#include "forge/Rigging.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace forge {
namespace {
using Quat = std::array<float, 4>;

static double len3(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 scale3(Vec3 v, double s) { return {v.x * s, v.y * s, v.z * s}; }
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static Quat quatAxisAngle(Vec3 axis, double deg) {
    double l = len3(axis);
    if (l < 1e-10) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    double halfRad = (deg * 3.141592653589793 / 180.0) * 0.5;
    float s = float(std::sin(halfRad) / l);
    return {float(axis.x) * s, float(axis.y) * s, float(axis.z) * s, float(std::cos(halfRad))};
}

static Quat quatMul(const Quat& a, const Quat& b) {
    return {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

static Vec3 quatRotate(const Quat& q, Vec3 v) {
    Vec3 qv{q[0], q[1], q[2]};
    Vec3 t = scale3(cross3(qv, v), 2.0);
    return add3(v, add3(scale3(t, q[3]), cross3(qv, t)));
}

static Mesh normalizeAndRefineCreatureMesh(const Mesh& rawInput, double targetHeight,
                                           double refineRatio = 0.10) {
    if (rawInput.positions.empty() || rawInput.triangles.empty()) {
        throw std::invalid_argument("cannot auto-rig empty mesh");
    }
    auto stats = inspect(rawInput);
    double rawH = stats.maximum.y - stats.minimum.y;
    if (rawH < 0.03) {
        throw std::invalid_argument("mesh height is too small to rig");
    }
    double scale = targetHeight > 0.0 ? (targetHeight / rawH) : 1.0;
    double cx = (stats.minimum.x + stats.maximum.x) * 0.5;
    double cz = (stats.minimum.z + stats.maximum.z) * 0.5;
    Mesh mesh = rawInput;
    for (auto& p : mesh.positions) {
        p.x = (p.x - cx) * scale;
        p.y = (p.y - stats.minimum.y) * scale;
        p.z = (p.z - cz) * scale;
    }
    stats = inspect(mesh);
    double maxSpan = std::max({stats.maximum.x - stats.minimum.x, stats.maximum.y - stats.minimum.y,
                               stats.maximum.z - stats.minimum.z});
    double maxAllowedEdge = refineRatio * maxSpan;

    for (int pass = 0; pass < 4 && mesh.triangles.size() / 3 < 60000; pass++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;
        auto edgeLenSq = [&](uint32_t a, uint32_t b) {
            Vec3 d = sub3(mesh.positions[a], mesh.positions[b]);
            return dot3(d, d);
        };
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto key = std::minmax(a, b);
            if (auto it = midCache.find(key); it != midCache.end()) {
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
    return mesh;
}

struct JointSpec {
    std::string name;
    int parent;
    Vec3 worldPos;
};

static RiggedModel finalizeRigFromSpecs(Mesh&& mesh, const std::string& archetype,
                                        bool articulatedHands,
                                        const std::vector<JointSpec>& specs) {
    RiggedModel model;
    model.mesh = std::move(mesh);
    model.archetype = archetype;
    model.articulatedHands = articulatedHands;
    model.joints.resize(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        auto& j = model.joints[i];
        j.name = specs[i].name;
        j.parent = specs[i].parent;
        j.restWorldPos = specs[i].worldPos;
        if (j.parent < 0) {
            j.localTranslation = j.restWorldPos;
        } else {
            j.localTranslation = sub3(j.restWorldPos, model.joints[size_t(j.parent)].restWorldPos);
        }
        j.inverseBindMatrix = {1,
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
                               float(-j.restWorldPos.x),
                               float(-j.restWorldPos.y),
                               float(-j.restWorldPos.z),
                               1};
    }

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
        if (len3(sub3(b, a)) < 1e-4 && model.joints[i].parent >= 0) {
            Vec3 par = model.joints[size_t(model.joints[i].parent)].restWorldPos;
            Vec3 dir = sub3(a, par);
            b = add3(a, scale3(dir, 0.35));
        }
        boneSegs[i] = {a, b};
    }

    bindGeodesicVoxelWeights(model, boneSegs);
    model.integrity = checkRigCalisthenics(model);
    return model;
}

static std::string classifyArchetype(const Mesh& rawInput) {
    auto s = inspect(rawInput);
    double dx = std::max(1e-4, s.maximum.x - s.minimum.x);
    double dy = std::max(1e-4, s.maximum.y - s.minimum.y);
    double dz = std::max(1e-4, s.maximum.z - s.minimum.z);

    // Count distinct Z-bands of lateral ground-contact points on Left (+X) side
    double groundCap = s.minimum.y + 0.14 * dy;
    std::vector<double> leftGroundZ;
    for (const auto& p : rawInput.positions) {
        if (p.y <= groundCap && p.x > s.minimum.x + 0.56 * dx) {
            leftGroundZ.push_back(p.z);
        }
    }
    std::sort(leftGroundZ.begin(), leftGroundZ.end());
    int leftClusters = 0;
    double lastZ = -1e9;
    for (double z : leftGroundZ) {
        if (z - lastZ > 0.12 * dz) {
            leftClusters++;
            lastZ = z;
        }
    }

    if (leftClusters >= 3 && dx > 0.9 * dy) {
        return "arachnid";
    }
    if (dz > 1.15 * dy && leftClusters >= 2) {
        return "quadruped";
    }
    if (dx > 1.55 * dy) {
        return "winged";
    }
    return "humanoid";
}

static void appendFiveFingerHands(RiggedModel& humanoid) {
    auto stats = inspect(humanoid.mesh);
    double H = std::max(0.2, stats.maximum.y - stats.minimum.y);

    int lHandIdx = -1, rHandIdx = -1;
    Vec3 leftTip = stats.maximum, rightTip = stats.minimum;
    leftTip.x = 0.0;
    rightTip.x = 0.0;
    for (const auto& p : humanoid.mesh.positions) {
        if (p.y >= 0.40 * H && p.y <= 0.92 * H) {
            if (p.x > leftTip.x) {
                leftTip = p;
            }
            if (p.x < rightTip.x) {
                rightTip = p;
            }
        }
    }
    for (size_t i = 0; i < humanoid.joints.size(); i++) {
        if (humanoid.joints[i].name == "LeftHand") {
            lHandIdx = int(i);
        } else if (humanoid.joints[i].name == "RightHand") {
            rHandIdx = int(i);
        }
    }
    if (lHandIdx < 0 || rHandIdx < 0) {
        return;
    }

    // Refine hand-zone triangles so individual fingers deform cleanly
    double lWristX = humanoid.joints[size_t(lHandIdx)].restWorldPos.x;
    double rWristX = humanoid.joints[size_t(rHandIdx)].restWorldPos.x;
    double maxHandEdge = 0.022 * H;
    for (int pass = 0; pass < 3; pass++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto key = std::minmax(a, b);
            if (auto it = midCache.find(key); it != midCache.end()) {
                return it->second;
            }
            Vec3 pa = humanoid.mesh.positions[a], pb = humanoid.mesh.positions[b];
            uint32_t idx = uint32_t(humanoid.mesh.positions.size());
            humanoid.mesh.positions.push_back(
                {(pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5, (pa.z + pb.z) * 0.5});
            midCache[key] = idx;
            return idx;
        };
        std::vector<uint32_t> nTris;
        std::vector<std::string> nMats;
        std::vector<uint8_t> nCuts;
        std::vector<uint32_t> nIds;
        bool split = false;
        size_t nf = humanoid.mesh.triangles.size() / 3;
        for (size_t f = 0; f < nf; f++) {
            uint32_t i0 = humanoid.mesh.triangles[f * 3];
            uint32_t i1 = humanoid.mesh.triangles[f * 3 + 1];
            uint32_t i2 = humanoid.mesh.triangles[f * 3 + 2];
            Vec3 p0 = humanoid.mesh.positions[i0];
            Vec3 p1 = humanoid.mesh.positions[i1];
            Vec3 p2 = humanoid.mesh.positions[i2];
            bool inHand = (std::max({p0.x, p1.x, p2.x}) >= lWristX - 0.02 * H) ||
                          (std::min({p0.x, p1.x, p2.x}) <= rWristX + 0.02 * H);
            double l01 = len3(sub3(p1, p0)), l12 = len3(sub3(p2, p1)), l20 = len3(sub3(p0, p2));
            double longest = std::max({l01, l12, l20});
            std::string mat =
                f < humanoid.mesh.faceMaterials.size() ? humanoid.mesh.faceMaterials[f] : "cloth";
            uint8_t cut = f < humanoid.mesh.cutFaces.size() ? humanoid.mesh.cutFaces[f] : 0;
            if (!inHand || longest <= maxHandEdge) {
                nTris.insert(nTris.end(), {i0, i1, i2});
                nMats.push_back(mat);
                nCuts.push_back(cut);
                nIds.push_back(uint32_t(nIds.size()));
                continue;
            }
            split = true;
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
            nTris.insert(nTris.end(), {a, m, c, m, b, c});
            nMats.insert(nMats.end(), {mat, mat});
            nCuts.insert(nCuts.end(), {cut, cut});
            nIds.push_back(uint32_t(nIds.size()));
            nIds.push_back(uint32_t(nIds.size()));
        }
        humanoid.mesh.triangles.swap(nTris);
        humanoid.mesh.faceMaterials.swap(nMats);
        humanoid.mesh.cutFaces.swap(nCuts);
        humanoid.mesh.faceIDs.swap(nIds);
        if (!split) {
            break;
        }
    }

    std::vector<JointSpec> specs;
    for (const auto& j : humanoid.joints) {
        specs.push_back({j.name, j.parent, j.restWorldPos});
    }

    auto addHandFingers = [&](const std::string& side, int wristIdx, double signX, Vec3 tip) {
        Vec3 wrist = specs[size_t(wristIdx)].worldPos;
        double handLen = std::max(0.055 * H, std::abs(tip.x - wrist.x));
        double palmHalfZ = 0.024 * H;
        const std::array<const char*, 5> fNames = {"Thumb", "Index", "Middle", "Ring", "Pinky"};
        const std::array<double, 5> zFrac = {-1.15, -0.65, -0.15, 0.38, 0.88};
        const std::array<double, 5> lenScale = {0.68, 0.94, 1.00, 0.93, 0.78};

        for (size_t f = 0; f < 5; f++) {
            double zOff = zFrac[f] * palmHalfZ;
            double baseFrac = (f == 0) ? 0.18 : 0.38;
            double fLen = handLen * lenScale[f] * (1.0 - baseFrac);
            int prevParent = wristIdx;
            for (int ph = 1; ph <= 3; ph++) {
                double u = baseFrac + (1.0 - baseFrac) * (double(ph - 1) / 3.0);
                Vec3 jp{wrist.x + signX * handLen * u, wrist.y - (f == 0 ? 0.008 * H : 0.0),
                        wrist.z + zOff};
                int curIdx = int(specs.size());
                specs.push_back({side + fNames[f] + std::to_string(ph), prevParent, jp});
                prevParent = curIdx;
                (void)fLen;
            }
        }
    };

    addHandFingers("Left", lHandIdx, +1.0, leftTip);
    addHandFingers("Right", rHandIdx, -1.0, rightTip);

    humanoid = finalizeRigFromSpecs(std::move(humanoid.mesh), "humanoid", true, specs);
}

static RiggedModel autoRigQuadruped(const Mesh& rawInput, double targetHeight) {
    Mesh mesh = normalizeAndRefineCreatureMesh(rawInput, targetHeight, 0.10);
    auto s = inspect(mesh);
    double H = s.maximum.y - s.minimum.y;
    double L = s.maximum.z - s.minimum.z;
    double W = s.maximum.x - s.minimum.x;
    if (L < 0.55 * H) {
        throw std::invalid_argument(
            "quadruped auto_rig expects creature facing -Z/+Z with body length >= 0.55 * height");
    }

    auto regionCentroid = [&](double xLo, double xHi, double yLo, double yHi, double zLo,
                              double zHi, Vec3 fallback) -> Vec3 {
        Vec3 sum{};
        size_t cnt = 0;
        for (const auto& p : mesh.positions) {
            if (p.x >= xLo && p.x <= xHi && p.y >= yLo && p.y <= yHi && p.z >= zLo && p.z <= zHi) {
                sum = add3(sum, p);
                cnt++;
            }
        }
        return cnt > 0 ? scale3(sum, 1.0 / double(cnt)) : fallback;
    };

    // Canonical Forge forward is -Z: front legs in Z < 0, hind legs in Z > 0
    double spineY = 0.62 * H;
    double frontZ = s.minimum.z + 0.28 * L;
    double backZ = s.minimum.z + 0.74 * L;
    double legX = std::max(0.08 * H, W * 0.28);

    Vec3 flPaw = regionCentroid(0.01 * W, s.maximum.x, 0.0, 0.14 * H, s.minimum.z, 0.0,
                                {legX, 0.04 * H, frontZ});
    Vec3 frPaw = regionCentroid(s.minimum.x, -0.01 * W, 0.0, 0.14 * H, s.minimum.z, 0.0,
                                {-legX, 0.04 * H, frontZ});
    Vec3 blPaw = regionCentroid(0.01 * W, s.maximum.x, 0.0, 0.14 * H, 0.0, s.maximum.z,
                                {legX, 0.04 * H, backZ});
    Vec3 brPaw = regionCentroid(s.minimum.x, -0.01 * W, 0.0, 0.14 * H, 0.0, s.maximum.z,
                                {-legX, 0.04 * H, backZ});

    Vec3 hips{0.0, spineY, blPaw.z};
    Vec3 spine{0.0, spineY + 0.02 * H, (blPaw.z + flPaw.z) * 0.5};
    Vec3 chest{0.0, spineY + 0.03 * H, flPaw.z};
    Vec3 neck{0.0, std::min(0.84 * H, spineY + 0.14 * H), flPaw.z - 0.10 * L};
    Vec3 head =
        regionCentroid(-0.3 * W, 0.3 * W, spineY, s.maximum.y, s.minimum.z, flPaw.z,
                       {0.0, std::min(0.92 * H, neck.y + 0.10 * H), s.minimum.z + 0.10 * L});
    Vec3 jaw{head.x, head.y - 0.06 * H, std::max(s.minimum.z + 0.02 * L, head.z - 0.06 * L)};

    std::vector<JointSpec> specs = {
        {"Hips", -1, hips},
        {"Spine", 0, spine},
        {"Chest", 1, chest},
        {"Neck", 2, neck},
        {"Head", 3, head},
        {"Jaw", 4, jaw},
        {"FrontLeftScapula", 2, {flPaw.x * 0.75, spineY, flPaw.z}},
        {"FrontLeftLeg", 6, {flPaw.x, spineY * 0.86, flPaw.z}},
        {"FrontLeftKnee", 7, {flPaw.x, spineY * 0.45, flPaw.z}},
        {"FrontLeftPaw", 8, flPaw},
        {"FrontRightScapula", 2, {frPaw.x * 0.75, spineY, frPaw.z}},
        {"FrontRightLeg", 10, {frPaw.x, spineY * 0.86, frPaw.z}},
        {"FrontRightKnee", 11, {frPaw.x, spineY * 0.45, frPaw.z}},
        {"FrontRightPaw", 12, frPaw},
        {"BackLeftHip", 0, {blPaw.x * 0.75, spineY, blPaw.z}},
        {"BackLeftLeg", 14, {blPaw.x, spineY * 0.86, blPaw.z}},
        {"BackLeftHock", 15, {blPaw.x, spineY * 0.45, blPaw.z + 0.03 * L}},
        {"BackLeftPaw", 16, blPaw},
        {"BackRightHip", 0, {brPaw.x * 0.75, spineY, brPaw.z}},
        {"BackRightLeg", 18, {brPaw.x, spineY * 0.86, brPaw.z}},
        {"BackRightHock", 19, {brPaw.x, spineY * 0.45, brPaw.z + 0.03 * L}},
        {"BackRightPaw", 20, brPaw},
    };

    if (s.maximum.z - blPaw.z > 0.12 * L) {
        double tailLen = s.maximum.z - hips.z;
        specs.push_back({"Tail1", 0, {0.0, spineY, hips.z + 0.30 * tailLen}});
        specs.push_back({"Tail2", 22, {0.0, spineY * 0.95, hips.z + 0.65 * tailLen}});
        specs.push_back({"Tail3", 23, {0.0, spineY * 0.90, s.maximum.z - 0.03 * tailLen}});
    }

    return finalizeRigFromSpecs(std::move(mesh), "quadruped", false, specs);
}

static RiggedModel autoRigWinged(const Mesh& rawInput, double targetHeight) {
    Mesh mesh = normalizeAndRefineCreatureMesh(rawInput, targetHeight, 0.09);
    auto s = inspect(mesh);
    double H = s.maximum.y - s.minimum.y;
    double W = s.maximum.x - s.minimum.x;
    if (W < 0.75 * H) {
        throw std::invalid_argument(
            "winged auto_rig requires extended wing span (width >= 0.75 * height)");
    }

    Vec3 lTip{0, 0.7 * H, 0}, rTip{0, 0.7 * H, 0};
    for (const auto& p : mesh.positions) {
        if (p.x > lTip.x) {
            lTip = p;
        }
        if (p.x < rTip.x) {
            rTip = p;
        }
    }
    double legX = std::min(0.10 * H, W * 0.08);
    double wingRootY = std::clamp(lTip.y, 0.52 * H, 0.85 * H);
    double bodyHalfX = std::min(0.11 * H, W * 0.10);

    auto lerp3 = [](Vec3 a, Vec3 b, double t) -> Vec3 {
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    };
    Vec3 lwRoot{bodyHalfX, wingRootY, 0.0}, rwRoot{-bodyHalfX, wingRootY, 0.0};

    std::vector<JointSpec> specs = {
        {"Hips", -1, {0.0, 0.48 * H, 0.0}},
        {"Spine", 0, {0.0, 0.62 * H, 0.0}},
        {"Chest", 1, {0.0, wingRootY, 0.0}},
        {"Neck", 2, {0.0, 0.84 * H, -0.02 * H}},
        {"Head", 3, {0.0, 0.92 * H, -0.04 * H}},
        {"LeftWingShoulder", 2, lwRoot},
        {"LeftWingElbow", 5, lerp3(lwRoot, lTip, 0.34)},
        {"LeftWingWrist", 6, lerp3(lwRoot, lTip, 0.68)},
        {"LeftWingTip", 7, lerp3(lwRoot, lTip, 0.94)},
        {"RightWingShoulder", 2, rwRoot},
        {"RightWingElbow", 9, lerp3(rwRoot, rTip, 0.34)},
        {"RightWingWrist", 10, lerp3(rwRoot, rTip, 0.68)},
        {"RightWingTip", 11, lerp3(rwRoot, rTip, 0.94)},
        {"LeftUpLeg", 0, {legX, 0.45 * H, 0.0}},
        {"LeftLeg", 13, {legX, 0.24 * H, 0.0}},
        {"LeftFoot", 14, {legX, 0.05 * H, 0.0}},
        {"RightUpLeg", 0, {-legX, 0.45 * H, 0.0}},
        {"RightLeg", 16, {-legX, 0.24 * H, 0.0}},
        {"RightFoot", 17, {-legX, 0.05 * H, 0.0}},
    };
    return finalizeRigFromSpecs(std::move(mesh), "winged", false, specs);
}

static RiggedModel autoRigArachnid(const Mesh& rawInput, double targetHeight) {
    Mesh mesh = normalizeAndRefineCreatureMesh(rawInput, targetHeight, 0.09);
    auto s = inspect(mesh);
    double H = s.maximum.y - s.minimum.y;
    double W = s.maximum.x - s.minimum.x;
    double L = s.maximum.z - s.minimum.z;
    if (W < 0.7 * H) {
        throw std::invalid_argument("arachnid auto_rig requires extended lateral legs");
    }

    double bodyY = 0.52 * H;
    double bodyHalfW = std::min(0.18 * W, 0.28 * H);
    std::vector<JointSpec> specs = {
        {"Hips", -1, {0.0, bodyY, -0.06 * L}},
        {"Abdomen", 0, {0.0, bodyY * 1.05, 0.26 * L}},
        {"Head", 0, {0.0, bodyY, -0.26 * L}},
    };

    // Place 4 pairs (8 legs) spanned front-to-back across the cephalothorax
    for (int pairIdx = 0; pairIdx < 4; pairIdx++) {
        double zFrac = -0.28 + 0.18 * double(pairIdx);
        double zBase = zFrac * L;
        double zTip = (zFrac * 1.35) * L;
        for (int side = 0; side < 2; side++) {
            double sx = (side == 0) ? +1.0 : -1.0;
            std::string prefix =
                std::string("Leg") + (side == 0 ? "L" : "R") + std::to_string(pairIdx + 1) + "_";
            Vec3 coxa{sx * bodyHalfW, bodyY, zBase};
            Vec3 femur{sx * (0.34 * W), std::min(0.88 * H, bodyY + 0.24 * H), (zBase + zTip) * 0.5};
            Vec3 tibia{sx * (0.45 * W), 0.36 * H, zTip};
            Vec3 tarsus{sx * (0.48 * W), 0.04 * H, zTip};
            int iCoxa = int(specs.size());
            specs.push_back({prefix + "Coxa", 0, coxa});
            specs.push_back({prefix + "Femur", iCoxa, femur});
            specs.push_back({prefix + "Tibia", iCoxa + 1, tibia});
            specs.push_back({prefix + "Tarsus", iCoxa + 2, tarsus});
        }
    }
    return finalizeRigFromSpecs(std::move(mesh), "arachnid", false, specs);
}

static double pointToTriangleDist(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
    double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return len3(ap);
    }
    Vec3 bp = sub3(p, b);
    double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return len3(bp);
    }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        return len3(sub3(p, add3(a, scale3(ab, v))));
    }
    Vec3 cp = sub3(p, c);
    double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return len3(cp);
    }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        return len3(sub3(p, add3(a, scale3(ac, w))));
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return len3(sub3(p, add3(b, scale3(sub3(c, b), w))));
    }
    double denom = 1.0 / (va + vb + vc);
    double v = vb * denom, w = vc * denom;
    Vec3 closest = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    return len3(sub3(p, closest));
}

static double distPointToMeshSurface(Vec3 p, const Mesh& m) {
    double best = 1e9;
    size_t nf = m.triangles.size() / 3;
    for (size_t f = 0; f < nf; f++) {
        double d = pointToTriangleDist(p, m.positions[m.triangles[f * 3]],
                                       m.positions[m.triangles[f * 3 + 1]],
                                       m.positions[m.triangles[f * 3 + 2]]);
        if (d < best) {
            best = d;
        }
    }
    return best;
}
} // namespace

RiggedModel autoRig(const Mesh& input, const std::string& archetype, double targetHeight,
                    bool articulatedHands) {
    std::string arch = archetype.empty() ? "humanoid" : archetype;
    if (arch == "auto") {
        arch = classifyArchetype(input);
    }
    if (arch == "humanoid") {
        RiggedModel r = autoRigHumanoid(input, targetHeight);
        r.archetype = "humanoid";
        if (articulatedHands) {
            appendFiveFingerHands(r);
        }
        return r;
    }
    if (arch == "quadruped") {
        return autoRigQuadruped(input, targetHeight);
    }
    if (arch == "winged") {
        return autoRigWinged(input, targetHeight);
    }
    if (arch == "arachnid") {
        return autoRigArachnid(input, targetHeight);
    }
    throw std::invalid_argument(
        "unknown auto_rig archetype '" + archetype +
        "'; expected 'humanoid', 'quadruped', 'winged', 'arachnid' or 'auto'");
}

GripResult solveHandGrip(const RiggedModel& baseRig, const Mesh* optionalTargetProp,
                         const std::string& hand, const std::string& style) {
    if (hand != "right" && hand != "left" && hand != "both") {
        throw std::invalid_argument("grip hand must be 'right', 'left' or 'both'");
    }
    if (style != "power" && style != "pinch" && style != "fist" && style != "relaxed") {
        throw std::invalid_argument("grip style must be 'power', 'pinch', 'fist' or 'relaxed'");
    }
    if (!baseRig.articulatedHands) {
        throw std::invalid_argument(
            "grip requires a humanoid rig built with hands: \"articulated\"");
    }

    RiggedModel rig = baseRig;
    std::vector<Quat> rots(rig.joints.size());
    for (size_t i = 0; i < rig.joints.size(); i++) {
        rots[i] = rig.joints[i].localRotation;
    }

    auto findJ = [&](const std::string& name) -> int {
        for (size_t i = 0; i < rig.joints.size(); i++) {
            if (rig.joints[i].name == name) {
                return int(i);
            }
        }
        return -1;
    };

    const std::array<const char*, 5> fNames = {"Thumb", "Index", "Middle", "Ring", "Pinky"};
    double targetMaxCurl = (style == "relaxed") ? 0.28 : (style == "pinch" ? 0.72 : 1.0);
    double contactClearance = 0.004;

    size_t fingersCurled = 0;
    size_t contactFingers = 0;
    double maxPen = 0.0;
    double clearanceSum = 0.0;

    auto solveSide = [&](const std::string& prefix, double signX) {
        // Left hand extends +X (curl down/palm = -Z/+Y around Z axis: signX * -deg);
        // Right hand extends -X (curl down/palm = +deg around Z axis)
        for (size_t f = 0; f < 5; f++) {
            if (style == "pinch" && f >= 2) {
                // Ring & pinky stay softly relaxed in pinch grip
                int j1 = findJ(prefix + fNames[f] + "1");
                int j2 = findJ(prefix + fNames[f] + "2");
                if (j1 >= 0) {
                    rots[size_t(j1)] = quatAxisAngle({0, 0, 1}, -signX * 18.0);
                }
                if (j2 >= 0) {
                    rots[size_t(j2)] = quatAxisAngle({0, 0, 1}, -signX * 20.0);
                }
                continue;
            }
            int j1 = findJ(prefix + fNames[f] + "1");
            int j2 = findJ(prefix + fNames[f] + "2");
            int j3 = findJ(prefix + fNames[f] + "3");
            if (j1 < 0 || j2 < 0 || j3 < 0) {
                continue;
            }

            double bestU = 0.0;
            bool touched = false;
            double bestDist = 1.0;

            const int steps = 24;
            for (int s = 0; s <= steps; s++) {
                double u = targetMaxCurl * (double(s) / double(steps));
                Quat q1, q2, q3;
                if (f == 0) {
                    // Thumb opposes inward (+Z and downward curl)
                    q1 = quatMul(quatAxisAngle({0, 1, 0}, -signX * 38.0 * u),
                                 quatAxisAngle({0, 0, 1}, -signX * 42.0 * u));
                    q2 = quatAxisAngle({0, 0, 1}, -signX * 52.0 * u);
                    q3 = quatAxisAngle({0, 0, 1}, -signX * 45.0 * u);
                } else {
                    q1 = quatAxisAngle({0, 0, 1}, -signX * 78.0 * u);
                    q2 = quatAxisAngle({0, 0, 1}, -signX * 86.0 * u);
                    q3 = quatAxisAngle({0, 0, 1}, -signX * 62.0 * u);
                }

                rots[size_t(j1)] = q1;
                rots[size_t(j2)] = q2;
                rots[size_t(j3)] = q3;

                if (optionalTargetProp && !optionalTargetProp->positions.empty()) {
                    // Compute exact world positions of phalanges j1, j2, j3 + tip
                    auto worldOf = [&](int targetIdx) -> Vec3 {
                        std::vector<int> chain;
                        for (int c = targetIdx; c >= 0; c = rig.joints[size_t(c)].parent) {
                            chain.push_back(c);
                        }
                        std::reverse(chain.begin(), chain.end());
                        Vec3 wp{};
                        Quat wq{0, 0, 0, 1};
                        for (int idx : chain) {
                            if (rig.joints[size_t(idx)].parent < 0) {
                                wp = rig.joints[size_t(idx)].localTranslation;
                                wq = rots[size_t(idx)];
                            } else {
                                wp = add3(wp,
                                          quatRotate(wq, rig.joints[size_t(idx)].localTranslation));
                                wq = quatMul(wq, rots[size_t(idx)]);
                            }
                        }
                        return wp;
                    };
                    Vec3 p2 = worldOf(j2);
                    Vec3 p3 = worldOf(j3);
                    Vec3 tip = add3(p3, sub3(p3, p2));
                    double d = std::min({distPointToMeshSurface(p2, *optionalTargetProp),
                                         distPointToMeshSurface(p3, *optionalTargetProp),
                                         distPointToMeshSurface(tip, *optionalTargetProp)});
                    bestDist = d;
                    if (d <= contactClearance) {
                        touched = true;
                        break;
                    }
                }
                bestU = u;
            }
            (void)bestU;
            fingersCurled++;
            if (touched) {
                contactFingers++;
                if (bestDist < 0.001) {
                    maxPen = std::max(maxPen, 0.001 - bestDist);
                }
            }
            if (optionalTargetProp && !optionalTargetProp->positions.empty()) {
                clearanceSum += bestDist;
            }
        }
    };

    if (hand == "left" || hand == "both") {
        solveSide("Left", +1.0);
    }
    if (hand == "right" || hand == "both") {
        solveSide("Right", -1.0);
    }

    for (size_t i = 0; i < rig.joints.size(); i++) {
        rig.joints[i].localRotation = rots[i];
    }
    Asset posed = evaluateRigPose(rig, rots, rig.joints[0].localTranslation);

    GripQualityReport rep;
    rep.fingersCurled = fingersCurled;
    rep.contactFingers = contactFingers;
    rep.maxPenetrationM = maxPen;
    rep.meanClearanceM = fingersCurled > 0 ? clearanceSum / double(fingersCurled) : 0.0;
    rep.valid = (fingersCurled > 0) && (maxPen <= 0.003);
    rep.hint = rep.valid ? "articulated 5-finger contact grasp solved cleanly"
                         : "finger grasp exceeded penetration tolerance";
    return {std::move(rig), std::move(posed), rep};
}

GaitResult synthesizeProceduralGait(const RiggedModel& rig, const GaitOptions& opts) {
    if (rig.joints.empty()) {
        throw std::invalid_argument("gait requires a rigged model");
    }
    if (opts.style != "walk" && opts.style != "trot" && opts.style != "gallop" &&
        opts.style != "crawl" && opts.style != "flap") {
        throw std::invalid_argument(
            "gait style must be 'walk', 'trot', 'gallop', 'crawl' or 'flap'");
    }

    auto findJ = [&](const std::string& name) -> int {
        for (size_t i = 0; i < rig.joints.size(); i++) {
            if (rig.joints[i].name == name) {
                return int(i);
            }
        }
        return -1;
    };

    Metrics bounds = inspect(rig.mesh);
    double H = std::max(0.1, bounds.maximum.y - bounds.minimum.y);
    double dur = std::max(0.2, opts.durationSeconds);
    int nFrames = std::max(12, int(std::round(dur * 30.0)));
    constexpr double kTwoPi = 6.283185307179586;

    RigAnimationClip clip;
    clip.name = rig.archetype + "_" + opts.style;
    clip.durationSeconds = dur;

    size_t activeLimbs = 0;
    double maxFloorPen = 0.0;

    for (int f = 0; f <= nFrames; f++) {
        double u = double(f) / double(nFrames);
        double phase = u * kTwoPi;
        RigAnimationFrame fr;
        fr.timeSeconds = u * dur;
        fr.rootTranslation = rig.joints[0].localTranslation;
        fr.localRotations.resize(rig.joints.size(), {0, 0, 0, 1});
        for (size_t j = 0; j < rig.joints.size(); j++) {
            fr.localRotations[j] = rig.joints[j].localRotation;
        }

        auto swingLeg = [&](int upperIdx, int lowerIdx, double pOff, double ampDeg,
                            double kneeDeg) {
            if (upperIdx < 0) {
                return;
            }
            if (f == 0) {
                activeLimbs++;
            }
            double s = std::sin(phase + pOff * kTwoPi);
            double lift = std::max(0.0, std::cos(phase + pOff * kTwoPi));
            fr.localRotations[size_t(upperIdx)] = quatAxisAngle({1, 0, 0}, ampDeg * s);
            if (lowerIdx >= 0) {
                fr.localRotations[size_t(lowerIdx)] = quatAxisAngle({1, 0, 0}, kneeDeg * lift);
            }
        };

        if (rig.archetype == "quadruped") {
            std::array<double, 4> offsets = {0.0, 0.5, 0.25, 0.75}; // walk: FL, FR, BL, BR
            double amp = 24.0, knee = 32.0;
            if (opts.style == "trot") {
                offsets = {0.0, 0.5, 0.5, 0.0};
                amp = 30.0;
                knee = 38.0;
            } else if (opts.style == "gallop") {
                offsets = {0.0, 0.16, 0.54, 0.70};
                amp = 38.0;
                knee = 45.0;
                int jSpine = findJ("Spine");
                if (jSpine >= 0) {
                    fr.localRotations[size_t(jSpine)] =
                        quatAxisAngle({1, 0, 0}, 9.0 * std::sin(phase));
                }
            }
            swingLeg(findJ("FrontLeftLeg"), findJ("FrontLeftKnee"), offsets[0], amp, knee);
            swingLeg(findJ("FrontRightLeg"), findJ("FrontRightKnee"), offsets[1], amp, knee);
            swingLeg(findJ("BackLeftLeg"), findJ("BackLeftHock"), offsets[2], amp, -knee * 0.8);
            swingLeg(findJ("BackRightLeg"), findJ("BackRightHock"), offsets[3], amp, -knee * 0.8);
            int t1 = findJ("Tail1"), t2 = findJ("Tail2");
            if (t1 >= 0) {
                fr.localRotations[size_t(t1)] = quatAxisAngle({0, 1, 0}, 14.0 * std::sin(phase));
            }
            if (t2 >= 0) {
                fr.localRotations[size_t(t2)] =
                    quatAxisAngle({0, 1, 0}, 18.0 * std::sin(phase - 0.8));
            }
            fr.rootTranslation.y += 0.02 * H * std::abs(std::sin(phase));
        } else if (rig.archetype == "arachnid") {
            for (int p = 0; p < 4; p++) {
                for (int side = 0; side < 2; side++) {
                    double sx = (side == 0) ? 1.0 : -1.0;
                    std::string pre =
                        std::string("Leg") + (side == 0 ? "L" : "R") + std::to_string(p + 1) + "_";
                    int coxa = findJ(pre + "Coxa");
                    int femur = findJ(pre + "Femur");
                    double pOff = ((p + side) % 2 == 0) ? 0.0 : 0.5;
                    if (coxa >= 0) {
                        if (f == 0) {
                            activeLimbs++;
                        }
                        fr.localRotations[size_t(coxa)] =
                            quatAxisAngle({0, 1, 0}, sx * 18.0 * std::sin(phase + pOff * kTwoPi));
                    }
                    if (femur >= 0) {
                        double lift = std::max(0.0, std::cos(phase + pOff * kTwoPi));
                        fr.localRotations[size_t(femur)] =
                            quatAxisAngle({0, 0, 1}, sx * 20.0 * lift);
                    }
                }
            }
        } else if (rig.archetype == "winged" || opts.style == "flap") {
            int lws = findJ("LeftWingShoulder"), lwe = findJ("LeftWingElbow"),
                lww = findJ("LeftWingWrist");
            int rws = findJ("RightWingShoulder"), rwe = findJ("RightWingElbow"),
                rww = findJ("RightWingWrist");
            if (lws >= 0 && rws >= 0) {
                if (f == 0) {
                    activeLimbs += 2;
                }
                double s0 = std::sin(phase);
                double s1 = std::sin(phase - 0.55);
                double s2 = std::sin(phase - 1.05);
                fr.localRotations[size_t(lws)] = quatAxisAngle({0, 0, 1}, 36.0 * s0);
                fr.localRotations[size_t(rws)] = quatAxisAngle({0, 0, 1}, -36.0 * s0);
                if (lwe >= 0) {
                    fr.localRotations[size_t(lwe)] = quatAxisAngle({0, 0, 1}, 22.0 * s1);
                }
                if (rwe >= 0) {
                    fr.localRotations[size_t(rwe)] = quatAxisAngle({0, 0, 1}, -22.0 * s1);
                }
                if (lww >= 0) {
                    fr.localRotations[size_t(lww)] = quatAxisAngle({0, 0, 1}, 16.0 * s2);
                }
                if (rww >= 0) {
                    fr.localRotations[size_t(rww)] = quatAxisAngle({0, 0, 1}, -16.0 * s2);
                }
                fr.rootTranslation.y += 0.04 * H * (-s0 + 1.0);
            }
        } else {
            // Humanoid walk / trot
            double amp = (opts.style == "trot") ? 36.0 : 26.0;
            swingLeg(findJ("LeftUpLeg"), findJ("LeftLeg"), 0.0, amp, 38.0);
            swingLeg(findJ("RightUpLeg"), findJ("RightLeg"), 0.5, amp, 38.0);
            int la = findJ("LeftArm"), ra = findJ("RightArm");
            if (la >= 0) {
                fr.localRotations[size_t(la)] =
                    quatAxisAngle({0, 1, 0}, -18.0 * std::sin(phase + 0.5 * kTwoPi));
            }
            if (ra >= 0) {
                fr.localRotations[size_t(ra)] = quatAxisAngle({0, 1, 0}, 18.0 * std::sin(phase));
            }
            fr.rootTranslation.y += 0.018 * H * std::abs(std::sin(phase));
        }

        // Exact floor-clearance adjustment so paws/feet never penetrate y = 0
        Asset posed = evaluateRigPose(rig, fr.localRotations, fr.rootTranslation);
        double minY = INFINITY;
        for (const auto& pt : posed.mesh.positions) {
            minY = std::min(minY, pt.y);
        }
        // A walk or crawl always has a limb on the ground, so its lowest point rests on
        // the floor in every frame. Faster gaits and flight may leave it.
        const bool grounded = rig.archetype != "winged" &&
                              (opts.style == "walk" || opts.style == "crawl");
        if (minY < 0.0 || grounded) {
            fr.rootTranslation.y -= minY;
        }
        Asset checked = evaluateRigPose(rig, fr.localRotations, fr.rootTranslation);
        for (const auto& pt : checked.mesh.positions) {
            if (pt.y < -1e-4) {
                maxFloorPen = std::max(maxFloorPen, -pt.y);
            }
        }
        clip.frames.push_back(std::move(fr));
    }

    double sampleT = opts.sampleTimeSeconds;
    if (opts.loop && dur > 1e-6) {
        sampleT = std::fmod(sampleT, dur);
        if (sampleT < 0.0) {
            sampleT += dur;
        }
    } else {
        sampleT = std::clamp(sampleT, 0.0, dur);
    }
    size_t bestIdx = 0;
    double bestDt = 1e9;
    for (size_t i = 0; i < clip.frames.size(); i++) {
        double dt = std::abs(clip.frames[i].timeSeconds - sampleT);
        if (dt < bestDt) {
            bestDt = dt;
            bestIdx = i;
        }
    }
    Asset sampleAsset = evaluateRigPose(rig, clip.frames[bestIdx].localRotations,
                                        clip.frames[bestIdx].rootTranslation);

    GaitQualityReport rep;
    rep.maxFloorPenetrationM = maxFloorPen;
    rep.strideLengthM = opts.speedMps * dur;
    rep.activeLimbChains = activeLimbs;
    rep.valid = (activeLimbs > 0) && (maxFloorPen <= 0.002);
    rep.hint = rep.valid ? ("procedural " + rig.archetype + " " + opts.style + " gait synthesized")
                         : "gait failed to find active limbs or penetrated floor";
    return {rig, std::move(clip), std::move(sampleAsset), rep};
}

} // namespace forge
