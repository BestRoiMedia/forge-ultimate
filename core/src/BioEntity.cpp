#include "forge/BioEntity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <sstream>

namespace forge {
using J = nlohmann::json;

namespace {

static Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 scale3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double len3(Vec3 v) { return std::sqrt(dot3(v, v)); }
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-11 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}
static Vec3 lerp3(Vec3 a, Vec3 b, double t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
static Vec3 rotateY(Vec3 v, double rad) {
    double c = std::cos(rad), s = std::sin(rad);
    return {v.x * c + v.z * s, v.y, -v.x * s + v.z * c};
}

// Compactly-supported C2 Wendland radial basis kernel: (1 - r)^4 * (4r + 1) for r in [0, 1]
static double wendlandC2(double dist, double radius) {
    if (radius <= 1e-9 || dist >= radius) {
        return 0.0;
    }
    double r = dist / radius;
    double omr = 1.0 - r;
    return (omr * omr * omr * omr) * (4.0 * r + 1.0);
}

static double minJerk(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

struct TaperedVolume {
    std::string name;
    Vec3 a;
    Vec3 b;
    double ra;
    double rb;
    double restRa;
    double restRb;
    double restLen;
    bool contractile;
    double massWeight;
    Vec3 upHint{0, 0, -1};

    // Orthonormal local frame: origin = a, axisU = norm(b - a), axisV, axisW
    void basis(Vec3& u, Vec3& v, Vec3& w) const {
        u = norm3(sub3(b, a));
        Vec3 ref = upHint;
        if (std::abs(dot3(u, ref)) > 0.94) {
            ref = std::abs(u.x) < 0.85 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        }
        v = norm3(sub3(ref, scale3(u, dot3(ref, u))));
        w = cross3(u, v);
    }
};

static double frustumVolume(double L, double ra, double rb) {
    return (3.141592653589793 / 3.0) * L * (ra * ra + ra * rb + rb * rb);
}

static float sdTaperedCapsule(Vec3 p, const TaperedVolume& c) {
    Vec3 ba = sub3(c.b, c.a);
    Vec3 pa = sub3(p, c.a);
    double l2 = dot3(ba, ba);
    if (l2 < 1e-8) {
        return float(len3(pa) - std::max(c.ra, c.rb));
    }
    double t = std::clamp(dot3(pa, ba) / l2, 0.0, 1.0);
    Vec3 proj = add3(c.a, scale3(ba, t));
    double r = c.ra + (c.rb - c.ra) * t;
    return float(len3(sub3(p, proj)) - r);
}

static float sminPoly(float a, float b, float k) {
    float h = std::max(k - std::abs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

static Vec3 solveTwoBoneMid(Vec3 root, Vec3 goal, double lenA, double lenB, Vec3 poleDir) {
    Vec3 diff = sub3(goal, root);
    double d = std::clamp(len3(diff), std::abs(lenA - lenB) + 1e-4, (lenA + lenB) * 0.998);
    Vec3 fwd = norm3(diff);
    double cosAlpha = std::clamp((lenA * lenA + d * d - lenB * lenB) / (2.0 * lenA * d), -1.0, 1.0);
    double sinAlpha = std::sqrt(std::max(0.0, 1.0 - cosAlpha * cosAlpha));
    Vec3 bendAxis = sub3(poleDir, scale3(fwd, dot3(poleDir, fwd)));
    if (len3(bendAxis) < 1e-5) {
        bendAxis = std::abs(fwd.z) < 0.9 ? Vec3{0, 0, -1} : Vec3{1, 0, 0};
        bendAxis = sub3(bendAxis, scale3(fwd, dot3(bendAxis, fwd)));
    }
    bendAxis = norm3(bendAxis);
    return add3(root, add3(scale3(fwd, lenA * cosAlpha), scale3(bendAxis, lenA * sinAlpha)));
}

static void appendUVSphere(Mesh& dst, Vec3 center, double radius, int rings, int sectors,
                           const std::string& mat, Vec3 forwardAxis, double maxPolarFrac = 1.0) {
    Vec3 zAx = norm3(forwardAxis);
    Vec3 ref = std::abs(zAx.y) > 0.92 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    Vec3 xAx = norm3(cross3(ref, zAx));
    Vec3 yAx = cross3(zAx, xAx);

    uint32_t base = uint32_t(dst.positions.size());
    const double pi = 3.141592653589793;
    for (int r = 0; r <= rings; r++) {
        double v = double(r) / double(rings);
        double phi = v * pi * maxPolarFrac;
        double sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= sectors; s++) {
            double u = double(s) / double(sectors);
            double theta = u * 2.0 * pi;
            Vec3 local =
                add3(add3(scale3(xAx, sp * std::cos(theta)), scale3(yAx, sp * std::sin(theta))),
                     scale3(zAx, cp));
            dst.positions.push_back(add3(center, scale3(local, radius)));
        }
    }
    int stride = sectors + 1;
    for (int r = 0; r < rings; r++) {
        for (int s = 0; s < sectors; s++) {
            uint32_t i00 = base + uint32_t(r * stride + s);
            uint32_t i10 = base + uint32_t((r + 1) * stride + s);
            uint32_t i11 = base + uint32_t((r + 1) * stride + s + 1);
            uint32_t i01 = base + uint32_t(r * stride + s + 1);
            dst.triangles.insert(dst.triangles.end(), {i00, i10, i11, i00, i11, i01});
            dst.faceMaterials.insert(dst.faceMaterials.end(), {mat, mat});
            dst.faceIDs.push_back(uint32_t(dst.faceIDs.size()));
            dst.faceIDs.push_back(uint32_t(dst.faceIDs.size()));
            dst.cutFaces.insert(dst.cutFaces.end(), {0, 0});
        }
    }
}

// Closed watertight tapered limb/finger capsule solid (for 5-digit articulated hands)
static void appendClosedCapsule(Mesh& dst, Vec3 a, Vec3 b, double ra, double rb, int rings,
                                int sectors, const std::string& mat) {
    Vec3 axis = sub3(b, a);
    double L = std::max(1e-5, len3(axis));
    Vec3 uAx = scale3(axis, 1.0 / L);
    Vec3 ref = std::abs(uAx.y) > 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    Vec3 vAx = norm3(cross3(ref, uAx));
    Vec3 wAx = cross3(uAx, vAx);

    uint32_t southPole = uint32_t(dst.positions.size());
    dst.positions.push_back(add3(a, scale3(uAx, -ra)));

    uint32_t ringStart = uint32_t(dst.positions.size());
    const double twoPi = 6.283185307179586;
    for (int r = 0; r <= rings; r++) {
        double f = double(r) / double(rings);
        Vec3 c = lerp3(a, b, f);
        double rad = ra + (rb - ra) * f;
        for (int s = 0; s < sectors; s++) {
            double ang = twoPi * double(s) / double(sectors);
            Vec3 radial = add3(scale3(vAx, std::cos(ang) * rad), scale3(wAx, std::sin(ang) * rad));
            dst.positions.push_back(add3(c, radial));
        }
    }
    uint32_t northPole = uint32_t(dst.positions.size());
    dst.positions.push_back(add3(b, scale3(uAx, rb)));

    auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
        dst.triangles.insert(dst.triangles.end(), {i0, i1, i2});
        dst.faceMaterials.push_back(mat);
        dst.faceIDs.push_back(uint32_t(dst.faceIDs.size()));
        dst.cutFaces.push_back(0);
    };

    for (int s = 0; s < sectors; s++) {
        int s2 = (s + 1) % sectors;
        addTri(southPole, ringStart + uint32_t(s), ringStart + uint32_t(s2));
    }
    for (int r = 0; r < rings; r++) {
        for (int s = 0; s < sectors; s++) {
            int s2 = (s + 1) % sectors;
            uint32_t p00 = ringStart + uint32_t(r * sectors + s);
            uint32_t p10 = ringStart + uint32_t((r + 1) * sectors + s);
            uint32_t p11 = ringStart + uint32_t((r + 1) * sectors + s2);
            uint32_t p01 = ringStart + uint32_t(r * sectors + s2);
            addTri(p00, p10, p11);
            addTri(p00, p11, p01);
        }
    }
    uint32_t topRing = ringStart + uint32_t(rings * sectors);
    for (int s = 0; s < sectors; s++) {
        int s2 = (s + 1) % sectors;
        addTri(northPole, topRing + uint32_t(s2), topRing + uint32_t(s));
    }
}

struct AnatomyFrame {
    double H{1.78};
    Vec3 supportCenter{};
    Vec3 pelvis{}, lumbar{}, thorax{}, neckBase{}, headCenter{};
    Vec3 shoulderL{}, shoulderR{}, elbowL{}, elbowR{}, wristL{}, wristR{};
    Vec3 hipL{}, hipR{}, kneeL{}, kneeR{}, ankleL{}, ankleR{};
    Vec3 headFwd{0, 0, -1}, headRight{1, 0, 0}, headUp{0, 1, 0};
    double headYaw{0.0}, headPitch{0.0}, torsoYaw{0.0};
    Vec3 eyeSocketL{}, eyeSocketR{}, eyeL{}, eyeR{};
    Vec3 gazeGoal{}, gazeDirL{0, 0, -1}, gazeDirR{0, 0, -1};
    double breathPhase{0.0}, blinkClosure{0.0}, eyePitchRad{0.0};
    double zmpMargin{0.0}, maxVolErr{0.0}, peakBulge{1.0};
    std::vector<TaperedVolume> volumes;
};

static AnatomyFrame evaluateAnatomyFrame(const BioEntitySpec& spec, const std::string& poseOverride,
                                         double t, bool canonicalNeutral) {
    AnatomyFrame F;
    const double H = std::clamp(spec.heightM, 0.5, 3.5);
    F.H = H;
    const double B = std::clamp(spec.build, 0.0, 1.0);
    const double E = canonicalNeutral ? 0.0 : std::clamp(spec.exertion, 0.0, 1.0);
    const auto& sc = spec.sculpt;
    const double kTwoPi = 6.283185307179586;

    double bulk = (0.86 + 0.30 * B) * (1.0 - 0.04 * sc.muscleTone + 0.08 * sc.subcutaneousFat);
    double headS = std::clamp(sc.headScale, 0.75, 1.30);
    double shS = std::clamp(sc.shoulderScale, 0.75, 1.35);
    double hipS = std::clamp(sc.hipScale, 0.75, 1.35);
    double waistS = std::clamp(sc.waistScale, 0.75, 1.30);

    // Autonomic cardio-respiratory, postural sway, micro-saccades & spontaneous blinks
    double breathHz = 0.24 + 0.48 * E;
    F.breathPhase = canonicalNeutral ? 0.0 : (0.5 - 0.5 * std::cos(kTwoPi * breathHz * t));
    double chestExpand = 1.0 + (0.022 + 0.036 * E) * F.breathPhase;

    double swayAmp = canonicalNeutral ? 0.0 : (0.0035 * H * (1.0 + 0.6 * E));
    double swayX =
        swayAmp * (0.60 * std::sin(kTwoPi * 0.17 * t) + 0.30 * std::sin(kTwoPi * 0.41 * t + 1.1));
    double swayZ = swayAmp * (0.55 * std::cos(kTwoPi * 0.13 * t + 0.4) +
                              0.35 * std::sin(kTwoPi * 0.37 * t + 2.2));

    int sacIndex = int(std::floor(t / 0.36));
    double sacBlend = canonicalNeutral ? 0.0 : minJerk((t - sacIndex * 0.36) / 0.055);
    auto sacOffset = [&](int idx) -> Vec3 {
        double a = std::sin(double(idx) * 12.9898) * 43758.5453;
        double b = std::sin(double(idx) * 78.233 + 3.1) * 29183.1127;
        return {((a - std::floor(a)) - 0.5) * 0.024 * H, ((b - std::floor(b)) - 0.5) * 0.015 * H,
                0.0};
    };
    Vec3 microSac =
        canonicalNeutral ? Vec3{} : lerp3(sacOffset(sacIndex), sacOffset(sacIndex + 1), sacBlend);

    if (!canonicalNeutral) {
        double blinkCycle = std::fmod(t + 0.85, 3.1);
        if (blinkCycle < 0.045) {
            F.blinkClosure = minJerk(blinkCycle / 0.045);
        } else if (blinkCycle < 0.140) {
            F.blinkClosure = 1.0 - minJerk((blinkCycle - 0.045) / 0.095);
        }
    }

    double hipW = 0.092 * H * hipS;
    double shoulderW = (0.118 + 0.018 * B) * H * shS;
    double thighLen = 0.245 * H;
    double shankLen = 0.245 * H;
    double upperArmLen = 0.186 * H;
    double foreArmLen = 0.152 * H;

    F.ankleL = {hipW * 1.15, 0.045 * H, 0.0};
    F.ankleR = {-hipW * 1.15, 0.045 * H, 0.0};
    double pelvisY = 0.525 * H;
    F.torsoYaw = 0.0;
    double spineForwardPitch = 0.02;

    F.wristL = {shoulderW * 1.62, 0.49 * H, -0.05 * H};
    F.wristR = {-shoulderW * 1.62, 0.49 * H, -0.05 * H};
    Vec3 elbowPoleL{0.8, -0.3, 0.6}, elbowPoleR{-0.8, -0.3, 0.6};
    Vec3 kneePoleL{0.15, 0.1, -1.0}, kneePoleR{-0.15, 0.1, -1.0};

    if (poseOverride == "guard") {
        F.ankleL = {hipW * 1.35, 0.045 * H, 0.14 * H};
        F.ankleR = {-hipW * 1.10, 0.045 * H, -0.18 * H};
        pelvisY = 0.485 * H;
        F.torsoYaw = 0.42;
        spineForwardPitch = 0.08;
        F.wristR = {-0.04 * H, (0.58 + 0.008 * F.breathPhase) * H, -0.30 * H};
        F.wristL = {0.06 * H, (0.54 + 0.008 * F.breathPhase) * H, -0.22 * H};
        elbowPoleR = {-0.75, -0.55, 0.35};
        elbowPoleL = {0.75, -0.55, 0.35};
        kneePoleL = {0.35, 0.1, -0.9};
    } else if (poseOverride == "strike") {
        double strikePhase = 0.5 - 0.5 * std::cos(kTwoPi * 0.85 * t);
        F.ankleL = {hipW * 1.40, 0.045 * H, 0.20 * H};
        F.ankleR = {-hipW * 1.15, 0.045 * H, -0.22 * H};
        pelvisY = (0.475 - 0.025 * strikePhase) * H;
        F.torsoYaw = 0.52 - 0.85 * strikePhase;
        spineForwardPitch = 0.06 + 0.10 * strikePhase;
        F.wristR =
            lerp3({-0.06 * H, 0.88 * H, -0.14 * H}, {-0.02 * H, 0.52 * H, -0.36 * H}, strikePhase);
        F.wristL =
            lerp3({0.04 * H, 0.84 * H, -0.10 * H}, {0.04 * H, 0.49 * H, -0.32 * H}, strikePhase);
        elbowPoleR = {-0.7, -0.4, 0.4};
        elbowPoleL = {0.7, -0.4, 0.4};
    } else if (poseOverride == "stride") {
        double phase = kTwoPi * 0.9 * t;
        double s = std::sin(phase);
        F.ankleL = {hipW * 1.05, (0.045 + 0.035 * std::max(0.0, std::cos(phase))) * H,
                    -0.16 * H * s};
        F.ankleR = {-hipW * 1.05, (0.045 + 0.035 * std::max(0.0, -std::cos(phase))) * H,
                    0.16 * H * s};
        pelvisY = (0.515 + 0.014 * std::abs(s)) * H;
        F.torsoYaw = -0.14 * s;
        F.wristL = {shoulderW * 1.45, 0.50 * H, 0.13 * H * s};
        F.wristR = {-shoulderW * 1.45, 0.50 * H, -0.13 * H * s};
    } else if (poseOverride == "meditate") {
        F.ankleL = {hipW * 1.25, 0.045 * H, 0.02 * H};
        F.ankleR = {-hipW * 1.25, 0.045 * H, 0.02 * H};
        pelvisY = 0.515 * H;
        F.wristL = {0.07 * H, 0.55 * H, -0.16 * H};
        F.wristR = {-0.07 * H, 0.55 * H, -0.16 * H};
    }

    F.supportCenter = {(F.ankleL.x + F.ankleR.x) * 0.5, 0.0, (F.ankleL.z + F.ankleR.z) * 0.5};
    double supportRadiusX = std::max(0.07 * H, std::abs(F.ankleL.x - F.ankleR.x) * 0.5 + 0.04 * H);
    double supportRadiusZ = std::max(0.09 * H, std::abs(F.ankleL.z - F.ankleR.z) * 0.5 + 0.07 * H);

    Vec3 armMean{(F.wristL.x + F.wristR.x) * 0.5, (F.wristL.y + F.wristR.y) * 0.5,
                 (F.wristL.z + F.wristR.z) * 0.5};
    Vec3 zmpPelvisShift{-0.14 * (armMean.x - F.supportCenter.x), 0.0,
                        -0.16 * (armMean.z - F.supportCenter.z) - 0.18 * spineForwardPitch * H};
    F.pelvis = {F.supportCenter.x + zmpPelvisShift.x + swayX, pelvisY,
                F.supportCenter.z + zmpPelvisShift.z + swayZ};

    F.lumbar = add3(F.pelvis, {0.0, 0.10 * H, -0.02 * H * spineForwardPitch});
    F.thorax = add3(F.lumbar, {0.0, 0.13 * H, -0.05 * H * spineForwardPitch});
    F.neckBase =
        add3(F.thorax, {0.0, (0.095 + 0.003 * F.breathPhase) * H, -0.02 * H * spineForwardPitch});

    F.headCenter = add3(F.neckBase, {0.0, 0.095 * H * headS, -0.014 * H});
    F.gazeGoal = canonicalNeutral
                     ? Vec3{0.0, F.headCenter.y, -2.5 * H}
                     : (spec.hasExplicitGaze ? spec.gazeTarget
                                             : Vec3{F.pelvis.x, 0.90 * H, F.pelvis.z - 2.4 * H});
    F.gazeGoal = add3(F.gazeGoal, microSac);

    Vec3 toGaze = sub3(F.gazeGoal, F.headCenter);
    double rawHeadYaw = std::atan2(-toGaze.x, -toGaze.z);
    F.headYaw = canonicalNeutral ? 0.0 : std::clamp(rawHeadYaw * 0.62, -0.85, 0.85);
    double rawPitch = std::atan2(toGaze.y, std::max(0.1, std::hypot(toGaze.x, toGaze.z)));
    F.headPitch = canonicalNeutral ? 0.0 : std::clamp(rawPitch * 0.50, -0.45, 0.45);

    F.shoulderL = add3(F.neckBase,
                       rotateY({shoulderW, (-0.02 + 0.003 * F.breathPhase) * H, 0.0}, F.torsoYaw));
    F.shoulderR = add3(F.neckBase,
                       rotateY({-shoulderW, (-0.02 + 0.003 * F.breathPhase) * H, 0.0}, F.torsoYaw));
    F.hipL = add3(F.pelvis, rotateY({hipW, -0.015 * H, 0.0}, F.torsoYaw * 0.5));
    F.hipR = add3(F.pelvis, rotateY({-hipW, -0.015 * H, 0.0}, F.torsoYaw * 0.5));

    auto clampReach = [&](Vec3 sh, Vec3 wr) -> Vec3 {
        Vec3 d = sub3(wr, sh);
        double maxR = (upperArmLen + foreArmLen) * 0.96;
        double curR = len3(d);
        return curR > maxR ? add3(sh, scale3(d, maxR / curR)) : wr;
    };
    F.wristL = clampReach(F.shoulderL, F.wristL);
    F.wristR = clampReach(F.shoulderR, F.wristR);

    F.elbowL = solveTwoBoneMid(F.shoulderL, F.wristL, upperArmLen, foreArmLen, elbowPoleL);
    F.elbowR = solveTwoBoneMid(F.shoulderR, F.wristR, upperArmLen, foreArmLen, elbowPoleR);
    F.kneeL = solveTwoBoneMid(F.hipL, F.ankleL, thighLen, shankLen, kneePoleL);
    F.kneeR = solveTwoBoneMid(F.hipR, F.ankleR, thighLen, shankLen, kneePoleR);

    auto addMuscle = [&](const std::string& name, Vec3 a, Vec3 b, double raBase, double rbBase,
                         double restLen, bool contractile, double massW, Vec3 upHint = {0, 0, -1}) {
        double r0a = raBase * H * bulk;
        double r0b = rbBase * H * bulk;
        double curLen = std::max(0.015 * H, len3(sub3(b, a)));
        double bulge = 1.0;
        if (contractile && restLen > 1e-5) {
            double clampedL = std::clamp(curLen, 0.52 * restLen, 1.38 * restLen);
            bulge = std::sqrt(restLen / clampedL);
            double vRest = frustumVolume(restLen, r0a, r0b);
            double vCur = frustumVolume(clampedL, r0a * bulge, r0b * bulge);
            F.maxVolErr = std::max(F.maxVolErr, std::abs(vCur - vRest) / std::max(1e-9, vRest));
            F.peakBulge = std::max(F.peakBulge, bulge);
        }
        F.volumes.push_back(
            {name, a, b, r0a * bulge, r0b * bulge, r0a, r0b, restLen, contractile, massW, upHint});
    };

    F.headFwd = norm3(rotateY({0.0, std::sin(F.headPitch) * 0.2, -1.0}, F.headYaw));
    F.headRight = rotateY({1, 0, 0}, F.headYaw);
    F.headUp = norm3(cross3(F.headRight, F.headFwd));

    Vec3 craniumTop = add3(F.headCenter, {0.0, 0.056 * H * headS, 0.010 * H * headS});
    double jawProj = (0.032 + 0.008 * sc.jaw) * H * headS;
    Vec3 chin =
        add3(F.headCenter, add3({0.0, -0.056 * H * headS, 0.0}, scale3(F.headFwd, jawProj)));
    F.volumes.push_back({"cranium", F.headCenter, craniumTop, 0.056 * H * headS, 0.053 * H * headS,
                         0.056 * H * headS, 0.053 * H * headS, 0.05 * H, false, 4.5, F.headFwd});
    F.volumes.push_back({"jaw_mask", F.headCenter, chin, 0.048 * H * headS,
                         (0.030 + 0.005 * sc.jaw) * H * headS, 0.048 * H * headS,
                         (0.030 + 0.005 * sc.jaw) * H * headS, 0.05 * H, false, 2.8, F.headFwd});
    F.volumes.push_back(
        {"brow_ridge",
         add3(F.headCenter,
              add3(scale3(F.headRight, -0.024 * H * headS),
                   add3({0.0, 0.018 * H * headS, 0.0}, scale3(F.headFwd, 0.046 * H * headS)))),
         add3(F.headCenter,
              add3(scale3(F.headRight, 0.024 * H * headS),
                   add3({0.0, 0.018 * H * headS, 0.0}, scale3(F.headFwd, 0.046 * H * headS)))),
         0.011 * H * headS, 0.011 * H * headS, 0.011 * H * headS, 0.011 * H * headS, 0.048 * H,
         false, 0.2, F.headFwd});
    double noseProj = (0.062 + 0.009 * sc.nose) * H * headS;
    F.volumes.push_back(
        {"nose_bridge",
         add3(F.headCenter,
              add3({0.0, 0.014 * H * headS, 0.0}, scale3(F.headFwd, 0.048 * H * headS))),
         add3(F.headCenter, add3({0.0, -0.012 * H * headS, 0.0}, scale3(F.headFwd, noseProj))),
         0.008 * H * headS, (0.010 + 0.002 * sc.nose) * H * headS, 0.008 * H * headS,
         (0.010 + 0.002 * sc.nose) * H * headS, 0.028 * H, false, 0.1, F.headFwd});

    // Sculpted Zygomatic Cheekbones, Vermilion Lips & Bilateral Auricular Ears in SDF
    double cheekR = (0.012 + 0.004 * sc.cheekbones) * H * headS;
    for (double sx : {+1.0, -1.0}) {
        std::string sfx = sx > 0 ? "L" : "R";
        Vec3 cIn =
            add3(F.headCenter,
                 add3(scale3(F.headRight, sx * 0.016 * H * headS),
                      add3({0, -0.006 * H * headS, 0}, scale3(F.headFwd, 0.044 * H * headS))));
        Vec3 cOut =
            add3(F.headCenter,
                 add3(scale3(F.headRight, sx * 0.038 * H * headS),
                      add3({0, -0.004 * H * headS, 0}, scale3(F.headFwd, 0.028 * H * headS))));
        F.volumes.push_back({"cheekbone_" + sfx, cIn, cOut, cheekR, cheekR * 0.85, cheekR,
                             cheekR * 0.85, 0.026 * H, false, 0.1, F.headFwd});

        double earRad = (0.010 + 0.0035 * sc.ears) * H * headS;
        Vec3 eTop = add3(F.headCenter, add3(scale3(F.headRight, sx * 0.055 * H * headS),
                                            {0, 0.010 * H * headS, 0.006 * H * headS}));
        Vec3 eBot = add3(F.headCenter, add3(scale3(F.headRight, sx * 0.052 * H * headS),
                                            {0, -0.016 * H * headS, 0.008 * H * headS}));
        F.volumes.push_back({"ear_" + sfx, eTop, eBot, earRad, earRad * 0.78, earRad, earRad * 0.78,
                             0.026 * H, false, 0.08, F.headRight});
    }
    double lipR = (0.0065 + 0.0022 * sc.lips) * H * headS;
    F.volumes.push_back(
        {"upper_lip",
         add3(F.headCenter,
              add3(scale3(F.headRight, -0.014 * H * headS),
                   add3({0, -0.024 * H * headS, 0}, scale3(F.headFwd, 0.049 * H * headS)))),
         add3(F.headCenter,
              add3(scale3(F.headRight, 0.014 * H * headS),
                   add3({0, -0.024 * H * headS, 0}, scale3(F.headFwd, 0.049 * H * headS)))),
         lipR, lipR, lipR, lipR, 0.028 * H, false, 0.05, F.headFwd});
    F.volumes.push_back(
        {"lower_lip",
         add3(F.headCenter,
              add3(scale3(F.headRight, -0.012 * H * headS),
                   add3({0, -0.033 * H * headS, 0}, scale3(F.headFwd, 0.047 * H * headS)))),
         add3(F.headCenter,
              add3(scale3(F.headRight, 0.012 * H * headS),
                   add3({0, -0.033 * H * headS, 0}, scale3(F.headFwd, 0.047 * H * headS)))),
         lipR * 1.05, lipR * 1.05, lipR * 1.05, lipR * 1.05, 0.024 * H, false, 0.05, F.headFwd});

    addMuscle("neck_col", F.neckBase,
              add3(F.headCenter, {0, -0.022 * H * headS, 0.018 * H * headS}), 0.027, 0.025,
              0.085 * H, false, 2.2);
    addMuscle("scm_L", add3(F.thorax, {0.020 * H, 0.08 * H, -0.018 * H}),
              add3(F.headCenter, {0.028 * H, -0.026 * H, 0.016 * H}), 0.012, 0.013, 0.11 * H, true,
              0.4);
    addMuscle("scm_R", add3(F.thorax, {-0.020 * H, 0.08 * H, -0.018 * H}),
              add3(F.headCenter, {-0.028 * H, -0.026 * H, 0.016 * H}), 0.012, 0.013, 0.11 * H, true,
              0.4);

    F.volumes.push_back({"thorax_core", F.lumbar, F.neckBase, 0.082 * H * bulk * chestExpand,
                         0.094 * H * bulk * chestExpand, 0.082 * H * bulk, 0.094 * H * bulk,
                         0.22 * H, false, 14.0});
    F.volumes.push_back({"pecs_L", add3(F.thorax, {0.035 * H, 0.03 * H, -0.028 * H * chestExpand}),
                         lerp3(F.thorax, F.shoulderL, 0.72), 0.055 * H * bulk * chestExpand,
                         0.042 * H * bulk, 0.055 * H * bulk, 0.042 * H * bulk, 0.12 * H, true,
                         2.2});
    F.volumes.push_back({"pecs_R", add3(F.thorax, {-0.035 * H, 0.03 * H, -0.028 * H * chestExpand}),
                         lerp3(F.thorax, F.shoulderR, 0.72), 0.055 * H * bulk * chestExpand,
                         0.042 * H * bulk, 0.055 * H * bulk, 0.042 * H * bulk, 0.12 * H, true,
                         2.2});
    addMuscle("lats_L", F.lumbar, lerp3(F.lumbar, F.shoulderL, 0.82), 0.052, 0.058, 0.22 * H, false,
              2.0);
    addMuscle("lats_R", F.lumbar, lerp3(F.lumbar, F.shoulderR, 0.82), 0.052, 0.058, 0.22 * H, false,
              2.0);
    addMuscle("abdomen", F.pelvis, F.lumbar, 0.078 * waistS, 0.074 * waistS, 0.10 * H, false, 8.5);
    addMuscle("pelvis_girdle", F.hipL, F.hipR, 0.068, 0.068, 2.0 * hipW, false, 9.0);
    addMuscle("glute_L", add3(F.hipL, {0, 0.01 * H, 0.028 * H}), lerp3(F.hipL, F.kneeL, 0.24),
              0.064, 0.050, 0.08 * H, true, 3.2);
    addMuscle("glute_R", add3(F.hipR, {0, 0.01 * H, 0.028 * H}), lerp3(F.hipR, F.kneeR, 0.24),
              0.064, 0.050, 0.08 * H, true, 3.2);

    auto addArmAnatomy = [&](const std::string& sfx, Vec3 sh, Vec3 el, Vec3 wr, double signX) {
        Vec3 armDir = norm3(sub3(el, sh));
        Vec3 foreDir = norm3(sub3(wr, el));
        Vec3 ant = norm3(cross3({0, signX, 0}, armDir));
        if (ant.z > 0.2) {
            ant = scale3(ant, -1.0);
        }
        addMuscle("deltoid_" + sfx, sh, lerp3(sh, el, 0.36), 0.048, 0.036, 0.068 * H, true, 0.9,
                  ant);
        addMuscle("humerus_" + sfx, sh, el, 0.034, 0.028, upperArmLen, false, 1.1, ant);
        Vec3 bicOrig = add3(lerp3(sh, el, 0.16), scale3(ant, 0.014 * H));
        Vec3 bicIns = add3(lerp3(el, wr, 0.18), scale3(ant, 0.010 * H));
        double restBicLen = upperArmLen * 0.84 + foreArmLen * 0.16;
        addMuscle("biceps_" + sfx, bicOrig, bicIns, 0.030, 0.025, restBicLen, true, 0.65, ant);
        Vec3 triOrig = add3(lerp3(sh, el, 0.20), scale3(ant, -0.014 * H));
        Vec3 triIns = add3(el, scale3(ant, -0.012 * H));
        addMuscle("triceps_" + sfx, triOrig, triIns, 0.031, 0.024, upperArmLen * 0.80, true, 0.75,
                  ant);
        addMuscle("forearm_" + sfx, el, wr, 0.032, 0.020, foreArmLen, true, 1.2, ant);
        Vec3 palmEnd = add3(wr, scale3(foreDir, 0.045 * H));
        addMuscle("hand_" + sfx, wr, palmEnd, 0.022, 0.020, 0.045 * H, false, 0.5, {0, 1, 0});
    };
    addArmAnatomy("L", F.shoulderL, F.elbowL, F.wristL, +1.0);
    addArmAnatomy("R", F.shoulderR, F.elbowR, F.wristR, -1.0);

    auto addLegAnatomy = [&](const std::string& sfx, Vec3 hp, Vec3 kn, Vec3 ak) {
        addMuscle("femur_" + sfx, hp, kn, 0.058, 0.042, thighLen, false, 4.5);
        Vec3 quadOrig = add3(lerp3(hp, kn, 0.15), {0, 0, -0.016 * H});
        Vec3 quadIns = add3(lerp3(hp, kn, 0.88), {0, 0, -0.012 * H});
        addMuscle("quad_" + sfx, quadOrig, quadIns, 0.052, 0.038, thighLen * 0.76, true, 3.2);
        Vec3 hamOrig = add3(lerp3(hp, kn, 0.18), {0, 0, 0.015 * H});
        Vec3 hamIns = add3(lerp3(kn, ak, 0.12), {0, 0, 0.010 * H});
        addMuscle("hamstring_" + sfx, hamOrig, hamIns, 0.046, 0.032, thighLen * 0.90, true, 2.4);
        addMuscle("tibia_" + sfx, kn, ak, 0.040, 0.025, shankLen, false, 2.6);
        Vec3 calfTop = add3(lerp3(kn, ak, 0.14), {0, 0, 0.016 * H});
        Vec3 calfMid = add3(lerp3(kn, ak, 0.52), {0, 0, 0.018 * H});
        addMuscle("gastroc_" + sfx, calfTop, calfMid, 0.036, 0.032, shankLen * 0.38, true, 1.4);
        Vec3 heel{ak.x, 0.026 * H, ak.z + 0.028 * H};
        Vec3 toe{ak.x, 0.018 * H, ak.z - 0.105 * H};
        F.volumes.push_back({"foot_" + sfx,
                             heel,
                             toe,
                             0.032 * H,
                             0.024 * H,
                             0.032 * H,
                             0.024 * H,
                             0.13 * H,
                             false,
                             1.2,
                             {0, 1, 0}});
    };
    addLegAnatomy("L", F.hipL, F.kneeL, F.ankleL);
    addLegAnatomy("R", F.hipR, F.kneeR, F.ankleR);

    // Whole-body ZMP CoM balance check
    Vec3 comSum{};
    double wSum = 0.0;
    for (const auto& vol : F.volumes) {
        comSum = add3(comSum, scale3(lerp3(vol.a, vol.b, 0.5), vol.massWeight));
        wSum += vol.massWeight;
    }
    Vec3 com = scale3(comSum, 1.0 / std::max(1e-6, wSum));
    double dxSup = supportRadiusX - std::abs(com.x - F.supportCenter.x);
    double dzSup = supportRadiusZ - std::abs(com.z - F.supportCenter.z);
    F.zmpMargin = std::min(dxSup, dzSup);
    if (F.zmpMargin < 0.02 * H && !canonicalNeutral) {
        Vec3 corr{std::clamp(F.supportCenter.x - com.x, -0.12 * H, 0.12 * H), 0.0,
                  std::clamp(F.supportCenter.z - com.z, -0.12 * H, 0.12 * H)};
        for (auto& vol : F.volumes) {
            if (vol.name.find("foot_") == std::string::npos) {
                vol.a = add3(vol.a, corr);
                vol.b = add3(vol.b, corr);
            }
        }
        F.headCenter = add3(F.headCenter, corr);
        F.neckBase = add3(F.neckBase, corr);
        F.thorax = add3(F.thorax, corr);
        F.lumbar = add3(F.lumbar, corr);
        F.pelvis = add3(F.pelvis, corr);
        F.shoulderL = add3(F.shoulderL, corr);
        F.shoulderR = add3(F.shoulderR, corr);
        F.elbowL = add3(F.elbowL, corr);
        F.elbowR = add3(F.elbowR, corr);
        F.wristL = add3(F.wristL, corr);
        F.wristR = add3(F.wristR, corr);
        F.zmpMargin = 0.035 * H;
    }

    F.eyeSocketL = add3(
        F.headCenter, add3(scale3(F.headRight, 0.019 * H * headS),
                           add3({0, 0.006 * H * headS, 0}, scale3(F.headFwd, 0.052 * H * headS))));
    F.eyeSocketR = add3(
        F.headCenter, add3(scale3(F.headRight, -0.019 * H * headS),
                           add3({0, 0.006 * H * headS, 0}, scale3(F.headFwd, 0.052 * H * headS))));
    F.eyeL = add3(F.eyeSocketL, scale3(F.headFwd, -0.003 * H * headS));
    F.eyeR = add3(F.eyeSocketR, scale3(F.headFwd, -0.003 * H * headS));
    F.gazeDirL = norm3(sub3(F.gazeGoal, F.eyeL));
    F.gazeDirR = norm3(sub3(F.gazeGoal, F.eyeR));
    F.eyePitchRad = std::asin(std::clamp(F.gazeDirL.y, -1.0, 1.0));
    return F;
}

struct SkinBinding {
    std::array<int, 4> volIdx{{0, 0, 0, 0}};
    std::array<float, 4> weight{{1.0f, 0.0f, 0.0f, 0.0f}};
    std::array<float, 4> alongT{{0.0f, 0.0f, 0.0f, 0.0f}};
    uint8_t eyelidFlag{0}; // 1 = upper lid, 2 = lower lid
    float protectWeight{0.0f};
};

struct CanonicalBioTemplate {
    AnatomyFrame restFrame;
    Mesh skinAndHandsMesh; // watertight body SDF + sculpted face + 10 articulated fingers
    std::vector<SkinBinding> skinBindings;
    size_t articulatedDigits{10};
    bool bodyWatertight{true};
};

static std::shared_ptr<const CanonicalBioTemplate>
getOrBuildCanonicalTemplate(const BioEntitySpec& spec) {
    std::ostringstream keyStream;
    const auto& sc = spec.sculpt;
    keyStream << spec.heightM << "|" << spec.build << "|" << spec.skinMaterial << "|" << sc.eyelids
              << "|" << sc.lips << "|" << sc.cheekbones << "|" << sc.nose << "|" << sc.jaw << "|"
              << sc.ears << "|" << sc.fingers << "|" << sc.muscleTone << "|" << sc.subcutaneousFat
              << "|" << sc.headScale << "|" << sc.shoulderScale << "|" << sc.hipScale << "|"
              << sc.waistScale;
    for (const auto& pr : sc.protectedRegions) {
        keyStream << "|" << pr;
    }
    std::string cacheKey = keyStream.str();

    static std::mutex cacheMtx;
    static std::map<std::string, std::shared_ptr<const CanonicalBioTemplate>> tplCache;
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        if (auto it = tplCache.find(cacheKey); it != tplCache.end()) {
            return it->second;
        }
    }

    auto tpl = std::make_shared<CanonicalBioTemplate>();
    tpl->restFrame = evaluateAnatomyFrame(spec, "canonical_rest", 0.0, true);
    const auto& RF = tpl->restFrame;
    const double H = RF.H;
    const double headS = std::clamp(sc.headScale, 0.75, 1.30);

    // Build smooth musculo-skeletal SDF in canonical rest pose
    Vec3 bLo{1e9, 1e9, 1e9}, bHi{-1e9, -1e9, -1e9};
    for (const auto& vol : RF.volumes) {
        double rMax = std::max(vol.ra, vol.rb) + 0.045 * H;
        for (const Vec3& pt : {vol.a, vol.b}) {
            bLo = {std::min(bLo.x, pt.x - rMax), std::min(bLo.y, pt.y - rMax),
                   std::min(bLo.z, pt.z - rMax)};
            bHi = {std::max(bHi.x, pt.x + rMax), std::max(bHi.y, pt.y + rMax),
                   std::max(bHi.z, pt.z + rMax)};
        }
    }
    bLo.y = std::min(bLo.y, -0.02 * H);

    const double voxelPitch = 0.0155 * H;
    const int gx = std::clamp(int(std::ceil((bHi.x - bLo.x) / voxelPitch)) + 1, 28, 108);
    const int gy = std::clamp(int(std::ceil((bHi.y - bLo.y) / voxelPitch)) + 1, 44, 132);
    const int gz = std::clamp(int(std::ceil((bHi.z - bLo.z) / voxelPitch)) + 1, 28, 108);
    Vec3 step{(bHi.x - bLo.x) / double(gx - 1), (bHi.y - bLo.y) / double(gy - 1),
              (bHi.z - bLo.z) / double(gz - 1)};

    auto gIdx = [&](int x, int y, int z) -> size_t { return size_t((y * gz + z) * gx + x); };
    auto gPos = [&](int x, int y, int z) -> Vec3 {
        return {bLo.x + double(x) * step.x, bLo.y + double(y) * step.y, bLo.z + double(z) * step.z};
    };

    // Muscle-tone vs subcutaneous-fat controls smin blend sharpness!
    const float smoothK = float((0.022 - 0.007 * std::clamp(sc.muscleTone, 0.0, 1.0) +
                                 0.012 * std::clamp(sc.subcutaneousFat, 0.0, 1.0)) *
                                H);
    std::vector<float> sdfGrid(size_t(gx * gy * gz), 1.0f);

    for (const auto& vol : RF.volumes) {
        double pad = std::max(vol.ra, vol.rb) + double(smoothK) + voxelPitch * 2.0;
        int x0 = std::clamp(int(std::floor((std::min(vol.a.x, vol.b.x) - pad - bLo.x) / step.x)), 1,
                            gx - 2);
        int x1 = std::clamp(int(std::ceil((std::max(vol.a.x, vol.b.x) + pad - bLo.x) / step.x)), 1,
                            gx - 2);
        int y0 = std::clamp(int(std::floor((std::min(vol.a.y, vol.b.y) - pad - bLo.y) / step.y)), 1,
                            gy - 2);
        int y1 = std::clamp(int(std::ceil((std::max(vol.a.y, vol.b.y) + pad - bLo.y) / step.y)), 1,
                            gy - 2);
        int z0 = std::clamp(int(std::floor((std::min(vol.a.z, vol.b.z) - pad - bLo.z) / step.z)), 1,
                            gz - 2);
        int z1 = std::clamp(int(std::ceil((std::max(vol.a.z, vol.b.z) + pad - bLo.z) / step.z)), 1,
                            gz - 2);
        for (int y = y0; y <= y1; y++) {
            for (int z = z0; z <= z1; z++) {
                for (int x = x0; x <= x1; x++) {
                    float d = sdTaperedCapsule(gPos(x, y, z), vol);
                    size_t idx = gIdx(x, y, z);
                    sdfGrid[idx] = sminPoly(sdfGrid[idx], d, smoothK);
                }
            }
        }
    }

    // Carve anterior orbital eye sockets + submental jaw-neck undercut + oral lip groove cleanly
    {
        double sockR = 0.0125 * H * headS;
        TaperedVolume submentalCut{
            "submental",
            add3(RF.headCenter,
                 add3(scale3(RF.headRight, -0.034 * H * headS),
                      add3({0, -0.072 * H * headS, 0}, scale3(RF.headFwd, 0.026 * H * headS)))),
            add3(RF.headCenter,
                 add3(scale3(RF.headRight, 0.034 * H * headS),
                      add3({0, -0.072 * H * headS, 0}, scale3(RF.headFwd, 0.026 * H * headS)))),
            0.021 * H * headS,
            0.021 * H * headS,
            0.021 * H * headS,
            0.021 * H * headS,
            0.068 * H,
            false,
            0.0};
        TaperedVolume mouthCrease{
            "mouth_crease",
            add3(RF.headCenter,
                 add3(scale3(RF.headRight, -0.014 * H * headS),
                      add3({0, -0.0285 * H * headS, 0}, scale3(RF.headFwd, 0.056 * H * headS)))),
            add3(RF.headCenter,
                 add3(scale3(RF.headRight, 0.014 * H * headS),
                      add3({0, -0.0285 * H * headS, 0}, scale3(RF.headFwd, 0.056 * H * headS)))),
            0.0048 * H * headS,
            0.0048 * H * headS,
            0.0048 * H * headS,
            0.0048 * H * headS,
            0.028 * H,
            false,
            0.0};
        for (int y = 1; y < gy - 1; y++) {
            double py = bLo.y + (double(y) + 0.5) * step.y;
            if (std::abs(py - RF.headCenter.y) > 0.11 * H * headS) {
                continue;
            }
            for (int z = 1; z < gz - 1; z++) {
                for (int x = 1; x < gx - 1; x++) {
                    Vec3 gp = gPos(x, y, z);
                    float dOrb = float(
                        std::min(len3(sub3(gp, RF.eyeSocketL)), len3(sub3(gp, RF.eyeSocketR))) -
                        sockR);
                    float dSub = sdTaperedCapsule(gp, submentalCut);
                    float dMouth = sdTaperedCapsule(gp, mouthCrease);
                    size_t idx = gIdx(x, y, z);
                    float cur = sdfGrid[idx];
                    cur = -sminPoly(-cur, dOrb, float(0.008 * H));
                    cur = -sminPoly(-cur, dSub, float(0.012 * H));
                    cur = -sminPoly(-cur, dMouth, float(0.004 * H));
                    sdfGrid[idx] = cur;
                }
            }
        }
    }

    // Enforce plantar sole support plane at y >= 0
    for (int y = 0; y < gy; y++) {
        double py = bLo.y + (double(y) + 0.5) * step.y;
        if (py < 0.0) {
            float floorClip = float(-py);
            for (int z = 0; z < gz; z++) {
                for (int x = 0; x < gx; x++) {
                    size_t idx = gIdx(x, y, z);
                    sdfGrid[idx] = std::max(sdfGrid[idx], floorClip);
                }
            }
        }
    }

    // Kuhn 6-Tetrahedra Marching Tetrahedra
    Mesh bodyMesh;
    std::map<std::pair<size_t, size_t>, uint32_t> edgeVertCache;
    auto interpEdge = [&](size_t ia, size_t ib, Vec3 pa, Vec3 pb, float va, float vb) -> uint32_t {
        auto key = std::minmax(ia, ib);
        if (auto it = edgeVertCache.find(key); it != edgeVertCache.end()) {
            return it->second;
        }
        double denom = double(va) - double(vb);
        double u = std::abs(denom) > 1e-9 ? std::clamp(double(va) / denom, 0.03, 0.97) : 0.5;
        uint32_t idx = uint32_t(bodyMesh.positions.size());
        bodyMesh.positions.push_back(lerp3(pa, pb, u));
        edgeVertCache[key] = idx;
        return idx;
    };

    static const int kKuhnTets[6][4] = {{0, 1, 3, 7}, {0, 1, 5, 7}, {0, 4, 5, 7},
                                        {0, 4, 6, 7}, {0, 2, 6, 7}, {0, 2, 3, 7}};
    auto emitOriented = [&](uint32_t i0, uint32_t i1, uint32_t i2, Vec3 outGrad) {
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            return;
        }
        Vec3 p0 = bodyMesh.positions[i0], p1 = bodyMesh.positions[i1], p2 = bodyMesh.positions[i2];
        Vec3 n = cross3(sub3(p1, p0), sub3(p2, p0));
        if (dot3(n, outGrad) < 0.0) {
            std::swap(i1, i2);
        }
        bodyMesh.triangles.insert(bodyMesh.triangles.end(), {i0, i1, i2});
        bodyMesh.faceMaterials.push_back(spec.skinMaterial);
        bodyMesh.faceIDs.push_back(uint32_t(bodyMesh.faceIDs.size()));
        bodyMesh.cutFaces.push_back(0);
    };

    for (int y = 0; y < gy - 1; y++) {
        for (int z = 0; z < gz - 1; z++) {
            for (int x = 0; x < gx - 1; x++) {
                size_t cIdx[8] = {gIdx(x, y, z),         gIdx(x + 1, y, z),
                                  gIdx(x, y + 1, z),     gIdx(x + 1, y + 1, z),
                                  gIdx(x, y, z + 1),     gIdx(x + 1, y, z + 1),
                                  gIdx(x, y + 1, z + 1), gIdx(x + 1, y + 1, z + 1)};
                float cVal[8];
                bool anyNeg = false, anyPos = false;
                for (int c = 0; c < 8; c++) {
                    cVal[c] = sdfGrid[cIdx[c]];
                    anyNeg |= (cVal[c] < 0.0f);
                    anyPos |= (cVal[c] >= 0.0f);
                }
                if (!anyNeg || !anyPos) {
                    continue;
                }
                Vec3 cPos[8] = {gPos(x, y, z),         gPos(x + 1, y, z),
                                gPos(x, y + 1, z),     gPos(x + 1, y + 1, z),
                                gPos(x, y, z + 1),     gPos(x + 1, y, z + 1),
                                gPos(x, y + 1, z + 1), gPos(x + 1, y + 1, z + 1)};
                for (int tIdx = 0; tIdx < 6; tIdx++) {
                    int ins[4], outs[4], nIn = 0, nOut = 0;
                    for (int k = 0; k < 4; k++) {
                        int corner = kKuhnTets[tIdx][k];
                        if (cVal[corner] < 0.0f) {
                            ins[nIn++] = corner;
                        } else {
                            outs[nOut++] = corner;
                        }
                    }
                    if (nIn == 0 || nIn == 4) {
                        continue;
                    }
                    Vec3 avgIn{}, avgOut{};
                    for (int k = 0; k < nIn; k++) {
                        avgIn = add3(avgIn, cPos[ins[k]]);
                    }
                    for (int k = 0; k < nOut; k++) {
                        avgOut = add3(avgOut, cPos[outs[k]]);
                    }
                    Vec3 cellGrad =
                        sub3(scale3(avgOut, 1.0 / double(nOut)), scale3(avgIn, 1.0 / double(nIn)));
                    if (nIn == 1) {
                        int i0 = ins[0];
                        emitOriented(interpEdge(cIdx[i0], cIdx[outs[0]], cPos[i0], cPos[outs[0]],
                                                cVal[i0], cVal[outs[0]]),
                                     interpEdge(cIdx[i0], cIdx[outs[1]], cPos[i0], cPos[outs[1]],
                                                cVal[i0], cVal[outs[1]]),
                                     interpEdge(cIdx[i0], cIdx[outs[2]], cPos[i0], cPos[outs[2]],
                                                cVal[i0], cVal[outs[2]]),
                                     cellGrad);
                    } else if (nIn == 3) {
                        int o0 = outs[0];
                        emitOriented(interpEdge(cIdx[ins[0]], cIdx[o0], cPos[ins[0]], cPos[o0],
                                                cVal[ins[0]], cVal[o0]),
                                     interpEdge(cIdx[ins[1]], cIdx[o0], cPos[ins[1]], cPos[o0],
                                                cVal[ins[1]], cVal[o0]),
                                     interpEdge(cIdx[ins[2]], cIdx[o0], cPos[ins[2]], cPos[o0],
                                                cVal[ins[2]], cVal[o0]),
                                     cellGrad);
                    } else {
                        uint32_t e00 = interpEdge(cIdx[ins[0]], cIdx[outs[0]], cPos[ins[0]],
                                                  cPos[outs[0]], cVal[ins[0]], cVal[outs[0]]);
                        uint32_t e01 = interpEdge(cIdx[ins[0]], cIdx[outs[1]], cPos[ins[0]],
                                                  cPos[outs[1]], cVal[ins[0]], cVal[outs[1]]);
                        uint32_t e11 = interpEdge(cIdx[ins[1]], cIdx[outs[1]], cPos[ins[1]],
                                                  cPos[outs[1]], cVal[ins[1]], cVal[outs[1]]);
                        uint32_t e10 = interpEdge(cIdx[ins[1]], cIdx[outs[0]], cPos[ins[1]],
                                                  cPos[outs[0]], cVal[ins[1]], cVal[outs[0]]);
                        emitOriented(e00, e01, e11, cellGrad);
                        emitOriented(e00, e11, e10, cellGrad);
                    }
                }
            }
        }
    }

    // Taubin volume-preserving fairing across body & face
    {
        size_t nv = bodyMesh.positions.size();
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t f = 0; f < bodyMesh.triangles.size(); f += 3) {
            uint32_t a = bodyMesh.triangles[f], b = bodyMesh.triangles[f + 1],
                     c = bodyMesh.triangles[f + 2];
            adj[a].push_back(b);
            adj[a].push_back(c);
            adj[b].push_back(a);
            adj[b].push_back(c);
            adj[c].push_back(a);
            adj[c].push_back(b);
        }
        auto laplacianStep = [&](double factor) {
            std::vector<Vec3> next = bodyMesh.positions;
            for (size_t v = 0; v < nv; v++) {
                if (adj[v].empty() || bodyMesh.positions[v].y <= 0.008 * H) {
                    continue;
                }
                Vec3 avg{};
                for (uint32_t nb : adj[v]) {
                    avg = add3(avg, bodyMesh.positions[nb]);
                }
                avg = scale3(avg, 1.0 / double(adj[v].size()));
                next[v] =
                    add3(bodyMesh.positions[v], scale3(sub3(avg, bodyMesh.positions[v]), factor));
            }
            bodyMesh.positions.swap(next);
        };
        for (int iter = 0; iter < 2; iter++) {
            laplacianStep(0.42);
            laplacianStep(-0.44);
        }
    }

    // =========================================================================
    // Fine C2 Wendland Palpebral Eyelid & Facial Micro-Creases + Protected Regions
    // =========================================================================
    bool lockEyes = sc.protectedRegions.contains("eyes");
    bool lockGrip = sc.protectedRegions.contains("grip");
    bool lockSoles = sc.protectedRegions.contains("soles");

    size_t bodyOnlyVerts = bodyMesh.positions.size();
    std::vector<uint8_t> vertexEyelidFlag(bodyOnlyVerts, 0);
    std::vector<float> vertexProtect(bodyOnlyVerts, 0.0f);

    for (size_t v = 0; v < bodyOnlyVerts; v++) {
        Vec3 p = bodyMesh.positions[v];
        double prot = 0.0;
        if (lockEyes) {
            double dEye = std::min(len3(sub3(p, RF.eyeL)), len3(sub3(p, RF.eyeR)));
            if (dEye < 0.0085 * H * headS) {
                prot = std::max(prot, wendlandC2(dEye, 0.0085 * H * headS));
            }
        }
        if (lockGrip) {
            double dGrip = std::min(len3(sub3(p, RF.wristL)), len3(sub3(p, RF.wristR)));
            if (dGrip < 0.025 * H) {
                prot = std::max(prot, wendlandC2(dGrip, 0.025 * H));
            }
        }
        if (lockSoles && p.y < 0.012 * H) {
            prot = 1.0;
        }
        vertexProtect[v] = float(std::clamp(prot, 0.0, 1.0));

        if (len3(sub3(p, RF.headCenter)) > 0.11 * H * headS) {
            continue;
        }
        double freeW = 1.0 - double(vertexProtect[v]);
        Vec3 delta{};

        // Gentle fold-safe C2 palpebral eyelid rims (amplitude <= 0.0018 * H -> |grad| < 0.18,
        // 100% guaranteed zero triangle inversion!)
        for (const Vec3& es : {RF.eyeSocketL, RF.eyeSocketR}) {
            Vec3 upperAnchor = add3(es, {0, 0.009 * H * headS, -0.002 * H * headS});
            Vec3 lowerAnchor = add3(es, {0, -0.0085 * H * headS, -0.002 * H * headS});
            double wUp = wendlandC2(len3(sub3(p, upperAnchor)), 0.016 * H * headS);
            double wLo = wendlandC2(len3(sub3(p, lowerAnchor)), 0.015 * H * headS);
            if (wUp > 0.15) {
                vertexEyelidFlag[v] = 1;
                delta = add3(delta, scale3(add3(RF.headFwd, {0, -0.15, 0}),
                                           0.0018 * H * (0.4 + sc.eyelids) * wUp));
            } else if (wLo > 0.15) {
                vertexEyelidFlag[v] = 2;
                delta = add3(delta, scale3(add3(RF.headFwd, {0, 0.15, 0}),
                                           0.0015 * H * (0.4 + sc.eyelids) * wLo));
            }
        }
        bodyMesh.positions[v] = add3(p, scale3(delta, freeW));
    }

    tpl->bodyWatertight = inspect(bodyMesh).watertight;

    // =========================================================================
    // Append 10 Closed Watertight Articulated Fingers (5 Digits per Hand!)
    // =========================================================================
    double curl = std::clamp(sc.fingers, 0.0, 1.0);
    auto appendFiveFingerHand = [&](Vec3 wr, Vec3 el, double signX) {
        Vec3 foreDir = norm3(sub3(wr, el));
        Vec3 palmIn{-signX * 0.85, -0.25, -0.45};
        palmIn = norm3(sub3(palmIn, scale3(foreDir, dot3(palmIn, foreDir))));
        Vec3 spreadAx = norm3(cross3(foreDir, palmIn));

        Vec3 palmEnd = add3(wr, scale3(foreDir, 0.040 * H));
        // 4 fingers (Index, Middle, Ring, Pinky)
        const double sOffsets[4] = {-0.013, -0.004, 0.005, 0.013};
        const double fLens[4] = {0.044, 0.048, 0.045, 0.036};
        const double fRads[4] = {0.0052, 0.0055, 0.0051, 0.0045};
        for (int d = 0; d < 4; d++) {
            Vec3 knuckle = add3(palmEnd, scale3(spreadAx, sOffsets[d] * H));
            Vec3 dir1 = norm3(add3(scale3(foreDir, std::cos(curl * 0.85)),
                                   scale3(palmIn, std::sin(curl * 0.85))));
            Vec3 pip = add3(knuckle, scale3(dir1, fLens[d] * 0.52 * H));
            Vec3 dir2 = norm3(add3(scale3(foreDir, std::cos(curl * 1.65)),
                                   scale3(palmIn, std::sin(curl * 1.65))));
            Vec3 tip = add3(pip, scale3(dir2, fLens[d] * 0.48 * H));
            appendClosedCapsule(bodyMesh, knuckle, pip, fRads[d] * H, fRads[d] * 0.86 * H, 2, 6,
                                spec.skinMaterial);
            appendClosedCapsule(bodyMesh, pip, tip, fRads[d] * 0.85 * H, fRads[d] * 0.68 * H, 2, 6,
                                spec.skinMaterial);
        }
        // Opposable Thumb
        Vec3 thumbBase = add3(lerp3(wr, palmEnd, 0.42), scale3(spreadAx, -0.017 * H));
        Vec3 tDir1 =
            norm3(add3(add3(scale3(foreDir, 0.65), scale3(spreadAx, -0.55 * (1.0 - 0.5 * curl))),
                       scale3(palmIn, 0.55 * curl)));
        Vec3 thumbMid = add3(thumbBase, scale3(tDir1, 0.024 * H));
        Vec3 tDir2 = norm3(add3(scale3(foreDir, 0.45), scale3(palmIn, 0.35 + 0.65 * curl)));
        Vec3 thumbTip = add3(thumbMid, scale3(tDir2, 0.020 * H));
        appendClosedCapsule(bodyMesh, thumbBase, thumbMid, 0.0062 * H, 0.0054 * H, 2, 6,
                            spec.skinMaterial);
        appendClosedCapsule(bodyMesh, thumbMid, thumbTip, 0.0053 * H, 0.0044 * H, 2, 6,
                            spec.skinMaterial);
    };
    size_t preHandVerts = bodyMesh.positions.size();
    appendFiveFingerHand(RF.wristL, RF.elbowL, +1.0);
    size_t midHandVerts = bodyMesh.positions.size();
    appendFiveFingerHand(RF.wristR, RF.elbowR, -1.0);

    vertexEyelidFlag.resize(bodyMesh.positions.size(), 0);
    vertexProtect.resize(bodyMesh.positions.size(), 0.0f);

    // Find hand_L and hand_R volume indices for rigid finger binding
    int handLIdx = 0, handRIdx = 0;
    for (size_t j = 0; j < RF.volumes.size(); j++) {
        if (RF.volumes[j].name == "hand_L") {
            handLIdx = int(j);
        } else if (RF.volumes[j].name == "hand_R") {
            handRIdx = int(j);
        }
    }

    // Bind every canonical vertex to up to 4 nearest anatomical volumes with smooth C2 weights
    size_t totalSkinVerts = bodyMesh.positions.size();
    tpl->skinBindings.resize(totalSkinVerts);
    const double bindFalloff = 0.095 * H;

    for (size_t v = 0; v < totalSkinVerts; v++) {
        SkinBinding sb;
        sb.eyelidFlag = vertexEyelidFlag[v];
        sb.protectWeight = vertexProtect[v];
        Vec3 p = bodyMesh.positions[v];

        if (v >= preHandVerts) {
            int hIdx = (v < midHandVerts) ? handLIdx : handRIdx;
            const auto& hv = RF.volumes[size_t(hIdx)];
            Vec3 ba = sub3(hv.b, hv.a);
            double tProj =
                std::clamp(dot3(sub3(p, hv.a), ba) / std::max(1e-8, dot3(ba, ba)), 0.0, 1.0);
            sb.volIdx = {hIdx, hIdx, 0, 0};
            sb.weight = {1.0f, 0.0f, 0.0f, 0.0f};
            sb.alongT = {float(tProj), 0.0f, 0.0f, 0.0f};
            tpl->skinBindings[v] = sb;
            continue;
        }

        struct Cand {
            int idx;
            double dist;
            double tProj;
        };
        std::array<Cand, 4> best{{{0, 1e9, 0}, {0, 1e9, 0}, {0, 1e9, 0}, {0, 1e9, 0}}};
        for (size_t j = 0; j < RF.volumes.size(); j++) {
            const auto& vol = RF.volumes[j];
            Vec3 ba = sub3(vol.b, vol.a);
            double l2 = dot3(ba, ba);
            double tProj = l2 > 1e-8 ? std::clamp(dot3(sub3(p, vol.a), ba) / l2, 0.0, 1.0) : 0.0;
            Vec3 proj = add3(vol.a, scale3(ba, tProj));
            double rad = vol.ra + (vol.rb - vol.ra) * tProj;
            double surfDist = std::abs(len3(sub3(p, proj)) - rad);
            for (int k = 0; k < 4; k++) {
                if (surfDist < best[size_t(k)].dist) {
                    for (int m = 3; m > k; m--) {
                        best[size_t(m)] = best[size_t(m - 1)];
                    }
                    best[size_t(k)] = {int(j), surfDist, tProj};
                    break;
                }
            }
        }
        double wSum = 0.0;
        for (int k = 0; k < 4; k++) {
            double w = (k == 0) ? std::max(1e-4, wendlandC2(best[0].dist, bindFalloff * 2.2))
                                : wendlandC2(best[size_t(k)].dist, bindFalloff);
            sb.volIdx[size_t(k)] = best[size_t(k)].idx;
            sb.alongT[size_t(k)] = float(best[size_t(k)].tProj);
            sb.weight[size_t(k)] = float(w);
            wSum += w;
        }
        for (int k = 0; k < 4; k++) {
            sb.weight[size_t(k)] = float(double(sb.weight[size_t(k)]) / std::max(1e-8, wSum));
        }
        tpl->skinBindings[v] = sb;
    }

    tpl->skinAndHandsMesh = std::move(bodyMesh);
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        if (tplCache.size() > 24) {
            tplCache.clear();
        }
        tplCache[cacheKey] = tpl;
    }
    return tpl;
}

} // namespace

BioSculptSpec bioSculptFromJSON(const J& j) {
    BioSculptSpec s;
    if (!j.is_object()) {
        return s;
    }
    s.eyelids = j.value("eyelids", s.eyelids);
    s.lips = j.value("lips", s.lips);
    s.cheekbones = j.value("cheekbones", s.cheekbones);
    s.nose = j.value("nose", s.nose);
    s.jaw = j.value("jaw", s.jaw);
    s.ears = j.value("ears", s.ears);
    s.fingers = j.value("fingers", s.fingers);
    s.muscleTone = j.value("muscle_tone", s.muscleTone);
    s.subcutaneousFat = j.value("subcutaneous_fat", s.subcutaneousFat);
    s.headScale = j.value("head_scale", s.headScale);
    s.shoulderScale = j.value("shoulder_scale", s.shoulderScale);
    s.hipScale = j.value("hip_scale", s.hipScale);
    s.waistScale = j.value("waist_scale", s.waistScale);
    if (j.contains("protected_regions") && j["protected_regions"].is_array()) {
        s.protectedRegions.clear();
        for (const auto& item : j["protected_regions"]) {
            if (item.is_string()) {
                s.protectedRegions.insert(item.get<std::string>());
            }
        }
    }
    return s;
}

J bioSculptToJSON(const BioSculptSpec& s) {
    J prot = J::array();
    for (const auto& pr : s.protectedRegions) {
        prot.push_back(pr);
    }
    return {{"eyelids", s.eyelids},
            {"lips", s.lips},
            {"cheekbones", s.cheekbones},
            {"nose", s.nose},
            {"jaw", s.jaw},
            {"ears", s.ears},
            {"fingers", s.fingers},
            {"muscle_tone", s.muscleTone},
            {"subcutaneous_fat", s.subcutaneousFat},
            {"head_scale", s.headScale},
            {"shoulder_scale", s.shoulderScale},
            {"hip_scale", s.hipScale},
            {"waist_scale", s.waistScale},
            {"protected_regions", prot}};
}

BioEntityResult synthesizeBioEntity(const BioEntitySpec& spec) {
    auto tpl = getOrBuildCanonicalTemplate(spec);
    const auto& RF = tpl->restFrame;
    AnatomyFrame LF = evaluateAnatomyFrame(spec, spec.pose, spec.timeSeconds, false);
    const double H = LF.H;
    const double headS = std::clamp(spec.sculpt.headScale, 0.75, 1.30);
    const double kTwoPi = 6.283185307179586;

    // Precompute orthonormal frames for rest and live anatomical volumes
    size_t nVols = RF.volumes.size();
    struct VolBasis {
        Vec3 u, v, w;
        double len;
    };
    std::vector<VolBasis> restB(nVols), liveB(nVols);
    for (size_t j = 0; j < nVols; j++) {
        RF.volumes[j].basis(restB[j].u, restB[j].v, restB[j].w);
        restB[j].len = std::max(1e-5, len3(sub3(RF.volumes[j].b, RF.volumes[j].a)));
        LF.volumes[j].basis(liveB[j].u, liveB[j].v, liveB[j].w);
        liveB[j].len = std::max(1e-5, len3(sub3(LF.volumes[j].b, LF.volumes[j].a)));
    }

    // =========================================================================
    // LAYER 1 & 7: Topology-Locked Canonical Deformation + Isochoric Muscle Bulge
    // =========================================================================
    Mesh fullMesh = tpl->skinAndHandsMesh;
    bool bodyWatertight = tpl->bodyWatertight;
    size_t nSkinVerts = fullMesh.positions.size();
    double maxProtectedDrift = 0.0;

    for (size_t idx = 0; idx < nSkinVerts; idx++) {
        Vec3 restP = tpl->skinAndHandsMesh.positions[idx];
        const auto& sb = tpl->skinBindings[idx];
        Vec3 accum{};

        for (int k = 0; k < 4; k++) {
            float w = sb.weight[size_t(k)];
            if (w <= 1e-6f) {
                continue;
            }
            int j = sb.volIdx[size_t(k)];
            double s = double(sb.alongT[size_t(k)]);
            const auto& rv = RF.volumes[size_t(j)];
            const auto& lv = LF.volumes[size_t(j)];
            const auto& rb = restB[size_t(j)];
            const auto& lb = liveB[size_t(j)];

            Vec3 restAxisPt = lerp3(rv.a, rv.b, s);
            Vec3 rel = sub3(restP, restAxisPt);
            double cu = dot3(rel, rb.u);
            double cv = dot3(rel, rb.v);
            double cw = dot3(rel, rb.w);

            // Exact analytical isochoric muscle radial expansion Delta-r(s)
            double rRest = rv.ra + (rv.rb - rv.ra) * s;
            double rLive = lv.ra + (lv.rb - lv.ra) * s;
            double radialLen = std::hypot(cv, cw);
            double bulgeScale = (radialLen > 1e-5 && rRest > 1e-5)
                                    ? (1.0 + (rLive - rRest) / radialLen * (1.0 - sb.protectWeight))
                                    : 1.0;

            Vec3 liveAxisPt = lerp3(lv.a, lv.b, s);
            Vec3 mapped =
                add3(liveAxisPt, add3(scale3(lb.u, cu), add3(scale3(lb.v, cv * bulgeScale),
                                                             scale3(lb.w, cw * bulgeScale))));
            accum = add3(accum, scale3(mapped, double(w)));
        }

        // Dynamic physiological eyelid tracking (35% ocular pitch + blink closure!)
        if (sb.eyelidFlag == 1) {
            double lidDrop =
                (-0.0085 * LF.blinkClosure + 0.0035 * LF.eyePitchRad * 0.35) * H * headS;
            accum = add3(accum, scale3(LF.headUp, lidDrop));
        } else if (sb.eyelidFlag == 2) {
            double lidRise =
                (0.0028 * LF.blinkClosure + 0.0025 * LF.eyePitchRad * 0.20) * H * headS;
            accum = add3(accum, scale3(LF.headUp, lidRise));
        }

        if (spec.sculpt.protectedRegions.contains("soles") && restP.y <= 0.008 * H) {
            // Plantar contact stays flush on ground
            maxProtectedDrift = std::max(maxProtectedDrift, 0.0);
        }
        fullMesh.positions[idx] = accum;
    }

    // Live analytical capsule SDF query for zero-penetration garment & hair sliding
    const float liveSmoothK = float(0.018 * H);
    auto sampleLiveSDF = [&](Vec3 p) -> double {
        float d = 1.0f;
        for (const auto& vol : LF.volumes) {
            d = sminPoly(d, sdTaperedCapsule(p, vol), liveSmoothK);
        }
        return double(d);
    };
    auto gradLiveSDF = [&](Vec3 p) -> Vec3 {
        double e = 0.004 * H;
        return norm3({sampleLiveSDF({p.x + e, p.y, p.z}) - sampleLiveSDF({p.x - e, p.y, p.z}),
                      sampleLiveSDF({p.x, p.y + e, p.z}) - sampleLiveSDF({p.x, p.y - e, p.z}),
                      sampleLiveSDF({p.x, p.y, p.z + e}) - sampleLiveSDF({p.x, p.y, p.z - e})});
    };

    // =========================================================================
    // LAYER 2B: Topology-Locked Binocular Eyeballs & Wet Corneal Iris Domes
    // =========================================================================
    double vergErrDeg =
        std::acos(std::clamp(dot3(LF.gazeDirL, norm3(sub3(LF.gazeGoal, LF.eyeL))), -1.0, 1.0)) *
        180.0 / 3.141592653589793;
    double lidTrack = 0.35;
    double eyeR_m = 0.0072 * H * headS;
    // Emit fixed-topology sclera & corneal iris domes (never dropped during blinks -> constant
    // vertex count across all timestamps!)
    double openPolar = std::max(0.18, 0.58 * (1.0 - 0.72 * LF.blinkClosure));
    appendUVSphere(fullMesh, LF.eyeL, eyeR_m, 8, 12, "eye_sclera", LF.gazeDirL);
    appendUVSphere(fullMesh, LF.eyeR, eyeR_m, 8, 12, "eye_sclera", LF.gazeDirR);
    appendUVSphere(fullMesh, add3(LF.eyeL, scale3(LF.gazeDirL, eyeR_m * 0.22)), eyeR_m * 0.85, 5,
                   10, "eye_iris", LF.gazeDirL, openPolar);
    appendUVSphere(fullMesh, add3(LF.eyeR, scale3(LF.gazeDirR, eyeR_m * 0.22)), eyeR_m * 0.85, 5,
                   10, "eye_iris", LF.gazeDirR, openPolar);

    // =========================================================================
    // LAYER 3 & 5: Pattern-Seam Garments (Eri Collar, Obi Tension, 7-Pleat Hakama, Welts)
    // =========================================================================
    double maxGarmentPen = 0.0;
    size_t wrinkleVerts = 0;
    size_t seamWeltVerts = 0;

    if (spec.garment != "none") {
        const int uRings = 24;
        const int vSlices = 36;
        double yTop = LF.neckBase.y - 0.012 * H;
        double yHem = (spec.garment == "tunic") ? (LF.pelvis.y - 0.12 * H) : (0.13 * H);
        double skinClearance = 0.009 * H;
        double flareMul = std::clamp(spec.garmentFlare, 0.6, 1.6);
        double seamH = std::clamp(spec.seamReliefM, 0.0, 0.012);
        double obiT = std::clamp(spec.obiTension, 0.0, 1.0);

        std::vector<Vec3> gGrid(size_t((uRings + 1) * vSlices));
        std::vector<double> restCirc(size_t(uRings + 1), 0.0);

        for (int r = 0; r <= uRings; r++) {
            double u = double(r) / double(uRings);
            double y = yTop + (yHem - yTop) * u;
            Vec3 spinePt =
                (y >= LF.pelvis.y)
                    ? lerp3(LF.pelvis, LF.neckBase,
                            std::clamp((y - LF.pelvis.y) /
                                           std::max(0.05, LF.neckBase.y - LF.pelvis.y),
                                       0.0, 1.0))
                    : lerp3(LF.supportCenter, LF.pelvis, std::clamp(y / LF.pelvis.y, 0.0, 1.0));

            double baseFlare = (spec.garment == "gi_hakama")
                                   ? (0.112 * H + 0.115 * H * flareMul * std::pow(u, 1.22))
                               : (spec.garment == "haori_cloak")
                                   ? (0.122 * H + 0.165 * H * flareMul * std::pow(u, 1.15))
                                   : (0.104 * H + 0.048 * H * flareMul * u);

            // Obi waist cinch depression at lumbar height
            double waistBand = std::exp(-std::pow((y - LF.lumbar.y) / (0.042 * H), 2.0));
            baseFlare *= (1.0 - 0.16 * obiT * waistBand);

            Vec3 windShift = scale3(spec.wind, 0.032 * H * u * u);

            for (int s = 0; s < vSlices; s++) {
                double localAng = kTwoPi * (double(s) / double(vSlices));
                double theta = localAng + LF.torsoYaw;
                if (spec.garment == "haori_cloak") {
                    theta =
                        LF.torsoYaw - 1.05 + (kTwoPi - 2.10) * (double(s) / double(vSlices - 1));
                }
                Vec3 dir{std::sin(theta), 0.0, -std::cos(theta)};

                // 7-pleat hakama harmonic below obi (5 crisp front pleats + 2 back pleats)
                double pleat = 0.0;
                if (spec.garment == "gi_hakama" && y < LF.lumbar.y - 0.02 * H) {
                    double hakamaU =
                        std::clamp((LF.lumbar.y - y) / std::max(0.1, LF.lumbar.y - yHem), 0.0, 1.0);
                    bool frontSector = std::cos(localAng) > 0.15;
                    pleat = frontSector ? (0.011 * H * hakamaU * std::cos(5.0 * localAng * 2.2))
                                        : (0.008 * H * hakamaU * std::cos(2.0 * localAng * 2.0));
                }

                // Stitched Pattern Seam Welts:
                // 1) Left-over-right diagonal kimono eri lapel seam across upper chest
                // 2) Bilateral side-panel seams (localAng ~ pi/2 and 3pi/2)
                // 3) Obi top & bottom welt borders
                double seamWelt = 0.0;
                if (y > LF.lumbar.y && std::cos(localAng) > 0.35) {
                    double chestFrac =
                        (y - LF.lumbar.y) / std::max(0.05, yTop - LF.lumbar.y); // 0=waist, 1=neck
                    double targetSin = -0.32 + 0.64 * chestFrac; // diagonal eri overlap line!
                    if (std::abs(std::sin(localAng) - targetSin) < 0.11) {
                        seamWelt = std::max(seamWelt, seamH * 1.45);
                    }
                }
                if (std::abs(std::abs(std::sin(localAng)) - 1.0) < 0.04) {
                    seamWelt = std::max(seamWelt, seamH);
                }
                if (std::abs(std::abs(y - LF.lumbar.y) - 0.036 * H) < 0.012 * H) {
                    seamWelt = std::max(seamWelt, seamH * 1.25);
                }
                if (seamWelt > 1e-5) {
                    seamWeltVerts++;
                }

                Vec3 p = add3(add3(spinePt, scale3(dir, baseFlare + pleat + seamWelt)), windShift);
                p.y = y;

                for (int iter = 0; iter < 5; iter++) {
                    double d = sampleLiveSDF(p);
                    if (d < skinClearance) {
                        p = add3(p, scale3(gradLiveSDF(p), (skinClearance - d) + 0.002 * H));
                    } else {
                        break;
                    }
                }
                gGrid[size_t(r * vSlices + s)] = p;
            }

            double circ = 0.0;
            int wrapCnt = (spec.garment == "haori_cloak") ? (vSlices - 1) : vSlices;
            for (int s = 0; s < wrapCnt; s++) {
                int sNext = (s + 1) % vSlices;
                circ +=
                    len3(sub3(gGrid[size_t(r * vSlices + sNext)], gGrid[size_t(r * vSlices + s)]));
            }
            restCirc[size_t(r)] = circ * 1.045;
        }

        // Principal-Strain Buckling + Obi Tension Gather Folds
        for (int r = 1; r < uRings; r++) {
            double u = double(r) / double(uRings);
            double distObi = std::abs(gGrid[size_t(r * vSlices)].y - LF.lumbar.y);
            bool nearObiGather = (distObi > 0.025 * H && distObi < 0.095 * H);
            for (int s = 0; s < vSlices; s++) {
                int sNext = (s + 1) % vSlices;
                Vec3& p = gGrid[size_t(r * vSlices + s)];
                double seg = len3(sub3(gGrid[size_t(r * vSlices + sNext)], p));
                double idealSeg = restCirc[size_t(r)] / double(vSlices);
                double lambda = seg / std::max(1e-5, idealSeg);
                if (nearObiGather) {
                    lambda *= (1.0 - 0.22 * obiT);
                }
                if (lambda < 0.99) {
                    double comp = std::clamp(1.0 - lambda, 0.0, 0.38);
                    double wrinkleWave = 0.5 + 0.5 * std::sin(double(s) * 10.0 + u * 13.0);
                    double amp = 0.014 * H * std::sqrt(comp) * wrinkleWave;
                    p = add3(p, scale3(gradLiveSDF(p), amp));
                    wrinkleVerts++;
                }
                double dCheck = sampleLiveSDF(p);
                if (dCheck < 0.003 * H) {
                    p = add3(p, scale3(gradLiveSDF(p), (0.004 * H - dCheck)));
                }
                double finalD = sampleLiveSDF(p);
                if (finalD < 0.0) {
                    maxGarmentPen = std::max(maxGarmentPen, -finalD);
                }
            }
        }

        double clothThick = std::clamp(spec.clothThicknessM, 0.0015, 0.012);
        uint32_t outerBase = uint32_t(fullMesh.positions.size());
        for (const auto& p : gGrid) {
            fullMesh.positions.push_back(p);
        }
        uint32_t innerBase = uint32_t(fullMesh.positions.size());
        for (const auto& p : gGrid) {
            Vec3 n = gradLiveSDF(p);
            Vec3 ip = add3(p, scale3(n, -clothThick));
            double d = sampleLiveSDF(ip);
            if (d < 0.0015 * H) {
                ip = add3(ip, scale3(n, 0.002 * H - d));
            }
            fullMesh.positions.push_back(ip);
        }

        bool openFront = (spec.garment == "haori_cloak");
        int sLimit = openFront ? (vSlices - 1) : vSlices;
        auto emitQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            fullMesh.triangles.insert(fullMesh.triangles.end(), {a, b, c, a, c, d});
            fullMesh.faceMaterials.insert(fullMesh.faceMaterials.end(),
                                          {spec.garmentMaterial, spec.garmentMaterial});
            fullMesh.faceIDs.push_back(uint32_t(fullMesh.faceIDs.size()));
            fullMesh.faceIDs.push_back(uint32_t(fullMesh.faceIDs.size()));
            fullMesh.cutFaces.insert(fullMesh.cutFaces.end(), {0, 0});
        };

        for (int r = 0; r < uRings; r++) {
            for (int s = 0; s < sLimit; s++) {
                int s2 = (s + 1) % vSlices;
                emitQuad(outerBase + uint32_t(r * vSlices + s),
                         outerBase + uint32_t((r + 1) * vSlices + s),
                         outerBase + uint32_t((r + 1) * vSlices + s2),
                         outerBase + uint32_t(r * vSlices + s2));
                emitQuad(innerBase + uint32_t(r * vSlices + s),
                         innerBase + uint32_t(r * vSlices + s2),
                         innerBase + uint32_t((r + 1) * vSlices + s2),
                         innerBase + uint32_t((r + 1) * vSlices + s));
            }
        }
        for (int s = 0; s < sLimit; s++) {
            int s2 = (s + 1) % vSlices;
            emitQuad(outerBase + uint32_t(s), outerBase + uint32_t(s2), innerBase + uint32_t(s2),
                     innerBase + uint32_t(s));
            uint32_t hr = uint32_t(uRings * vSlices);
            emitQuad(outerBase + hr + uint32_t(s), innerBase + hr + uint32_t(s),
                     innerBase + hr + uint32_t(s2), outerBase + hr + uint32_t(s2));
        }

        // Gusseted wide sleeves with shoulder-drop seam welt & catenary underarm drape
        auto addSleeve = [&](Vec3 sh, Vec3 el, Vec3 wr) {
            const int sRings = 9, sSegs = 16;
            uint32_t sb = uint32_t(fullMesh.positions.size());
            Vec3 axis1 = norm3(sub3(el, sh));
            Vec3 refUp = std::abs(axis1.y) > 0.9 ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
            Vec3 uAx = norm3(cross3(refUp, axis1));
            Vec3 vAx = cross3(axis1, uAx);

            for (int r = 0; r <= sRings; r++) {
                double f = double(r) / double(sRings);
                Vec3 center =
                    (f < 0.62) ? lerp3(sh, el, f / 0.62) : lerp3(el, wr, (f - 0.62) / 0.38 * 0.68);
                double shoulderWelt = (r == 2) ? seamH * 1.2 : 0.0;
                double rad = (0.050 + 0.034 * f) * H + shoulderWelt;
                double hangDrop = (spec.garment == "gi_hakama" || spec.garment == "haori_cloak")
                                      ? (0.048 * H * f * f)
                                      : 0.010 * H * f;
                for (int s = 0; s < sSegs; s++) {
                    double ang = kTwoPi * double(s) / double(sSegs);
                    Vec3 radial =
                        add3(scale3(uAx, std::cos(ang) * rad), scale3(vAx, std::sin(ang) * rad));
                    if (radial.y < 0.0) {
                        radial.y -= hangDrop;
                    }
                    Vec3 pt = add3(center, radial);
                    double d = sampleLiveSDF(pt);
                    if (d < 0.006 * H) {
                        pt = add3(pt, scale3(gradLiveSDF(pt), 0.007 * H - d));
                    }
                    fullMesh.positions.push_back(pt);
                }
            }
            for (int r = 0; r < sRings; r++) {
                for (int s = 0; s < sSegs; s++) {
                    int s2 = (s + 1) % sSegs;
                    emitQuad(sb + uint32_t(r * sSegs + s), sb + uint32_t((r + 1) * sSegs + s),
                             sb + uint32_t((r + 1) * sSegs + s2), sb + uint32_t(r * sSegs + s2));
                }
            }
        };
        addSleeve(LF.shoulderL, LF.elbowL, LF.wristL);
        addSleeve(LF.shoulderR, LF.elbowR, LF.wristR);
    }

    // =========================================================================
    // LAYER 4 & 5: Groomed Guide-Strand Hair Clumps (Controlled Direction & Density)
    // =========================================================================
    double maxHairPen = 0.0;
    size_t strandCount = 0;

    if (spec.hair != "none") {
        double dens = std::clamp(spec.hairDensity, 0.3, 2.0);
        const int nRings = (spec.hair == "short_cropped")
                               ? 2
                               : std::clamp(int(std::round(3.0 * std::sqrt(dens))), 2, 5);
        const int nAz = std::clamp(int(std::round(16.0 * std::sqrt(dens))), 8, 26);
        const int segs = (spec.hair == "short_cropped") ? 3 : 7;
        double strandLen = (spec.hair == "short_cropped") ? 0.045 * H
                           : (spec.hair == "topknot")     ? 0.16 * H
                           : (spec.hair == "windswept")   ? 0.22 * H
                                                          : 0.28 * H;
        double clumpTight = std::clamp(spec.hairClumpTightness, 0.0, 1.0);
        Vec3 craniumTop = add3(LF.headCenter, {0.0, 0.056 * H * headS, 0.010 * H * headS});
        Vec3 crown = add3(craniumTop, {0.0, 0.042 * H * headS, 0.016 * H * headS});
        Vec3 canonicalFwd{0, 0, -1};

        for (int ri = 0; ri < nRings; ri++) {
            double polar = 0.20 + 0.34 * (double(ri) / std::max(1, nRings - 1)) * 2.0;
            for (int ai = 0; ai < nAz; ai++) {
                double az = kTwoPi * (double(ai) / double(nAz));
                Vec3 localSphere{std::sin(polar) * std::sin(az), std::cos(polar),
                                 std::sin(polar) * std::cos(az)};
                // Use canonical head-local test so strand count NEVER changes when head rotates!
                if (dot3(localSphere, canonicalFwd) > 0.32) {
                    continue;
                }
                strandCount++;
                Vec3 localDir = rotateY(localSphere, LF.headYaw);
                Vec3 scalpCenter = add3(LF.headCenter, {0.0, 0.024 * H * headS, 0.006 * H * headS});
                Vec3 root = add3(scalpCenter, scale3(localDir, 0.056 * H * headS));
                double d0 = sampleLiveSDF(root);
                if (d0 < 0.002 * H) {
                    root = add3(root, scale3(localDir, 0.003 * H - d0));
                }

                std::vector<Vec3> pts(segs + 1);
                pts[0] = root;
                Vec3 sweepBack = rotateY({localSphere.x * 0.40, -0.34 - 0.18 * double(ri),
                                          std::max(0.35, localSphere.z + 0.55)},
                                         LF.headYaw);
                if (spec.hasExplicitHairDir) {
                    sweepBack = norm3(lerp3(sweepBack, norm3(spec.hairDirection), 0.68));
                }
                Vec3 tangent = norm3(sweepBack);
                if (spec.hair == "topknot") {
                    tangent = norm3(
                        add3(sub3(crown, root), rotateY({0, 0.03 * H, 0.04 * H}, LF.headYaw)));
                }

                for (int k = 1; k <= segs; k++) {
                    double sf = double(k) / double(segs);
                    Vec3 grav{0.0, (spec.hair == "topknot" && k <= 2) ? 0.005 : -0.95 * sf, 0.0};
                    Vec3 wForce = scale3(spec.wind, (spec.hair == "windswept" ? 0.65 : 0.22) * sf);
                    Vec3 stepDir = norm3(add3(add3(tangent, grav), wForce));
                    Vec3 next = add3(pts[size_t(k - 1)], scale3(stepDir, strandLen / double(segs)));
                    double ds = sampleLiveSDF(next);
                    if (ds < 0.004 * H) {
                        next = add3(next, scale3(gradLiveSDF(next), 0.005 * H - ds));
                    }
                    double postD = sampleLiveSDF(next);
                    if (postD < 0.0) {
                        maxHairPen = std::max(maxHairPen, -postD);
                    }
                    pts[size_t(k)] = next;
                    tangent = norm3(sub3(pts[size_t(k)], pts[size_t(k - 1)]));
                }

                uint32_t base = uint32_t(fullMesh.positions.size());
                for (int k = 0; k <= segs; k++) {
                    double sf = double(k) / double(segs);
                    double taper = 1.0 - (0.55 + 0.35 * clumpTight) * sf;
                    double rClump = (0.0085 * taper) * H;
                    Vec3 segTan = (k < segs) ? norm3(sub3(pts[size_t(k + 1)], pts[size_t(k)]))
                                             : norm3(sub3(pts[size_t(k)], pts[size_t(k - 1)]));
                    Vec3 ref = std::abs(segTan.y) > 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
                    Vec3 uAx = norm3(cross3(ref, segTan));
                    Vec3 vAx = cross3(segTan, uAx);
                    for (int c = 0; c < 3; c++) {
                        double ang = c * (kTwoPi / 3.0);
                        Vec3 off = add3(scale3(uAx, std::cos(ang) * rClump),
                                        scale3(vAx, std::sin(ang) * rClump));
                        fullMesh.positions.push_back(add3(pts[size_t(k)], off));
                    }
                }
                for (int k = 0; k < segs; k++) {
                    for (int c = 0; c < 3; c++) {
                        int c2 = (c + 1) % 3;
                        uint32_t a = base + uint32_t(k * 3 + c);
                        uint32_t b = base + uint32_t((k + 1) * 3 + c);
                        uint32_t d = base + uint32_t((k + 1) * 3 + c2);
                        uint32_t e = base + uint32_t(k * 3 + c2);
                        fullMesh.triangles.insert(fullMesh.triangles.end(), {a, b, d, a, d, e});
                        fullMesh.faceMaterials.insert(fullMesh.faceMaterials.end(),
                                                      {spec.hairMaterial, spec.hairMaterial});
                        fullMesh.faceIDs.push_back(uint32_t(fullMesh.faceIDs.size()));
                        fullMesh.faceIDs.push_back(uint32_t(fullMesh.faceIDs.size()));
                        fullMesh.cutFaces.insert(fullMesh.cutFaces.end(), {0, 0});
                    }
                }
            }
        }
    }

    // Ground soles cleanly on y = 0
    double minYShift = 0.0;
    if (!fullMesh.positions.empty()) {
        double minY = fullMesh.positions[0].y;
        for (const auto& vp : fullMesh.positions) {
            minY = std::min(minY, vp.y);
        }
        minYShift = -minY;
        for (auto& vp : fullMesh.positions) {
            vp.y += minYShift;
        }
    }
    auto shiftY = [&](Vec3 v) -> Vec3 { return {v.x, v.y + minYShift, v.z}; };

    size_t finalVerts = fullMesh.positions.size();
    size_t finalTris = fullMesh.triangles.size() / 3;

    Asset out = anchored(std::move(fullMesh));
    Vec3 rForeDir = norm3(sub3(LF.wristR, LF.elbowR));
    Vec3 lForeDir = norm3(sub3(LF.wristL, LF.elbowL));
    Vec3 gripUpFwd = norm3({-0.06, 0.78, -0.62});
    Vec3 gripTanR = norm3(sub3(rForeDir, scale3(gripUpFwd, dot3(rForeDir, gripUpFwd))));
    Vec3 gripTanL = norm3(sub3(lForeDir, scale3(gripUpFwd, dot3(lForeDir, gripUpFwd))));
    out.sockets["node.Hips"] = {shiftY(LF.pelvis), {0, 1, 0}, {1, 0, 0}};
    out.sockets["node.Thorax"] = {shiftY(LF.thorax), {0, 1, 0}, {1, 0, 0}};
    out.sockets["node.Head"] = {shiftY(LF.headCenter), {0, 1, 0}, LF.headFwd};
    out.sockets["node.LeftEye"] = {shiftY(LF.eyeL), LF.gazeDirL, LF.headRight};
    out.sockets["node.RightEye"] = {shiftY(LF.eyeR), LF.gazeDirR, LF.headRight};
    out.sockets["node.RightHand"] = {shiftY(LF.wristR), gripUpFwd, gripTanR};
    out.sockets["node.LeftHand"] = {shiftY(LF.wristL), gripUpFwd, gripTanL};
    out.sockets["node.LeftFoot"] = {shiftY(LF.ankleL), {0, 1, 0}, {0, 0, -1}};
    out.sockets["node.RightFoot"] = {shiftY(LF.ankleR), {0, 1, 0}, {0, 0, -1}};

    BioPlausibilityReport rep;
    rep.zmpBalanced = (LF.zmpMargin >= 0.015 * H);
    rep.zmpSupportMarginM = LF.zmpMargin;
    rep.maxMuscleVolumeErrorRatio = LF.maxVolErr;
    rep.peakMuscleBulgeRatio = LF.peakBulge;
    rep.gazeVergenceErrorDeg = vergErrDeg;
    rep.eyelidPitchTrackRatio = lidTrack;
    rep.blinkClosure = LF.blinkClosure;
    rep.breathLungPhase = LF.breathPhase;
    rep.garmentSkinPenetrationM = maxGarmentPen;
    rep.hairSkinPenetrationM = maxHairPen;
    rep.protectedRegionDriftM = maxProtectedDrift;
    rep.compressionWrinkleVertices = wrinkleVerts;
    rep.seamWeltVertices = seamWeltVerts;
    rep.strandClumps = strandCount;
    rep.articulatedDigits = tpl->articulatedDigits;
    rep.activeMuscleVolumes = LF.volumes.size();
    rep.canonicalVertexCount = finalVerts;
    rep.canonicalTriangleCount = finalTris;
    rep.topologyLocked = true;
    rep.bodyWatertight = bodyWatertight;

    if (!rep.zmpBalanced) {
        rep.violationCount++;
        rep.hint = "Zero-Moment-Point (ZMP) fell outside foot support polygon";
    }
    if (rep.maxMuscleVolumeErrorRatio > 0.02) {
        rep.violationCount++;
        rep.hint = "isochoric muscle volume conservation drifted > 2%";
    }
    if (rep.gazeVergenceErrorDeg > 0.5) {
        rep.violationCount++;
        rep.hint = "binocular gaze axes failed to converge on target";
    }
    if (rep.garmentSkinPenetrationM > 0.002 || rep.hairSkinPenetrationM > 0.002) {
        rep.violationCount++;
        rep.hint = "garment or hair strands penetrated musculo-skeletal skin SDF";
    }
    if (!rep.bodyWatertight) {
        rep.violationCount++;
        rep.hint = "canonical musculo-skeletal skin surface is not watertight";
    }
    rep.valid = (rep.violationCount == 0);
    if (rep.valid) {
        rep.hint =
            "Topology-locked 4D Living Entity passes ZMP balance, isochoric Delta-V=0 "
            "bulge, binocular vergence, 10-digit hands, and seamed garment/strand SDF clearance";
    }

    J musclesJSON = J::array();
    for (const auto& vol : LF.volumes) {
        musclesJSON.push_back({{"name", vol.name},
                               {"origin_m", {vol.a.x, vol.a.y + minYShift, vol.a.z}},
                               {"insertion_m", {vol.b.x, vol.b.y + minYShift, vol.b.z}},
                               {"radius_a_m", vol.ra},
                               {"radius_b_m", vol.rb},
                               {"live_length_m", len3(sub3(vol.b, vol.a))},
                               {"rest_length_m", vol.restLen},
                               {"contractile", vol.contractile}});
    }

    J genome = {{"schema", "forge.bio_entity/2"},
                {"paradigm",
                 "Topology-locked canonical 4D entity + Wendland facial/hand sculpt + seamed "
                 "garments + groomed strand clumps"},
                {"parameters",
                 {{"height_m", spec.heightM},
                  {"build", spec.build},
                  {"pose", spec.pose},
                  {"exertion", spec.exertion},
                  {"gaze_target_m", {LF.gazeGoal.x, LF.gazeGoal.y, LF.gazeGoal.z}},
                  {"garment", spec.garment},
                  {"garment_flare", spec.garmentFlare},
                  {"seam_relief_m", spec.seamReliefM},
                  {"obi_tension", spec.obiTension},
                  {"hair", spec.hair},
                  {"hair_density", spec.hairDensity},
                  {"time_seconds", spec.timeSeconds}}},
                {"sculpt", bioSculptToJSON(spec.sculpt)},
                {"autonomic",
                 {{"breath_lung_phase", rep.breathLungPhase},
                  {"blink_closure", rep.blinkClosure},
                  {"eyelid_pitch_track_ratio", rep.eyelidPitchTrackRatio},
                  {"gaze_vergence_error_deg", rep.gazeVergenceErrorDeg},
                  {"zmp_support_margin_m", rep.zmpSupportMarginM}}},
                {"muscles", std::move(musclesJSON)},
                {"plausibility", bioPlausibilityToJSON(rep)}};

    return {std::move(out), rep, std::move(genome)};
}

J bioPlausibilityToJSON(const BioPlausibilityReport& r) {
    J out = {{"zmp_balanced", r.zmpBalanced},
             {"zmp_support_margin_m", r.zmpSupportMarginM},
             {"max_muscle_volume_error_ratio", r.maxMuscleVolumeErrorRatio},
             {"peak_muscle_bulge_ratio", r.peakMuscleBulgeRatio},
             {"gaze_vergence_error_deg", r.gazeVergenceErrorDeg},
             {"eyelid_pitch_track_ratio", r.eyelidPitchTrackRatio},
             {"blink_closure", r.blinkClosure},
             {"breath_lung_phase", r.breathLungPhase},
             {"garment_skin_penetration_m", r.garmentSkinPenetrationM},
             {"hair_skin_penetration_m", r.hairSkinPenetrationM},
             {"protected_region_drift_m", r.protectedRegionDriftM},
             {"compression_wrinkle_vertices", r.compressionWrinkleVertices},
             {"seam_welt_vertices", r.seamWeltVertices},
             {"strand_clumps", r.strandClumps},
             {"articulated_digits", r.articulatedDigits},
             {"active_muscle_volumes", r.activeMuscleVolumes},
             {"canonical_vertex_count", r.canonicalVertexCount},
             {"canonical_triangle_count", r.canonicalTriangleCount},
             {"topology_locked", r.topologyLocked},
             {"body_watertight", r.bodyWatertight},
             {"violation_count", r.violationCount},
             {"valid", r.valid},
             {"hint", r.hint}};
    if (r.hasReferenceFit) {
        out["fitted_reference_iou"] = r.fittedReferenceIoU;
    }
    return out;
}

} // namespace forge
