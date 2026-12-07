#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::anatomy {

struct SourceSpan {
    std::string file;
    int line{1};
    int column{1};
    std::string format() const;
};

class AnatomyError : public std::runtime_error {
  public:
    SourceSpan span;
    AnatomyError(const SourceSpan& s, const std::string& msg);
};

enum class Dimension {
    Dimensionless,
    Length,     // SI: meters (m)
    Area,       // SI: m^2
    Volume,     // SI: m^3
    Angle,      // SI: radians (rad)
    Time,       // SI: seconds (s)
    Mass,       // SI: kilograms (kg)
    Force,      // SI: Newtons (N)
    Pressure,   // SI: Pascals (Pa)
    Strain,     // dimensionless Cauchy/Green strain
    Ratio,      // dimensionless scale/proportion
    Confidence, // [0, 1]
    Count       // integer count
};

std::string dimensionName(Dimension d);

struct TypedScalar {
    double siValue{0.0};
    Dimension dimension{Dimension::Dimensionless};
    std::string originalUnit;
    SourceSpan span;

    double require(Dimension expected, const std::string& slotName) const;
};

TypedScalar parseTypedScalar(const std::string& token, const SourceSpan& span);
TypedScalar makeLengthM(double meters, const SourceSpan& s = {});
TypedScalar makeAngleRad(double radians, const SourceSpan& s = {});
TypedScalar makeAngleDeg(double degrees, const SourceSpan& s = {});
TypedScalar makeRatio(double val, const SourceSpan& s = {});

// Authoritative FANA 0.1 Right-Handed Coordinate Convention (SPEC.txt Section 1 & 2):
// +X = Subject Anatomical LEFT
// +Y = UP (World ground Y = 0)
// +Z = POSTERIOR (Occiput / Back); Subject looks toward -Z!
// d(x) > 0 means OUTSIDE tissue; clearance shell d_clear(x) = d_body(x) - c (c > 0).
struct Vec3d {
    double x{0.0}, y{0.0}, z{0.0};
};

inline Vec3d operator+(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d operator-(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d operator-(Vec3d a) { return {-a.x, -a.y, -a.z}; }
inline Vec3d operator*(Vec3d a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3d operator*(double s, Vec3d a) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3d operator/(Vec3d a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline double dot3(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross3(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length3(Vec3d v) { return std::sqrt(dot3(v, v)); }
inline Vec3d normalize3(Vec3d v, Vec3d fallback = {0.0, 1.0, 0.0}) {
    double l = length3(v);
    return l > 1e-12 ? (v / l) : fallback;
}
inline Vec3d lerp3(Vec3d a, Vec3d b, double t) { return a + (b - a) * t; }

// Unit quaternion (x, y, z, w) representing proper SO(3) rotation (det == +1 always!)
struct Quatd {
    double x{0.0}, y{0.0}, z{0.0}, w{1.0};

    static Quatd identity() { return {0.0, 0.0, 0.0, 1.0}; }
    static Quatd fromAxisAngle(Vec3d axis, double angleRad);
    static Quatd fromExpMap(Vec3d omegaRad);
    static Quatd fromSwingTwist(double swingXRad, double swingYRad, double twistZRad);
    Quatd normalized() const;
    Quatd conjugate() const { return {-x, -y, -z, w}; }
    Vec3d rotate(Vec3d v) const;
    std::array<double, 9> toMatrix3x3() const;
};

Quatd operator*(Quatd a, Quatd b);

// Proper rigid SE(3) + positive uniform/axial scale check (negative-determinant mirrors forbidden!)
struct SE3Transform {
    Vec3d translation{0.0, 0.0, 0.0};
    Quatd rotation{0.0, 0.0, 0.0, 1.0};

    static SE3Transform identity() { return {}; }
    Vec3d transformPoint(Vec3d p) const { return translation + rotation.rotate(p); }
    Vec3d transformDirection(Vec3d d) const { return rotation.rotate(d); }
    Vec3d transformNormal(Vec3d n) const { return normalize3(rotation.rotate(n)); }
    Vec3d inverseTransformPoint(Vec3d p) const {
        return rotation.conjugate().rotate(p - translation);
    }
    Vec3d inverseTransformDirection(Vec3d d) const { return rotation.conjugate().rotate(d); }
    SE3Transform inverse() const {
        Quatd invR = rotation.conjugate();
        return {invR.rotate(-translation), invR};
    }
    SE3Transform compose(const SE3Transform& child) const {
        return {translation + rotation.rotate(child.translation),
                (rotation * child.rotation).normalized()};
    }
    // Verify proper right-handed basis (det == +1 within 1e-9); rejects negative-det 3x3 matrices.
    static bool validateProperBasis(Vec3d e1, Vec3d e2, Vec3d e3, double* outDet = nullptr);
    static SE3Transform fromProperBasis(Vec3d origin, Vec3d xAxis, Vec3d yAxis, Vec3d zAxis,
                                        const SourceSpan& span = {});
};

// Bilateral coordinate reflection helper: maps a subject-left (+X) frame/point to subject-right
// (-X) while keeping a proper right-handed det=+1 rotation basis!
SE3Transform reflectFrameBilateralProper(const SE3Transform& leftFrame);

enum class EvidenceKind {
    MEASURED,
    MANUALLY_ANNOTATED,
    MODEL_ESTIMATED,
    INFERRED,
    INFERRED_GENERATED,
    INFERRED_GENERATED_LATER,
    DESIGN_PRIOR,
    UNBOUND
};

std::string evidenceKindToString(EvidenceKind k);
std::optional<EvidenceKind> parseEvidenceKind(const std::string& s);

enum class PresenceState { Present, AbsentExplicit, OptionalUninstantiated };

std::string presenceStateToString(PresenceState p);

enum class DistanceKind {
    ExactSDF,               // ||grad d|| == 1 a.e.; metric offsets d(x) - c are exact
    ConservativeLowerBound, // 0 < |d_bound(x)| <= dist(x, surface); safe for sphere tracing
    RawLevelSet // zero-isosurface only; requires closest-point projection for metric offset
};

std::string distanceKindToString(DistanceKind k);

struct AABB3d {
    Vec3d lo{1e9, 1e9, 1e9};
    Vec3d hi{-1e9, -1e9, -1e9};

    bool valid() const { return lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z; }
    void expand(Vec3d p);
    void expandBox(const AABB3d& b);
    AABB3d padded(double marginM) const;
    Vec3d center() const { return (lo + hi) * 0.5; }
    Vec3d extent() const { return hi - lo; }
    double distanceOutside(Vec3d p) const;
};

struct UncertaintyRecord {
    double stdDevM{0.0};
    std::array<double, 6> covarianceUpperTri{{0, 0, 0, 0, 0, 0}}; // xx, xy, xz, yy, yz, zz
    double visibility{0.0};                                       // [0, 1]
    double confidence{0.0};                                       // [0, 1]
};

struct TypedVec3Param {
    Vec3d siValue{0.0, 0.0, 0.0};
    Dimension dimension{Dimension::Length};
    SourceSpan span;
};

struct BindingRecord {
    std::string featureId;
    std::string family;
    std::string familyVersion{"0.1"};
    std::string physicalOwner;
    std::string frameId;
    SE3Transform localFrame;
    std::map<std::string, TypedScalar> scalarParams;
    std::map<std::string, TypedVec3Param> vec3Params;
    std::map<std::string, std::vector<double>> arrayParams;
    std::vector<std::string> attachments;
    PresenceState presence{PresenceState::Present};
    std::string variantTag{"standard"};
    std::string materialRole{"skin"};
    EvidenceKind evidence{EvidenceKind::UNBOUND};
    std::vector<std::string> evidenceIds;
    UncertaintyRecord uncertainty;
    double solverResidual{0.0};
    AABB3d bounds;
    uint64_t cacheHash{0};

    nlohmann::json toJSON() const;
};

uint64_t hashCombine64(uint64_t seed, const std::string& bytes);
uint64_t hashDouble64(uint64_t seed, double v);

} // namespace forge::anatomy
