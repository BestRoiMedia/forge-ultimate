#include "forge/anatomy/AnatomyTypes.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace forge::anatomy {

std::string SourceSpan::format() const {
    if (file.empty()) {
        return "line " + std::to_string(line) + ":" + std::to_string(column);
    }
    return file + ":" + std::to_string(line) + ":" + std::to_string(column);
}

AnatomyError::AnatomyError(const SourceSpan& s, const std::string& msg)
    : std::runtime_error(s.format() + ": " + msg), span(s) {}

std::string dimensionName(Dimension d) {
    switch (d) {
    case Dimension::Dimensionless:
        return "dimensionless";
    case Dimension::Length:
        return "Length(m)";
    case Dimension::Area:
        return "Area(m^2)";
    case Dimension::Volume:
        return "Volume(m^3)";
    case Dimension::Angle:
        return "Angle(rad)";
    case Dimension::Time:
        return "Time(s)";
    case Dimension::Mass:
        return "Mass(kg)";
    case Dimension::Force:
        return "Force(N)";
    case Dimension::Pressure:
        return "Pressure(Pa)";
    case Dimension::Strain:
        return "Strain";
    case Dimension::Ratio:
        return "Ratio";
    case Dimension::Confidence:
        return "Confidence[0..1]";
    case Dimension::Count:
        return "Count";
    }
    return "unknown";
}

double TypedScalar::require(Dimension expected, const std::string& slotName) const {
    if (!std::isfinite(siValue)) {
        throw AnatomyError(span, "non-finite numeric value for '" + slotName + "'");
    }
    if (expected == Dimension::Ratio || expected == Dimension::Strain ||
        expected == Dimension::Dimensionless) {
        if (dimension != Dimension::Dimensionless && dimension != Dimension::Ratio &&
            dimension != Dimension::Strain) {
            throw AnatomyError(span, "type mismatch for '" + slotName + "': expected " +
                                         dimensionName(expected) + ", got " +
                                         dimensionName(dimension));
        }
        return siValue;
    }
    if (expected == Dimension::Confidence) {
        if (dimension != Dimension::Dimensionless && dimension != Dimension::Confidence &&
            dimension != Dimension::Ratio) {
            throw AnatomyError(span, "type mismatch for '" + slotName +
                                         "': expected Confidence[0..1], got " +
                                         dimensionName(dimension));
        }
        if (siValue < 0.0 || siValue > 1.0) {
            throw AnatomyError(span, "confidence value for '" + slotName + "' out of [0, 1]");
        }
        return siValue;
    }
    if (expected == Dimension::Count) {
        if (dimension != Dimension::Dimensionless && dimension != Dimension::Count) {
            throw AnatomyError(span,
                               "type mismatch for '" + slotName + "': expected integer Count");
        }
        if (std::floor(siValue) != siValue || siValue < 0.0) {
            throw AnatomyError(span, "'" + slotName + "' requires a non-negative integer");
        }
        return siValue;
    }
    if (dimension != expected) {
        throw AnatomyError(span, "dimensional type error for '" + slotName + "': expected " +
                                     dimensionName(expected) + ", got " +
                                     (originalUnit.empty() ? "unitless literal"
                                                           : ("'" + originalUnit + "' (" +
                                                              dimensionName(dimension) + ")")));
    }
    return siValue;
}

TypedScalar parseTypedScalar(const std::string& token, const SourceSpan& span) {
    if (token.empty()) {
        throw AnatomyError(span, "empty scalar token");
    }
    size_t idx = 0;
    double raw = 0.0;
    try {
        raw = std::stod(token, &idx);
    } catch (const std::exception&) {
        throw AnatomyError(span, "invalid numeric literal '" + token + "'");
    }
    if (!std::isfinite(raw)) {
        throw AnatomyError(span, "non-finite scalar literal '" + token + "'");
    }
    std::string unit = token.substr(idx);
    TypedScalar out;
    out.originalUnit = unit;
    out.span = span;

    if (unit.empty()) {
        out.siValue = raw;
        out.dimension = Dimension::Dimensionless;
    } else if (unit == "m") {
        out.siValue = raw;
        out.dimension = Dimension::Length;
    } else if (unit == "cm") {
        out.siValue = raw * 0.01;
        out.dimension = Dimension::Length;
    } else if (unit == "mm") {
        out.siValue = raw * 0.001;
        out.dimension = Dimension::Length;
    } else if (unit == "um") {
        out.siValue = raw * 1e-6;
        out.dimension = Dimension::Length;
    } else if (unit == "m2") {
        out.siValue = raw;
        out.dimension = Dimension::Area;
    } else if (unit == "cm2") {
        out.siValue = raw * 1e-4;
        out.dimension = Dimension::Area;
    } else if (unit == "mm2") {
        out.siValue = raw * 1e-6;
        out.dimension = Dimension::Area;
    } else if (unit == "m3") {
        out.siValue = raw;
        out.dimension = Dimension::Volume;
    } else if (unit == "cm3") {
        out.siValue = raw * 1e-6;
        out.dimension = Dimension::Volume;
    } else if (unit == "mm3") {
        out.siValue = raw * 1e-9;
        out.dimension = Dimension::Volume;
    } else if (unit == "rad") {
        out.siValue = raw;
        out.dimension = Dimension::Angle;
    } else if (unit == "deg") {
        out.siValue = raw * (3.14159265358979323846 / 180.0);
        out.dimension = Dimension::Angle;
    } else if (unit == "s") {
        out.siValue = raw;
        out.dimension = Dimension::Time;
    } else if (unit == "ms") {
        out.siValue = raw * 0.001;
        out.dimension = Dimension::Time;
    } else if (unit == "kg") {
        out.siValue = raw;
        out.dimension = Dimension::Mass;
    } else if (unit == "g") {
        out.siValue = raw * 0.001;
        out.dimension = Dimension::Mass;
    } else if (unit == "N") {
        out.siValue = raw;
        out.dimension = Dimension::Force;
    } else if (unit == "Pa") {
        out.siValue = raw;
        out.dimension = Dimension::Pressure;
    } else if (unit == "kPa") {
        out.siValue = raw * 1000.0;
        out.dimension = Dimension::Pressure;
    } else if (unit == "MPa") {
        out.siValue = raw * 1e6;
        out.dimension = Dimension::Pressure;
    } else if (unit == "%") {
        out.siValue = raw * 0.01;
        out.dimension = Dimension::Ratio;
    } else if (unit == "strain") {
        out.siValue = raw;
        out.dimension = Dimension::Strain;
    } else {
        throw AnatomyError(span, "unknown physical unit '" + unit + "' in '" + token + "'");
    }
    return out;
}

TypedScalar makeLengthM(double meters, const SourceSpan& s) {
    return {meters, Dimension::Length, "m", s};
}
TypedScalar makeAngleRad(double radians, const SourceSpan& s) {
    return {radians, Dimension::Angle, "rad", s};
}
TypedScalar makeAngleDeg(double degrees, const SourceSpan& s) {
    return {degrees * (3.14159265358979323846 / 180.0), Dimension::Angle, "deg", s};
}
TypedScalar makeRatio(double val, const SourceSpan& s) { return {val, Dimension::Ratio, "", s}; }

Quatd Quatd::normalized() const {
    double n = std::sqrt(x * x + y * y + z * z + w * w);
    if (n < 1e-12) {
        return identity();
    }
    return {x / n, y / n, z / n, w / n};
}

Quatd Quatd::fromAxisAngle(Vec3d axis, double angleRad) {
    Vec3d u = normalize3(axis, {0.0, 1.0, 0.0});
    double half = 0.5 * angleRad;
    double s = std::sin(half);
    return Quatd{u.x * s, u.y * s, u.z * s, std::cos(half)}.normalized();
}

Quatd Quatd::fromExpMap(Vec3d omegaRad) {
    double theta = length3(omegaRad);
    if (theta < 1e-8) {
        return Quatd{0.5 * omegaRad.x, 0.5 * omegaRad.y, 0.5 * omegaRad.z, 1.0}.normalized();
    }
    return fromAxisAngle(omegaRad / theta, theta);
}

Quatd Quatd::fromSwingTwist(double swingXRad, double swingYRad, double twistZRad) {
    Quatd qSwing = fromExpMap({swingXRad, swingYRad, 0.0});
    Quatd qTwist = fromAxisAngle({0.0, 0.0, 1.0}, twistZRad);
    return (qSwing * qTwist).normalized();
}

Quatd operator*(Quatd a, Quatd b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

Vec3d Quatd::rotate(Vec3d v) const {
    Vec3d u{x, y, z};
    Vec3d t = 2.0 * cross3(u, v);
    return v + w * t + cross3(u, t);
}

std::array<double, 9> Quatd::toMatrix3x3() const {
    Quatd q = normalized();
    double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return {{1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 2.0 * (xy + wz),
             1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 2.0 * (xz - wy), 2.0 * (yz + wx),
             1.0 - 2.0 * (xx + yy)}};
}

bool SE3Transform::validateProperBasis(Vec3d e1, Vec3d e2, Vec3d e3, double* outDet) {
    double det = dot3(e1, cross3(e2, e3));
    if (outDet) {
        *outDet = det;
    }
    if (det <= 0.0 || std::abs(det - 1.0) > 1e-3) {
        return false;
    }
    if (std::abs(dot3(e1, e2)) > 1e-3 || std::abs(dot3(e2, e3)) > 1e-3 ||
        std::abs(dot3(e1, e3)) > 1e-3) {
        return false;
    }
    return true;
}

SE3Transform SE3Transform::fromProperBasis(Vec3d origin, Vec3d xAxis, Vec3d yAxis, Vec3d zAxis,
                                           const SourceSpan& span) {
    double det = 0.0;
    if (!validateProperBasis(xAxis, yAxis, zAxis, &det)) {
        throw AnatomyError(
            span, "improper or negative-determinant frame basis (det=" + std::to_string(det) +
                      "); mirror transforms with det < 0 are forbidden by SPEC.txt");
    }
    double m00 = xAxis.x, m01 = yAxis.x, m02 = zAxis.x;
    double m10 = xAxis.y, m11 = yAxis.y, m12 = zAxis.y;
    double m20 = xAxis.z, m21 = yAxis.z, m22 = zAxis.z;
    double tr = m00 + m11 + m22;
    Quatd q;
    if (tr > 0.0) {
        double s = std::sqrt(tr + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q.w = (m21 - m12) / s;
        q.x = 0.25 * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25 * s;
        q.z = (m12 + m21) / s;
    } else {
        double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25 * s;
    }
    return {origin, q.normalized()};
}

SE3Transform reflectFrameBilateralProper(const SE3Transform& leftFrame) {
    // Reflects translation X -> -X and mirrors rotation across sagittal YZ plane while keeping det
    // == +1: For axis-angle (ux, uy, uz; theta), reflection across X=0 gives (-ux, uy, uz; -theta)
    // == (ux, -uy, -uz; theta).
    SE3Transform out;
    out.translation = {-leftFrame.translation.x, leftFrame.translation.y, leftFrame.translation.z};
    out.rotation = Quatd{leftFrame.rotation.x, -leftFrame.rotation.y, -leftFrame.rotation.z,
                         leftFrame.rotation.w}
                       .normalized();
    return out;
}

std::string evidenceKindToString(EvidenceKind k) {
    switch (k) {
    case EvidenceKind::MEASURED:
        return "measured";
    case EvidenceKind::MANUALLY_ANNOTATED:
        return "manually_annotated";
    case EvidenceKind::MODEL_ESTIMATED:
        return "model_estimated";
    case EvidenceKind::INFERRED:
        return "inferred";
    case EvidenceKind::INFERRED_GENERATED:
        return "inferred_generated";
    case EvidenceKind::INFERRED_GENERATED_LATER:
        return "inferred_generated_later";
    case EvidenceKind::DESIGN_PRIOR:
        return "design_prior";
    case EvidenceKind::UNBOUND:
        return "UNBOUND";
    }
    return "UNBOUND";
}

std::optional<EvidenceKind> parseEvidenceKind(const std::string& s) {
    if (s == "measured" || s == "MEASURED") {
        return EvidenceKind::MEASURED;
    }
    if (s == "manually_annotated" || s == "MANUALLY_ANNOTATED") {
        return EvidenceKind::MANUALLY_ANNOTATED;
    }
    if (s == "model_estimated" || s == "MODEL_ESTIMATED") {
        return EvidenceKind::MODEL_ESTIMATED;
    }
    if (s == "inferred" || s == "INFERRED") {
        return EvidenceKind::INFERRED;
    }
    if (s == "inferred_generated" || s == "INFERRED_GENERATED") {
        return EvidenceKind::INFERRED_GENERATED;
    }
    if (s == "inferred_generated_later" || s == "INFERRED_GENERATED_LATER") {
        return EvidenceKind::INFERRED_GENERATED_LATER;
    }
    if (s == "design_prior" || s == "DESIGN_PRIOR") {
        return EvidenceKind::DESIGN_PRIOR;
    }
    if (s == "UNBOUND" || s == "unbound") {
        return EvidenceKind::UNBOUND;
    }
    return std::nullopt;
}

std::string presenceStateToString(PresenceState p) {
    switch (p) {
    case PresenceState::Present:
        return "present";
    case PresenceState::AbsentExplicit:
        return "absent_explicit";
    case PresenceState::OptionalUninstantiated:
        return "optional_uninstantiated";
    }
    return "present";
}

std::string distanceKindToString(DistanceKind k) {
    switch (k) {
    case DistanceKind::ExactSDF:
        return "exact_sdf";
    case DistanceKind::ConservativeLowerBound:
        return "conservative_lower_bound";
    case DistanceKind::RawLevelSet:
        return "raw_level_set";
    }
    return "conservative_lower_bound";
}

void AABB3d::expand(Vec3d p) {
    lo.x = std::min(lo.x, p.x);
    lo.y = std::min(lo.y, p.y);
    lo.z = std::min(lo.z, p.z);
    hi.x = std::max(hi.x, p.x);
    hi.y = std::max(hi.y, p.y);
    hi.z = std::max(hi.z, p.z);
}

void AABB3d::expandBox(const AABB3d& b) {
    if (!b.valid()) {
        return;
    }
    expand(b.lo);
    expand(b.hi);
}

AABB3d AABB3d::padded(double marginM) const {
    if (!valid()) {
        return *this;
    }
    return {{lo.x - marginM, lo.y - marginM, lo.z - marginM},
            {hi.x + marginM, hi.y + marginM, hi.z + marginM}};
}

double AABB3d::distanceOutside(Vec3d p) const {
    if (!valid()) {
        return 1e9;
    }
    double dx = std::max({lo.x - p.x, 0.0, p.x - hi.x});
    double dy = std::max({lo.y - p.y, 0.0, p.y - hi.y});
    double dz = std::max({lo.z - p.z, 0.0, p.z - hi.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

uint64_t hashCombine64(uint64_t seed, const std::string& bytes) {
    uint64_t h = seed == 0 ? 14695981039346656037ull : seed;
    for (unsigned char c : bytes) {
        h ^= uint64_t(c);
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t hashDouble64(uint64_t seed, double v) {
    if (v == 0.0) {
        v = 0.0; // canonicalize -0.0
    }
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    uint64_t h = seed == 0 ? 14695981039346656037ull : seed;
    for (int i = 0; i < 8; i++) {
        h ^= (bits >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

nlohmann::json BindingRecord::toJSON() const {
    using J = nlohmann::json;
    J sp = J::object();
    for (const auto& [k, v] : scalarParams) {
        sp[k] = {{"si_value", v.siValue},
                 {"dimension", dimensionName(v.dimension)},
                 {"unit", v.originalUnit}};
    }
    J vp = J::object();
    for (const auto& [k, v] : vec3Params) {
        vp[k] = {{"si_value", {v.siValue.x, v.siValue.y, v.siValue.z}},
                 {"dimension", dimensionName(v.dimension)}};
    }
    return {{"feature_id", featureId},
            {"family", family},
            {"family_version", familyVersion},
            {"physical_owner", physicalOwner.empty() ? featureId : physicalOwner},
            {"frame_id", frameId},
            {"local_frame",
             {{"translation_m",
               {localFrame.translation.x, localFrame.translation.y, localFrame.translation.z}},
              {"rotation_xyzw",
               {localFrame.rotation.x, localFrame.rotation.y, localFrame.rotation.z,
                localFrame.rotation.w}}}},
            {"scalar_params", sp},
            {"vec3_params", vp},
            {"attachments", attachments},
            {"presence", presenceStateToString(presence)},
            {"variant", variantTag},
            {"material_role", materialRole},
            {"evidence", evidenceKindToString(evidence)},
            {"evidence_ids", evidenceIds},
            {"uncertainty",
             {{"std_dev_m", uncertainty.stdDevM},
              {"visibility", uncertainty.visibility},
              {"confidence", uncertainty.confidence}}},
            {"solver_residual", solverResidual},
            {"bounds_m",
             {{"lo", {bounds.lo.x, bounds.lo.y, bounds.lo.z}},
              {"hi", {bounds.hi.x, bounds.hi.y, bounds.hi.z}}}},
            {"cache_hash_hex", [&]() {
                 std::ostringstream os;
                 os << std::hex << cacheHash;
                 return os.str();
             }()}};
}

} // namespace forge::anatomy
