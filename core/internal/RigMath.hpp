#pragma once
// Small double-precision rotation and matrix helpers shared by the animation passes.
#include "forge/Rigging.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace forge::rigmath {
using Quat = std::array<float, 4>;
using Mat4 = std::array<float, 16>;
constexpr double kPi = 3.141592653589793;

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline bool finite(Vec3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

struct Rot { // unit quaternion, double precision
    double x{}, y{}, z{}, w{1};
};
inline Rot normalized(Rot q) {
    double l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(l > 1e-12))
        return {};
    return {q.x / l, q.y / l, q.z / l, q.w / l};
}
inline Rot fromQuat(const Quat& q) { return normalized({q[0], q[1], q[2], q[3]}); }
inline Quat toQuat(Rot q) { return {float(q.x), float(q.y), float(q.z), float(q.w)}; }
inline Rot operator*(Rot a, Rot b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline Rot conj(Rot q) { return {-q.x, -q.y, -q.z, q.w}; }
inline Vec3 rotate(Rot q, Vec3 v) {
    Vec3 u{q.x, q.y, q.z};
    Vec3 t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}
inline Rot fromRotVec(Vec3 r) {
    double angle = length(r);
    if (angle < 1e-12)
        return normalized({r.x * .5, r.y * .5, r.z * .5, 1});
    double s = std::sin(angle * .5) / angle;
    return {r.x * s, r.y * s, r.z * s, std::cos(angle * .5)};
}
inline Vec3 toRotVec(Rot q) {
    if (q.w < 0)
        q = {-q.x, -q.y, -q.z, -q.w};
    double s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (s < 1e-12)
        return {q.x * 2, q.y * 2, q.z * 2};
    double angle = 2.0 * std::atan2(s, q.w);
    return Vec3{q.x, q.y, q.z} * (angle / s);
}
inline Rot slerp(Rot a, Rot b, double t) { return fromRotVec(toRotVec(b * conj(a)) * t) * a; }
inline double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

struct Mat3 { // row major
    std::array<double, 9> m{};
};
inline Mat3 toMat3(Rot q) {
    double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return {{1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy), 2 * (xy + wz), 1 - 2 * (xx + zz),
             2 * (yz - wx), 2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)}};
}
inline Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r.m[i * 3 + j] += a.m[i * 3 + k] * b.m[k * 3 + j];
    return r;
}
inline Mat3 transpose(const Mat3& a) {
    return {{a.m[0], a.m[3], a.m[6], a.m[1], a.m[4], a.m[7], a.m[2], a.m[5], a.m[8]}};
}
inline Vec3 mul(const Mat3& a, Vec3 v) {
    return {a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z, a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
            a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z};
}
inline Mat3 rotated(const Mat3& inertia, Rot q) {
    Mat3 r = toMat3(q);
    return mul(mul(r, inertia), transpose(r));
}
// Point-mass inertia about the origin of r.
inline void addPointInertia(Mat3& inertia, Vec3 r, double mass) {
    double d = dot(r, r);
    inertia.m[0] += mass * (d - r.x * r.x);
    inertia.m[4] += mass * (d - r.y * r.y);
    inertia.m[8] += mass * (d - r.z * r.z);
    inertia.m[1] -= mass * r.x * r.y;
    inertia.m[3] -= mass * r.x * r.y;
    inertia.m[2] -= mass * r.x * r.z;
    inertia.m[6] -= mass * r.x * r.z;
    inertia.m[5] -= mass * r.y * r.z;
    inertia.m[7] -= mass * r.y * r.z;
}
inline bool solve(const Mat3& a, Vec3 b, Vec3& out) {
    const auto& m = a.m;
    double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                 m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (!(std::abs(det) > 1e-18))
        return false;
    Vec3 c0{m[0], m[3], m[6]}, c1{m[1], m[4], m[7]}, c2{m[2], m[5], m[8]};
    out = {dot(b, cross(c1, c2)) / det, dot(c0, cross(b, c2)) / det, dot(c0, cross(c1, b)) / det};
    return true;
}

inline Vec3 transformPoint(const Mat4& m, Vec3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
inline Mat4 matMul(const Mat4& a, const Mat4& b) {
    Mat4 m{};
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            for (int k = 0; k < 4; k++)
                m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return m;
}
// Origin of the frame whose inverse is the given affine matrix.
inline Vec3 bindOrigin(const Mat4& inverseBind) {
    Mat3 linear{{inverseBind[0], inverseBind[4], inverseBind[8], inverseBind[1], inverseBind[5],
                 inverseBind[9], inverseBind[2], inverseBind[6], inverseBind[10]}};
    Vec3 origin;
    Vec3 t{inverseBind[12], inverseBind[13], inverseBind[14]};
    if (!solve(linear, t * -1.0, origin))
        throw std::invalid_argument("motion physics found a singular inverse bind matrix");
    return origin;
}
inline double distanceToSegment(Vec3 p, Vec3 a, Vec3 b) {
    Vec3 ab = b - a;
    double l2 = dot(ab, ab);
    double t = l2 > 1e-12 ? std::clamp(dot(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    return length(p - (a + ab * t));
}

} // namespace forge::rigmath
