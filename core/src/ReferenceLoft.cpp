#include "forge/ReferenceLoft.hpp"
#include "forge/Core.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/anatomy/AnatomyCharts.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;

struct RawStation {
    Vec3 p{};
    double side{0.02}; // lateral half-width (along eAcross)
    double deep{0.02}; // sagittal half-depth (along eDeep)
    double power{2.0}; // superellipse exponent (2 = ellipse, >2 = squared muzzle/hoof/chest)
    anatomy::FourierSectionKnot fourier{};
};

struct SampledFrame {
    double u{0.0};
    Vec3 pos{};
    Vec3 tan{0, 0, 1};
    Vec3 across{1, 0, 0};
    Vec3 deep{0, 1, 0};
    double side{0.02};
    double deepR{0.02};
    double power{2.0};
    std::array<double, 4> ak{{0, 0, 0, 0}};
    std::array<double, 4> bk{{0, 0, 0, 0}};
};

struct LoftPart {
    std::string name;
    std::string group{"body"}; // "body" unless separate == true
    double blendM{0.025};
    double capStart{1.0};
    double capEnd{1.0};
    bool cut{false};
    bool hasColour{false};
    std::array<float, 3> colour{{0.3f, 0.3f, 0.3f}};
    int mirrorSign{0}; // 0 = centre/unmirrored, +1 = left (+X), -1 = right (-X)
    std::vector<RawStation> stations;
    std::vector<SampledFrame> curve;
    Vec3 low{1e9, 1e9, 1e9}, high{-1e9, -1e9, -1e9};
    // Planform part: a thin sheet (wing, fin, blade) traced as an outline in one plane.
    // axis = the sheet's normal (0 x, 1 y, 2 z); (u, v) are the other two world axes in order.
    bool planform{false};
    int axis{1};
    bool bendAlongV{false};
    std::vector<std::array<double, 2>> outline;            // (u, v) metres, closed polygon
    std::vector<std::array<double, 2>> bend;               // (coordinate, offset along normal), piecewise linear
    std::vector<std::array<double, 2>> thickness;          // (coordinate, half-thickness), same coordinate as bend
    double edgeTaper{0.0};                                 // metres from the outline over which the sheet thins to an edge
    double edgeRatio{0.25};                                // thickness kept at the very edge (fraction)
};

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
Vec3 vNorm(Vec3 a, Vec3 fallback = {0, 1, 0}) {
    const double l = vLen(a);
    return l > 1e-12 ? Vec3{a.x / l, a.y / l, a.z / l} : fallback;
}

// Rotate vector v by minimal rotation carrying unit tPrev -> unit tCur.
Vec3 transportVector(Vec3 v, Vec3 tPrev, Vec3 tCur) {
    const Vec3 axis = vCross(tPrev, tCur);
    const double sinA = vLen(axis);
    const double cosA = std::clamp(vDot(tPrev, tCur), -1.0, 1.0);
    if (sinA <= 1e-9) {
        return cosA < 0.0 ? vScale(v, -1.0) : v;
    }
    const Vec3 k = vScale(axis, 1.0 / sinA);
    return vAdd(vAdd(vScale(v, cosA), vScale(vCross(k, v), sinA)),
                vScale(k, vDot(k, v) * (1.0 - cosA)));
}

// Fritsch-Carlson monotone piecewise cubic Hermite interpolation (PCHIP):
// C1 smooth with zero overshoot on tapered ears, ankles, snouts, and hooves.
struct MonotoneScalarSpline {
    std::vector<double> t;
    std::vector<double> y;
    std::vector<double> m;

    void build(const std::vector<double>& knotsT, const std::vector<double>& knotsY) {
        t = knotsT;
        y = knotsY;
        const size_t n = t.size();
        m.assign(n, 0.0);
        if (n < 2) return;
        std::vector<double> h(n - 1), delta(n - 1);
        for (size_t i = 0; i + 1 < n; ++i) {
            h[i] = std::max(1e-9, t[i + 1] - t[i]);
            delta[i] = (y[i + 1] - y[i]) / h[i];
        }
        if (n == 2) {
            m[0] = m[1] = delta[0];
            return;
        }
        m[0] = delta[0];
        m[n - 1] = delta[n - 2];
        for (size_t i = 1; i + 1 < n; ++i) {
            if (delta[i - 1] * delta[i] <= 0.0) {
                m[i] = 0.0;
            } else {
                const double w1 = 2.0 * h[i] + h[i - 1];
                const double w2 = h[i] + 2.0 * h[i - 1];
                m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
            }
        }
    }

    double eval(double q) const {
        if (y.empty()) return 0.0;
        if (y.size() == 1 || q <= t.front()) return y.front();
        if (q >= t.back()) return y.back();
        size_t lo = 0, hi = t.size() - 1;
        while (lo + 1 < hi) {
            const size_t mid = (lo + hi) / 2;
            if (t[mid] <= q) lo = mid;
            else hi = mid;
        }
        const double span = std::max(1e-9, t[lo + 1] - t[lo]);
        const double u = std::clamp((q - t[lo]) / span, 0.0, 1.0);
        const double u2 = u * u, u3 = u2 * u;
        const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        const double h10 = u3 - 2.0 * u2 + u;
        const double h01 = -2.0 * u3 + 3.0 * u2;
        const double h11 = u3 - u2;
        return h00 * y[lo] + h10 * span * m[lo] + h01 * y[lo + 1] + h11 * span * m[lo + 1];
    }
};

// Barry-Goldman centripetal Catmull-Rom spline (alpha = 0.5): passes through every station
// with zero self-intersections or cusps even when station spacing changes abruptly.
Vec3 evalCentripetalCatmullRom(const std::vector<Vec3>& pts, const std::vector<double>& knots, double q) {
    const size_t n = pts.size();
    if (n == 0) return {};
    if (n == 1 || q <= knots.front()) return pts.front();
    if (q >= knots.back()) return pts.back();
    if (n == 2) {
        const double u = std::clamp((q - knots[0]) / std::max(1e-9, knots[1] - knots[0]), 0.0, 1.0);
        return vAdd(vScale(pts[0], 1.0 - u), vScale(pts[1], u));
    }
    size_t i = 0;
    while (i + 2 < n && knots[i + 1] < q) ++i;

    const Vec3 p1 = pts[i], p2 = pts[i + 1];
    const double t1 = knots[i], t2 = knots[i + 1];
    const Vec3 p0 = (i == 0) ? vSub(vScale(p1, 2.0), p2) : pts[i - 1];
    const Vec3 p3 = (i + 2 >= n) ? vSub(vScale(p2, 2.0), p1) : pts[i + 2];
    const double dt0 = std::max(1e-4, std::sqrt(vLen(vSub(p1, p0))));
    const double dt2 = std::max(1e-4, std::sqrt(vLen(vSub(p3, p2))));
    const double t0 = t1 - dt0;
    const double t3 = t2 + dt2;

    auto lerpT = [](Vec3 a, Vec3 b, double ta, double tb, double t) {
        const double d = std::max(1e-9, tb - ta);
        const double w = (t - ta) / d;
        return vAdd(vScale(a, 1.0 - w), vScale(b, w));
    };
    const Vec3 a1 = lerpT(p0, p1, t0, t1, q);
    const Vec3 a2 = lerpT(p1, p2, t1, t2, q);
    const Vec3 a3 = lerpT(p2, p3, t2, t3, q);
    const Vec3 b1 = lerpT(a1, a2, t0, t2, q);
    const Vec3 b2 = lerpT(a2, a3, t1, t3, q);
    return lerpT(b1, b2, t1, t2, q);
}

void buildSampledCurve(LoftPart& part, double voxel) {
    const size_t n = part.stations.size();
    std::vector<Vec3> pts(n);
    std::vector<double> knots(n, 0.0);
    std::vector<double> sides(n), deeps(n), powers(n);
    std::array<std::vector<double>, 4> aks, bks;
    for (int k = 0; k < 4; ++k) {
        aks[size_t(k)].resize(n, 0.0);
        bks[size_t(k)].resize(n, 0.0);
    }
    for (size_t i = 0; i < n; ++i) {
        pts[i] = part.stations[i].p;
        sides[i] = part.stations[i].side;
        deeps[i] = part.stations[i].deep;
        powers[i] = part.stations[i].power;
        for (int k = 0; k < 4; ++k) {
            aks[size_t(k)][i] = part.stations[i].fourier.ak[size_t(k)];
            bks[size_t(k)][i] = part.stations[i].fourier.bk[size_t(k)];
        }
        if (i > 0) {
            knots[i] = knots[i - 1] + std::max(1e-4, std::sqrt(vLen(vSub(pts[i], pts[i - 1]))));
        }
    }
    const double tMax = std::max(1e-6, knots.back());
    MonotoneScalarSpline spSide, spDeep, spPow;
    spSide.build(knots, sides);
    spDeep.build(knots, deeps);
    spPow.build(knots, powers);
    std::array<MonotoneScalarSpline, 4> spAk, spBk;
    for (int k = 0; k < 4; ++k) {
        spAk[size_t(k)].build(knots, aks[size_t(k)]);
        spBk[size_t(k)].build(knots, bks[size_t(k)]);
    }

    const int K = std::clamp(int(n * 18), 36, 180);
    part.curve.resize(size_t(K + 1));
    for (int i = 0; i <= K; ++i) {
        const double u = double(i) / double(K);
        const double q = u * tMax;
        SampledFrame& f = part.curve[size_t(i)];
        f.u = u;
        f.pos = evalCentripetalCatmullRom(pts, knots, q);
        f.side = std::max(1e-4, spSide.eval(q));
        f.deepR = std::max(1e-4, spDeep.eval(q));
        f.power = std::clamp(spPow.eval(q), 1.4, 6.0);
        for (int k = 0; k < 4; ++k) {
            f.ak[size_t(k)] = spAk[size_t(k)].eval(q);
            f.bk[size_t(k)] = spBk[size_t(k)].eval(q);
        }
    }

    // Compute smooth tangents and lateral-anchored rotation-minimizing Bishop frames.
    for (int i = 0; i <= K; ++i) {
        const Vec3 prev = part.curve[size_t(std::max(0, i - 1))].pos;
        const Vec3 next = part.curve[size_t(std::min(K, i + 1))].pos;
        part.curve[size_t(i)].tan = vNorm(vSub(next, prev), {0, 0, 1});
    }
    const Vec3 t0 = part.curve[0].tan;
    Vec3 latHint = (std::fabs(t0.x) < 0.92) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
    Vec3 eAcross = vNorm(vSub(latHint, vScale(t0, vDot(latHint, t0))), {1, 0, 0});
    part.curve[0].across = eAcross;
    part.curve[0].deep = vNorm(vCross(t0, eAcross), {0, 1, 0});

    for (int i = 1; i <= K; ++i) {
        const Vec3 tPrev = part.curve[size_t(i - 1)].tan;
        const Vec3 tCur = part.curve[size_t(i)].tan;
        Vec3 transported = transportVector(part.curve[size_t(i - 1)].across, tPrev, tCur);
        transported = vNorm(vSub(transported, vScale(tCur, vDot(transported, tCur))), {1, 0, 0});
        // Gently blend with projected world +X when the spine isn't pointing laterally so
        // side/deep radii stay faithfully aligned with front/side orthographic drawings.
        const double absTx = std::fabs(tCur.x);
        if (absTx < 0.85) {
            Vec3 worldLat = vNorm(vSub(Vec3{1, 0, 0}, vScale(tCur, tCur.x)), transported);
            if (vDot(worldLat, transported) < 0.0) worldLat = vScale(worldLat, -1.0);
            const double wLat = std::clamp((0.85 - absTx) / 0.35, 0.0, 1.0) * 0.35;
            transported = vNorm(vAdd(vScale(transported, 1.0 - wLat), vScale(worldLat, wLat)), transported);
        }
        part.curve[size_t(i)].across = transported;
        part.curve[size_t(i)].deep = vNorm(vCross(tCur, transported), {0, 1, 0});
    }

    part.low = {1e9, 1e9, 1e9};
    part.high = {-1e9, -1e9, -1e9};
    for (const SampledFrame& f : part.curve) {
        double maxHarmonic = 0.0;
        for (int k = 0; k < 4; ++k) maxHarmonic += std::fabs(f.ak[size_t(k)]) + std::fabs(f.bk[size_t(k)]);
        const double r = std::max(f.side, f.deepR) * std::exp(std::min(1.0, maxHarmonic)) + part.blendM + 3.0 * voxel;
        part.low = {std::min(part.low.x, f.pos.x - r), std::min(part.low.y, f.pos.y - r), std::min(part.low.z, f.pos.z - r)};
        part.high = {std::max(part.high.x, f.pos.x + r), std::max(part.high.y, f.pos.y + r), std::max(part.high.z, f.pos.z + r)};
    }
}

// Evaluates approximate signed distance (unit-gradient Taubin normal distance + C1 end-cap dome)
// to a single continuous Bishop-transported Fourier spline tube — zero internal capsule bulges.
double planformTable(const std::vector<std::array<double, 2>>& table, double t, double* slope = nullptr) {
    if (slope) *slope = 0.0;
    if (table.empty()) return 0.0;
    if (t <= table.front()[0]) return table.front()[1];
    if (t >= table.back()[0]) return table.back()[1];
    for (size_t i = 1; i < table.size(); ++i)
        if (t <= table[i][0]) {
            const double span = std::max(1e-9, table[i][0] - table[i - 1][0]);
            const double k = (t - table[i - 1][0]) / span;
            // Catmull-Rom through the knots: no flat spots between them, so the sheet bends evenly
            const auto y = [&](long j) { return table[size_t(std::clamp<long>(j, 0, long(table.size()) - 1))][1]; };
            const long a = long(i) - 1, b = long(i);
            const double m0 = (y(b) - y(a - 1)) / (a > 0 ? (table[size_t(b)][0] - table[size_t(a - 1)][0]) / span : 1.0) * (a > 0 ? 1.0 : 1.0);
            const double m1 = (y(b + 1) - y(a)) / (b + 1 < long(table.size()) ? (table[size_t(b + 1)][0] - table[size_t(a)][0]) / span : 1.0);
            const double k2 = k * k, k3 = k2 * k;
            const double value = (2 * k3 - 3 * k2 + 1) * y(a) + (k3 - 2 * k2 + k) * m0 + (-2 * k3 + 3 * k2) * y(b) + (k3 - k2) * m1;
            if (slope) *slope = ((6 * k2 - 6 * k) * y(a) + (3 * k2 - 4 * k + 1) * m0 + (-6 * k2 + 6 * k) * y(b) + (3 * k2 - 2 * k) * m1) / span;
            return value;
        }
    return table.back()[1];
}

// Signed distance from (u, v) to a closed polygon, negative inside (even-odd).
double polygonSignedDistance(const std::vector<std::array<double, 2>>& poly, double u, double v) {
    double best = 1e30;
    bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const double ax = poly[j][0], ay = poly[j][1], bx = poly[i][0], by = poly[i][1];
        const double ex = bx - ax, ey = by - ay, wx = u - ax, wy = v - ay;
        const double h = std::clamp((wx * ex + wy * ey) / std::max(1e-18, ex * ex + ey * ey), 0.0, 1.0);
        const double dx = wx - ex * h, dy = wy - ey * h;
        best = std::min(best, dx * dx + dy * dy);
        if (((ay > v) != (by > v)) && (u < (bx - ax) * (v - ay) / (by - ay) + ax)) inside = !inside;
    }
    return inside ? -std::sqrt(best) : std::sqrt(best);
}

double evalPlanformSDF(const LoftPart& part, Vec3 q) {
    if (part.mirrorSign < 0) q.x = -q.x;
    const double c[3] = {q.x, q.y, q.z};
    const int ua = part.axis == 0 ? 1 : 0, va = part.axis == 2 ? 1 : 2;
    const double u = c[ua], v = c[va], n = c[part.axis];
    const double d2 = polygonSignedDistance(part.outline, u, v);
    const double t = part.bendAlongV ? v : u;
    double slope = 0.0;
    const double centre = planformTable(part.bend, t, &slope);
    double half = planformTable(part.thickness, t);
    if (part.edgeTaper > 0) {
        const double k = std::clamp(-d2 / part.edgeTaper, 0.0, 1.0);
        half *= part.edgeRatio + (1 - part.edgeRatio) * std::sqrt(k * (2 - k));
    }
    // distance measured square to the bent sheet, not straight along the axis
    const double dn = std::fabs(n - centre) / std::sqrt(1 + slope * slope) - half;
    const double outside = std::hypot(std::max(d2, 0.0), std::max(dn, 0.0));
    return outside + std::min(std::max(d2, dn), 0.0);
}

double evalFourierSplineTubeSDF(const LoftPart& part, Vec3 q) {
    const auto& c = part.curve;
    const size_t last = c.size() - 1;
    size_t bestSeg = 0;
    double bestSegT = 0.0;
    double bestD2 = 1e30;

    // Coarse stride-4 scan then local refinement around best centerline segment.
    const size_t stride = std::max<size_t>(1, last / 20);
    size_t coarseIdx = 0;
    for (size_t i = 0; i <= last; i += stride) {
        const double d2 = vDot(vSub(q, c[i].pos), vSub(q, c[i].pos));
        if (d2 < bestD2) {
            bestD2 = d2;
            coarseIdx = i;
        }
    }
    const size_t segLo = (coarseIdx > stride * 2) ? (coarseIdx - stride * 2) : 0;
    const size_t segHi = std::min(last, coarseIdx + stride * 2 + 1);
    bestD2 = 1e30;
    for (size_t i = segLo; i < segHi; ++i) {
        const Vec3 ab = vSub(c[i + 1].pos, c[i].pos);
        const Vec3 aq = vSub(q, c[i].pos);
        const double len2 = vDot(ab, ab);
        const double t = len2 > 1e-16 ? std::clamp(vDot(aq, ab) / len2, 0.0, 1.0) : 0.0;
        const Vec3 diff = vSub(aq, vScale(ab, t));
        const double d2 = vDot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestSeg = i;
            bestSegT = t;
        }
    }

    const SampledFrame& A = c[bestSeg];
    const SampledFrame& B = c[bestSeg + 1];
    const double t = bestSegT;
    const Vec3 center = vAdd(vScale(A.pos, 1.0 - t), vScale(B.pos, t));
    const Vec3 tan = vNorm(vAdd(vScale(A.tan, 1.0 - t), vScale(B.tan, t)), A.tan);
    Vec3 across = vAdd(vScale(A.across, 1.0 - t), vScale(B.across, t));
    across = vNorm(vSub(across, vScale(tan, vDot(across, tan))), A.across);
    const Vec3 deep = vCross(tan, across);

    const double sideBase = A.side * (1.0 - t) + B.side * t;
    const double deepBase = A.deepR * (1.0 - t) + B.deepR * t;
    const double pExp = A.power * (1.0 - t) + B.power * t;

    const Vec3 rel = vSub(q, center);
    double axial = 0.0;
    double capRound = 1.0;
    if (bestSeg == 0 && t <= 1e-6) {
        axial = std::max(0.0, -vDot(rel, c.front().tan));
        capRound = part.capStart;
    } else if (bestSeg + 1 == last && t >= 1.0 - 1e-6) {
        axial = std::max(0.0, vDot(rel, c.back().tan));
        capRound = part.capEnd;
    }
    const Vec3 relPerp = vSub(rel, vScale(tan, vDot(rel, tan)));
    const double ux = vDot(relPerp, across);
    const double uy = vDot(relPerp, deep);

    // Evaluate FANA FourierSectionKnot harmonic modulation in cross-section angle theta.
    const double theta = std::atan2(uy / std::max(1e-5, deepBase), ux / std::max(1e-5, sideBase));
    double harmonicSum = 0.0;
    for (int k = 1; k <= 4; ++k) {
        const double ak = A.ak[size_t(k - 1)] * (1.0 - t) + B.ak[size_t(k - 1)] * t;
        const double bk = A.bk[size_t(k - 1)] * (1.0 - t) + B.bk[size_t(k - 1)] * t;
        harmonicSum += ak * std::cos(double(k) * theta) + bk * std::sin(double(k) * theta);
    }
    const double mod = std::exp(std::clamp(harmonicSum, -1.1, 1.1));
    const double rx = std::max(1e-4, sideBase * mod);
    const double ry = std::max(1e-4, deepBase * mod);

    const double axRatio = std::fabs(ux) / rx;
    const double ayRatio = std::fabs(uy) / ry;
    double dPerp = -std::min(rx, ry);
    if (axRatio > 1e-7 || ayRatio > 1e-7) {
        const double rho = std::pow(std::pow(axRatio, pExp) + std::pow(ayRatio, pExp), 1.0 / pExp);
        // First-order Taubin gradient-normalized distance keeps |grad dPerp| ~= 1 even on flat ears/fins.
        const double gx = std::pow(axRatio, pExp - 1.0) / rx;
        const double gy = std::pow(ayRatio, pExp - 1.0) / ry;
        const double gradNorm = std::pow(rho, 1.0 - pExp) * std::hypot(gx, gy);
        dPerp = (rho - 1.0) / std::max(1e-6, gradNorm);
    }

    if (axial <= 0.0) {
        return dPerp;
    }
    const double rCap = std::clamp(capRound, 0.03, 1.0) * std::min(rx, ry);
    const double coreShift = dPerp + rCap;
    if (coreShift > 0.0) {
        return std::hypot(coreShift, axial) - rCap;
    }
    return axial - rCap;
}

Mesh extractAndFairField(const std::vector<float>& field, int nx, int ny, int nz, Vec3 low, double voxel) {
    auto at = [&](int x, int y, int z) { return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x); };
    auto point = [&](int x, int y, int z) { return Vec3{low.x + x * voxel, low.y + y * voxel, low.z + z * voxel}; };

    Mesh mesh;
    std::map<std::pair<size_t, size_t>, uint32_t> edges;
    struct Corner {
        size_t id;
        Vec3 p;
        double v;
    };
    auto onEdge = [&](const Corner& a, const Corner& b) {
        const auto key = std::minmax(a.id, b.id);
        const auto found = edges.find(key);
        if (found != edges.end()) return found->second;
        const double t = std::clamp(a.v / (a.v - b.v), 0.02, 0.98);
        mesh.positions.push_back({a.p.x + (b.p.x - a.p.x) * t, a.p.y + (b.p.y - a.p.y) * t, a.p.z + (b.p.z - a.p.z) * t});
        return edges[key] = uint32_t(mesh.positions.size() - 1);
    };
    auto emit = [&](uint32_t a, uint32_t b, uint32_t c, Vec3 outward) {
        const Vec3 &p = mesh.positions[a], &q = mesh.positions[b], &r = mesh.positions[c];
        const Vec3 n = vCross(vSub(q, p), vSub(r, p));
        if (vDot(n, outward) < 0.0) std::swap(b, c);
        mesh.triangles.insert(mesh.triangles.end(), {a, b, c});
    };
    const int tets[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    for (int z = 0; z + 1 < nz; ++z)
        for (int y = 0; y + 1 < ny; ++y)
            for (int x = 0; x + 1 < nx; ++x) {
                Corner cube[8];
                int inside = 0;
                for (int c = 0; c < 8; ++c) {
                    const int cx = x + (c & 1), cy = y + ((c >> 1) & 1), cz = z + ((c >> 2) & 1);
                    cube[c] = {at(cx, cy, cz), point(cx, cy, cz), field[at(cx, cy, cz)]};
                    inside += cube[c].v < 0.0;
                }
                if (inside == 0 || inside == 8) continue;
                for (const auto& tet : tets) {
                    std::vector<int> in, out;
                    for (int k : tet) (cube[k].v < 0.0 ? in : out).push_back(k);
                    if (in.empty() || out.empty()) continue;
                    Vec3 away{0, 0, 0};
                    for (int k : out) away = vAdd(away, vScale(cube[k].p, 1.0 / double(out.size())));
                    for (int k : in) away = vSub(away, vScale(cube[k].p, 1.0 / double(in.size())));
                    if (in.size() == 2) {
                        const uint32_t a = onEdge(cube[in[0]], cube[out[0]]), b = onEdge(cube[in[0]], cube[out[1]]);
                        const uint32_t c = onEdge(cube[in[1]], cube[out[1]]), d = onEdge(cube[in[1]], cube[out[0]]);
                        emit(a, b, c, away);
                        emit(a, c, d, away);
                    } else {
                        const std::vector<int>& one = in.size() == 1 ? in : out;
                        const std::vector<int>& three = in.size() == 1 ? out : in;
                        emit(onEdge(cube[one[0]], cube[three[0]]), onEdge(cube[one[0]], cube[three[1]]), onEdge(cube[one[0]], cube[three[2]]), away);
                    }
                }
            }
    if (mesh.triangles.empty()) return mesh;

    // Deduplicate undirected adjacency and run volume-preserving Taubin fairing.
    std::vector<std::vector<uint32_t>> adj(mesh.positions.size());
    for (size_t t = 0; t + 2 < mesh.triangles.size(); t += 3) {
        for (size_t k = 0; k < 3; ++k) {
            const uint32_t u = mesh.triangles[t + k];
            const uint32_t w = mesh.triangles[t + (k + 1) % 3];
            if (u != w) {
                adj[u].push_back(w);
                adj[w].push_back(u);
            }
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
    for (int round = 0; round < 64; ++round) {
        const double step = (round % 2) ? -0.525 : 0.50;
        std::vector<Vec3> moved = mesh.positions;
        for (size_t p = 0; p < moved.size(); ++p) {
            if (adj[p].empty()) continue;
            Vec3 mean{0, 0, 0};
            for (uint32_t q : adj[p]) mean = vAdd(mean, mesh.positions[q]);
            const double invN = 1.0 / double(adj[p].size());
            const bool solePinned = mesh.positions[p].y < 0.35 * voxel;
            moved[p] = {
                moved[p].x + (mean.x * invN - moved[p].x) * step,
                solePinned ? 0.0 : std::max(0.0, moved[p].y + (mean.y * invN - moved[p].y) * step),
                moved[p].z + (mean.z * invN - moved[p].z) * step,
            };
        }
        mesh.positions = std::move(moved);
    }
    return mesh;
}

std::vector<Vec3> computeSmoothNormals(const Mesh& mesh) {
    std::vector<Vec3> normals(mesh.positions.size(), {0, 0, 0});
    for (size_t t = 0; t + 2 < mesh.triangles.size(); t += 3) {
        const uint32_t i0 = mesh.triangles[t], i1 = mesh.triangles[t + 1], i2 = mesh.triangles[t + 2];
        const Vec3 fn = vCross(vSub(mesh.positions[i1], mesh.positions[i0]), vSub(mesh.positions[i2], mesh.positions[i0]));
        normals[i0] = vAdd(normals[i0], fn);
        normals[i1] = vAdd(normals[i1], fn);
        normals[i2] = vAdd(normals[i2], fn);
    }
    for (Vec3& n : normals) n = vNorm(n, {0, 1, 0});
    return normals;
}

struct NamedOutputMesh {
    std::string name;
    Mesh mesh;
    std::vector<float> colours; // optional linear RGB per vertex (3 * positions.size())
};

void writeNamedPartsGLB(const std::vector<NamedOutputMesh>& namedMeshes,
                        const J& loftExtras, const std::string& outputPath) {
    J json = {
        {"asset", {{"version", "2.0"}, {"generator", "forge-ultimate reference-loft"}, {"extras", loftExtras}}},
        {"scene", 0},
        {"scenes", J::array({{{"nodes", J::array()}}})},
        {"nodes", J::array()},
        {"materials", J::array()},
        {"meshes", J::array()},
        {"accessors", J::array()},
        {"bufferViews", J::array()},
    };
    std::vector<uint8_t> bin;
    auto addView = [&](const void* data, size_t size, int target) {
        while (bin.size() % 4) bin.push_back(0);
        J view = {{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", size}};
        if (target) view["target"] = target;
        json["bufferViews"].push_back(view);
        const auto* bytes = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), bytes, bytes + size);
        return json["bufferViews"].size() - 1;
    };

    for (const auto& item : namedMeshes) {
        const std::string& name = item.name;
        const Mesh& mesh = item.mesh;
        const std::vector<Vec3> normals = computeSmoothNormals(mesh);
        std::vector<float> posBuf, normBuf;
        posBuf.reserve(mesh.positions.size() * 3);
        normBuf.reserve(normals.size() * 3);
        std::array<double, 3> low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
        for (size_t v = 0; v < mesh.positions.size(); ++v) {
            const float px = float(mesh.positions[v].x), py = float(mesh.positions[v].y), pz = float(mesh.positions[v].z);
            posBuf.insert(posBuf.end(), {px, py, pz});
            low[0] = std::min(low[0], double(px)), low[1] = std::min(low[1], double(py)), low[2] = std::min(low[2], double(pz));
            high[0] = std::max(high[0], double(px)), high[1] = std::max(high[1], double(py)), high[2] = std::max(high[2], double(pz));
            normBuf.insert(normBuf.end(), {float(normals[v].x), float(normals[v].y), float(normals[v].z)});
        }
        const size_t posAcc = json["accessors"].size();
        json["accessors"].push_back({{"bufferView", addView(posBuf.data(), posBuf.size() * sizeof(float), 34962)},
                                     {"componentType", 5126},
                                     {"count", mesh.positions.size()},
                                     {"type", "VEC3"},
                                     {"min", low},
                                     {"max", high}});
        const size_t normAcc = json["accessors"].size();
        json["accessors"].push_back({{"bufferView", addView(normBuf.data(), normBuf.size() * sizeof(float), 34962)},
                                     {"componentType", 5126},
                                     {"count", normals.size()},
                                     {"type", "VEC3"}});
        J attrs = {{"POSITION", posAcc}, {"NORMAL", normAcc}};
        if (item.colours.size() == mesh.positions.size() * 3) {
            const size_t colAcc = json["accessors"].size();
            json["accessors"].push_back({{"bufferView", addView(item.colours.data(), item.colours.size() * sizeof(float), 34962)},
                                         {"componentType", 5126},
                                         {"count", mesh.positions.size()},
                                         {"type", "VEC3"}});
            attrs["COLOR_0"] = colAcc;
        }
        const size_t idxAcc = json["accessors"].size();
        json["accessors"].push_back({{"bufferView", addView(mesh.triangles.data(), mesh.triangles.size() * sizeof(uint32_t), 34963)},
                                     {"componentType", 5125},
                                     {"count", mesh.triangles.size()},
                                     {"type", "SCALAR"}});

        const size_t matIdx = json["materials"].size();
        json["materials"].push_back({{"name", name}, {"pbrMetallicRoughness", {{"metallicFactor", 0.0}, {"roughnessFactor", 0.85}}}});
        const size_t meshIdx = json["meshes"].size();
        json["meshes"].push_back({{"name", name},
                                  {"primitives", J::array({{{"attributes", attrs}, {"indices", idxAcc}, {"material", matIdx}}})}});
        const size_t nodeIdx = json["nodes"].size();
        json["nodes"].push_back({{"name", name}, {"mesh", meshIdx}});
        json["scenes"][0]["nodes"].push_back(nodeIdx);
    }

    while (bin.size() % 4) bin.push_back(0);
    json["buffers"] = J::array({{{"byteLength", bin.size()}}});
    std::string text = json.dump();
    while (text.size() % 4) text.push_back(' ');
    std::filesystem::create_directories(std::filesystem::absolute(outputPath).parent_path());
    std::ofstream out(outputPath, std::ios::binary);
    if (!out) throw std::runtime_error("reference-loft: cannot open output " + outputPath);
    auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    u32(0x46546C67), u32(2), u32(uint32_t(28 + text.size() + bin.size()));
    u32(uint32_t(text.size())), u32(0x4E4F534A);
    out.write(text.data(), std::streamsize(text.size()));
    u32(uint32_t(bin.size())), u32(0x004E4942);
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
}

} // namespace

nlohmann::json loftFromReference(const nlohmann::json& spec, const std::string& outputPath,
                                 const LoftOptions& options) {
    // Support both 2D reference-sheet station coordinates ("side" + "front") and pure 3D metric specs.
    const bool has2DCameras = spec.contains("side") && spec.contains("front");
    double sx = 0.0, sy = 0.0, sp = 1.0, fp = 1.0;
    double sideFacingSign = 1.0; // +1 when side drawing faces left (+Z = sx - x_px), -1 when facing right
    if (has2DCameras) {
        const J& side = spec.at("side");
        const J& front = spec.at("front");
        sx = side.at("origin_px").at(0).get<double>();
        sy = side.at("origin_px").at(1).get<double>();
        sp = side.at("pixels_per_meter").get<double>();
        fp = front.at("pixels_per_meter").get<double>();
        if (sp <= 0.0 || fp <= 0.0) throw std::invalid_argument("reference-loft: pixels_per_meter must be positive");
        if (side.value("faces", "left") == "right") sideFacingSign = -1.0;
    }

    const double voxel = spec.value("voxel_mm", 5.0) / 1000.0;
    if (voxel < 0.001 || voxel > 0.05) throw std::invalid_argument("reference-loft: voxel_mm must be 1 to 50");
    const bool floorClip = spec.value("floor_clip", true);

    const std::string defaultGroupName = spec.value("name", std::string("body"));
    const double grain = spec.value("grain", 0.16);
    bool anyExplicitColour = spec.contains("colour");
    std::vector<LoftPart> parts;
    std::vector<std::string> groupOrder = {defaultGroupName};
    J skeletonCurves = J::array();

    for (const J& entry : spec.at("parts")) {
        LoftPart base;
        base.name = entry.at("name").get<std::string>();
        base.blendM = std::max(0.0005, entry.value("blend_mm", 25.0) / 1000.0);
        base.cut = entry.value("cut", false);
        if (entry.contains("colour") || spec.contains("colour")) {
            anyExplicitColour = true;
            base.hasColour = true;
            const J col = entry.value("colour", spec.value("colour", J::array({128, 128, 128})));
            for (size_t c = 0; c < 3; ++c) {
                const double v = col.at(c).get<double>() / 255.0;
                base.colour[c] = float(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
            }
        }
        const bool separate = !base.cut && entry.value("separate", false);
        base.group = separate ? base.name : entry.value("group", defaultGroupName);
        if (std::find(groupOrder.begin(), groupOrder.end(), base.group) == groupOrder.end()) {
            groupOrder.push_back(base.group);
        }

        // Default flatter end-cap on parts named *hoof / *foot / *paw unless explicitly set.
        const bool looksLikeFoot = base.name.find("hoof") != std::string::npos ||
                                   base.name.find("foot") != std::string::npos ||
                                   base.name.find("paw") != std::string::npos;
        base.capStart = entry.value("cap_start", 1.0);
        base.capEnd = entry.value("cap_end", looksLikeFoot ? 0.18 : 1.0);
        const double defaultPower = entry.value("squareness", looksLikeFoot ? 2.3 : 2.0);
        const double defaultBellyDrop = entry.value("belly_drop", 0.0); // Fourier sin(theta) dorsal/ventral asymmetry
        const double defaultPinch = entry.value("pinch", 0.0);          // Fourier cos(2*theta) modulation

        if (entry.contains("planform")) {
            const J& pf = entry.at("planform");
            base.planform = true;
            const std::string axis = pf.value("axis", std::string("y"));
            base.axis = axis == "x" ? 0 : axis == "z" ? 2 : 1;
            base.bendAlongV = pf.value("bend_along", std::string("u")) == "v";
            for (const J& pt : pf.at("outline_m")) base.outline.push_back({pt.at(0).get<double>(), pt.at(1).get<double>()});
            for (const J& pt : pf.value("bend_m", J::array())) base.bend.push_back({pt.at(0).get<double>(), pt.at(1).get<double>()});
            for (const J& pt : pf.at("half_thickness_m")) base.thickness.push_back({pt.at(0).get<double>(), pt.at(1).get<double>()});
            if (base.bend.empty()) base.bend.push_back({0.0, pf.value("offset_m", 0.0)});
            base.edgeTaper = pf.value("edge_taper_m", 0.0);
            base.edgeRatio = pf.value("edge_ratio", 0.25);
            if (base.outline.size() < 3) throw std::invalid_argument("reference-loft: planform " + base.name + " needs an outline of three points or more");
            auto byCoord = [](const std::array<double, 2>& a, const std::array<double, 2>& b) { return a[0] < b[0]; };
            std::sort(base.bend.begin(), base.bend.end(), byCoord);
            std::sort(base.thickness.begin(), base.thickness.end(), byCoord);
            const bool mirroredPf = entry.value("mirror", false);
            for (int copy = 0; copy < (mirroredPf ? 2 : 1); ++copy) {
                LoftPart part = base;
                part.mirrorSign = mirroredPf ? (copy == 0 ? +1 : -1) : 0;
                double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
                const int ua = part.axis == 0 ? 1 : 0, va = part.axis == 2 ? 1 : 2;
                double maxHalf = 0, nLo = 1e9, nHi = -1e9;
                for (const auto& t : part.thickness) maxHalf = std::max(maxHalf, t[1]);
                for (const auto& o : part.outline) {
                    lo[ua] = std::min(lo[ua], o[0]); hi[ua] = std::max(hi[ua], o[0]);
                    lo[va] = std::min(lo[va], o[1]); hi[va] = std::max(hi[va], o[1]);
                    const double t = part.bendAlongV ? o[1] : o[0];
                    const double cOff = planformTable(part.bend, t);
                    nLo = std::min(nLo, cOff), nHi = std::max(nHi, cOff);
                }
                for (const auto& b : part.bend) nLo = std::min(nLo, b[1]), nHi = std::max(nHi, b[1]);
                lo[part.axis] = nLo - 3 * maxHalf; hi[part.axis] = nHi + 3 * maxHalf;
                const double pad = part.blendM + 2 * voxel;
                part.low = {lo[0] - pad, lo[1] - pad, lo[2] - pad};
                part.high = {hi[0] + pad, hi[1] + pad, hi[2] + pad};
                if (part.mirrorSign < 0) { const double a = part.low.x; part.low.x = -part.high.x; part.high.x = -a; }
                parts.push_back(std::move(part));
            }
            continue;
        }
        for (const J& s : entry.at("stations")) {
            RawStation st;
            st.power = defaultPower;
            st.fourier.bk[0] = -defaultBellyDrop;
            st.fourier.ak[1] = defaultPinch;
            if (s.is_array()) {
                if (!has2DCameras && s.size() >= 5) {
                    st.p = {s.at(0).get<double>(), s.at(1).get<double>(), s.at(2).get<double>()};
                    st.side = s.at(3).get<double>();
                    st.deep = s.at(4).get<double>();
                } else {
                    if (!has2DCameras) {
                        throw std::invalid_argument("reference-loft: array stations without side/front calibration need [x_m, y_m, z_m, side_m, deep_m]");
                    }
                    st.p = {s.at(3).get<double>() / fp, (sy - s.at(1).get<double>()) / sp, sideFacingSign * (sx - s.at(0).get<double>()) / sp};
                    st.deep = s.at(2).get<double>() / sp;
                    st.side = s.at(4).get<double>() / fp;
                    if (s.size() >= 6) st.fourier.bk[0] = s.at(5).get<double>();
                    if (s.size() >= 7) st.fourier.ak[1] = s.at(6).get<double>();
                    if (s.size() >= 8) st.power = s.at(7).get<double>();
                }
            } else if (s.is_object()) {
                if (s.contains("at_m")) {
                    const J& at = s.at("at_m");
                    st.p = {at.at(0).get<double>(), at.at(1).get<double>(), at.at(2).get<double>()};
                    st.side = s.value("side_m", s.value("rx_m", 0.02));
                    st.deep = s.value("deep_m", s.value("ry_m", st.side));
                } else if (has2DCameras && s.contains("side_px")) {
                    const J& spx = s.at("side_px");
                    st.p = {s.value("across_offset_px", 0.0) / fp, (sy - spx.at(1).get<double>()) / sp, sideFacingSign * (sx - spx.at(0).get<double>()) / sp};
                    st.deep = s.at("deep_r_px").get<double>() / sp;
                    st.side = s.at("across_r_px").get<double>() / fp;
                } else {
                    throw std::invalid_argument("reference-loft: object station in " + base.name + " requires at_m or side_px");
                }
                st.power = s.value("squareness", st.power);
                if (s.contains("ak")) {
                    const J& ak = s.at("ak");
                    for (size_t k = 0; k < std::min<size_t>(4, ak.size()); ++k) st.fourier.ak[k] = ak[k].get<double>();
                }
                if (s.contains("bk")) {
                    const J& bk = s.at("bk");
                    for (size_t k = 0; k < std::min<size_t>(4, bk.size()); ++k) st.fourier.bk[k] = bk[k].get<double>();
                }
            } else {
                throw std::invalid_argument("reference-loft: invalid station in " + base.name);
            }
            if (st.deep <= 0.0 || st.side <= 0.0) {
                throw std::invalid_argument("reference-loft: radii of " + base.name + " must be above zero");
            }
            st.fourier.rRefM = 0.5 * (st.side + st.deep);
            base.stations.push_back(st);
        }
        if (base.stations.size() < 2) {
            throw std::invalid_argument("reference-loft: " + base.name + " needs two stations or more");
        }
        const bool mirrored = entry.value("mirror", false);
        for (int copy = 0; copy < (mirrored ? 2 : 1); ++copy) {
            LoftPart part = base;
            if (mirrored) {
                part.mirrorSign = (copy == 0) ? +1 : -1;
                if (copy == 1) {
                    for (RawStation& st : part.stations) st.p.x = -st.p.x;
                }
            }
            buildSampledCurve(part, voxel);
            if (!part.cut) {
                J ptsJson = J::array();
                for (const RawStation& st : part.stations) {
                    ptsJson.push_back({st.p.x, st.p.y, st.p.z, st.side, st.deep});
                }
                skeletonCurves.push_back({
                    {"name", part.name},
                    {"group", part.group},
                    {"side", part.mirrorSign > 0 ? "left" : (part.mirrorSign < 0 ? "right" : "center")},
                    {"stations_m", ptsJson},
                });
            }
            parts.push_back(std::move(part));
        }
    }
    if (parts.empty()) throw std::invalid_argument("reference-loft: no parts");

    // Optional silhouette clamping against VIEWS.json so lofted regions stay faithful to reference outlines.
    struct ViewStencil {
        ReviewCamera camera;
        Vec3 right{1, 0, 0}, toward{0, 0, 1};
        std::vector<float> signedPxDist; // negative inside silhouette, positive outside
    };
    std::vector<ViewStencil> stencils;
    if (!options.viewsPath.empty()) {
        std::ifstream vf(options.viewsPath);
        if (!vf) throw std::invalid_argument("reference-loft: cannot open views " + options.viewsPath);
        const J viewsJson = J::parse(vf);
        const std::filesystem::path baseDir = options.baseDir.empty()
                                                  ? std::filesystem::absolute(options.viewsPath).parent_path()
                                                  : std::filesystem::path(options.baseDir);
        const std::string sheetImg = viewsJson.value("image", "");
        for (const J& vj : viewsJson.value("views", J::array())) {
            const std::string vname = vj.value("name", "");
            if (vname != "front" && vname != "profile" && vname != "rear") continue;
            const std::string imgRel = vj.value("image", sheetImg);
            if (imgRel.empty()) continue;
            const ReviewImage raw = loadReviewImage((baseDir / imgRel).string());
            int x0 = 0, y0 = 0, x1 = raw.width, y1 = raw.height;
            if (vj.contains("crop_px") && vj["crop_px"].size() == 4) {
                x0 = std::clamp(vj["crop_px"][0].get<int>(), 0, raw.width);
                y0 = std::clamp(vj["crop_px"][1].get<int>(), 0, raw.height);
                x1 = std::clamp(vj["crop_px"][2].get<int>(), x0 + 1, raw.width);
                y1 = std::clamp(vj["crop_px"][3].get<int>(), y0 + 1, raw.height);
            }
            const int cw = x1 - x0, ch = y1 - y0;
            // Background colour from border median.
            uint8_t bg[3] = {255, 255, 255};
            std::vector<uint8_t> rs, gs, bs;
            for (int x = x0; x < x1; ++x) {
                for (int y : {y0, y1 - 1}) {
                    const uint8_t* p = &raw.rgba[(size_t(y) * size_t(raw.width) + size_t(x)) * 4];
                    if (p[3] > 200) rs.push_back(p[0]), gs.push_back(p[1]), bs.push_back(p[2]);
                }
            }
            if (!rs.empty()) {
                std::sort(rs.begin(), rs.end());
                std::sort(gs.begin(), gs.end());
                std::sort(bs.begin(), bs.end());
                bg[0] = rs[rs.size() / 2], bg[1] = gs[gs.size() / 2], bg[2] = bs[bs.size() / 2];
            }
            std::vector<uint8_t> mask(size_t(cw) * size_t(ch), 0);
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x) {
                    const uint8_t* p = &raw.rgba[(size_t(y0 + y) * size_t(raw.width) + size_t(x0 + x)) * 4];
                    const int diff = std::max({std::abs(int(p[0]) - int(bg[0])), std::abs(int(p[1]) - int(bg[1])), std::abs(int(p[2]) - int(bg[2]))});
                    mask[size_t(y) * size_t(cw) + size_t(x)] = (p[3] > 40 && diff > 14) ? 1 : 0;
                }
            // Signed Chamfer distance (negative inside, positive outside) smoothed for C1 bilinear lookup.
            std::vector<float> outDist(size_t(cw) * size_t(ch), 1e6f), inDist(size_t(cw) * size_t(ch), 1e6f);
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i]) outDist[i] = 0.0f;
                else inDist[i] = 0.0f;
            }
            auto chamfer = [&](std::vector<float>& dGrid) {
                for (int y = 0; y < ch; ++y)
                    for (int x = 0; x < cw; ++x) {
                        float& d = dGrid[size_t(y) * size_t(cw) + size_t(x)];
                        if (x > 0) d = std::min(d, dGrid[size_t(y) * size_t(cw) + size_t(x - 1)] + 1.0f);
                        if (y > 0) d = std::min(d, dGrid[size_t(y - 1) * size_t(cw) + size_t(x)] + 1.0f);
                        if (x > 0 && y > 0) d = std::min(d, dGrid[size_t(y - 1) * size_t(cw) + size_t(x - 1)] + 1.4142f);
                    }
                for (int y = ch - 1; y >= 0; --y)
                    for (int x = cw - 1; x >= 0; --x) {
                        float& d = dGrid[size_t(y) * size_t(cw) + size_t(x)];
                        if (x + 1 < cw) d = std::min(d, dGrid[size_t(y) * size_t(cw) + size_t(x + 1)] + 1.0f);
                        if (y + 1 < ch) d = std::min(d, dGrid[size_t(y + 1) * size_t(cw) + size_t(x)] + 1.0f);
                        if (x + 1 < cw && y + 1 < ch) d = std::min(d, dGrid[size_t(y + 1) * size_t(cw) + size_t(x + 1)] + 1.4142f);
                    }
            };
            chamfer(outDist);
            chamfer(inDist);
            std::vector<float> outsideDist(size_t(cw) * size_t(ch), 0.0f);
            for (size_t i = 0; i < mask.size(); ++i) outsideDist[i] = outDist[i] - inDist[i];
            for (int blur = 0; blur < 4; ++blur) {
                std::vector<float> nextD = outsideDist;
                for (int y = 1; y + 1 < ch; ++y)
                    for (int x = 1; x + 1 < cw; ++x) {
                        float sum = 0.0f;
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                                sum += outsideDist[size_t(y + dy) * size_t(cw) + size_t(x + dx)];
                        nextD[size_t(y) * size_t(cw) + size_t(x)] = sum / 9.0f;
                    }
                outsideDist = std::move(nextD);
            }

            ViewStencil st;
            const double yaw = vj.value("yaw_deg", 0.0) * 3.14159265358979323846 / 180.0;
            st.toward = vj.contains("toward_camera")
                            ? vNorm({vj["toward_camera"][0].get<double>(), vj["toward_camera"][1].get<double>(), vj["toward_camera"][2].get<double>()})
                            : Vec3{std::sin(yaw), 0.0, std::cos(yaw)};
            const Vec3 up = {0, 1, 0};
            st.right = vNorm(vCross(up, st.toward), {1, 0, 0});
            st.camera.width = cw;
            st.camera.height = ch;
            st.camera.pixelsPerMeter = vj.at("pixels_per_meter").get<double>();
            st.camera.originX = vj.at("origin_px").at(0).get<double>() - x0;
            st.camera.originY = vj.at("origin_px").at(1).get<double>() - y0;
            st.signedPxDist = std::move(outsideDist);
            stencils.push_back(std::move(st));
        }
    }

    std::vector<NamedOutputMesh> outputMeshes;
    size_t totalTriangles = 0;

    for (const std::string& grp : groupOrder) {
        Vec3 low{1e9, 1e9, 1e9}, high{-1e9, -1e9, -1e9};
        bool anySolid = false;
        for (const LoftPart& p : parts) {
            if (p.cut || p.group != grp) continue;
            anySolid = true;
            low = {std::min(low.x, p.low.x), std::min(low.y, p.low.y), std::min(low.z, p.low.z)};
            high = {std::max(high.x, p.high.x), std::max(high.y, p.high.y), std::max(high.z, p.high.z)};
        }
        if (!anySolid) continue;
        if (floorClip) low.y = -2.0 * voxel;

        const int nx = int((high.x - low.x) / voxel) + 3;
        const int ny = int((high.y - low.y) / voxel) + 3;
        const int nz = int((high.z - low.z) / voxel) + 3;
        if (double(nx) * ny * nz > 6.5e7) {
            throw std::invalid_argument("reference-loft: grid too large, raise voxel_mm");
        }
        auto at = [&](int x, int y, int z) { return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x); };
        auto point = [&](int x, int y, int z) { return Vec3{low.x + x * voxel, low.y + y * voxel, low.z + z * voxel}; };
        std::vector<float> field(size_t(nx) * size_t(ny) * size_t(nz), float(12.0 * voxel));

        // Pass 0: smooth C2 polynomial union (FANA fieldSmoothUnion) of additive parts.
        // Pass 1: smooth C2 polynomial subtraction (FANA fieldSmoothSubtract) of cavity cuts.
        for (int pass = 0; pass < 2; ++pass) {
            for (const LoftPart& part : parts) {
                if (part.cut != (pass == 1)) continue;
                if (!part.cut && part.group != grp) continue;
                auto fromIdx = [&](double v, double o) { return std::max(0, int((v - o) / voxel)); };
                auto toIdx = [&](double v, double o, int n) { return std::min(n - 1, int((v - o) / voxel) + 1); };
                for (int z = fromIdx(part.low.z, low.z); z <= toIdx(part.high.z, low.z, nz); ++z)
                    for (int y = fromIdx(part.low.y, low.y); y <= toIdx(part.high.y, low.y, ny); ++y)
                        for (int x = fromIdx(part.low.x, low.x); x <= toIdx(part.high.x, low.x, nx); ++x) {
                            float& val = field[at(x, y, z)];
                            const double dTube = part.planform ? evalPlanformSDF(part, point(x, y, z)) : evalFourierSplineTubeSDF(part, point(x, y, z));
                            anatomy::FieldSample sa, sb;
                            sa.value = double(val);
                            sb.value = dTube;
                            if (!part.cut) {
                                val = float(anatomy::fieldSmoothUnion(sa, sb, part.blendM).value);
                            } else {
                                val = float(anatomy::fieldSmoothSubtract(sa, sb, part.blendM).value);
                            }
                        }
            }
        }

        // Optional C2-smooth bilinear silhouette guard when --views is supplied (ignores cropped panel borders
        // and allows perspective tolerance across views so smooth barrels never get scanline-terraced).
        if (!stencils.empty() && grp == defaultGroupName) {
            for (int z = 0; z < nz; ++z)
                for (int y = 0; y < ny; ++y)
                    for (int x = 0; x < nx; ++x) {
                        float& val = field[at(x, y, z)];
                        if (val >= float(4.0 * voxel)) continue;
                        const Vec3 p = point(x, y, z);
                        for (const ViewStencil& st : stencils) {
                            const double fx = st.camera.originX + vDot(p, st.right) * st.camera.pixelsPerMeter;
                            const double fy = st.camera.originY - p.y * st.camera.pixelsPerMeter;
                            if (fx < 8.0 || fy < 8.0 || fx >= st.camera.width - 9.0 || fy >= st.camera.height - 9.0) continue;
                            const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                            const double tx = fx - x0, ty = fy - y0;
                            const auto sampleD = [&](int sx2, int sy2) {
                                return double(st.signedPxDist[size_t(sy2) * size_t(st.camera.width) + size_t(sx2)]);
                            };
                            const double dPx = (sampleD(x0, y0) * (1.0 - tx) + sampleD(x0 + 1, y0) * tx) * (1.0 - ty) +
                                               (sampleD(x0, y0 + 1) * (1.0 - tx) + sampleD(x0 + 1, y0 + 1) * tx) * ty;
                            // Allow 10px (~2cm) cross-view perspective tolerance and blend smoothly via C2 intersection.
                            const double envSDF = (dPx - 10.0) / st.camera.pixelsPerMeter;
                            if (envSDF > -0.025) {
                                anatomy::FieldSample negA, negB;
                                negA.value = -double(val);
                                negB.value = -envSDF;
                                val = float(-anatomy::fieldSmoothUnion(negA, negB, 0.018).value);
                            }
                        }
                    }
        }

        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    float& value = field[at(x, y, z)];
                    if (floorClip) value = std::max(value, float(-point(x, y, z).y));
                    if (x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1) {
                        value = std::max(value, float(voxel));
                    }
                    if (value == 0.0f) value = 1e-7f;
                }

        Mesh mesh = extractAndFairField(field, nx, ny, nz, low, voxel);
        if (!mesh.triangles.empty()) {
            totalTriangles += mesh.triangles.size() / 3;
            std::vector<float> colours;
            if (anyExplicitColour) {
                colours.reserve(mesh.positions.size() * 3);
                for (const Vec3& q : mesh.positions) {
                    const LoftPart* nearest = nullptr;
                    double best = 1e9;
                    for (const LoftPart& part : parts) {
                        if (part.cut || part.group != grp) continue;
                        if (q.x < part.low.x || q.y < part.low.y || q.z < part.low.z || q.x > part.high.x || q.y > part.high.y || q.z > part.high.z) continue;
                        const double d = part.planform ? evalPlanformSDF(part, q) : evalFourierSplineTubeSDF(part, q);
                        if (d < best) best = d, nearest = &part;
                    }
                    const double h = std::sin(std::floor(q.x / 0.006) * 12.9898 + std::floor(q.y / 0.014) * 78.233 + std::floor(q.z / 0.008) * 37.719) * 43758.5453;
                    const float shade = float(1.0 + grain * (2.0 * (h - std::floor(h)) - 1.0));
                    const std::array<float, 3> baseCol = (nearest && nearest->hasColour) ? nearest->colour : std::array<float, 3>{0.25f, 0.25f, 0.25f};
                    for (size_t c = 0; c < 3; ++c) colours.push_back(std::clamp(baseCol[c] * shade, 0.0f, 1.0f));
                }
            }
            outputMeshes.push_back({grp, std::move(mesh), std::move(colours)});
        }
    }

    if (outputMeshes.empty()) throw std::runtime_error("reference-loft: nothing to build");
    const J loftExtras = {{"forge_loft_skeleton", skeletonCurves}};
    writeNamedPartsGLB(outputMeshes, loftExtras, outputPath);

    J partNames = J::array();
    for (const auto& item : outputMeshes) {
        partNames.push_back({{"name", item.name}, {"triangles", item.mesh.triangles.size() / 3}});
    }
    return {
        {"ok", true},
        {"model", outputPath},
        {"parts", parts.size()},
        {"meshes", partNames},
        {"triangles", totalTriangles},
        {"voxel_mm", voxel * 1000.0},
    };
}

} // namespace forge
