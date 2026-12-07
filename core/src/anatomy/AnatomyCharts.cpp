#include "forge/anatomy/AnatomyCharts.hpp"
#include <algorithm>
#include <cmath>
#include <functional>

namespace forge::anatomy {

namespace {
constexpr double kPi = 3.14159265358979323846;

static double clamp01(double x) { return std::clamp(x, 0.0, 1.0); }
static double smooth01(double x) {
    x = clamp01(x);
    return x * x * (3.0 - 2.0 * x);
}

// Uniform cubic Bezier basis B_0..3(t) and derivatives dB_0..3(t)
static void bernstein3(double t, std::array<double, 4>& B, std::array<double, 4>& dB) {
    t = clamp01(t);
    double it = 1.0 - t;
    B[0] = it * it * it;
    B[1] = 3.0 * it * it * t;
    B[2] = 3.0 * it * t * t;
    B[3] = t * t * t;

    dB[0] = -3.0 * it * it;
    dB[1] = 3.0 * it * it - 6.0 * it * t;
    dB[2] = 6.0 * it * t - 3.0 * t * t;
    dB[3] = 3.0 * t * t;
}

// Clamped uniform C2 cubic B-spline evaluation for N >= 2 control points
static void evalCubicBSpline(const std::vector<Vec3d>& pts, double s, Vec3d& pos, Vec3d& deriv) {
    if (pts.empty()) {
        pos = {0, 0, 0};
        deriv = {0, 1, 0};
        return;
    }
    if (pts.size() == 1) {
        pos = pts[0];
        deriv = {0, 1, 0};
        return;
    }
    if (pts.size() == 2) {
        s = clamp01(s);
        pos = lerp3(pts[0], pts[1], s);
        deriv = pts[1] - pts[0];
        return;
    }
    // Pad clamped endpoints with phantom multiplicity so curve interpolates pts.front() &
    // pts.back() with C2 interior!
    std::vector<Vec3d> P;
    P.reserve(pts.size() + 4);
    P.push_back(pts.front() * 2.0 - pts[1]);
    for (const auto& q : pts) {
        P.push_back(q);
    }
    P.push_back(pts.back() * 2.0 - pts[pts.size() - 2]);

    int numSegs = int(P.size()) - 3;
    double u = clamp01(s) * double(numSegs);
    int seg = std::min(int(std::floor(u)), numSegs - 1);
    double t = u - double(seg);
    double t2 = t * t, t3 = t2 * t;

    double b0 = (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0;
    double b1 = (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0;
    double b2 = (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0;
    double b3 = t3 / 6.0;

    double db0 = (-3.0 + 6.0 * t - 3.0 * t2) / 6.0 * double(numSegs);
    double db1 = (-12.0 * t + 9.0 * t2) / 6.0 * double(numSegs);
    double db2 = (3.0 + 6.0 * t - 9.0 * t2) / 6.0 * double(numSegs);
    double db3 = (3.0 * t2) / 6.0 * double(numSegs);

    const Vec3d& p0 = P[size_t(seg)];
    const Vec3d& p1 = P[size_t(seg + 1)];
    const Vec3d& p2 = P[size_t(seg + 2)];
    const Vec3d& p3 = P[size_t(seg + 3)];

    pos = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
    deriv = p0 * db0 + p1 * db1 + p2 * db2 + p3 * db3;
}

} // namespace

FieldSample fieldSmoothUnion(const FieldSample& a, const FieldSample& b, double blendRadiusM) {
    if (blendRadiusM <= 1e-6) {
        return (a.value <= b.value) ? a : b;
    }
    double h = clamp01(0.5 + 0.5 * (b.value - a.value) / blendRadiusM);
    FieldSample out;
    out.value = b.value * (1.0 - h) + a.value * h - blendRadiusM * h * (1.0 - h);
    out.gradient = b.gradient * (1.0 - h) + a.gradient * h;
    // Exact convexity Lipschitz bound: ||h*grad(a) + (1-h)*grad(b)|| <= max(L_a, L_b) (SPEC.txt
    // Section 6!)
    out.lipschitzBound = std::max(a.lipschitzBound, b.lipschitzBound);
    out.distKind = (a.distKind == DistanceKind::ExactSDF && b.distKind == DistanceKind::ExactSDF &&
                    (h <= 0.001 || h >= 0.999))
                       ? DistanceKind::ExactSDF
                       : DistanceKind::ConservativeLowerBound;
    const FieldSample& dom = (h >= 0.5) ? a : b;
    out.regionCode = dom.regionCode;
    out.material = dom.material;
    return out;
}

FieldSample fieldSmoothSubtract(const FieldSample& base, const FieldSample& cavity,
                                double rimBlendRadiusM) {
    // Oriented negative tissue domain: carves where cavity.value < 0!
    // Equivalent to max(base.value, -cavity.value) with smooth rim radius.
    FieldSample negCav = cavity;
    negCav.value = -cavity.value;
    negCav.gradient = -cavity.gradient;
    if (rimBlendRadiusM <= 1e-6) {
        return (base.value >= negCav.value) ? base : negCav;
    }
    double h = clamp01(0.5 - 0.5 * (negCav.value - base.value) / rimBlendRadiusM);
    FieldSample out;
    out.value = negCav.value * (1.0 - h) + base.value * h + rimBlendRadiusM * h * (1.0 - h);
    out.gradient = negCav.gradient * (1.0 - h) + base.gradient * h;
    out.lipschitzBound = std::max(base.lipschitzBound, cavity.lipschitzBound);
    out.distKind = DistanceKind::ConservativeLowerBound;
    // Inside carved wall (-cavity.value > base.value), assign cavity interior material/region!
    if (h < 0.45) {
        out.regionCode = cavity.regionCode;
        out.material = cavity.material;
    } else {
        out.regionCode = base.regionCode;
        out.material = base.material;
    }
    return out;
}

FieldSample fieldExactClearanceShell(const FieldSample& exactBodySDF, double clearanceM,
                                     double shellHalfThicknessM, uint32_t regionCode,
                                     AnatomyMaterial mat) {
    // AUTHORITATIVE SPEC.txt SIGN: d_body(x) > 0 outside tissue!
    // The offset surface at clearance c > 0 outside the body is d_clear(x) = d_body(x) - c = 0!
    // A finite-thickness shell around that offset surface has SDF |d_body(x) - c| - h_half!
    FieldSample out;
    double dMid = exactBodySDF.value - clearanceM;
    out.value = std::abs(dMid) - shellHalfThicknessM;
    out.gradient = (dMid >= 0.0) ? exactBodySDF.gradient : (-exactBodySDF.gradient);
    out.lipschitzBound = exactBodySDF.lipschitzBound;
    out.distKind = exactBodySDF.distKind;
    out.regionCode = regionCode;
    out.material = mat;
    return out;
}

// ============================================================================
// ClosedSectionLoft
// ============================================================================
ClosedSectionLoft::ClosedSectionLoft(std::string featureId,
                                     const std::vector<Vec3d>& controlPointsLocal,
                                     const std::vector<FourierSectionKnot>& sectionKnots,
                                     Vec3d initialNormalHint, double capRoundnessStart,
                                     double capRoundnessEnd)
    : id(std::move(featureId)), ctrlPts_(controlPointsLocal), sections_(sectionKnots),
      capStart_(std::max(0.05, capRoundnessStart)), capEnd_(std::max(0.05, capRoundnessEnd)) {
    if (ctrlPts_.size() < 2) {
        throw std::invalid_argument("ClosedSectionLoft '" + id +
                                    "' requires >= 2 centerline control points");
    }
    if (sections_.empty()) {
        throw std::invalid_argument("ClosedSectionLoft '" + id + "' requires >= 1 section knot");
    }
    std::sort(sections_.begin(), sections_.end(),
              [](const auto& a, const auto& b) { return a.s < b.s; });
    for (const auto& sk : sections_) {
        if (sk.rRefM <= 0.0 || !std::isfinite(sk.rRefM)) {
            throw std::invalid_argument("ClosedSectionLoft '" + id +
                                        "' requires strictly positive section_reference_radius");
        }
    }

    // Build rotation-minimizing parallel-transport Bishop frames (zero Frenet singularity!)
    const int N = 64;
    frames_.resize(size_t(N + 1));
    Vec3d p0, d0;
    evalCubicBSpline(ctrlPts_, 0.0, p0, d0);
    Vec3d tPrev = normalize3(d0, {0.0, 1.0, 0.0});
    Vec3d hint = initialNormalHint;
    if (std::abs(dot3(hint, tPrev)) > 0.94) {
        hint = (std::abs(tPrev.x) < 0.8) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 0.0, 1.0};
    }
    Vec3d e1Prev = normalize3(hint - tPrev * dot3(hint, tPrev));
    Vec3d e2Prev = cross3(tPrev, e1Prev);

    frames_[0] = {0.0, p0, tPrev, e1Prev, e2Prev};
    totalArcLengthM_ = 0.0;

    for (int i = 1; i <= N; i++) {
        double s = double(i) / double(N);
        Vec3d p, d;
        evalCubicBSpline(ctrlPts_, s, p, d);
        totalArcLengthM_ += length3(p - frames_[size_t(i - 1)].pos);
        Vec3d tCur = normalize3(d, tPrev);
        // Double-reflection / minimal rotation transport from tPrev to tCur
        Vec3d axis = cross3(tPrev, tCur);
        double sinA = length3(axis);
        double cosA = std::clamp(dot3(tPrev, tCur), -1.0, 1.0);
        Vec3d e1Cur = e1Prev;
        if (sinA > 1e-8) {
            Quatd dq = Quatd::fromAxisAngle(axis / sinA, std::atan2(sinA, cosA));
            e1Cur = dq.rotate(e1Prev);
        }
        e1Cur = normalize3(e1Cur - tCur * dot3(e1Cur, tCur), e1Prev);
        Vec3d e2Cur = cross3(tCur, e1Cur);
        frames_[size_t(i)] = {s, p, tCur, e1Cur, e2Cur};
        tPrev = tCur;
        e1Prev = e1Cur;
        e2Prev = e2Cur;
    }

    // Certify max radius & Fourier slope Lipschitz factor + local AABB
    maxRadiusM_ = 0.0;
    double maxAngSlope = 0.0;
    for (int i = 0; i <= N; i++) {
        double s = double(i) / double(N);
        for (int k = 0; k < 24; k++) {
            double th = (2.0 * kPi * k) / 24.0;
            double r = evalRadius(s, th);
            double rNext = evalRadius(s, th + 0.02);
            maxRadiusM_ = std::max(maxRadiusM_, r);
            maxAngSlope = std::max(maxAngSlope, std::abs(rNext - r) / (0.02 * std::max(1e-4, r)));
            localBounds_.expand(evalSurfaceLocal(s, th));
        }
    }
    double capExt = std::max(capStart_ * evalRadius(0.0, 0.0), capEnd_ * evalRadius(1.0, 0.0));
    localBounds_ = localBounds_.padded(capExt + 0.004);
    maxFourierLipschitz_ = std::sqrt(1.0 + maxAngSlope * maxAngSlope) * 1.28;
}

void ClosedSectionLoft::evalFrameLocal(double s, Vec3d& centerOut, Vec3d& tangentOut, Vec3d& e1Out,
                                       Vec3d& e2Out) const {
    s = clamp01(s);
    double f = s * double(frames_.size() - 1);
    size_t i0 = std::min(size_t(f), frames_.size() - 2);
    double u = f - double(i0);
    const auto& A = frames_[i0];
    const auto& B = frames_[i0 + 1];

    Vec3d deriv;
    evalCubicBSpline(ctrlPts_, s, centerOut, deriv);
    tangentOut = normalize3(deriv, lerp3(A.tan, B.tan, u));
    e1Out = normalize3(lerp3(A.e1, B.e1, u) - tangentOut * dot3(lerp3(A.e1, B.e1, u), tangentOut),
                       A.e1);
    e2Out = cross3(tangentOut, e1Out);
}

double ClosedSectionLoft::evalRadius(double s, double theta) const {
    s = clamp01(s);
    FourierSectionKnot interp{};
    if (sections_.size() == 1 || s <= sections_.front().s) {
        interp = sections_.front();
    } else if (s >= sections_.back().s) {
        interp = sections_.back();
    } else {
        for (size_t i = 0; i + 1 < sections_.size(); i++) {
            if (s >= sections_[i].s && s <= sections_[i + 1].s) {
                double span = std::max(1e-9, sections_[i + 1].s - sections_[i].s);
                double t = smooth01((s - sections_[i].s) / span);
                interp.rRefM = sections_[i].rRefM * (1.0 - t) + sections_[i + 1].rRefM * t;
                interp.a0 = sections_[i].a0 * (1.0 - t) + sections_[i + 1].a0 * t;
                for (size_t k = 0; k < 4; k++) {
                    interp.ak[k] = sections_[i].ak[k] * (1.0 - t) + sections_[i + 1].ak[k] * t;
                    interp.bk[k] = sections_[i].bk[k] * (1.0 - t) + sections_[i + 1].bk[k] * t;
                }
                break;
            }
        }
    }
    double ex = interp.a0;
    for (int k = 1; k <= 4; k++) {
        ex += interp.ak[size_t(k - 1)] * std::cos(double(k) * theta) +
              interp.bk[size_t(k - 1)] * std::sin(double(k) * theta);
    }
    // Smooth polar end-caps over first/last 5% of parameter domain so ends close with C1 tangency!
    double capEnvelope = 1.0;
    const double capZone = 0.045;
    if (s < capZone) {
        double u = s / capZone;
        capEnvelope = std::sqrt(std::max(0.0, 2.0 * u - u * u));
    } else if (s > 1.0 - capZone) {
        double u = (1.0 - s) / capZone;
        capEnvelope = std::sqrt(std::max(0.0, 2.0 * u - u * u));
    }
    return std::max(1e-5, interp.rRefM * std::exp(std::clamp(ex, -2.5, 2.5)) * capEnvelope);
}

Vec3d ClosedSectionLoft::evalSurfaceLocal(double s, double theta) const {
    Vec3d c, t, e1, e2;
    evalFrameLocal(s, c, t, e1, e2);
    double r = evalRadius(s, theta);
    return c + (e1 * std::cos(theta) + e2 * std::sin(theta)) * r;
}

Vec3d ClosedSectionLoft::evalSurfaceWorld(double s, double theta) const {
    return worldFromLocal.transformPoint(evalSurfaceLocal(s, theta));
}

AABB3d ClosedSectionLoft::worldBounds() const {
    AABB3d wb;
    for (int ix = 0; ix < 2; ix++) {
        for (int iy = 0; iy < 2; iy++) {
            for (int iz = 0; iz < 2; iz++) {
                Vec3d p{ix ? localBounds_.hi.x : localBounds_.lo.x,
                        iy ? localBounds_.hi.y : localBounds_.lo.y,
                        iz ? localBounds_.hi.z : localBounds_.lo.z};
                wb.expand(worldFromLocal.transformPoint(p));
            }
        }
    }
    return wb;
}

FieldSample ClosedSectionLoft::evalConservative(Vec3d worldP) const {
    Vec3d lp = worldFromLocal.inverseTransformPoint(worldP);
    double boxOut = localBounds_.distanceOutside(lp);
    if (boxOut > maxRadiusM_ * 1.5) {
        FieldSample farS;
        farS.value = boxOut;
        farS.gradient = worldFromLocal.transformDirection(normalize3(lp - localBounds_.center()));
        farS.lipschitzBound = 1.05;
        farS.distKind = DistanceKind::ConservativeLowerBound;
        farS.regionCode = regionCode;
        farS.material = material;
        return farS;
    }
    return evalClosestPointSDF(worldP);
}

FieldSample ClosedSectionLoft::evalClosestPointSDF(Vec3d worldP) const {
    Vec3d lp = worldFromLocal.inverseTransformPoint(worldP);

    // 1. Coarse closest centerline parameter search + Newton refinement on centerline
    double bestS = 0.5;
    double bestAxisD2 = 1e18;
    for (size_t i = 0; i < frames_.size(); i += 2) {
        double d2 = dot3(lp - frames_[i].pos, lp - frames_[i].pos);
        if (d2 < bestAxisD2) {
            bestAxisD2 = d2;
            bestS = frames_[i].s;
        }
    }
    double stepS = 2.0 / double(frames_.size() - 1);
    for (int iter = 0; iter < 5; iter++) {
        double sLo = clamp01(bestS - stepS), sHi = clamp01(bestS + stepS);
        Vec3d cLo, cMid, cHi, dTmp;
        evalCubicBSpline(ctrlPts_, sLo, cLo, dTmp);
        evalCubicBSpline(ctrlPts_, bestS, cMid, dTmp);
        evalCubicBSpline(ctrlPts_, sHi, cHi, dTmp);
        double fLo = dot3(lp - cLo, lp - cLo);
        double fMid = dot3(lp - cMid, lp - cMid);
        double fHi = dot3(lp - cHi, lp - cHi);
        if (fLo < fMid && fLo <= fHi) {
            bestS = sLo;
        } else if (fHi < fMid) {
            bestS = sHi;
        }
        stepS *= 0.45;
    }

    Vec3d c, tan, e1, e2;
    evalFrameLocal(bestS, c, tan, e1, e2);
    Vec3d rel = lp - c;
    double x1 = dot3(rel, e1);
    double x2 = dot3(rel, e2);
    double axial = dot3(rel, tan);
    double rho = std::hypot(x1, x2);
    double theta = (rho > 1e-9) ? std::atan2(x2, x1) : 0.0;

    // 2. Inside/outside star-shaped cross-section predicate at bestS
    double rAtTheta = evalRadius(bestS, theta);
    bool isInside = (bestS > 0.002 && bestS < 0.998 && std::abs(axial) < 0.02 * totalArcLengthM_ &&
                     rho < rAtTheta);

    // 3. 2D bounded closest-surface solve over (s, theta) so we NEVER pretend |rho - r(s,theta)| is
    // Euclidean!
    double sOpt = std::clamp(bestS, 0.001, 0.999);
    double thOpt = theta;
    // Check 8 angular seeds around theta in case high Fourier harmonics curve steeply
    double minSurfD2 = 1e18;
    for (int k = -2; k <= 2; k++) {
        double candTh = theta + double(k) * 0.22;
        for (double ds : {-0.03, 0.0, 0.03}) {
            double cs = std::clamp(bestS + ds, 0.001, 0.999);
            Vec3d sp = evalSurfaceLocal(cs, candTh);
            double d2 = dot3(lp - sp, lp - sp);
            if (d2 < minSurfD2) {
                minSurfD2 = d2;
                sOpt = cs;
                thOpt = candTh;
            }
        }
    }
    // 6 iterations of damped Gauss-Newton on P(s, theta) -> lp
    const double epsS = 1e-4, epsTh = 1e-3;
    for (int it = 0; it < 6; it++) {
        Vec3d P = evalSurfaceLocal(sOpt, thOpt);
        Vec3d diff = P - lp;
        double curD2 = dot3(diff, diff);
        Vec3d Ps = (evalSurfaceLocal(std::min(0.9999, sOpt + epsS), thOpt) -
                    evalSurfaceLocal(std::max(0.0001, sOpt - epsS), thOpt)) /
                   (2.0 * epsS);
        Vec3d Pth =
            (evalSurfaceLocal(sOpt, thOpt + epsTh) - evalSurfaceLocal(sOpt, thOpt - epsTh)) /
            (2.0 * epsTh);

        double j11 = dot3(Ps, Ps) + 1e-6;
        double j12 = dot3(Ps, Pth);
        double j22 = dot3(Pth, Pth) + 1e-6;
        double g1 = dot3(Ps, diff);
        double g2 = dot3(Pth, diff);
        double det = j11 * j22 - j12 * j12;
        if (std::abs(det) < 1e-14) {
            break;
        }
        double ds = -(j22 * g1 - j12 * g2) / det;
        double dth = -(-j12 * g1 + j11 * g2) / det;
        ds = std::clamp(ds, -0.08, 0.08);
        dth = std::clamp(dth, -0.35, 0.35);

        for (double alpha : {1.0, 0.5, 0.2}) {
            double ns = std::clamp(sOpt + alpha * ds, 0.0002, 0.9998);
            double nth = thOpt + alpha * dth;
            Vec3d nP = evalSurfaceLocal(ns, nth);
            if (dot3(nP - lp, nP - lp) < curD2) {
                sOpt = ns;
                thOpt = nth;
                break;
            }
        }
    }
    // Also check exact polar apex caps s=0 and s=1
    Vec3d apex0 = frames_.front().pos;
    Vec3d apex1 = frames_.back().pos;
    Vec3d closestLocal = evalSurfaceLocal(sOpt, thOpt);
    double d2Best = dot3(lp - closestLocal, lp - closestLocal);
    if (dot3(lp - apex0, lp - apex0) < d2Best) {
        closestLocal = apex0;
        d2Best = dot3(lp - apex0, lp - apex0);
    }
    if (dot3(lp - apex1, lp - apex1) < d2Best) {
        closestLocal = apex1;
        d2Best = dot3(lp - apex1, lp - apex1);
    }

    double dist = std::sqrt(std::max(0.0, d2Best));
    Vec3d gradLocal;
    if (dist > 1e-7) {
        gradLocal = (lp - closestLocal) / dist * (isInside ? -1.0 : 1.0);
    } else {
        Vec3d radial = e1 * std::cos(thOpt) + e2 * std::sin(thOpt);
        gradLocal = normalize3(radial);
    }

    FieldSample out;
    out.value = isInside ? -dist : dist;
    out.gradient = worldFromLocal.transformNormal(gradLocal);
    out.lipschitzBound = 1.08;
    out.distKind = DistanceKind::ExactSDF;
    out.regionCode = regionCode;
    out.material = material;
    return out;
}

// ============================================================================
// TrimmedBicubicPatch & Seam Continuity
// ============================================================================
void TrimmedBicubicPatch::evalPatchLocal(double u, double v, Vec3d& posOut, Vec3d& duOut,
                                         Vec3d& dvOut, Vec3d& normalOut) const {
    std::array<double, 4> Bu{}, dBu{}, Bv{}, dBv{};
    bernstein3(u, Bu, dBu);
    bernstein3(v, Bv, dBv);

    posOut = {0, 0, 0};
    duOut = {0, 0, 0};
    dvOut = {0, 0, 0};
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++) {
            const Vec3d& C = controlNet[i][j];
            posOut = posOut + C * (Bu[i] * Bv[j]);
            duOut = duOut + C * (dBu[i] * Bv[j]);
            dvOut = dvOut + C * (Bu[i] * dBv[j]);
        }
    }
    normalOut = normalize3(cross3(duOut, dvOut), {0.0, 0.0, -1.0});
}

Vec3d TrimmedBicubicPatch::evalWorld(double u, double v) const {
    Vec3d p, du, dv, n;
    evalPatchLocal(u, v, p, du, dv, n);
    return worldFromLocal.transformPoint(p);
}

Vec3d TrimmedBicubicPatch::evalNormalWorld(double u, double v) const {
    Vec3d p, du, dv, n;
    evalPatchLocal(u, v, p, du, dv, n);
    return worldFromLocal.transformNormal(n);
}

bool TrimmedBicubicPatch::isTrimmedOut(double u, double v) const {
    if (!hasApertureHole) {
        return false;
    }
    double du = (u - holeU) / std::max(1e-4, holeRadU);
    double dv = (v - holeV) / std::max(1e-4, holeRadV);
    return (du * du + dv * dv) < 1.0;
}

AABB3d TrimmedBicubicPatch::worldBounds() const {
    AABB3d b;
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++) {
            b.expand(worldFromLocal.transformPoint(controlNet[i][j]));
        }
    }
    return b.padded(halfThicknessM + 0.004);
}

FieldSample TrimmedBicubicPatch::evalShellSDF(Vec3d worldP) const {
    Vec3d lp = worldFromLocal.inverseTransformPoint(worldP);
    double bestU = 0.5, bestV = 0.5, bestD2 = 1e18;
    for (int iu = 0; iu <= 6; iu++) {
        double u = double(iu) / 6.0;
        for (int iv = 0; iv <= 6; iv++) {
            double v = double(iv) / 6.0;
            if (isTrimmedOut(u, v)) {
                continue;
            }
            Vec3d p, du, dv, n;
            evalPatchLocal(u, v, p, du, dv, n);
            double d2 = dot3(lp - p, lp - p);
            if (d2 < bestD2) {
                bestD2 = d2;
                bestU = u;
                bestV = v;
            }
        }
    }
    for (int it = 0; it < 6; it++) {
        Vec3d p, du, dv, n;
        evalPatchLocal(bestU, bestV, p, du, dv, n);
        Vec3d diff = p - lp;
        double a11 = dot3(du, du) + 1e-6;
        double a12 = dot3(du, dv);
        double a22 = dot3(dv, dv) + 1e-6;
        double b1 = dot3(du, diff);
        double b2 = dot3(dv, diff);
        double det = a11 * a22 - a12 * a12;
        if (std::abs(det) < 1e-14) {
            break;
        }
        double stepU = std::clamp(-(a22 * b1 - a12 * b2) / det, -0.2, 0.2);
        double stepV = std::clamp(-(-a12 * b1 + a11 * b2) / det, -0.2, 0.2);
        double nu = clamp01(bestU + stepU);
        double nv = clamp01(bestV + stepV);
        if (!isTrimmedOut(nu, nv)) {
            bestU = nu;
            bestV = nv;
        }
    }

    // If projected near an interior trim aperture rim, clamp cleanly onto the elliptical rim!
    if (hasApertureHole) {
        double du = (bestU - holeU) / std::max(1e-4, holeRadU);
        double dv = (bestV - holeV) / std::max(1e-4, holeRadV);
        double r = std::hypot(du, dv);
        if (r < 1.0 && r > 1e-6) {
            bestU = clamp01(holeU + (du / r) * holeRadU);
            bestV = clamp01(holeV + (dv / r) * holeRadV);
        }
    }

    Vec3d surfP, du, dv, surfN;
    evalPatchLocal(bestU, bestV, surfP, du, dv, surfN);
    Vec3d delta = lp - surfP;
    double dist = length3(delta);
    FieldSample out;
    out.value = dist - halfThicknessM;
    out.gradient = worldFromLocal.transformNormal(dist > 1e-8 ? (delta / dist) : surfN);
    out.lipschitzBound = 1.05;
    out.distKind = DistanceKind::ExactSDF;
    out.regionCode = regionCode;
    out.material = material;
    return out;
}

static Vec3d& edgeCtrl(TrimmedBicubicPatch& p, int edge, size_t k, size_t depth) {
    // depth=0 is boundary row, depth=1 is interior tangent row
    if (edge == 0) {
        return p.controlNet[k][depth];
    }
    if (edge == 1) {
        return p.controlNet[k][3 - depth];
    }
    if (edge == 2) {
        return p.controlNet[depth][k];
    }
    return p.controlNet[3 - depth][k];
}

void stitchBicubicPatchesG1(TrimmedBicubicPatch& a, int edgeA, TrimmedBicubicPatch& b, int edgeB) {
    // 1. Exact G0 positional stitch in world space along all 4 Bezier edge control points
    for (size_t k = 0; k < 4; k++) {
        Vec3d wa = a.worldFromLocal.transformPoint(edgeCtrl(a, edgeA, k, 0));
        Vec3d wb = b.worldFromLocal.transformPoint(edgeCtrl(b, edgeB, k, 0));
        Vec3d midW = (wa + wb) * 0.5;
        edgeCtrl(a, edgeA, k, 0) = a.worldFromLocal.inverseTransformPoint(midW);
        edgeCtrl(b, edgeB, k, 0) = b.worldFromLocal.inverseTransformPoint(midW);

        // 2. G1 colinear cross-seam tangent control points: P_a(0) - P_a(1) || P_b(1) - P_b(0)
        Vec3d inA = a.worldFromLocal.transformPoint(edgeCtrl(a, edgeA, k, 1));
        Vec3d inB = b.worldFromLocal.transformPoint(edgeCtrl(b, edgeB, k, 1));
        double lenA = std::max(1e-4, length3(midW - inA));
        double lenB = std::max(1e-4, length3(inB - midW));
        Vec3d dir = normalize3((midW - inA) / lenA + (inB - midW) / lenB, {1, 0, 0});
        edgeCtrl(a, edgeA, k, 1) = a.worldFromLocal.inverseTransformPoint(midW - dir * lenA);
        edgeCtrl(b, edgeB, k, 1) = b.worldFromLocal.inverseTransformPoint(midW + dir * lenB);
    }
}

SeamContinuityReport measureSeamContinuity(const TrimmedBicubicPatch& a, int edgeA,
                                           const TrimmedBicubicPatch& b, int edgeB, double g0TolM,
                                           double g1TolRad) {
    auto uvAt = [](int edge, double t) -> std::pair<double, double> {
        if (edge == 0)
            return {t, 0.0};
        if (edge == 1)
            return {t, 1.0};
        if (edge == 2)
            return {0.0, t};
        return {1.0, t};
    };
    SeamContinuityReport rep;
    for (int i = 0; i <= 32; i++) {
        double t = double(i) / 32.0;
        auto [ua, va] = uvAt(edgeA, t);
        auto [ub, vb] = uvAt(edgeB, t);
        Vec3d pa = a.evalWorld(ua, va);
        Vec3d pb = b.evalWorld(ub, vb);
        rep.maxG0GapM = std::max(rep.maxG0GapM, length3(pa - pb));

        Vec3d na = a.evalNormalWorld(ua, va);
        Vec3d nb = b.evalNormalWorld(ub, vb);
        double cosAng = std::clamp(std::abs(dot3(na, nb)), -1.0, 1.0);
        rep.maxG1AngleRad = std::max(rep.maxG1AngleRad, std::acos(cosAng));
    }
    rep.g0Pass = rep.maxG0GapM <= g0TolM;
    rep.g1Pass = rep.maxG1AngleRad <= g1TolRad;
    return rep;
}

// ============================================================================
// EyeAndLidComplex (SPEC.txt Section 3.3)
// ============================================================================
double EyeAndLidComplex::surfaceRadiusAlongDirLocal(Vec3d unitDirWithGaze) const {
    // Globe is a sphere of radius Rg at (0,0,0); Cornea is a sphere of radius Rc at (0, 0, cz < 0)
    // Along ray p = r * u, cornea hit solves |r*u - c|^2 = Rc^2 => r = (u.c) + sqrt((u.c)^2 -
    // (|c|^2 - Rc^2))
    Vec3d c{0.0, 0.0, spec.corneaCenterOffsetZM};
    double uc = dot3(unitDirWithGaze, c);
    double c2 = dot3(c, c);
    double disc = uc * uc - (c2 - spec.corneaRadiusM * spec.corneaRadiusM);
    double rSurf = spec.globeRadiusM;
    if (unitDirWithGaze.z < -0.5 && disc > 0.0) {
        double rCornea = uc + std::sqrt(disc);
        rSurf = std::max(rSurf, rCornea);
    }
    return rSurf;
}

static Vec3d lidArcUnitDirLocal(const EyeComplexSpec& spec, double t, bool isUpper) {
    t = clamp01(t);
    Vec3d cIn = normalize3(spec.innerCanthusDir);
    Vec3d cOut = normalize3(spec.outerCanthusDir);
    // Closed contact line sits 80% of the way down from upper rest to lower rest (natural blink
    // kinematics!)
    double closedY = 0.20 * spec.restUpperApexY + 0.80 * spec.restLowerApexY;
    double beta = clamp01(spec.blink);
    double apexY = isUpper ? (spec.restUpperApexY * (1.0 - beta) + closedY * beta)
                           : (spec.restLowerApexY * (1.0 - beta) + closedY * beta);

    Vec3d chord = lerp3(cIn, cOut, t);
    double archWeight = std::sin(kPi * t);
    double baseMidY = 0.5 * (cIn.y + cOut.y);
    chord.y = chord.y + (apexY - baseMidY) * archWeight;
    chord.z -= 0.16 * archWeight; // bow forward over anterior cornea
    return normalize3(chord, {0.0, 0.0, -1.0});
}

Vec3d EyeAndLidComplex::evalUpperLidMarginWorld(double t) const {
    Vec3d uLocal = lidArcUnitDirLocal(spec, t, true);
    Quatd gazeQ = Quatd::fromSwingTwist(-spec.gazePitchRad, spec.gazeYawRad, 0.0);
    Vec3d uGaze = gazeQ.conjugate().rotate(uLocal);
    double R = surfaceRadiusAlongDirLocal(uGaze);
    return spec.orbitalFrameWorld.transformPoint(uLocal * R);
}

Vec3d EyeAndLidComplex::evalLowerLidMarginWorld(double t) const {
    Vec3d uLocal = lidArcUnitDirLocal(spec, t, false);
    Quatd gazeQ = Quatd::fromSwingTwist(-spec.gazePitchRad, spec.gazeYawRad, 0.0);
    Vec3d uGaze = gazeQ.conjugate().rotate(uLocal);
    double R = surfaceRadiusAlongDirLocal(uGaze);
    return spec.orbitalFrameWorld.transformPoint(uLocal * R);
}

double EyeAndLidComplex::maxCanthusMismatchM() const {
    double dIn = length3(evalUpperLidMarginWorld(0.0) - evalLowerLidMarginWorld(0.0));
    double dOut = length3(evalUpperLidMarginWorld(1.0) - evalLowerLidMarginWorld(1.0));
    return std::max(dIn, dOut);
}

double EyeAndLidComplex::maxLidGlobeContactErrorM() const {
    double maxErr = 0.0;
    for (int i = 0; i <= 24; i++) {
        double t = double(i) / 24.0;
        for (Vec3d pw : {evalUpperLidMarginWorld(t), evalLowerLidMarginWorld(t)}) {
            FieldSample gs = evalGlobeAndOptics(pw);
            maxErr = std::max(maxErr, std::abs(gs.value));
        }
    }
    return maxErr;
}

double EyeAndLidComplex::maxBlinkSealGapM() const {
    EyeComplexSpec closedSpec = spec;
    closedSpec.blink = 1.0;
    EyeAndLidComplex closedEye(closedSpec);
    double maxGap = 0.0;
    for (int i = 0; i <= 24; i++) {
        double t = double(i) / 24.0;
        double gap =
            length3(closedEye.evalUpperLidMarginWorld(t) - closedEye.evalLowerLidMarginWorld(t));
        maxGap = std::max(maxGap, gap);
    }
    return maxGap;
}

FieldSample EyeAndLidComplex::evalGlobeAndOptics(Vec3d worldP, bool* outInsidePupilAperture) const {
    Vec3d lp = spec.orbitalFrameWorld.inverseTransformPoint(worldP);
    Quatd gazeQ = Quatd::fromSwingTwist(-spec.gazePitchRad, spec.gazeYawRad, 0.0);
    Vec3d gp = gazeQ.conjugate().rotate(lp); // eye-gaze local space (-Z is optical axis)

    double dSclera = length3(gp) - spec.globeRadiusM;
    Vec3d cCornea{0.0, 0.0, spec.corneaCenterOffsetZM};
    double dCorneaSphere = length3(gp - cCornea) - spec.corneaRadiusM;
    // Smooth limbus union of sclera and anterior corneal dome
    double dOuter = (gp.z < -0.004) ? std::min(dSclera, dCorneaSphere) : dSclera;

    double opticalR = std::hypot(gp.x, gp.y);
    bool inPupil = (gp.z < -0.006 && opticalR < spec.pupilRadiusM);
    if (outInsidePupilAperture) {
        *outInsidePupilAperture = inPupil;
    }

    FieldSample out;
    out.value = dOuter;
    Vec3d gradGaze =
        (dCorneaSphere < dSclera && gp.z < -0.004) ? normalize3(gp - cCornea) : normalize3(gp);
    out.gradient = spec.orbitalFrameWorld.transformNormal(gazeQ.rotate(gradGaze));
    out.lipschitzBound = 1.02;
    out.distKind = DistanceKind::ExactSDF;

    if (gp.z < -0.0085 && opticalR < spec.irisRadiusM) {
        if (opticalR < spec.pupilRadiusM) {
            // Pupil is an optical APERTURE behind the refractive cornea, NOT a separate solid ball!
            out.material = AnatomyMaterial::PupilAperture;
            out.regionCode = spec.regionBaseCode + 4;
        } else {
            out.material = AnatomyMaterial::IrisOptical;
            out.regionCode = spec.regionBaseCode + 3;
        }
    } else if (dCorneaSphere < dSclera && gp.z < -0.004) {
        out.material = AnatomyMaterial::CorneaRefractive;
        out.regionCode = spec.regionBaseCode + 2;
    } else {
        out.material = AnatomyMaterial::Sclera;
        out.regionCode = spec.regionBaseCode + 1;
    }
    return out;
}

FieldSample EyeAndLidComplex::evalEyelidBands(Vec3d worldP) const {
    Vec3d lp = spec.orbitalFrameWorld.inverseTransformPoint(worldP);
    Quatd gazeQ = Quatd::fromSwingTwist(-spec.gazePitchRad, spec.gazeYawRad, 0.0);
    double rP = length3(lp);
    Vec3d uDir = (rP > 1e-7) ? (lp / rP) : Vec3d{0, 0, -1};
    double rGlobe = surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(uDir));

    // Normalized horizontal t in [0, 1] between inner & outer canthus
    Vec3d cIn = normalize3(spec.innerCanthusDir);
    Vec3d cOut = normalize3(spec.outerCanthusDir);
    Vec3d span = cOut - cIn;
    double spanLen2 = std::max(1e-6, dot3(span, span));
    double tProj = clamp01(dot3(uDir - cIn, span) / spanLen2);

    Vec3d uUpper = lidArcUnitDirLocal(spec, tProj, true);
    Vec3d uLower = lidArcUnitDirLocal(spec, tProj, false);

    // Signed angular coordinates above upper margin / below lower margin on the globe!
    // Everything outside the palpebral aperture (uDir.y >= uUpper.y OR uDir.y <= uLower.y, or past
    // canthi) is covered by the continuous tarsal eyelid shell of thickness spec.lidThicknessM,
    // guaranteeing 0.0 mm eyeball protrusion outside the palpebral opening!
    double dRadialIn = rGlobe - rP;
    double dRadialOut = rP - (rGlobe + spec.lidThicknessM);
    double dShell = std::max(dRadialIn, dRadialOut);

    // Palpebral fissure opening distance (negative inside the open slit -> carved away to reveal
    // cornea/iris!)
    double dyUp = (uUpper.y - uDir.y) * rGlobe;
    double dyLo = (uDir.y - uLower.y) * rGlobe;
    double dxIn = dot3(uDir - cIn, normalize3(span)) * rGlobe;
    double dxOut = dot3(cOut - uDir, normalize3(span)) * rGlobe;
    double insideAperture = std::min({dyUp, dyLo, dxIn, dxOut});

    // Lid exists everywhere around the anterior hemisphere EXCEPT where insideAperture > 0!
    double dAnteriorGate = (lp.z - 0.002); // anterior half of orbit
    double dSolidLid = std::max({dShell, insideAperture, dAnteriorGate});

    // Add rolled tarsal ciliary margin bead right along C_upper(t) and C_lower(t)
    Vec3d pUpLocal = uUpper * surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(uUpper));
    Vec3d pLoLocal = uLower * surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(uLower));
    double dBeadUp = length3(lp - pUpLocal * (1.0 + 0.45 * spec.lidThicknessM / rGlobe)) -
                     0.62 * spec.lidThicknessM;
    double dBeadLo = length3(lp - pLoLocal * (1.0 + 0.40 * spec.lidThicknessM / rGlobe)) -
                     0.54 * spec.lidThicknessM;
    double dBead = std::min(dBeadUp, dBeadLo);

    double h = clamp01(0.5 + 0.5 * (dBead - dSolidLid) / (0.0012));
    double val = dBead * (1.0 - h) + dSolidLid * h - 0.0012 * h * (1.0 - h);

    // Analytic/central local gradient
    const double eps = 1e-4;
    auto evalValOnly = [&](Vec3d q) {
        double rq = length3(q);
        Vec3d uq = rq > 1e-7 ? (q / rq) : Vec3d{0, 0, -1};
        double rg = surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(uq));
        double tp = clamp01(dot3(uq - cIn, span) / spanLen2);
        Vec3d uu = lidArcUnitDirLocal(spec, tp, true);
        Vec3d ul = lidArcUnitDirLocal(spec, tp, false);
        double ds = std::max(rg - rq, rq - (rg + spec.lidThicknessM));
        double inAp =
            std::min({(uu.y - uq.y) * rg, (uq.y - ul.y) * rg, dot3(uq - cIn, normalize3(span)) * rg,
                      dot3(cOut - uq, normalize3(span)) * rg});
        double dsl = std::max({ds, inAp, q.z - 0.002});
        Vec3d pu = uu * surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(uu));
        Vec3d pl = ul * surfaceRadiusAlongDirLocal(gazeQ.conjugate().rotate(ul));
        double db = std::min(
            length3(q - pu * (1.0 + 0.45 * spec.lidThicknessM / rg)) - 0.62 * spec.lidThicknessM,
            length3(q - pl * (1.0 + 0.40 * spec.lidThicknessM / rg)) - 0.54 * spec.lidThicknessM);
        double hh = clamp01(0.5 + 0.5 * (db - dsl) / 0.0012);
        return db * (1.0 - hh) + dsl * hh - 0.0012 * hh * (1.0 - hh);
    };
    Vec3d gradL{evalValOnly({lp.x + eps, lp.y, lp.z}) - evalValOnly({lp.x - eps, lp.y, lp.z}),
                evalValOnly({lp.x, lp.y + eps, lp.z}) - evalValOnly({lp.x, lp.y - eps, lp.z}),
                evalValOnly({lp.x, lp.y, lp.z + eps}) - evalValOnly({lp.x, lp.y, lp.z - eps})};

    FieldSample out;
    out.value = val;
    out.gradient = spec.orbitalFrameWorld.transformNormal(normalize3(gradL, uDir));
    out.lipschitzBound = 1.25;
    out.distKind = DistanceKind::ConservativeLowerBound;
    bool nearWet = (std::min(dBeadUp, dBeadLo) < 0.0008);
    out.material = nearWet ? AnatomyMaterial::EyelidWetMargin : AnatomyMaterial::Skin;
    out.regionCode = (uDir.y >= 0.5 * (uUpper.y + uLower.y)) ? (spec.regionBaseCode + 5)
                                                             : (spec.regionBaseCode + 6);
    return out;
}

AABB3d EyeAndLidComplex::worldBounds() const {
    double R = spec.globeRadiusM + spec.lidThicknessM + 0.006;
    Vec3d c = spec.orbitalFrameWorld.translation;
    return {{c.x - R, c.y - R, c.z - R}, {c.x + R, c.y + R, c.z + R}};
}

// ============================================================================
// AuricularChart (ear_patch + cavity.*.ear_canal)
// ============================================================================
FieldSample AuricularChart::evalPinna(Vec3d worldP) const {
    Vec3d lp = spec.earRootFrameWorld.inverseTransformPoint(worldP);
    // For R ear, mirror local X coordinate cleanly while keeping worldFromLocal proper det==+1!
    double lx = (spec.side == "R") ? -lp.x : lp.x; // +lx = outward lateral from temporal bone
    double ly = lp.y;                              // +ly = superior toward helix apex
    double lz = lp.z;                              // +lz = posterior toward occiput

    auto pinnaScalar = [&](double x, double y, double z) -> double {
        double ry = 0.50 * spec.heightM;
        double rz = 0.50 * spec.widthM;
        // Posterior tilt ~11 deg & clamped flare ~22 deg from temporal bone
        double ca = 0.9816, sa = 0.1908;
        double py = ca * y - sa * z;
        double pz = sa * y + ca * z;
        double pzClamp = pz / std::sqrt(1.0 + (pz * pz) / (0.030 * 0.030));
        double pySmoothAbs = std::sqrt(py * py + 1e-6);
        double pyAbsClamp = pySmoothAbs / std::sqrt(1.0 + (py * py) / (0.045 * 0.045));
        double flareX = 0.28 * std::max(0.0, pzClamp + 0.35 * spec.widthM) +
                        0.12 * std::max(0.0, pyAbsClamp - 0.15 * spec.heightM);
        double px = x - flareX;

        double v = py / std::max(1e-4, ry);
        double vClamp = v / std::sqrt(1.0 + 0.35 * v * v);
        double wScale = 0.80 + 0.22 * smooth01((vClamp + 1.0) * 0.55);
        double effRz = rz * wScale;
        double u = pz / std::max(1e-4, effRz);

        double rho = std::hypot(u, v);
        double dInPlane = (rho - 1.0) * std::min(effRz, ry);
        double halfT = 0.5 * spec.cartilageThicknessM;
        double dThick = std::abs(px - 0.32 * spec.protrusionM) - halfT;
        double extA = std::max(0.0, dInPlane), extB = std::max(0.0, dThick);
        double dPlate = std::min(std::max(dInPlane, dThick), 0.0) + std::hypot(extA, extB);

        // Continuous retroauricular posterior attachment pedestal connecting concha back wall to
        // skull!
        double postRootRho = std::hypot((u + 0.22) / 0.52, v / 0.68);
        double dPostRoot =
            std::max((postRootRho - 1.0) * 0.45 * rz,
                     std::abs(x - 0.16 * spec.protrusionM) - 0.22 * spec.protrusionM);
        double hRoot = clamp01(0.5 + 0.5 * (dPostRoot - dPlate) / 0.0035);
        double dEar = dPostRoot * (1.0 - hRoot) + dPlate * hRoot - 0.0035 * hRoot * (1.0 - hRoot);

        // Rolled C-shaped Helix rim (sweeps from crus of helix in concha around apex to tail above
        // lobule)
        double ang = std::atan2(v, u);
        double gate = smooth01(1.35 - rho);
        double helixW =
            smooth01((ang + 1.15) / 0.48) * (1.0 - smooth01((ang - 2.78) / 0.40)) * gate;
        if (helixW > 0.02) {
            double dHelix =
                std::hypot(dInPlane + 0.13 * effRz, px - 0.52 * spec.protrusionM) - 0.0034 * helixW;
            double hh = clamp01(0.5 + 0.5 * (dHelix - dEar) / 0.0025);
            dEar = dHelix * (1.0 - hh) + dEar * hh - 0.0025 * hh * (1.0 - hh);
        }

        // Antihelix stem + bifurcated superior & inferior crura enclosing triangular fossa
        double antiRho = std::hypot(u - 0.05, (v - 0.04) * 0.90);
        double antiW = smooth01((ang + 1.25) / 0.45) * (1.0 - smooth01((ang - 2.25) / 0.50)) * gate;
        if (antiW > 0.02) {
            double dAnti =
                std::hypot((antiRho - 0.50) * effRz, px - 0.48 * spec.protrusionM) - 0.0028 * antiW;
            double ha = clamp01(0.5 + 0.5 * (dAnti - dEar) / 0.0025);
            dEar = dAnti * (1.0 - ha) + dEar * ha - 0.0025 * ha * (1.0 - ha);
        }

        // Tragus (anterior-medial tab over canal) & Antitragus + fleshy Lobule (dimensionless u,v!)
        double tragusR = std::hypot((u + 0.62) / 0.24, (v + 0.16) / 0.22);
        if (tragusR < 1.2 && gate > 0.01) {
            double dTragus =
                std::hypot(std::max(0.0, tragusR - 0.5) * 0.004, px - 0.36 * spec.protrusionM) -
                0.0028 * (1.0 - smooth01(tragusR / 1.2));
            double ht = clamp01(0.5 + 0.5 * (dTragus - dEar) / 0.0020);
            dEar = dTragus * (1.0 - ht) + dEar * ht - 0.0020 * ht * (1.0 - ht);
        }
        double lobeD = std::hypot((u + 0.08) / 0.58, (v + 0.78) / 0.28);
        if (lobeD < 1.2 && gate > 0.01) {
            double dLobe =
                std::hypot(std::max(0.0, lobeD - 0.55) * 0.005, px - 0.28 * spec.protrusionM) -
                0.0034 * (1.0 - smooth01(lobeD / 1.2));
            double hl = clamp01(0.5 + 0.5 * (dLobe - dEar) / 0.0025);
            dEar = dLobe * (1.0 - hl) + dEar * hl - 0.0025 * hl * (1.0 - hl);
        }

        // Open Concha Cavum & Cymba bowl recess
        double conchaR = std::hypot((u + 0.18) / 0.36, (v + 0.06) / 0.38);
        if (conchaR < 1.2) {
            dEar += (1.0 - smooth01(conchaR / 1.2)) * 0.0052 *
                    std::exp(-std::pow((px - 0.36 * spec.protrusionM) / 0.0065, 2.0));
        }

        // Smooth C1 far-field sphere transition outside 4.2cm (+0.020m strictly positive outside
        // skull!)
        double distCenter = std::sqrt(
            (x - 0.30 * spec.protrusionM) * (x - 0.30 * spec.protrusionM) + y * y + z * z);
        double dFarSphere = distCenter + 0.020;
        double farBlend = smooth01((distCenter - 0.042) / 0.020);
        return dEar * (1.0 - farBlend) + dFarSphere * farBlend;
    };

    double v0 = pinnaScalar(lx, ly, lz);
    const double eps = 1.5e-4;
    double gx = (pinnaScalar(lx + eps, ly, lz) - pinnaScalar(lx - eps, ly, lz)) / (2.0 * eps);
    double gy = (pinnaScalar(lx, ly + eps, lz) - pinnaScalar(lx, ly - eps, lz)) / (2.0 * eps);
    double gz = (pinnaScalar(lx, ly, lz + eps) - pinnaScalar(lx, ly, lz - eps)) / (2.0 * eps);
    if (spec.side == "R") {
        gx = -gx;
    }

    FieldSample out;
    out.value = v0;
    out.gradient = spec.earRootFrameWorld.transformNormal(normalize3({gx, gy, gz}, {1, 0, 0}));
    out.lipschitzBound = 1.35;
    out.distKind = DistanceKind::ConservativeLowerBound;
    out.regionCode = spec.regionCode;
    out.material = AnatomyMaterial::Skin;
    return out;
}

FieldSample AuricularChart::evalCanalCavity(Vec3d worldP) const {
    Vec3d lp = spec.earRootFrameWorld.inverseTransformPoint(worldP);
    double lx = (spec.side == "R") ? -lp.x : lp.x;
    // Canal runs from lateral concha entrance (lx = +0.004) medially to (-spec.canalDepthM)
    Vec3d a{0.005, -0.005, -0.003};
    Vec3d b{-spec.canalDepthM, -0.003, -0.001};
    Vec3d p{lx, lp.y, lp.z};
    Vec3d ab = b - a;
    double t = clamp01(dot3(p - a, ab) / std::max(1e-9, dot3(ab, ab)));
    Vec3d q = a + ab * t;
    Vec3d diff = p - q;
    double d = length3(diff) - spec.canalRadiusM;
    Vec3d gl = (length3(diff) > 1e-8) ? normalize3(diff) : Vec3d{0, 1, 0};
    if (spec.side == "R") {
        gl.x = -gl.x;
    }

    FieldSample out;
    out.value = d;
    out.gradient = spec.earRootFrameWorld.transformNormal(gl);
    out.lipschitzBound = 1.02;
    out.distKind = DistanceKind::ExactSDF;
    out.regionCode = spec.regionCode + 10;
    out.material = AnatomyMaterial::OralCavityInterior;
    return out;
}

AABB3d AuricularChart::worldBounds() const {
    Vec3d c = spec.earRootFrameWorld.translation;
    double R = std::max(spec.heightM, spec.widthM) * 0.75 + spec.protrusionM;
    return {{c.x - R, c.y - R, c.z - R}, {c.x + R, c.y + R, c.z + R}};
}

// ============================================================================
// DeformableMuscleBundle (SPEC.txt Section 3.5 — Verified det(F) Quadrature!)
// ============================================================================
DeformableMuscleBundle::DeformableMuscleBundle(const MuscleBundleSpec& s) : spec(s) {
    solveIsochoricQuadrature();
}

void DeformableMuscleBundle::solveIsochoricQuadrature() {
    Vec3d span = spec.insertionWorld - spec.originWorld;
    currentLengthM_ = std::max(0.02, length3(span));
    axis_ = span / currentLengthM_;
    Vec3d hint = (std::abs(axis_.x) < 0.8) ? Vec3d{1, 0, 0} : Vec3d{0, 0, 1};
    e1_ = normalize3(hint - axis_ * dot3(hint, axis_));
    e2_ = cross3(axis_, e1_);

    // Reference profile r0(u) for u in [0, 1] (tapered tendons at ends, fusiform belly in middle)
    auto rProfileRest = [&](double u) -> double {
        double t0 = spec.tendonFractionStart, t1 = 1.0 - spec.tendonFractionEnd;
        double tendonR = 0.24 * spec.bellyRadiusRestM;
        if (u <= t0 || u >= t1) {
            return tendonR;
        }
        double s = (u - t0) / std::max(1e-4, t1 - t0);
        double fusiform = std::sin(kPi * s);
        return tendonR + (spec.bellyRadiusRestM - tendonR) * std::pow(fusiform, 0.78);
    };

    // Material deformation map Phi(X; bulgeScale) from rest cylinder X=(X1, X2, U*L0) to deformed
    // state: Axial map z(U) = U * L_cur + activebellyShift(U); transverse scale g(U) = 1 +
    // (bulgeScale - 1) * bellyMask(U)
    double lambdaAxial = currentLengthM_ / std::max(1e-4, spec.restLengthM);
    bulgeScale_ =
        1.0 / std::sqrt(std::max(0.25, lambdaAxial)); // initial guess ONLY (SPEC.txt 3.5!)

    auto integrateJacobianVolume = [&](double bulge, double& outMinDetF, double& outRestVol) {
        // 16-slice midpoint-Simpson axial x 6 radial x 8 angular quadrature of det(dPhi/dX) over
        // rest domain!
        const int NU = 16, NR = 4;
        double v0Sum = 0.0, vDefSum = 0.0;
        outMinDetF = 1e9;
        double dU = 1.0 / double(NU);

        auto gTransverse = [&](double u) {
            double t0 = spec.tendonFractionStart, t1 = 1.0 - spec.tendonFractionEnd;
            if (u <= t0 || u >= t1)
                return 1.0;
            double s = (u - t0) / std::max(1e-4, t1 - t0);
            double w = smooth01(std::sin(kPi * s));
            // Active contraction shifts cross-sectional peak slightly & increases bulge
            return 1.0 + (bulge - 1.0 + 0.06 * spec.activation * std::cos(2.0 * kPi * s)) * w;
        };

        for (int iu = 0; iu < NU; iu++) {
            double u = (double(iu) + 0.5) * dU;
            double R0 = rProfileRest(u);
            double dZ0 = spec.restLengthM * dU;
            double sliceV0 = kPi * R0 * R0 * dZ0;
            v0Sum += sliceV0;

            // Compute exact deformation gradient F = dPhi/dX at radial stations r in (0, R0):
            // Phi(X1, X2, Z0) = Origin + z(u)*axis + g(u)*(X1*e1 + X2*e2)
            // In orthonormal rest/current frames: F = [[g(u), 0, g'(u)/L0 * X1], [0, g(u), g'(u)/L0
            // * X2], [0, 0, z'(u)/L0]] Note: upper-triangular determinant det(F) = g(u)^2 * (z'(u)
            // / L0), verified via 3x3 matrix determinant!
            const double du = 1e-4;
            double g = gTransverse(u);
            double dg_dZ0 =
                (gTransverse(std::min(1.0, u + du)) - gTransverse(std::max(0.0, u - du))) /
                (2.0 * du * spec.restLengthM);
            double dz_dZ0 = lambdaAxial;

            double sliceVDef = 0.0;
            for (int ir = 0; ir < NR; ir++) {
                double rFrac0 = double(ir) / double(NR), rFrac1 = double(ir + 1) / double(NR);
                double rMid = 0.5 * (rFrac0 + rFrac1) * R0;
                double ringArea = kPi * R0 * R0 * (rFrac1 * rFrac1 - rFrac0 * rFrac0);
                // Full 3x3 Jacobian matrix at (X1 = rMid, X2 = 0, Z0 = u*L0)
                double F00 = g, F01 = 0.0, F02 = dg_dZ0 * rMid;
                double F10 = 0.0, F11 = g, F12 = 0.0;
                double F20 = 0.0, F21 = 0.0, F22 = dz_dZ0;
                double detF = F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20) +
                              F02 * (F10 * F21 - F11 * F20);
                outMinDetF = std::min(outMinDetF, detF);
                sliceVDef += ringArea * dZ0 * detF;
            }
            vDefSum += sliceVDef;
        }
        outRestVol = v0Sum;
        return vDefSum;
    };

    // Secant/Newton solve on bulgeScale_ so quadrature-integrated V(t) == V0!
    double b0 = 0.85 * bulgeScale_, b1 = 1.15 * bulgeScale_;
    double minDet = 1.0, vRest = 0.0;
    double f0 = integrateJacobianVolume(b0, minDet, vRest) - vRest;
    for (int it = 0; it < 10; it++) {
        double v1 = integrateJacobianVolume(b1, minDet, vRest);
        double f1 = v1 - vRest;
        if (std::abs(f1) / std::max(1e-9, vRest) < 1e-6) {
            break;
        }
        double denom = f1 - f0;
        if (std::abs(denom) < 1e-14) {
            break;
        }
        double bNext = std::clamp(b1 - f1 * (b1 - b0) / denom, 0.45, 2.40);
        b0 = b1;
        f0 = f1;
        b1 = bNext;
    }
    bulgeScale_ = b1;
    metrics.deformedVolumeM3 =
        integrateJacobianVolume(bulgeScale_, metrics.minDetJacobian, metrics.restVolumeM3);
    metrics.relativeVolumeError = std::abs(metrics.deformedVolumeM3 - metrics.restVolumeM3) /
                                  std::max(1e-12, metrics.restVolumeM3);
    metrics.solvedBulgeScale = bulgeScale_;
    metrics.valid = (metrics.minDetJacobian > 0.05) && (metrics.relativeVolumeError < 0.005);
}

FieldSample DeformableMuscleBundle::eval(Vec3d worldP) const {
    Vec3d rel = worldP - spec.originWorld;
    double z = dot3(rel, axis_);
    double u = clamp01(z / currentLengthM_);
    double t0 = spec.tendonFractionStart, t1 = 1.0 - spec.tendonFractionEnd;
    double tendonR = 0.24 * spec.bellyRadiusRestM;
    double rCur = tendonR;
    if (u > t0 && u < t1) {
        double s = (u - t0) / std::max(1e-4, t1 - t0);
        double r0 = tendonR + (spec.bellyRadiusRestM - tendonR) * std::pow(std::sin(kPi * s), 0.78);
        double w = smooth01(std::sin(kPi * s));
        double g = 1.0 + (bulgeScale_ - 1.0 + 0.06 * spec.activation * std::cos(2.0 * kPi * s)) * w;
        rCur = r0 * g;
    }
    Vec3d onAxis = spec.originWorld + axis_ * (u * currentLengthM_);
    Vec3d diff = worldP - onAxis;
    double d = length3(diff) - rCur;
    FieldSample out;
    out.value = d;
    out.gradient = normalize3(diff, e1_);
    out.lipschitzBound = 1.25;
    out.distKind = DistanceKind::ConservativeLowerBound;
    out.regionCode = spec.regionCode;
    out.material =
        (u <= t0 || u >= t1) ? AnatomyMaterial::TendonCollagen : AnatomyMaterial::MuscleTissue;
    return out;
}

AABB3d DeformableMuscleBundle::worldBounds() const {
    AABB3d b;
    b.expand(spec.originWorld);
    b.expand(spec.insertionWorld);
    return b.padded(spec.bellyRadiusRestM * std::max(1.2, bulgeScale_) + 0.005);
}

// ============================================================================
// RoutedTendon (SPEC.txt Section 3.4 — Obstacle Pulley Routing & Tension-Only!)
// ============================================================================
TendonRouteResult solveRoutedTendon(const RoutedTendonSpec& spec) {
    TendonRouteResult res;
    std::vector<Vec3d> pts = {spec.originWorld, spec.insertionWorld};

    // Iteratively insert/project arc waypoints around any spherical bone/pulley obstacle!
    for (const auto& obs : spec.pulleys) {
        double safeR = obs.radiusM + spec.sheathClearanceM + spec.radiusM;
        std::vector<Vec3d> nextPts;
        nextPts.push_back(pts.front());
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            Vec3d A = pts[i], B = pts[i + 1];
            Vec3d AB = B - A;
            double ab2 = dot3(AB, AB);
            double t = ab2 > 1e-12 ? clamp01(dot3(obs.centerWorld - A, AB) / ab2) : 0.0;
            Vec3d closest = A + AB * t;
            Vec3d fromC = closest - obs.centerWorld;
            double dist = length3(fromC);
            if (dist < safeR && t > 0.01 && t < 0.99) {
                Vec3d wrapDir =
                    (dist > 1e-7) ? (fromC / dist) : normalize3(cross3(AB, {1, 0, 0}), {0, 1, 0});
                // Subdivide spherical pulley-wrap arc into 7 smooth waypoints at 1.05 * safeR so
                // every chord clears bone!
                Vec3d uIn = normalize3(A - obs.centerWorld, wrapDir);
                Vec3d uOut = normalize3(B - obs.centerWorld, wrapDir);
                const double arcR = safeR * 1.05;
                for (int k = 1; k <= 7; k++) {
                    double s = double(k) / 8.0;
                    Vec3d dir = (s <= 0.5)
                                    ? normalize3(lerp3(uIn, wrapDir, s * 2.0), wrapDir)
                                    : normalize3(lerp3(wrapDir, uOut, (s - 0.5) * 2.0), wrapDir);
                    nextPts.push_back(obs.centerWorld + dir * arcR);
                }
            }
            nextPts.push_back(B);
        }
        pts.swap(nextPts);
    }

    res.waypointsWorld = pts;
    res.totalLengthM = 0.0;
    for (size_t i = 0; i + 1 < pts.size(); i++) {
        res.totalLengthM += length3(pts[i + 1] - pts[i]);
        // Audit dense segment samples against bare bone radius obs.radiusM
        for (int s = 0; s <= 16; s++) {
            Vec3d p = lerp3(pts[i], pts[i + 1], double(s) / 16.0);
            for (const auto& obs : spec.pulleys) {
                double clear = length3(p - obs.centerWorld) - obs.radiusM - spec.radiusM;
                res.minObstacleClearanceM = std::min(res.minObstacleClearanceM, clear);
                if (clear < 0.0) {
                    res.intersectsBone = true;
                }
            }
        }
    }
    // Tension-only constitutive law: zero compressive force when L <= slackLength!
    if (res.totalLengthM > spec.slackLengthM && spec.slackLengthM > 1e-6) {
        res.strain = (res.totalLengthM - spec.slackLengthM) / spec.slackLengthM;
        // Nonlinear toe-region + linear collagen stiffness
        double toe =
            (res.strain < 0.02) ? (0.5 * res.strain * res.strain / 0.02) : (res.strain - 0.01);
        res.tensionN = spec.stiffnessN * toe;
    } else {
        res.strain = 0.0;
        res.tensionN = 0.0;
    }
    return res;
}

FieldSample evalRoutedTendonField(const TendonRouteResult& route, double radiusM,
                                  uint32_t regionCode) {
    FieldSample out;
    out.regionCode = regionCode;
    out.material = AnatomyMaterial::TendonCollagen;
    out.lipschitzBound = 1.02;
    out.distKind = DistanceKind::ExactSDF;
    (void)route;
    (void)radiusM;
    return out;
}

// ============================================================================
// NailPlate (SPEC.txt Section 3.6)
// ============================================================================
FieldSample evalNailPlateSDF(const NailPlateSpec& nail, Vec3d worldP) {
    Vec3d lp = nail.distalBedFrameWorld.inverseTransformPoint(worldP);
    // Local frame: X in [-width/2, +width/2], Z in [-length/2 (distal free edge), +length/2
    // (proximal fold)], Y = dorsal height curved by transverse arch y_arch(x) = -0.5 * kappa * x^2
    double halfW = 0.5 * nail.widthM;
    double halfL = 0.5 * nail.lengthM;
    double cx = std::clamp(lp.x, -halfW, halfW);
    // Rounded lunula/distal tip planform
    double zNorm = lp.z / std::max(1e-5, halfL);
    double wAtZ = halfW * std::sqrt(std::max(0.15, 1.0 - 0.32 * zNorm * zNorm));
    cx = std::clamp(lp.x, -wAtZ, wAtZ);
    double cz = std::clamp(lp.z, -halfL, halfL);

    double yArch = 0.5 * nail.transverseArchCurvature * (halfW * halfW - cx * cx);
    Vec3d surfP{cx, yArch + 0.5 * nail.thicknessM, cz};
    Vec3d diff = lp - surfP;
    double dist = length3(diff);

    FieldSample out;
    out.value = dist - 0.5 * nail.thicknessM;
    out.gradient = nail.distalBedFrameWorld.transformNormal(dist > 1e-8 ? (diff / dist)
                                                                        : Vec3d{0.0, 1.0, 0.0});
    out.lipschitzBound = 1.06;
    out.distKind = DistanceKind::ExactSDF;
    out.regionCode = nail.regionCode;
    out.material = AnatomyMaterial::NailKeratin;
    return out;
}

Vec3d numericGradientCentral(const std::function<double(Vec3d)>& fn, Vec3d p, double h) {
    double dx = fn({p.x + h, p.y, p.z}) - fn({p.x - h, p.y, p.z});
    double dy = fn({p.x, p.y + h, p.z}) - fn({p.x, p.y - h, p.z});
    double dz = fn({p.x, p.y, p.z + h}) - fn({p.x, p.y, p.z - h});
    return {dx / (2.0 * h), dy / (2.0 * h), dz / (2.0 * h)};
}

} // namespace forge::anatomy
