#include "forge/MotionPhysics.hpp"
#include "RigMath.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace forge {
using namespace rigmath;
namespace {
struct Point2 {
    double x, z;
};
std::vector<Point2> convexHull(std::vector<Point2> pts) {
    std::sort(pts.begin(), pts.end(),
              [](Point2 a, Point2 b) { return a.x < b.x || (a.x == b.x && a.z < b.z); });
    pts.erase(std::unique(pts.begin(), pts.end(),
                          [](Point2 a, Point2 b) { return a.x == b.x && a.z == b.z; }),
              pts.end());
    if (pts.size() < 3)
        return pts;
    auto turn = [](Point2 o, Point2 a, Point2 b) {
        return (a.x - o.x) * (b.z - o.z) - (a.z - o.z) * (b.x - o.x);
    };
    std::vector<Point2> hull(pts.size() * 2);
    size_t k = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        while (k >= 2 && turn(hull[k - 2], hull[k - 1], pts[i]) <= 0)
            --k;
        hull[k++] = pts[i];
    }
    for (size_t i = pts.size() - 1, lower = k + 1; i-- > 0;) {
        while (k >= lower && turn(hull[k - 2], hull[k - 1], pts[i]) <= 0)
            --k;
        hull[k++] = pts[i];
    }
    hull.resize(k - 1);
    return hull;
}
// Zero inside the hull, otherwise the distance to it.
double distanceOutside(const std::vector<Point2>& hull, Point2 p) {
    if (hull.empty())
        return std::numeric_limits<double>::infinity();
    auto segment = [&](Point2 a, Point2 b) {
        double dx = b.x - a.x, dz = b.z - a.z, l2 = dx * dx + dz * dz;
        double t = l2 > 1e-18 ? std::clamp(((p.x - a.x) * dx + (p.z - a.z) * dz) / l2, 0.0, 1.0) : 0;
        return std::hypot(p.x - (a.x + dx * t), p.z - (a.z + dz * t));
    };
    if (hull.size() == 1)
        return std::hypot(p.x - hull[0].x, p.z - hull[0].z);
    if (hull.size() == 2)
        return segment(hull[0], hull[1]);
    bool inside = true;
    double best = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < hull.size(); ++i) {
        Point2 a = hull[i], b = hull[(i + 1) % hull.size()];
        if ((b.x - a.x) * (p.z - a.z) - (b.z - a.z) * (p.x - a.x) < 0)
            inside = false;
        best = std::min(best, segment(a, b));
    }
    return inside ? 0.0 : best;
}

struct MassBody {
    size_t joint{};
    double mass{};
    Vec3 center{};  // bind space
    Mat3 inertia{}; // bind axes, about center
};

struct MassModel {
    std::vector<MassBody> bodies;
    std::vector<uint32_t> dominantJoint; // per vertex
    double height{};
};

MassModel buildMassModel(const RiggedModel& rig) {
    const size_t nj = rig.joints.size(), nv = rig.mesh.positions.size();
    if (nj == 0 || nv == 0 || rig.skinJoints.size() != nv || rig.skinWeights.size() != nv)
        throw std::invalid_argument("motion physics requires a skinned rig");
    MassModel model;
    double minY = std::numeric_limits<double>::infinity(), maxY = -minY;
    for (const auto& p : rig.mesh.positions) {
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    model.height = std::max(1e-3, maxY - minY);

    std::vector<Vec3> origin(nj);
    for (size_t j = 0; j < nj; ++j)
        origin[j] = bindOrigin(rig.joints[j].inverseBindMatrix);
    // Each joint's bone runs to the mean of its children; a leaf continues its parent's bone.
    std::vector<Vec3> tip(nj), childSum(nj);
    std::vector<int> childCount(nj);
    for (size_t j = 0; j < nj; ++j) {
        int p = rig.joints[j].parent;
        if (p >= 0 && size_t(p) < nj) {
            childSum[size_t(p)] = childSum[size_t(p)] + origin[j];
            ++childCount[size_t(p)];
        }
    }
    for (size_t j = 0; j < nj; ++j) {
        int p = rig.joints[j].parent;
        if (childCount[j])
            tip[j] = childSum[j] * (1.0 / childCount[j]);
        else if (p >= 0 && size_t(p) < nj)
            tip[j] = origin[j] + (origin[j] - origin[size_t(p)]) * 0.5;
        else
            tip[j] = origin[j];
    }

    std::vector<double> area(nv);
    const auto& tri = rig.mesh.triangles;
    for (size_t i = 0; i + 2 < tri.size(); i += 3) {
        if (tri[i] >= nv || tri[i + 1] >= nv || tri[i + 2] >= nv)
            throw std::invalid_argument("motion physics found a triangle index out of range");
        Vec3 a = rig.mesh.positions[tri[i]], b = rig.mesh.positions[tri[i + 1]],
             c = rig.mesh.positions[tri[i + 2]];
        double third = length(cross(b - a, c - a)) / 6.0;
        area[tri[i]] += third;
        area[tri[i + 1]] += third;
        area[tri[i + 2]] += third;
    }

    // A limb is close to a cylinder around its bone: volume = lateral area * radius / 2.
    model.dominantJoint.resize(nv);
    std::vector<double> vertexMass(nv), mass(nj);
    std::vector<Vec3> first(nj);
    const double minRadius = model.height * 1e-3;
    for (size_t v = 0; v < nv; ++v) {
        size_t best = 0;
        for (size_t k = 1; k < 4; ++k)
            if (rig.skinWeights[v][k] > rig.skinWeights[v][best])
                best = k;
        size_t dj = std::min<size_t>(rig.skinJoints[v][best], nj - 1);
        model.dominantJoint[v] = uint32_t(dj);
        double radius =
            std::max(minRadius, distanceToSegment(rig.mesh.positions[v], origin[dj], tip[dj]));
        vertexMass[v] = std::max(area[v], 1e-12) * radius * 0.5;
        double wsum = 0;
        for (size_t k = 0; k < 4; ++k)
            if (rig.skinWeights[v][k] > 0 && rig.skinJoints[v][k] < nj)
                wsum += rig.skinWeights[v][k];
        if (!(wsum > 1e-9))
            continue;
        for (size_t k = 0; k < 4; ++k) {
            if (!(rig.skinWeights[v][k] > 0) || rig.skinJoints[v][k] >= nj)
                continue;
            double m = vertexMass[v] * rig.skinWeights[v][k] / wsum;
            mass[rig.skinJoints[v][k]] += m;
            first[rig.skinJoints[v][k]] = first[rig.skinJoints[v][k]] + rig.mesh.positions[v] * m;
        }
    }
    double total = std::accumulate(mass.begin(), mass.end(), 0.0);
    if (!(total > 0) || !std::isfinite(total))
        throw std::invalid_argument("motion physics could not weigh the skinned mesh");
    std::vector<int> bodyOf(nj, -1);
    for (size_t j = 0; j < nj; ++j) {
        if (mass[j] / total < 1e-9)
            continue;
        bodyOf[j] = int(model.bodies.size());
        model.bodies.push_back({j, mass[j] / total, first[j] * (1.0 / mass[j]), {}});
    }
    for (size_t v = 0; v < nv; ++v) {
        double wsum = 0;
        for (size_t k = 0; k < 4; ++k)
            if (rig.skinWeights[v][k] > 0 && rig.skinJoints[v][k] < nj)
                wsum += rig.skinWeights[v][k];
        if (!(wsum > 1e-9))
            continue;
        for (size_t k = 0; k < 4; ++k) {
            if (!(rig.skinWeights[v][k] > 0) || rig.skinJoints[v][k] >= nj)
                continue;
            int b = bodyOf[rig.skinJoints[v][k]];
            if (b < 0)
                continue;
            auto& body = model.bodies[size_t(b)];
            addPointInertia(body.inertia, rig.mesh.positions[v] - body.center,
                            vertexMass[v] * rig.skinWeights[v][k] / wsum / total);
        }
    }
    return model;
}

struct FrameState {
    double time{};
    Vec3 com{}, momentum{}; // angular momentum about com
    Mat3 inertia{};         // about com
    Vec3 acceleration{};
    bool accelerationKnown{false};
    bool supported{false};
    std::vector<Point2> support;
    std::vector<uint8_t> contactJoint; // joint whose skin touches the floor
    double slip{};
    double minY{};
};

struct Analysis {
    std::vector<FrameState> frames;
    double floorY{};
};

Analysis analyze(const RiggedModel& rig, const MassModel& model, const RigAnimationClip& clip,
                 const MotionPhysicsOptions& options, double floorY, double* lowestOut = nullptr) {
    const size_t nf = clip.frames.size(), nj = rig.joints.size(), nv = rig.mesh.positions.size();
    const size_t nb = model.bodies.size();
    const double tolerance = options.contactHeightFraction * model.height;
    Analysis out;
    out.floorY = floorY;
    out.frames.resize(nf);
    std::vector<std::vector<Vec3>> bodyPos(nf, std::vector<Vec3>(nb));
    std::vector<std::vector<Rot>> bodyRot(nf, std::vector<Rot>(nb));
    std::vector<Vec3> previous, current(nv);
    std::vector<uint32_t> previousTouch, touch;
    double lowest = std::numeric_limits<double>::infinity();

    for (size_t f = 0; f < nf; ++f) {
        const auto& frame = clip.frames[f];
        auto& state = out.frames[f];
        state.time = frame.timeSeconds;
        auto world = computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation);
        std::vector<Mat4> skin(nj);
        for (size_t j = 0; j < nj; ++j)
            skin[j] = matMul(world[j], rig.joints[j].inverseBindMatrix);
        for (size_t b = 0; b < nb; ++b) {
            const auto& body = model.bodies[b];
            bodyPos[f][b] = transformPoint(skin[body.joint], body.center);
            bodyRot[f][b] = fromQuat(rotationFromRigMatrix(skin[body.joint].data()));
            state.com = state.com + bodyPos[f][b] * body.mass;
        }
        state.minY = std::numeric_limits<double>::infinity();
        touch.clear();
        state.contactJoint.assign(nj, 0);
        std::vector<Point2> contactPoints;
        for (size_t v = 0; v < nv; ++v) {
            Vec3 sum{};
            double wsum = 0;
            for (size_t k = 0; k < 4; ++k) {
                float w = rig.skinWeights[v][k];
                if (w > 0 && rig.skinJoints[v][k] < nj) {
                    sum = sum + transformPoint(skin[rig.skinJoints[v][k]], rig.mesh.positions[v]) * w;
                    wsum += w;
                }
            }
            current[v] = wsum > 1e-6 ? sum * (1.0 / wsum) : rig.mesh.positions[v];
            state.minY = std::min(state.minY, current[v].y);
            if (current[v].y <= floorY + tolerance) {
                touch.push_back(uint32_t(v));
                contactPoints.push_back({current[v].x, current[v].z});
                state.contactJoint[model.dominantJoint[v]] = 1;
            }
        }
        lowest = std::min(lowest, state.minY);
        state.supported = !touch.empty();
        state.support = convexHull(std::move(contactPoints));
        if (f > 0 && !previousTouch.empty() && !touch.empty()) {
            // Movement along the floor of skin that stays in contact.
            double sum = 0;
            size_t count = 0, i = 0;
            for (uint32_t v : previousTouch) {
                while (i < touch.size() && touch[i] < v)
                    ++i;
                if (i < touch.size() && touch[i] == v) {
                    sum += std::hypot(current[v].x - previous[v].x, current[v].z - previous[v].z);
                    ++count;
                }
            }
            state.slip = count ? sum / double(count) : 0.0;
        }
        previous = current;
        previousTouch = touch;
    }
    if (lowestOut)
        *lowestOut = lowest;

    // A closed loop repeats its first pose in its last frame.
    const bool loop = options.loop && nf >= 3;
    auto neighbours = [&](size_t f, size_t& a, size_t& b, double& ta, double& tb) {
        double duration = out.frames[nf - 1].time - out.frames[0].time;
        if (f > 0) {
            a = f - 1;
            ta = out.frames[a].time;
        } else if (loop) {
            a = nf - 2;
            ta = out.frames[a].time - duration;
        } else {
            a = f;
            ta = out.frames[f].time;
        }
        if (f + 1 < nf) {
            b = f + 1;
            tb = out.frames[b].time;
        } else if (loop) {
            b = 1;
            tb = out.frames[b].time + duration;
        } else {
            b = f;
            tb = out.frames[f].time;
        }
    };
    for (size_t f = 0; f < nf; ++f) {
        auto& state = out.frames[f];
        size_t a, b;
        double ta, tb;
        neighbours(f, a, b, ta, tb);
        double dt = tb - ta;
        Vec3 comVelocity = dt > 1e-9 ? (out.frames[b].com - out.frames[a].com) * (1.0 / dt) : Vec3{};
        for (size_t i = 0; i < nb; ++i) {
            const auto& body = model.bodies[i];
            Vec3 r = bodyPos[f][i] - state.com;
            Mat3 inertia = rotated(body.inertia, bodyRot[f][i]);
            for (size_t k = 0; k < 9; ++k)
                state.inertia.m[k] += inertia.m[k];
            addPointInertia(state.inertia, r, body.mass);
            if (dt > 1e-9) {
                Vec3 velocity = (bodyPos[b][i] - bodyPos[a][i]) * (1.0 / dt);
                Vec3 omega = toRotVec(bodyRot[b][i] * conj(bodyRot[a][i])) * (1.0 / dt);
                state.momentum =
                    state.momentum + cross(r, velocity - comVelocity) * body.mass + mul(inertia, omega);
            }
        }
        double h1 = state.time - ta, h2 = tb - state.time;
        if (a != f && b != f && h1 > 1e-9 && h2 > 1e-9) {
            state.acceleration = ((out.frames[b].com - state.com) * (1.0 / h2) -
                                  (state.com - out.frames[a].com) * (1.0 / h1)) *
                                 (2.0 / (h1 + h2));
            state.accelerationKnown = true;
        }
    }
    return out;
}

struct Interval {
    size_t takeoff, landing;
};

std::vector<Interval> ballisticIntervals(const Analysis& analysis, size_t& unanchored) {
    std::vector<Interval> out;
    const auto& frames = analysis.frames;
    unanchored = 0;
    for (size_t f = 0; f < frames.size();) {
        if (frames[f].supported) {
            ++f;
            continue;
        }
        size_t end = f;
        while (end + 1 < frames.size() && !frames[end + 1].supported)
            ++end;
        if (f > 0 && end + 1 < frames.size())
            out.push_back({f - 1, end + 1});
        else
            unanchored += end - f + 1;
        f = end + 1;
    }
    return out;
}

Vec3 arcPoint(const Analysis& a, Interval iv, double gravity, size_t frame) {
    const auto& f0 = a.frames[iv.takeoff];
    const auto& f1 = a.frames[iv.landing];
    double span = f1.time - f0.time, tau = a.frames[frame].time - f0.time;
    Vec3 g{0, -gravity, 0};
    Vec3 velocity = (f1.com - f0.com) * (1.0 / span) - g * (0.5 * span);
    return f0.com + velocity * tau + g * (0.5 * tau * tau);
}

double comDeviation(const Analysis& a, Interval iv, double gravity) {
    double worst = 0;
    for (size_t f = iv.takeoff + 1; f < iv.landing; ++f)
        worst = std::max(worst, length(a.frames[f].com - arcPoint(a, iv, gravity, f)));
    return worst;
}

Vec3 meanSpin(const Analysis& a, Interval iv) {
    Vec3 sum{};
    for (size_t f = iv.takeoff + 1; f < iv.landing; ++f)
        sum = sum + a.frames[f].momentum;
    return sum * (1.0 / double(iv.landing - iv.takeoff - 1));
}

// Largest departure from the mean spin while airborne, as a percentage of that spin.
// The floor on the denominator is a slow whole-body turn (total mass is one).
double spinVariation(const Analysis& a, Interval iv, double height) {
    Vec3 mean = meanSpin(a, iv);
    double worst = 0;
    for (size_t f = iv.takeoff + 1; f < iv.landing; ++f)
        worst = std::max(worst, length(a.frames[f].momentum - mean));
    return 100.0 * worst / std::max(length(mean), 0.02 * height * height);
}

// Gravity that best explains the authored height of the centre of mass.
double impliedGravity(const Analysis& a, Interval iv) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, y0 = 0, y1 = 0, y2 = 0;
    double t0 = a.frames[iv.takeoff].time;
    for (size_t f = iv.takeoff; f <= iv.landing; ++f) {
        double t = a.frames[f].time - t0, y = a.frames[f].com.y;
        s0 += 1;
        s1 += t;
        s2 += t * t;
        s3 += t * t * t;
        s4 += t * t * t * t;
        y0 += y;
        y1 += y * t;
        y2 += y * t * t;
    }
    Vec3 coefficients;
    if (!solve({{s0, s1, s2, s1, s2, s3, s2, s3, s4}}, {y0, y1, y2}, coefficients))
        return 0.0;
    return -2.0 * coefficients.z;
}

// Whole-body rotations about the centre of mass that hold the airborne spin constant.
// One pass integrates from takeoff and one back from landing; blending them leaves
// both contact poses untouched.
std::vector<Rot> spinCorrection(const Analysis& a, Interval iv, double maxDegrees,
                                double& appliedDegrees) {
    const size_t count = iv.landing - iv.takeoff + 1;
    std::vector<Rot> forward(count), backward(count), blended(count);
    Vec3 target = meanSpin(a, iv);
    auto rate = [&](size_t frame, Rot q) {
        frame = std::clamp(frame, iv.takeoff + 1, iv.landing - 1);
        const auto& state = a.frames[frame];
        Vec3 w{};
        if (!solve(rotated(state.inertia, q), target - rotate(q, state.momentum), w))
            return Vec3{};
        return w;
    };
    for (size_t i = 0; i + 1 < count; ++i) {
        double dt = a.frames[iv.takeoff + i + 1].time - a.frames[iv.takeoff + i].time;
        Vec3 w0 = rate(iv.takeoff + i, forward[i]);
        Rot predicted = fromRotVec(w0 * dt) * forward[i];
        Vec3 w1 = rate(iv.takeoff + i + 1, predicted);
        forward[i + 1] = normalized(fromRotVec((w0 + w1) * (0.5 * dt)) * forward[i]);
    }
    for (size_t i = count - 1; i > 0; --i) {
        double dt = a.frames[iv.takeoff + i].time - a.frames[iv.takeoff + i - 1].time;
        Vec3 w0 = rate(iv.takeoff + i, backward[i]);
        Rot predicted = fromRotVec(w0 * -dt) * backward[i];
        Vec3 w1 = rate(iv.takeoff + i - 1, predicted);
        backward[i - 1] = normalized(fromRotVec((w0 + w1) * (-0.5 * dt)) * backward[i]);
    }
    double span = a.frames[iv.landing].time - a.frames[iv.takeoff].time, worst = 0;
    for (size_t i = 0; i < count; ++i) {
        double u = (a.frames[iv.takeoff + i].time - a.frames[iv.takeoff].time) / span;
        blended[i] = slerp(forward[i], backward[i], smoothstep(u));
        worst = std::max(worst, length(toRotVec(blended[i])));
    }
    double limit = maxDegrees * kPi / 180.0;
    if (worst > limit && worst > 0)
        for (auto& q : blended)
            q = fromRotVec(toRotVec(q) * (limit / worst));
    appliedDegrees = std::min(worst, limit) * 180.0 / kPi;
    return blended;
}

struct Spring {
    double omega, stiffness, damping;
};
// Light, quick trailing at low amounts; slow and underdamped at one.
Spring followThroughSpring(double amount) {
    const double frequency = 12.0 + (2.0 - 12.0) * amount; // Hz
    const double omega = 2.0 * kPi * frequency;
    return {omega, omega * omega, 2.0 * (1.0 + (0.45 - 1.0) * amount) * omega};
}

std::vector<size_t> parentsFirst(const RiggedModel& rig) {
    std::vector<size_t> order;
    std::vector<uint8_t> done(rig.joints.size());
    auto visit = [&](auto& self, size_t j) -> void {
        if (done[j])
            return;
        done[j] = 1; // computeRigWorldMatrices has already rejected cycles
        int p = rig.joints[j].parent;
        if (p >= 0)
            self(self, size_t(p));
        order.push_back(j);
    };
    for (size_t j = 0; j < rig.joints.size(); ++j)
        visit(visit, j);
    return order;
}

// Joints trail their authored world rotation on a damped spring and swing against the
// acceleration of their pivot. Limbs that carry weight follow the authored pose exactly.
double applyFollowThrough(const RiggedModel& rig, const MassModel& model,
                          const Analysis& contacts, RigAnimationClip& clip,
                          const MotionPhysicsOptions& options) {
    const size_t nf = clip.frames.size(), nj = rig.joints.size();
    const double amount = std::clamp(options.followThrough, 0.0, 1.0);
    const auto order = parentsFirst(rig);
    const bool loop = options.loop && nf >= 3;

    std::vector<uint8_t> eligible(nj, 1);
    if (!options.followThroughFrom.empty()) {
        int from = -1;
        for (size_t j = 0; j < nj; ++j)
            if (rig.joints[j].name == options.followThroughFrom)
                from = int(j);
        if (from < 0)
            throw std::invalid_argument("follow-through joint '" + options.followThroughFrom +
                                        "' is not in the rig");
        std::fill(eligible.begin(), eligible.end(), 0);
        for (size_t j : order) {
            int p = rig.joints[j].parent;
            eligible[j] = int(j) == from || (p >= 0 && eligible[size_t(p)]);
        }
    }
    for (size_t j = 0; j < nj; ++j)
        if (rig.joints[j].parent < 0)
            eligible[j] = 0;

    // Weight per joint and frame: zero while the joint supports a contact, easing in and
    // out over a few frames, and zero at both ends of a clip that does not loop.
    std::vector<std::vector<double>> weight(nf, std::vector<double>(nj, 1.0));
    for (size_t f = 0; f < nf; ++f) {
        for (size_t j = 0; j < nj; ++j) {
            if (!contacts.frames[f].contactJoint[j])
                continue;
            for (int k = int(j); k >= 0; k = rig.joints[size_t(k)].parent)
                weight[f][size_t(k)] = 0.0;
        }
        if (!loop && (f == 0 || f + 1 == nf))
            std::fill(weight[f].begin(), weight[f].end(), 0.0);
    }
    const double step = 1.0 / double(std::max(1, options.contactBlendFrames) + 1);
    for (size_t j = 0; j < nj; ++j) {
        for (int pass = 0; pass < (loop ? 2 : 1); ++pass) {
            for (size_t f = 1; f < nf; ++f)
                weight[f][j] = std::min(weight[f][j], weight[f - 1][j] + step);
            if (loop)
                weight[0][j] = std::min(weight[0][j], weight[nf - 1][j]);
            for (size_t f = nf - 1; f-- > 0;)
                weight[f][j] = std::min(weight[f][j], weight[f + 1][j] + step);
            if (loop)
                weight[nf - 1][j] = std::min(weight[nf - 1][j], weight[0][j]);
        }
    }

    // Authored world poses.
    std::vector<std::vector<Vec3>> position(nf, std::vector<Vec3>(nj));
    std::vector<std::vector<Rot>> local(nf, std::vector<Rot>(nj));
    for (size_t f = 0; f < nf; ++f) {
        auto world = computeRigWorldMatrices(rig, clip.frames[f].localRotations,
                                             clip.frames[f].rootTranslation);
        for (size_t j = 0; j < nj; ++j) {
            position[f][j] = {world[j][12], world[j][13], world[j][14]};
            local[f][j] = fromQuat(clip.frames[f].localRotations[j]);
        }
    }
    std::vector<int> firstChild(nj, -1);
    for (size_t j = 0; j < nj; ++j) {
        int p = rig.joints[j].parent;
        if (p >= 0 && firstChild[size_t(p)] < 0)
            firstChild[size_t(p)] = int(j);
    }

    const Spring spring = followThroughSpring(amount);
    const double omega0 = spring.omega, stiffness = spring.stiffness, damping = spring.damping;
    const double maxLag = 30.0 * amount * kPi / 180.0;
    const double maxAcceleration = 3.0 * options.gravity;

    std::vector<Rot> state(nj), actual(nj);
    std::vector<Vec3> velocity(nj);
    double worst = 0;
    auto target = [&](size_t f, size_t j) {
        int p = rig.joints[j].parent;
        return p >= 0 ? normalized(actual[size_t(p)] * local[f][j]) : local[f][j];
    };
    for (size_t j : order) {
        actual[j] = target(0, j);
        state[j] = actual[j];
    }
    for (int pass = 0; pass < (loop ? 2 : 1); ++pass) {
        const bool write = pass == (loop ? 1 : 0);
        for (size_t f = 1; f < nf; ++f) {
            double dt = clip.frames[f].timeSeconds - clip.frames[f - 1].timeSeconds;
            if (!(dt > 1e-9))
                continue;
            int substeps = std::max(1, int(std::ceil(dt * omega0 / 0.5)));
            double h = dt / substeps;
            size_t before = f - 1, after = f + 1 < nf ? f + 1 : (loop ? 1 : f);
            for (size_t j : order) {
                Rot goal = target(f, j);
                if (!eligible[j]) {
                    actual[j] = goal;
                    state[j] = goal;
                    velocity[j] = {};
                    continue;
                }
                Vec3 swing{};
                if (firstChild[j] >= 0 && after != f) {
                    double h1 = dt, h2 = loop && f + 1 == nf
                                             ? clip.frames[1].timeSeconds - clip.frames[0].timeSeconds
                                             : clip.frames[after].timeSeconds -
                                                   clip.frames[f].timeSeconds;
                    Vec3 acceleration = ((position[after][j] - position[f][j]) * (1.0 / h2) -
                                         (position[f][j] - position[before][j]) * (1.0 / h1)) *
                                        (2.0 / (h1 + h2));
                    double magnitude = length(acceleration);
                    if (magnitude > maxAcceleration)
                        acceleration = acceleration * (maxAcceleration / magnitude);
                    Vec3 bone = position[f][size_t(firstChild[j])] - position[f][j];
                    double boneLength = std::max(length(bone), 0.05 * model.height);
                    if (length(bone) > 1e-9)
                        swing = cross(bone * (1.0 / length(bone)), acceleration * -1.0) *
                                (0.375 * amount / boneLength);
                }
                for (int s = 0; s < substeps; ++s) {
                    Vec3 error = toRotVec(goal * conj(state[j]));
                    velocity[j] =
                        velocity[j] + (error * stiffness - velocity[j] * damping + swing) * h;
                    state[j] = normalized(fromRotVec(velocity[j] * h) * state[j]);
                }
                Vec3 lag = toRotVec(state[j] * conj(goal));
                double lagAngle = length(lag);
                if (lagAngle > maxLag && lagAngle > 0)
                    state[j] = normalized(fromRotVec(lag * (maxLag / lagAngle)) * goal);
                double w = smoothstep(weight[f][j]);
                actual[j] = slerp(goal, state[j], w);
                if (w < 1.0) {
                    state[j] = actual[j];
                    velocity[j] = velocity[j] * w;
                }
                if (write)
                    worst = std::max(worst, length(toRotVec(actual[j] * conj(goal))));
            }
            if (!write)
                continue;
            for (size_t j : order) {
                int p = rig.joints[j].parent;
                if (p < 0)
                    continue;
                Rot q = normalized(conj(actual[size_t(p)]) * actual[j]);
                const auto& authored = clip.frames[f].localRotations[j];
                if (q.x * authored[0] + q.y * authored[1] + q.z * authored[2] + q.w * authored[3] < 0)
                    q = {-q.x, -q.y, -q.z, -q.w};
                clip.frames[f].localRotations[j] = toQuat(q);
            }
        }
    }
    if (loop)
        clip.frames[0].localRotations = clip.frames[nf - 1].localRotations;
    return worst * 180.0 / kPi;
}
} // namespace

MotionPhysicsResult applyMotionPhysics(const RiggedModel& rig, const RigAnimationClip& input,
                                       const MotionPhysicsOptions& options) {
    if (input.frames.size() < 2)
        throw std::invalid_argument("motion physics requires a clip with at least two frames");
    if (!std::isfinite(options.gravity) || options.gravity <= 0)
        throw std::invalid_argument("motion physics gravity must be positive");
    if (!std::isfinite(options.contactHeightFraction) || options.contactHeightFraction <= 0 ||
        options.contactHeightFraction > 0.5)
        throw std::invalid_argument("contact height must be between 0 and half the character");
    if (!std::isfinite(options.followThrough) || options.followThrough < 0 ||
        options.followThrough > 1)
        throw std::invalid_argument("follow_through must be between 0 and 1");
    for (size_t f = 0; f < input.frames.size(); ++f) {
        const auto& frame = input.frames[f];
        if (frame.localRotations.size() != rig.joints.size())
            throw std::invalid_argument("motion physics clip does not match the rig's joints");
        if (!finite(frame.rootTranslation) || !std::isfinite(frame.timeSeconds) ||
            (f > 0 && !(frame.timeSeconds > input.frames[f - 1].timeSeconds)))
            throw std::invalid_argument("motion physics clip needs finite, increasing frame times");
    }

    const MassModel model = buildMassModel(rig);
    const size_t root = rigMotionRoot(rig);
    size_t roots = 0;
    for (const auto& joint : rig.joints)
        roots += joint.parent < 0;

    MotionPhysicsReport report;
    report.frames = input.frames.size();
    report.massBodies = model.bodies.size();
    report.characterHeightM = model.height;

    RigAnimationClip clip = input;
    // A clip authored above the requested floor rests on its own lowest point.
    double lowest = 0;
    double floorY = options.floorY;
    Analysis analysis = analyze(rig, model, clip, options, floorY, &lowest);
    if (lowest > floorY + options.contactHeightFraction * model.height) {
        floorY = lowest;
        analysis = analyze(rig, model, clip, options, floorY);
    }
    report.floorY = floorY;

    if (options.followThrough > 0) {
        report.maxFollowThroughDeg = applyFollowThrough(rig, model, analysis, clip, options);
        analysis = analyze(rig, model, clip, options, floorY);
    }

    size_t unanchored = 0;
    const auto intervals = ballisticIntervals(analysis, unanchored);
    report.unanchoredAirborneFrames = unanchored;
    for (const auto& iv : intervals) {
        BallisticInterval b;
        b.takeoffFrame = iv.takeoff;
        b.landingFrame = iv.landing;
        b.airTimeSeconds = analysis.frames[iv.landing].time - analysis.frames[iv.takeoff].time;
        b.impliedGravity = impliedGravity(analysis, iv);
        b.comDeviationBeforeM = b.comDeviationAfterM = comDeviation(analysis, iv, options.gravity);
        b.spinVariationBeforePct = b.spinVariationAfterPct =
            spinVariation(analysis, iv, model.height);
        // Height the gravity arc reaches above takeoff.
        double span = b.airTimeSeconds;
        double vy = (analysis.frames[iv.landing].com.y - analysis.frames[iv.takeoff].com.y) / span +
                    0.5 * options.gravity * span;
        b.apexRiseM = vy > 0 ? vy * vy / (2.0 * options.gravity) : 0.0;
        report.intervals.push_back(b);
    }

    const bool correct = (options.correctBallistic || options.correctRotation) && !intervals.empty();
    std::string notes;
    if (correct && roots != 1) {
        notes += "The rig has several root joints, so its airborne frames were measured but not "
                 "corrected. ";
    } else if (correct) {
        if (options.correctRotation) {
            RigAnimationClip turned = clip;
            std::vector<double> applied(intervals.size());
            for (size_t i = 0; i < intervals.size(); ++i) {
                const auto iv = intervals[i];
                auto rotations =
                    spinCorrection(analysis, iv, options.maxRotationCorrectionDeg, applied[i]);
                for (size_t f = iv.takeoff + 1; f < iv.landing; ++f) {
                    Rot q = rotations[f - iv.takeoff];
                    auto& frame = turned.frames[f];
                    Vec3 com = analysis.frames[f].com;
                    frame.rootTranslation = com + rotate(q, frame.rootTranslation - com);
                    frame.localRotations[root] =
                        toQuat(normalized(q * fromQuat(frame.localRotations[root])));
                }
            }
            Analysis after = analyze(rig, model, turned, options, floorY);
            for (size_t i = 0; i < intervals.size(); ++i) {
                const auto iv = intervals[i];
                double variation = spinVariation(after, iv, model.height);
                // Keep a turn only where it brings the spin closer to constant.
                if (variation < report.intervals[i].spinVariationBeforePct) {
                    report.intervals[i].rotationCorrectionDeg = applied[i];
                    report.corrected = report.corrected || applied[i] > 1e-6;
                    for (size_t f = iv.takeoff + 1; f < iv.landing; ++f)
                        clip.frames[f] = turned.frames[f];
                }
            }
            analysis = analyze(rig, model, clip, options, floorY);
        }
        if (options.correctBallistic) {
            for (const auto& iv : intervals)
                for (size_t f = iv.takeoff + 1; f < iv.landing; ++f) {
                    Vec3 shift = arcPoint(analysis, iv, options.gravity, f) - analysis.frames[f].com;
                    if (length(shift) > 1e-9)
                        report.corrected = true;
                    clip.frames[f].rootTranslation = clip.frames[f].rootTranslation + shift;
                }
            analysis = analyze(rig, model, clip, options, floorY);
        }
        for (size_t i = 0; i < intervals.size(); ++i) {
            report.intervals[i].comDeviationAfterM =
                comDeviation(analysis, intervals[i], options.gravity);
            report.intervals[i].spinVariationAfterPct =
                spinVariation(analysis, intervals[i], model.height);
        }
    }

    size_t floaty = 0, heavy = 0;
    for (const auto& b : report.intervals) {
        report.maxComDeviationBeforeM = std::max(report.maxComDeviationBeforeM, b.comDeviationBeforeM);
        report.maxComDeviationM = std::max(report.maxComDeviationM, b.comDeviationAfterM);
        report.maxSpinVariationBeforePct =
            std::max(report.maxSpinVariationBeforePct, b.spinVariationBeforePct);
        report.maxSpinVariationPct = std::max(report.maxSpinVariationPct, b.spinVariationAfterPct);
        floaty += b.impliedGravity < 0.6 * options.gravity;
        heavy += b.impliedGravity > 1.6 * options.gravity;
    }

    const auto& frames = analysis.frames;
    const double balanceLimit = 0.05 * model.height;
    for (size_t f = 0; f < frames.size(); ++f) {
        const auto& state = frames[f];
        report.supportedFrames += state.supported;
        report.airborneFrames += !state.supported;
        if (!state.supported)
            continue;
        if (f > 0 && frames[f - 1].supported)
            report.maxContactSlipM = std::max(report.maxContactSlipM, state.slip);
        bool steady = state.accelerationKnown && (f == 0 || frames[f - 1].supported) &&
                      (f + 1 == frames.size() || frames[f + 1].supported);
        if (!steady)
            continue;
        double lift = state.acceleration.y + options.gravity;
        if (lift < 0.05 * options.gravity) {
            ++report.pulledDownFrames;
            continue;
        }
        double heightAboveFloor = state.com.y - floorY;
        Point2 zmp{state.com.x - heightAboveFloor * state.acceleration.x / lift,
                   state.com.z - heightAboveFloor * state.acceleration.z / lift};
        double outside = distanceOutside(state.support, zmp);
        if (outside > report.maxBalanceErrorM) {
            report.maxBalanceErrorM = outside;
            report.maxBalanceErrorTimeSeconds = state.time;
        }
        report.unbalancedFrames += outside > balanceLimit;
    }

    const bool wantArc = options.correctBallistic && roots == 1;
    report.valid = std::isfinite(report.maxComDeviationM) &&
                   (report.intervals.empty() || !wantArc || report.maxComDeviationM <= 0.01);
    for (const auto& frame : clip.frames)
        report.valid = report.valid && finite(frame.rootTranslation);

    if (report.intervals.empty() && report.airborneFrames == 0)
        notes += "The character stays in contact with the floor for the whole clip. ";
    if (floaty)
        notes += std::to_string(floaty) +
                 " airborne interval(s) were authored as if gravity were under 60% of the "
                 "requested value; at full gravity the same air time rises higher (see "
                 "apex_rise_m). Shorten the air time for a lower jump. ";
    if (heavy)
        notes += std::to_string(heavy) +
                 " airborne interval(s) fall faster than gravity allows; lengthen the air time or "
                 "lower the jump. ";
    if (report.unanchoredAirborneFrames)
        notes += std::to_string(report.unanchoredAirborneFrames) +
                 " airborne frame(s) touch the start or end of the clip and have no takeoff or "
                 "landing to anchor an arc. ";
    if (report.unbalancedFrames)
        notes += std::to_string(report.unbalancedFrames) +
                 " supported frame(s) need a push from outside the contact area (see "
                 "max_balance_error_m); move the centre of mass over the feet or slow the change "
                 "of speed. ";
    if (report.pulledDownFrames)
        notes += std::to_string(report.pulledDownFrames) +
                 " supported frame(s) drop faster than free fall. ";
    if (!report.valid)
        notes += "The centre of mass still leaves its gravity arc by more than 1 cm. ";
    if (notes.empty())
        notes = "Airborne motion follows gravity and keeps its spin.";
    while (!notes.empty() && notes.back() == ' ')
        notes.pop_back();
    report.hint = notes;

    double sample = options.sampleTimeSeconds;
    double start = clip.frames.front().timeSeconds, end = clip.frames.back().timeSeconds;
    if (options.loop && end > start)
        sample = start + std::fmod(std::fmod(sample - start, end - start) + (end - start), end - start);
    size_t best = 0;
    for (size_t f = 1; f < clip.frames.size(); ++f)
        if (std::abs(clip.frames[f].timeSeconds - sample) <
            std::abs(clip.frames[best].timeSeconds - sample))
            best = f;
    Asset posed =
        evaluateRigPose(rig, clip.frames[best].localRotations, clip.frames[best].rootTranslation);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}

std::vector<RigMassBody> rigMassBodies(const RiggedModel& rig) {
    const MassModel model = buildMassModel(rig);
    std::vector<RigMassBody> out;
    std::vector<int> index(rig.joints.size(), -1);
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& body : model.bodies) {
        index[body.joint] = int(out.size());
        out.push_back({body.joint, body.mass, body.center, {inf, inf, inf}, {-inf, -inf, -inf}});
    }
    for (size_t v = 0; v < rig.mesh.positions.size(); ++v) {
        int b = index[model.dominantJoint[v]];
        if (b < 0)
            continue;
        const auto& p = rig.mesh.positions[v];
        auto& body = out[size_t(b)];
        body.boundsMin = {std::min(body.boundsMin.x, p.x), std::min(body.boundsMin.y, p.y),
                          std::min(body.boundsMin.z, p.z)};
        body.boundsMax = {std::max(body.boundsMax.x, p.x), std::max(body.boundsMax.y, p.y),
                          std::max(body.boundsMax.z, p.z)};
    }
    for (auto& body : out)
        if (!(body.boundsMin.x <= body.boundsMax.x))
            body.boundsMin = body.boundsMax = body.center; // carries weight through blends only
    return out;
}

Vec3 rigCenterOfMass(const RiggedModel& rig, const std::vector<RigMassBody>& bodies,
                     const RigAnimationFrame& frame) {
    auto world = computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation);
    Vec3 sum{};
    double mass = 0;
    for (const auto& body : bodies) {
        if (body.joint >= world.size())
            throw std::invalid_argument("mass body does not belong to this rig");
        sum = sum + transformPoint(matMul(world[body.joint], rig.joints[body.joint].inverseBindMatrix),
                                   body.center) * body.mass;
        mass += body.mass;
    }
    return mass > 0 ? sum * (1.0 / mass) : Vec3{};
}

std::vector<double> followThroughCurve(const std::vector<double>& authored, double dt,
                                       double amount, double maxLag, double initialVelocity) {
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("follow-through needs a positive sample interval");
    if (!std::isfinite(amount) || amount < 0 || amount > 1)
        throw std::invalid_argument("follow_through must be between 0 and 1");
    std::vector<double> out = authored;
    if (authored.empty() || amount == 0)
        return out;
    const Spring spring = followThroughSpring(amount);
    const int substeps = std::max(1, int(std::ceil(dt * spring.omega / 0.5)));
    const double h = dt / substeps;
    if (!std::isfinite(initialVelocity))
        throw std::invalid_argument("follow-through needs a finite starting speed");
    double value = authored[0], velocity = initialVelocity;
    for (size_t i = 1; i < authored.size(); ++i) {
        if (!std::isfinite(authored[i]))
            throw std::invalid_argument("follow-through samples must be finite");
        for (int s = 0; s < substeps; ++s) {
            velocity += ((authored[i] - value) * spring.stiffness - velocity * spring.damping) * h;
            value += velocity * h;
        }
        if (maxLag > 0)
            value = std::clamp(value, authored[i] - maxLag, authored[i] + maxLag);
        out[i] = value;
    }
    return out;
}

nlohmann::json motionPhysicsToJSON(const MotionPhysicsReport& r) {
    nlohmann::json intervals = nlohmann::json::array();
    for (const auto& b : r.intervals)
        intervals.push_back({{"takeoff_frame", b.takeoffFrame},
                             {"landing_frame", b.landingFrame},
                             {"air_time_s", b.airTimeSeconds},
                             {"apex_rise_m", b.apexRiseM},
                             {"implied_gravity", b.impliedGravity},
                             {"com_deviation_before_m", b.comDeviationBeforeM},
                             {"com_deviation_m", b.comDeviationAfterM},
                             {"spin_variation_before_pct", b.spinVariationBeforePct},
                             {"spin_variation_pct", b.spinVariationAfterPct},
                             {"rotation_correction_deg", b.rotationCorrectionDeg}});
    return {{"frames", r.frames},
            {"supported_frames", r.supportedFrames},
            {"airborne_frames", r.airborneFrames},
            {"unanchored_airborne_frames", r.unanchoredAirborneFrames},
            {"mass_bodies", r.massBodies},
            {"character_height_m", r.characterHeightM},
            {"floor_y", r.floorY},
            {"ballistic_intervals", intervals},
            {"max_com_deviation_before_m", r.maxComDeviationBeforeM},
            {"max_com_deviation_m", r.maxComDeviationM},
            {"max_spin_variation_before_pct", r.maxSpinVariationBeforePct},
            {"max_spin_variation_pct", r.maxSpinVariationPct},
            {"max_balance_error_m", r.maxBalanceErrorM},
            {"max_balance_error_time_s", r.maxBalanceErrorTimeSeconds},
            {"unbalanced_frames", r.unbalancedFrames},
            {"pulled_down_frames", r.pulledDownFrames},
            {"max_contact_slip_m", r.maxContactSlipM},
            {"max_follow_through_deg", r.maxFollowThroughDeg},
            {"corrected", r.corrected},
            {"valid", r.valid},
            {"hint", r.hint}};
}
} // namespace forge
