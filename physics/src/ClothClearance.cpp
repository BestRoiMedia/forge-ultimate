#include "forge/ClothClearance.hpp"
#include "TriangleSurface.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <stdexcept>

namespace forge {
namespace {
using J = nlohmann::json;
using Point = std::array<double, 3>;
Point point(Vec3 p) { return {p.x, p.y, p.z}; }
Vec3 vector(Point p) { return {p[0], p[1], p[2]}; }
Point add(Point a, Point b) {
    for (size_t i = 0; i < 3; i++)
        a[i] += b[i];
    return a;
}
Point sub(Point a, Point b) {
    for (size_t i = 0; i < 3; i++)
        a[i] -= b[i];
    return a;
}
Point times(Point a, double s) {
    for (auto& x : a)
        x *= s;
    return a;
}
double dot(Point a, Point b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double length(Point a) { return std::hypot(a[0], a[1], a[2]); }
void fail(const std::string& msg) { throw std::invalid_argument("body_clearance: " + msg); }
Point readPoint(const J& j, const char* key) {
    const auto& v = j.at(key);
    if (!v.is_array() || v.size() != 3)
        fail(std::string(key) + " must contain three coordinates");
    Point p;
    for (size_t i = 0; i < 3; i++) {
        if (!v[i].is_number() || !std::isfinite(v[i].get<double>()))
            fail(std::string(key) + " must be finite");
        p[i] = v[i].get<double>();
    }
    return p;
}
double positive(const J& j, const char* key) {
    const auto& v = j.at(key);
    if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() <= 0)
        fail(std::string(key) + " must be positive metres");
    return v.get<double>();
}

using detail::proximity::TriangleSurface;

std::pair<Point, double> nearest(const TriangleSurface& surface, Point p) {
    auto hit = surface.nearest(vector(p));
    return {point(hit.point), std::sqrt(hit.squared)};
}

struct Control {
    Point anchor, delta;
    double radius, target;
    size_t witness;
};
Point controlDelta(const TriangleSurface& body, Point anchor, Point direction, double target,
                   double maximum) {
    auto [closest, distance] = nearest(body, anchor);
    if (distance <= target)
        return {};
    if (length(direction) == 0)
        direction = times(sub(closest, anchor), 1. / distance);
    // Unsigned distance is 1-Lipschitz. Sphere tracing the permitted direction
    // therefore cannot step through a triangle to the far side of the body.
    double travel = 0, bestDistance = distance, bestTravel = 0;
    for (int i = 0; i < 64 && travel < maximum && distance > target + 1e-7; i++) {
        travel = std::min(maximum, travel + distance - target);
        distance = nearest(body, add(anchor, times(direction, travel))).second;
        if (distance < bestDistance) {
            bestDistance = distance;
            bestTravel = travel;
        }
    }
    if (!bestTravel)
        fail("direction does not approach the collider at a selected anchor");
    return times(direction, bestTravel);
}
} // namespace

Mesh fitClothClearance(const Mesh& cloth, const Mesh& body, const J& operation, J* report) {
    meshBounds(cloth);
    if (cloth.positions.empty() || cloth.triangles.empty())
        fail("empty garment");
    const double target = positive(operation, "clearance_m"),
                 maximum = positive(operation, "max_move_m");
    double minimum = operation.contains("minimum_clearance_m")
                         ? positive(operation, "minimum_clearance_m")
                         : target * .25;
    if (minimum > target)
        fail("minimum_clearance_m must not exceed clearance_m");
    Point direction{};
    if (operation.contains("direction")) {
        direction = readPoint(operation, "direction");
        const double n = length(direction);
        if (std::abs(n - 1.) > 1e-4)
            fail("direction must be a unit vector");
        direction = times(direction, 1. / n);
    }
    const auto& anchors = operation.at("anchors");
    if (!anchors.is_array() || anchors.empty() || anchors.size() > 1024)
        fail("expected 1 to 1024 anchors");
    TriangleSurface surface(body);
    std::vector<Control> controls;
    std::set<Point> unique;
    for (const auto& item : anchors) {
        auto anchor = readPoint(item, "anchor_m");
        double radius = positive(item, "radius_m");
        double localTarget = item.contains("clearance_m") ? positive(item, "clearance_m") : target;
        if (localTarget < minimum)
            fail("anchor clearance_m must be at least minimum_clearance_m");
        if (!unique.insert(anchor).second)
            fail("duplicate anchor");
        size_t witness = 0;
        double nearest = INFINITY;
        for (size_t i = 0; i < cloth.positions.size(); i++) {
            auto delta = sub(point(cloth.positions[i]), anchor);
            double d = dot(delta, delta);
            if (d < nearest) {
                nearest = d;
                witness = i;
            }
        }
        if (nearest >= radius * radius)
            fail("no garment vertex inside anchor radius");
        controls.push_back({anchor, controlDelta(surface, anchor, direction, localTarget, maximum),
                            radius, localTarget, witness});
    }
    Mesh out = cloth;
    size_t moved = 0, limited = 0;
    double actualMax = 0.;
    for (size_t i = 0; i < cloth.positions.size(); i++) {
        Point p = point(cloth.positions[i]), delta{};
        double total = 1.;
        for (auto& c : controls) {
            double r = length(sub(p, c.anchor)) / c.radius;
            if (r >= 1)
                continue;
            if (r < 1e-10) {
                delta = c.delta;
                total = 1.;
                break;
            }
            double w = (1. - r) / r;
            w *= w;
            delta = add(delta, times(c.delta, w));
            total += w;
        }
        delta = times(delta, 1. / total);
        double travel = length(delta);
        if (travel < 1e-12)
            continue;
        // Sweep the entire vertex displacement. Dividing the path into safe
        // distance-field steps also permits oblique travel longer than the
        // initial normal gap without crossing the body.
        const auto axis = times(delta, 1. / travel);
        double safe = 0.;
        for (int step = 0; step < 40 && safe < travel; ++step) {
            const auto local = add(p, times(axis, safe));
            const double advance = nearest(surface, local).second - minimum;
            if (advance <= 1e-8)
                break;
            safe = std::min(travel, safe + advance);
        }
        if (safe < travel) {
            delta = times(axis, safe);
            travel = safe;
            ++limited;
        }
        if (travel == 0)
            continue;
        out.positions[i] = vector(add(p, delta));
        actualMax = std::max(actualMax, travel);
        ++moved;
    }
    if (report) {
        J samples = J::array();
        for (const auto& c : controls) {
            auto a = point(cloth.positions[c.witness]), b = point(out.positions[c.witness]);
            samples.push_back({{"anchor_m", c.anchor},
                               {"vertex", c.witness},
                               {"before_m", nearest(surface, a).second},
                               {"after_m", nearest(surface, b).second},
                               {"before_position_m", a},
                               {"after_position_m", b},
                               {"radius_m", c.radius},
                               {"target_clearance_m", c.target}});
        }
        *report = {{"body", operation.value("body", std::string{})},
                   {"controls", samples},
                   {"moved_vertices", moved},
                   {"limited_vertices", limited},
                   {"max_displacement_m", actualMax},
                   {"target_clearance_m", target},
                   {"minimum_clearance_m", minimum}};
    }
    return out;
}
} // namespace forge
