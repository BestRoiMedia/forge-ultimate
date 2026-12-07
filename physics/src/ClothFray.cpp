#include "forge/ClothFray.hpp"
#include "TriangleSurface.hpp"
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>

namespace forge {
namespace {
using J = nlohmann::json;
using namespace rigmath;

[[noreturn]] void fail(const std::string& text) {
    throw std::invalid_argument("cloth_fray: " + text);
}

double number(const J& v, const std::string& label) {
    if (!v.is_number() || !std::isfinite(v.get<double>()))
        fail(label + " must be finite");
    return v.get<double>();
}

Vec3 vector3(const J& v, const std::string& label) {
    if (!v.is_array() || v.size() != 3)
        fail(label + " needs three coordinates");
    return {number(v[0], label), number(v[1], label), number(v[2], label)};
}

std::array<double, 2> range(const J& v, const std::string& label) {
    if (!v.is_array() || v.size() != 2)
        fail(label + " needs [minimum, maximum] in metres");
    double lo = number(v[0], label), hi = number(v[1], label);
    if (!(lo > 0 && hi >= lo))
        fail(label + " needs an increasing positive range");
    return {lo, hi};
}

Vec3 normalized(Vec3 v) {
    double m = std::sqrt(dot(v, v));
    if (!(m > 0 && std::isfinite(m)))
        fail("an authored direction or fiber frame has zero length");
    return v * (1.0 / m);
}

using detail::proximity::Contact;
using detail::proximity::TriangleSurface;

Contact registerRoot(const TriangleSurface& surface, Vec3 p, double limit,
                     const std::string& name) {
    auto hit = surface.nearest(p, limit);
    if (hit.face == UINT32_MAX)
        fail("group '" + name + "' is outside max_snap_m; register its path to the garment");
    return hit;
}

struct Random {
    uint32_t state;
    explicit Random(uint32_t seed, const std::string& name) : state(2166136261u ^ seed) {
        for (unsigned char c : name)
            state = (state ^ c) * 16777619u;
        if (!state)
            state = 1;
    }
    double unit() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return double(state) / 4294967296.;
    }
    double signedUnit() { return 2 * unit() - 1; }
};

Vec3 perpendicular(Vec3 guide, Vec3 tangent) {
    Vec3 u = guide - tangent * dot(guide, tangent);
    if (dot(u, u) < 1e-12)
        u = cross(tangent, std::abs(tangent.y) < .8 ? Vec3{0, 1, 0} : Vec3{1, 0, 0});
    return normalized(u);
}

constexpr unsigned sides = 6;
constexpr std::array<double, 7> ringAlong{0., 0., .17, .40, .66, .86, .96};
// Each segment has two triangles per side, including both end fans together.
constexpr size_t maxStrands = 6'000'000 / (6 * sides * ringAlong.size());

double addFiber(Mesh& mesh, const Contact& root, Vec3 hem, Vec3 direction, double length,
                double radius, double flat, double curl, Random& rng) {
    // A torn strip follows the local fabric plane. Using just the projected hem
    // rotates wide strips edge-on where that hem bends sharply up a notch.
    const double ribbon = std::clamp((.55 - flat) / .35, 0., 1.);
    Vec3 widthAxis = perpendicular(hem, direction);
    Vec3 clothWidth = cross(root.normal, direction);
    if (dot(clothWidth, clothWidth) > .04) {
        clothWidth = normalized(clothWidth);
        if (dot(clothWidth, widthAxis) < 0)
            clothWidth = clothWidth * -1.;
        widthAxis = normalized(widthAxis * (1. - ribbon) + clothWidth * ribbon);
    }
    Vec3 depthAxis = normalized(cross(direction, widthAxis));
    Vec3 growth = normalized(direction + widthAxis * (.24 * rng.signedUnit()) +
                             depthAxis * (.16 * rng.signedUnit()));
    const double bend = curl * (.35 + .65 * rng.unit()) * rng.signedUnit();
    const double twist = .5 * rng.signedUnit();
    // A capped root starts inside the oriented face and passes through the exact
    // barycentric contact. Root inset is independent of the shell's overall scale.
    const double inset = std::min(.16 * length, radius * (.40 + .33 * ribbon));
    double alignment = dot(growth, root.normal);
    Vec3 exit = normalized(growth + root.normal * (std::max(.20, alignment) - alignment));
    // Pull the narrow cap behind the cloth and upstream by a bounded distance.
    // The broad faces grow from the warp threads rather than showing a flat cap.
    Vec3 upstream = exit - root.normal * dot(exit, root.normal);
    const Vec3 base =
        root.point - root.normal * inset - upstream * std::min(1.4 * radius, .16 * length);
    auto center = [&](double t) {
        Vec3 turn = (exit - growth) * (length * t * std::pow(1. - t, 3));
        double warpKink =
            ribbon * radius * .62 * curl * std::sin(kPi * t) * std::sin(2. * kPi * t + twist);
        return root.point + growth * (length * t) + turn +
               widthAxis * (length * bend * t * t + warpKink) +
               depthAxis * (length * curl * twist * t * t * (1.4 - t));
    };
    double shade = .67 + .30 * rng.unit();
    auto vertex = [&](Vec3 v, double t) {
        mesh.positions.push_back(v);
        float tone = float(std::clamp(shade * (.93 + .07 * t), 0., 1.));
        mesh.vertexColors.push_back({tone, tone, tone});
        return uint32_t(mesh.positions.size() - 1);
    };
    // Closed elliptical cross-sections yield flattened torn tabs or round yarn
    // from the same guide. Their pointed ends share a single, nondegenerate vertex.
    auto cap = vertex(base, 0.);
    constexpr std::array<double, 7> yarnTaper{.38, .83, 1., .86, .55, .27, .10};
    constexpr std::array<double, 7> tabTaper{.10, 1.20, 1.06, .88, .66, .49, .29};
    uint32_t previous = 0;
    for (size_t r = 0; r < ringAlong.size(); ++r) {
        double t = ringAlong[r];
        Vec3 c = r ? center(t) : base;
        Vec3 tangent = r == 0 ? normalized(root.point - base)
                              : (t ? normalized(center(t + .002) - center(t)) : exit);
        Vec3 u = perpendicular(widthAxis, tangent);
        Vec3 v = cross(tangent, u);
        double spin = twist * t;
        Vec3 width = u * std::cos(spin) + v * std::sin(spin);
        Vec3 depth = v * std::cos(spin) - u * std::sin(spin);
        uint32_t ring = uint32_t(mesh.positions.size());
        for (unsigned j = 0; j < sides; ++j) {
            double a = 2. * kPi * j / sides;
            // Separate warps break at different lengths. Offset the two edges
            // of a strip through its middle, with a common root ring and tip.
            double warp = std::sin(kPi * t);
            double side = std::cos(a);
            double taper = std::lerp(yarnTaper[r], tabTaper[r], ribbon);
            double bias = 1. + ribbon * .36 * twist * side * warp;
            Vec3 offset = width * (side * bias) + depth * (flat * std::sin(a));
            Vec3 tornEdge = tangent * (ribbon * radius * .58 * twist * side * warp);
            vertex(c + offset * (radius * taper) + tornEdge, t);
        }
        for (unsigned j = 0; j < sides; ++j) {
            unsigned k = (j + 1) % sides;
            if (!r)
                mesh.triangles.insert(mesh.triangles.end(), {cap, ring + k, ring + j});
            else
                mesh.triangles.insert(mesh.triangles.end(), {previous + j, previous + k, ring + k,
                                                             previous + j, ring + k, ring + j});
        }
        previous = ring;
    }
    auto tip = vertex(center(1.), 1.);
    for (unsigned j = 0; j < sides; ++j)
        mesh.triangles.insert(mesh.triangles.end(),
                              {previous + j, previous + (j + 1) % sides, tip});
    return inset;
}
} // namespace

Mesh makeClothFray(const Mesh& garment, const nlohmann::json& guide, nlohmann::json* report,
                   std::vector<ClothFrayRoot>* bindings) {
    if (!guide.is_object() || !guide.contains("version") || !guide["version"].is_number_integer() ||
        guide["version"] != 1)
        fail("expected a version-1 guide");
    if (!guide.contains("groups") || !guide["groups"].is_array() || guide["groups"].empty())
        fail("guide needs nonempty groups");
    J seedValue = guide.value("seed", J(1));
    if (!seedValue.is_number_integer() || number(seedValue, "seed") < 0 ||
        number(seedValue, "seed") > UINT32_MAX)
        fail("seed must be an unsigned 32-bit integer");
    uint32_t seed = seedValue.get<uint32_t>();
    if (guide.contains("color_linear")) {
        Vec3 c = vector3(guide["color_linear"], "color_linear");
        if (std::min({c.x, c.y, c.z}) < 0 || std::max({c.x, c.y, c.z}) > 1.)
            fail("color_linear must lie between 0 and 1");
    }
    double roughness = number(guide.value("roughness", J(.92)), "roughness");
    if (roughness < 0 || roughness > 1)
        fail("roughness must lie between 0 and 1");
    bool reportRoots = guide.value("report_roots", false) && report;
    TriangleSurface surface(garment);
    Mesh output;
    std::vector<ClothFrayRoot> contacts;
    size_t total = 0;
    double maxSnap = 0, maxInset = 0;
    std::set<std::string> names;
    J groups = J::array();
    for (const auto& group : guide["groups"]) {
        std::string name = group.at("name").get<std::string>();
        if (name.empty() || !names.insert(name).second)
            fail("each group needs a unique nonempty name");
        auto lengths = range(group.at("length_m"), name + ".length_m");
        auto radii = range(group.at("radius_m"), name + ".radius_m");
        double spacing = number(group.at("spacing_m"), name + ".spacing_m");
        double snap = number(group.at("max_snap_m"), name + ".max_snap_m");
        double curl = number(group.value("curl", J(.24)), name + ".curl");
        double flat = number(group.value("ribbon_ratio", J(.42)), name + ".ribbon_ratio");
        J packed = group.value("cluster_size", J(3));
        if (!packed.is_number_integer() || number(packed, "cluster_size") < 1 ||
            number(packed, "cluster_size") > 32)
            fail(name + ".cluster_size must be an integer from 1 to 32");
        size_t clusterSize = packed.get<size_t>();
        if (spacing <= 0 || snap <= 0 || flat <= 0 || flat > 1 || curl < 0 || curl > 1)
            fail(name + ": positive spacing and snap, 0 < ribbon_ratio <= 1, and 0 <= curl <= 1 "
                        "are required");
        Vec3 direction = normalized(vector3(group.at("direction"), name + ".direction"));
        const auto& path = group.at("path_m");
        if (!path.is_array() || path.size() < 2 || path.size() > 65536)
            fail(name + ".path_m requires 2–65536 ordered 3D points");
        std::vector<Vec3> points;
        std::vector<double> arc;
        double groupSnap = 0;
        for (const auto& value : path) {
            Vec3 p = vector3(value, name + ".path_m");
            auto contact = registerRoot(surface, p, snap, name);
            double next = points.empty() ? 0 : arc.back() + length(p - points.back());
            if (!arc.empty() && !(next > arc.back()))
                fail(name + ".path_m contains coincident consecutive points");
            groupSnap = std::max(groupSnap, std::sqrt(contact.squared));
            points.push_back(p);
            arc.push_back(next);
        }
        double requested = std::ceil(arc.back() / spacing);
        if (!(requested >= 1 && requested <= maxStrands - total))
            fail("guide exceeds the native mesh triangle budget");
        size_t count = size_t(requested);
        size_t batches = (count + clusterSize - 1) / clusterSize;
        Random rng(seed, name);
        J roots = J::array();
        double groupInset = 0, minLength = INFINITY, maxLength = 0, minRadius = INFINITY,
               maxRadius = 0;
        for (size_t batch = 0; batch < batches; ++batch) {
            const size_t members = std::min(clusterSize, count - batch * clusterSize);
            const double center = .5 + .18 * rng.signedUnit();
            const double span = members == 1 ? .40 : .47 + .18 * rng.unit();
            for (size_t i = 0; i < members; ++i) {
                const double slot = (double(i) + .5 + .24 * rng.signedUnit()) / members - .5;
                const double location = arc.back() * (batch + center + span * slot) / batches;
                auto upper = std::upper_bound(arc.begin(), arc.end(), location);
                size_t k = std::clamp<size_t>(size_t(upper - arc.begin()), 1, arc.size() - 1);
                Vec3 edge = points[k] - points[k - 1];
                Vec3 guidePoint =
                    points[k - 1] + edge * ((location - arc[k - 1]) / (arc[k] - arc[k - 1]));
                auto root = registerRoot(surface, guidePoint, snap, name);
                double strandLength = std::lerp(lengths[0], lengths[1], rng.unit());
                double radius = std::lerp(radii[0], radii[1], rng.unit());
                size_t firstVertex = output.positions.size(), firstIndex = output.triangles.size();
                double inset = addFiber(output, root, normalized(edge), direction, strandLength,
                                        radius, flat, curl, rng);
                if (bindings)
                    contacts.push_back({root.face, root.bary, firstVertex,
                                        output.positions.size() - firstVertex, firstIndex,
                                        output.triangles.size() - firstIndex});
                minLength = std::min(minLength, strandLength);
                maxLength = std::max(maxLength, strandLength);
                minRadius = std::min(minRadius, radius);
                maxRadius = std::max(maxRadius, radius);
                groupInset = std::max(groupInset, inset);
                groupSnap = std::max(groupSnap, std::sqrt(root.squared));
                if (reportRoots)
                    roots.push_back({{"triangle", root.face},
                                     {"barycentric", root.bary},
                                     {"root_m", {root.point.x, root.point.y, root.point.z}},
                                     {"inset_m", inset}});
            }
        }
        total += count;
        maxSnap = std::max(maxSnap, groupSnap);
        maxInset = std::max(maxInset, groupInset);
        if (report) {
            J stats = {{"name", name},
                       {"strand_count", count},
                       {"path_length_m", arc.back()},
                       {"max_root_snap_m", groupSnap},
                       {"max_root_inset_m", groupInset},
                       {"length_m", {minLength, maxLength}},
                       {"radius_m", {minRadius, maxRadius}}};
            if (reportRoots)
                stats["roots"] = std::move(roots);
            groups.push_back(std::move(stats));
        }
    }
    if (report)
        *report = {{"groups", std::move(groups)},
                   {"strand_count", total},
                   {"triangles", output.triangles.size() / 3},
                   {"max_root_snap_m", maxSnap},
                   {"max_root_inset_m", maxInset}};
    if (bindings)
        *bindings = std::move(contacts);
    return output;
}
} // namespace forge
