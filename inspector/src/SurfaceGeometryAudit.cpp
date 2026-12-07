#include "forge/SurfaceGeometryAudit.hpp"
#include "GLBScene.hpp"
#include "SurfaceIntegrity.hpp"
#include <algorithm>
#include <array>
#include <cgltf.h>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace forge {
namespace {
using Json = nlohmann::json;
using Point = std::array<double, 2>;

double number(const Json& value) {
    if (!value.is_number() || !std::isfinite(value.get<double>()))
        throw std::invalid_argument("expected a finite number in meters");
    return value.get<double>();
}
Point pairOf(const Json& value) {
    if (!value.is_array() || value.size() != 2)
        throw std::invalid_argument("expected a pair of plane coordinates");
    return {number(value[0]), number(value[1])};
}

struct Plane {
    int axis;
    double axial(Vec3 p) const { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
    Point project(Vec3 p) const {
        if (axis == 0)
            return {p.y, p.z};
        if (axis == 1)
            return {p.x, p.z};
        return {p.x, p.y};
    }
};
Plane normalAxis(const std::string& text) {
    auto i = std::string("xyz").find(text);
    if (text.size() != 1 || i == std::string::npos)
        throw std::invalid_argument("expected the axis x, y or z");
    return {int(i)};
}
Point subtract(Point a, Point b) { return {a[0] - b[0], a[1] - b[1]}; }
double cross(Point a, Point b) { return a[0] * b[1] - a[1] * b[0]; }

template <typename Visit>
void visitRayHits(const Mesh& mesh, Plane plane, double sign, Point ray, Visit visit) {
    for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
        const auto a = mesh.positions[mesh.triangles[i]], b = mesh.positions[mesh.triangles[i + 1]],
                   c = mesh.positions[mesh.triangles[i + 2]];
        const auto origin = plane.project(a);
        const auto ab = subtract(plane.project(b), origin), ac = subtract(plane.project(c), origin);
        const double determinant = cross(ab, ac);
        if (determinant == 0.)
            continue; // Edge-on faces cannot provide a ray depth.
        const auto offset = subtract(ray, origin);
        const double u = cross(offset, ac) / determinant, v = cross(ab, offset) / determinant;
        constexpr double barycentricTolerance = 1e-10;
        if (u < -barycentricTolerance || v < -barycentricTolerance ||
            u + v > 1. + barycentricTolerance)
            continue;
        const double depth = sign * (plane.axial(a) + u * (plane.axial(b) - plane.axial(a)) +
                                     v * (plane.axial(c) - plane.axial(a)));
        const double facing = determinant * (plane.axis == 1 ? -sign : sign);
        visit(depth, facing > 0.);
    }
}

std::optional<double> nearestSurface(const Mesh& mesh, Plane plane, double sign, Point ray) {
    std::optional<double> foremost;
    visitRayHits(mesh, plane, sign, ray, [&](double depth, bool) {
        if (!foremost || depth > *foremost)
            foremost = depth;
    });
    return foremost;
}
Json depthCheck(const Mesh& mesh, const Json& check) {
    const std::string axis = check.at("axis");
    if (axis.size() != 2 || (axis[0] != '+' && axis[0] != '-'))
        throw std::invalid_argument("depth_difference axis requires a sign, e.g. +z");
    const auto plane = normalAxis(axis.substr(1));
    auto a = nearestSurface(mesh, plane, axis[0] == '+' ? 1. : -1., pairOf(check.at("feature_m")));
    auto b = nearestSurface(mesh, plane, axis[0] == '+' ? 1. : -1., pairOf(check.at("neighbor_m")));
    if (!check.contains("min_m") && !check.contains("max_m"))
        throw std::invalid_argument("depth_difference requires min_m or max_m");
    double lo = check.contains("min_m") ? number(check.at("min_m"))
                                        : -std::numeric_limits<double>::infinity();
    double hi = check.contains("max_m") ? number(check.at("max_m"))
                                        : std::numeric_limits<double>::infinity();
    if (lo > hi)
        throw std::invalid_argument("min_m exceeds max_m");
    Json result = check;
    result["feature_depth_m"] = a ? Json(*a) : Json(nullptr);
    result["neighbor_depth_m"] = b ? Json(*b) : Json(nullptr);
    result["ok"] = a && b && *a - *b >= lo && *a - *b <= hi;
    result["difference_m"] = a && b ? Json(*a - *b) : Json(nullptr);
    if (!a || !b)
        result["reason"] = "ray_missed_surface";
    return result;
}

// Mesh triangles are emitted in active node, primitive, index order by restSceneMesh.
// Keeping the ranges here preserves instance identities after applying the world transforms.
using detail::AuditPart;
std::vector<AuditPart> sceneParts(const cgltf_data& scene, const detail::SceneNodes& nodes,
                                  const Mesh& mesh) {
    std::vector<AuditPart> parts;
    size_t index = 0;
    for (const auto* node : nodes) {
        if (!node->mesh)
            continue;
        if (node->has_mesh_gpu_instancing)
            throw std::invalid_argument(
                "expand EXT_mesh_gpu_instancing before checking layer order");
        const size_t first = index;
        for (size_t k = 0; k < node->mesh->primitives_count; ++k) {
            const auto& primitive = node->mesh->primitives[k];
            index += (primitive.indices
                          ? primitive.indices
                          : cgltf_find_accessor(&primitive, cgltf_attribute_type_position, 0))
                         ->count;
        }
        parts.push_back({size_t(node - scene.nodes), first, index, node->name ? node->name : "",
                         node->mesh->name ? node->mesh->name : ""});
    }
    if (index != mesh.triangles.size())
        throw std::logic_error("instance triangle counts do not match scene");
    return parts;
}
Json identity(const AuditPart& part) {
    return {{"node", part.nodeName}, {"node_index", part.nodeIndex}, {"mesh", part.meshName}};
}
Vec3 triple(const Json& value) {
    if (!value.is_array() || value.size() != 3)
        throw std::invalid_argument("expected three finite world coordinates");
    return {number(value[0]), number(value[1]), number(value[2])};
}
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 minus3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Vec3 normalized(Vec3 v, const char* label) {
    const double mag = std::hypot(v.x, v.y, v.z);
    if (mag < 1e-12 || !std::isfinite(mag))
        throw std::invalid_argument(std::string(label) + " is zero, nonfinite or degenerate");
    return {v.x / mag, v.y / mag, v.z / mag};
}

struct ReferencePlane {
    Point origin;
    double pixelsPerMeter;
    Vec3 right, up;

    Vec3 unproject(const Json& pixel) const {
        const auto p = pairOf(pixel);
        const auto u = (p[0] - origin[0]) / pixelsPerMeter;
        const auto v = (origin[1] - p[1]) / pixelsPerMeter;
        const Vec3 point{u * right.x + v * up.x, u * right.y + v * up.y, u * right.z + v * up.z};
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("reference view produced a nonfinite point");
        return point;
    }
};
std::optional<double> partDepth(const Mesh& mesh, const AuditPart& part, Vec3 point, Vec3 camera) {
    std::optional<double> closest;
    for (size_t i = part.first; i < part.end; i += 3) {
        const auto a = mesh.positions[mesh.triangles[i]];
        auto ab = minus3(mesh.positions[mesh.triangles[i + 1]], a);
        auto ac = minus3(mesh.positions[mesh.triangles[i + 2]], a);
        auto h = cross3(camera, ac);
        double det = dot3(ab, h);
        if (std::abs(det) <= 1e-14 * std::sqrt(dot3(ab, ab) * dot3(ac, ac)))
            continue;
        auto offset = minus3(point, a);
        auto q = cross3(offset, ab);
        double u = dot3(offset, h) / det, v = dot3(camera, q) / det;
        constexpr double edgeTolerance = 1e-10;
        if (u < -edgeTolerance || v < -edgeTolerance || u + v > 1.0 + edgeTolerance)
            continue;
        // Intersect the whole orthographic line. Depth is measured from the world origin.
        const double depth = dot3(point, camera) + dot3(ac, q) / det;
        if (!closest || depth > *closest)
            closest = depth;
    }
    return closest;
}

detail::AuditView referenceView(const Json& views, const std::string& name) {
    if (!views.is_object() || !views.contains(name))
        throw std::invalid_argument("unknown geometry.reference_views entry '" + name + "'");
    const auto& v = views.at(name);
    const Vec3 camera = normalized(triple(v.at("toward_camera")), "toward_camera");
    const Vec3 up = normalized(triple(v.at("up")), "up");
    const Vec3 right = normalized(cross3(up, camera), "cross(up, toward_camera)");
    const double density = number(v.at("pixels_per_meter"));
    if (density <= 0)
        throw std::invalid_argument("pixels_per_meter must be positive");
    return {pairOf(v.at("origin_px")), density, right, cross3(camera, right), camera};
}

Json layerOrderCheck(const Mesh& mesh, const std::vector<AuditPart>& parts, const Json& check,
                     const Json& views) {
    const auto& layers = check.at("layers");
    const bool frontmost = check.value("require_frontmost", false);
    if (!layers.is_array() || layers.empty() || (layers.size() == 1 && !frontmost))
        throw std::invalid_argument(
            "layers requires two or more parts, or one with require_frontmost");
    const bool pixelMode = check.contains("view") || check.contains("points_px");
    Vec3 camera;
    std::optional<ReferencePlane> plane;
    if (pixelMode) {
        if (check.contains("toward_camera") || check.contains("points_m") ||
            !check.contains("view") || !check.contains("points_px"))
            throw std::invalid_argument(
                "specify view and points_px together, or toward_camera and points_m");
        const auto v = referenceView(views, check.at("view"));
        camera = v.camera;
        plane = ReferencePlane{v.origin, v.pixelsPerMeter, v.right, v.up};
    } else {
        camera = normalized(triple(check.at("toward_camera")), "toward_camera");
    }
    const auto& points = check.at(pixelMode ? "points_px" : "points_m");
    if (!points.is_array() || points.empty())
        throw std::invalid_argument("layer_order requires at least one ray sample");
    const double separation = number(check.value("min_separation_m", Json(0.)));
    if (separation < 0)
        throw std::invalid_argument("min_separation_m must be nonnegative");
    const auto ignored = check.value("ignore_parts", Json::array());
    if (!ignored.is_array())
        throw std::invalid_argument("ignore_parts must be an array of part names");
    if (!ignored.empty() && !frontmost)
        throw std::invalid_argument("ignore_parts requires require_frontmost");
    Json result = check;
    result["ok"] = true;
    result["rays"] = Json::array();
    std::set<size_t> used;
    std::vector<size_t> ordered;
    for (const auto* names : {&layers, &ignored}) {
        for (auto& label : *names) {
            const auto name = label.get<std::string>();
            if (name.empty())
                throw std::invalid_argument("part name must be nonempty");
            std::vector<size_t> matches;
            for (size_t k = 0; k < parts.size(); ++k) {
                if (parts[k].nodeName == name || parts[k].meshName == name)
                    matches.push_back(k);
            }
            if (matches.size() != 1) {
                result["ok"] = false;
                result["reason"] = matches.empty() ? "unknown_part" : "ambiguous_part";
                result["part"] = name;
                result["candidates"] = Json::array();
                for (size_t k = 0; k < parts.size(); ++k)
                    if (matches.empty() || parts[k].nodeName == name || parts[k].meshName == name)
                        result["candidates"].push_back(identity(parts[k]));
                return result;
            }
            const size_t k = matches.front();
            if (!used.insert(k).second)
                throw std::invalid_argument(
                    "a part can appear just once in layers or ignore_parts");
            if (names == &layers)
                ordered.push_back(k);
        }
    }
    result["resolved_layers"] = Json::array();
    for (auto k : ordered)
        result["resolved_layers"].push_back(identity(parts[k]));
    constexpr double tieTolerance = 1e-7;
    for (const auto& sample : points) {
        const Vec3 point = plane ? plane->unproject(sample) : triple(sample);
        Json ray = {
            {"point_m", {point.x, point.y, point.z}}, {"depths_m", Json::array()}, {"ok", true}};
        if (plane)
            ray["point_px"] = sample;
        std::optional<double> first, previous;
        for (size_t i = 0; i < ordered.size(); ++i) {
            auto depth = partDepth(mesh, parts[ordered[i]], point, camera);
            ray["depths_m"].push_back(depth ? Json(*depth) : Json(nullptr));
            if (i == 0)
                first = depth;
            if (!depth) {
                ray["ok"] = false;
                ray["reason"] = "ray_missed_named_part";
            } else if (previous &&
                       (*previous - *depth <= tieTolerance || *previous - *depth < separation) &&
                       !ray.contains("reason")) {
                ray["ok"] = false;
                ray["reason"] = *previous < *depth - tieTolerance    ? "reversed_layer_order"
                                : *previous - *depth <= tieTolerance ? "coincident_layers"
                                                                     : "insufficient_separation";
            }
            previous = depth;
        }
        if (frontmost && first) {
            for (size_t k = 0; k < parts.size(); ++k) {
                if (used.contains(k))
                    continue;
                auto depth = partDepth(mesh, parts[k], point, camera);
                if (depth && *depth >= *first - tieTolerance) {
                    auto occluder = identity(parts[k]);
                    occluder["depth_m"] = *depth;
                    ray["other_occluders"].push_back(std::move(occluder));
                    ray["ok"] = false;
                    if (!ray.contains("reason"))
                        ray["reason"] = "unlisted_foreground_part";
                }
            }
        }
        if (!ray.at("ok").get<bool>())
            result["ok"] = false;
        result["rays"].push_back(std::move(ray));
    }
    return result;
}

// From outside a garment, a ray crosses the cloth face, its reverse face, then
// the covered surface. A single embossed solid cannot supply this sequence.
Json clearanceCheck(const Mesh& mesh, const Json& check) {
    const std::string axis = check.at("axis");
    if (axis.size() != 2 || (axis[0] != '+' && axis[0] != '-'))
        throw std::invalid_argument("layer_clearance requires a signed axis");
    const double minGap = number(check.at("min_gap_m"));
    const double maxWall = number(check.at("max_wall_m"));
    if (minGap <= 0. || maxWall <= 0.)
        throw std::invalid_argument("min_gap_m and max_wall_m must be positive");
    const auto plane = normalAxis(axis.substr(1));
    const auto ray = pairOf(check.at("point_m"));
    struct Hit {
        double depth;
        bool front;
    };
    std::vector<Hit> hits;
    visitRayHits(mesh, plane, axis[0] == '+' ? 1. : -1., ray,
                 [&](double depth, bool front) { hits.push_back({depth, front}); });
    std::sort(hits.begin(), hits.end(), [](Hit a, Hit b) { return a.depth > b.depth; });
    Json result = check;
    result["ok"] = false;
    std::vector<Hit> boundaries;
    for (size_t i = 0; i < hits.size() && boundaries.size() < 3;) {
        const Hit first = hits[i++];
        // A ray through a triangulation edge can hit both neighboring faces.
        // Mixed winding at one depth is ambiguous (grazing edge or contact).
        while (i < hits.size() && first.depth - hits[i].depth <= 1e-7) {
            if (first.front != hits[i++].front) {
                result["reason"] = "tangent_or_touching_surfaces";
                return result;
            }
        }
        boundaries.push_back(first);
    }
    if (boundaries.size() < 3 || !boundaries[0].front || boundaries[1].front ||
        !boundaries[2].front) {
        result["reason"] = "missing_separate_wall_and_backing";
        return result;
    }
    const double wall = boundaries[0].depth - boundaries[1].depth;
    const double gap = boundaries[1].depth - boundaries[2].depth;
    result["wall_m"] = wall;
    result["gap_m"] = gap;
    result["ok"] = wall <= maxWall && gap >= minGap;
    return result;
}

struct Section {
    std::map<Point, size_t> index;
    std::vector<Point> points;
    std::vector<std::set<size_t>> adjacent;
    size_t vertex(Point p) {
        auto [it, inserted] = index.try_emplace(p, points.size());
        if (inserted) {
            points.push_back(p);
            adjacent.emplace_back();
        }
        return it->second;
    }
    void connect(Point p, Point q) {
        if (p == q)
            return;
        size_t a = vertex(p), b = vertex(q);
        adjacent[a].insert(b);
        adjacent[b].insert(a);
    }
};
Section slice(const Mesh& mesh, Plane plane, double at) {
    Section result;
    for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
        std::array<Point, 2> hits;
        size_t count = 0;
        for (size_t e = 0; e < 3; ++e) {
            Vec3 a = mesh.positions[mesh.triangles[i + e]],
                 b = mesh.positions[mesh.triangles[i + (e + 1) % 3]];
            // Half-open convention evaluates the limit just above a coincident
            // vertex plane. Orient each edge identically on both incident faces,
            // so UV seam duplicates weld exactly without a scale-dependent grid.
            if (plane.axial(a) > plane.axial(b))
                std::swap(a, b);
            const double low = plane.axial(a), high = plane.axial(b);
            if (low > at || high <= at)
                continue;
            const auto start = plane.project(a), end = plane.project(b);
            const double t = (at - low) / (high - low);
            hits[count++] = {std::lerp(start[0], end[0], t), std::lerp(start[1], end[1], t)};
        }
        if (count == 2)
            result.connect(hits[0], hits[1]);
    }
    return result;
}

struct Outline {
    std::vector<Point> boundary;
    Point lo, hi;
};

double pointDistance(Point p, Point a, Point b) {
    auto ab = subtract(b, a), ap = subtract(p, a);
    double t =
        std::clamp((ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1]), 0., 1.);
    return std::hypot(ap[0] - t * ab[0], ap[1] - t * ab[1]);
}
bool insideOutline(Point p, const Outline& loop) {
    bool inside = false;
    for (size_t i = 0, j = loop.boundary.size() - 1; i < loop.boundary.size(); j = i++) {
        auto a = loop.boundary[j], b = loop.boundary[i];
        if ((a[1] > p[1]) != (b[1] > p[1]) &&
            p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]))
            inside = !inside;
    }
    return inside;
}
bool tooClose(const Outline& a, const Outline& b, double requested) {
    if (a.hi[1] + requested < b.lo[1] || b.hi[1] + requested < a.lo[1])
        return false;
    // Nested contours can describe a hollow part or two intersecting solids.
    // Neither establishes a second separated digit at this plane.
    if (insideOutline(a.boundary.front(), b) || insideOutline(b.boundary.front(), a))
        return true;
    for (size_t i = 0; i < a.boundary.size(); ++i) {
        Point p = a.boundary[i], q = a.boundary[(i + 1) % a.boundary.size()];
        for (size_t j = 0; j < b.boundary.size(); ++j) {
            Point r = b.boundary[j], s = b.boundary[(j + 1) % b.boundary.size()];
            bool apart = false;
            for (int axis = 0; axis < 2; ++axis)
                apart |= std::max(p[axis], q[axis]) + requested < std::min(r[axis], s[axis]) ||
                         std::max(r[axis], s[axis]) + requested < std::min(p[axis], q[axis]);
            if (apart)
                continue;
            Point pq = subtract(q, p), rs = subtract(s, r);
            double ar = cross(pq, subtract(r, p)), as = cross(pq, subtract(s, p));
            double bp = cross(rs, subtract(p, r)), bq = cross(rs, subtract(q, r));
            if (((ar > 0 && as < 0) || (ar < 0 && as > 0)) &&
                ((bp > 0 && bq < 0) || (bp < 0 && bq > 0)))
                return true;
            double distance = std::min({pointDistance(p, r, s), pointDistance(q, r, s),
                                        pointDistance(r, p, q), pointDistance(s, p, q)});
            if (distance == 0. || distance < requested)
                return true;
        }
    }
    return false;
}

// Only complete contours inside the region are counted. Report open or branched
// geometry inside it as a failed check even when enough other loops are present.
Json sectionCheck(const Mesh& mesh, const Json& check) {
    const Plane plane = normalAxis(check.at("axis"));
    const auto& roi = check.at("roi_m");
    if (!roi.is_array() || roi.size() != 2)
        throw std::invalid_argument("roi_m must contain two corners");
    const Point lo = pairOf(roi[0]), hi = pairOf(roi[1]);
    if (lo[0] >= hi[0] || lo[1] >= hi[1])
        throw std::invalid_argument("roi_m requires increasing bounds");
    const auto& count = check.at("count");
    if (!count.is_number_integer() || number(count) < 0 ||
        number(count) > double(std::numeric_limits<int>::max()))
        throw std::invalid_argument("count must be a nonnegative integer");
    double minArea = check.contains("min_area_m2") ? number(check.at("min_area_m2")) : 0.;
    if (minArea < 0)
        throw std::invalid_argument("min_area_m2 must be nonnegative");
    const bool testGap = check.contains("min_gap_m");
    const double gap = testGap ? number(check.at("min_gap_m")) : 0.;
    if (gap < 0)
        throw std::invalid_argument("min_gap_m must be nonnegative");
    auto section = slice(mesh, plane, number(check.at("at_m")));
    std::vector<bool> visited(section.points.size());
    int loops = 0, open = 0;
    std::vector<Outline> outlines;
    Json areas = Json::array();
    for (size_t first = 0; first < visited.size(); ++first) {
        if (visited[first])
            continue;
        std::vector<size_t> pending{first};
        visited[first] = true;
        bool contained = true, cycle = true;
        while (!pending.empty()) {
            const auto i = pending.back();
            pending.pop_back();
            const Point p = section.points[i];
            contained &= p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1];
            cycle &= section.adjacent[i].size() == 2;
            for (size_t j : section.adjacent[i])
                if (!visited[j]) {
                    visited[j] = true;
                    pending.push_back(j);
                }
        }
        if (!contained)
            continue;
        if (!cycle) {
            ++open;
            continue;
        }
        size_t previous = first, current = *section.adjacent[first].begin();
        Outline loop{{}, section.points[first], section.points[first]};
        if (testGap)
            loop.boundary.push_back(section.points[first]);
        double twiceArea = 0.;
        while (current != first) {
            if (testGap) {
                Point p = section.points[current];
                loop.boundary.push_back(p);
                for (int k = 0; k < 2; ++k) {
                    loop.lo[k] = std::min(loop.lo[k], p[k]);
                    loop.hi[k] = std::max(loop.hi[k], p[k]);
                }
            }
            const auto& neighbors = section.adjacent[current];
            size_t next = *neighbors.begin() == previous ? *neighbors.rbegin() : *neighbors.begin();
            twiceArea += cross(subtract(section.points[current], section.points[first]),
                               subtract(section.points[next], section.points[first]));
            previous = current;
            current = next;
        }
        double area = std::abs(twiceArea) * .5;
        if (area > 0. && area >= minArea) {
            ++loops;
            areas.push_back(area);
            if (testGap)
                outlines.push_back(std::move(loop));
        }
    }
    unsigned conflicts = 0;
    std::sort(outlines.begin(), outlines.end(),
              [](const Outline& a, const Outline& b) { return a.lo[0] < b.lo[0]; });
    for (size_t i = 0; i < outlines.size(); ++i)
        for (size_t j = i + 1; j < outlines.size() && outlines[j].lo[0] <= outlines[i].hi[0] + gap;
             ++j)
            if (tooClose(outlines[i], outlines[j], gap))
                ++conflicts;
    Json result = check;
    if (testGap)
        result["insufficient_gap_pairs"] = conflicts;
    result["observed_count"] = loops;
    result["open_or_branched_contours"] = open;
    result["loop_areas_m2"] = areas;
    result["ok"] = !open && !conflicts && loops == count.get<int>();
    return result;
}
} // namespace

nlohmann::json auditSurfaceGeometry(const std::string& assetPath, const std::string& contractPath) {
    std::ifstream file(contractPath);
    if (!file)
        throw std::runtime_error("cannot open surface contract: " + contractPath);
    return auditSurfaceGeometryDocument(assetPath, Json::parse(file), contractPath);
}

nlohmann::json auditSurfaceGeometryDocument(const std::string& assetPath, const Json& contract,
                                            const std::string& sourceLabel) {
    if (!contract.is_object() || !contract.contains("version") ||
        !contract.at("version").is_number_integer() || contract.at("version") != 1)
        throw std::invalid_argument("expected surface contract version 1");
    if (!contract.contains("geometry")) {
        if (!contract.contains("uv"))
            throw std::invalid_argument("surface contract requires geometry or uv");
        return {{"ok", true}, {"applied", false}, {"checks", Json::array()}};
    }
    const auto& checks = contract.at("geometry").at("checks");
    if (!checks.is_array() || checks.empty())
        throw std::invalid_argument("geometry.checks must be a nonempty array");
    const auto document = detail::readSceneDocument(assetPath);
    const auto nodes = detail::activeSceneNodes(*document);
    const auto mesh = detail::restSceneMesh(nodes);
    std::optional<std::vector<AuditPart>> namedParts;
    const auto views = contract.at("geometry").value("reference_views", Json::object());
    for (const auto& p : mesh.positions)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::runtime_error("mesh contains nonfinite coordinates");
    std::set<std::string> ids;
    bool ok = true;
    Json results = Json::array();
    for (const auto& check : checks) {
        const std::string id = check.at("id"), type = check.at("type");
        if (id.empty() || !ids.insert(id).second)
            throw std::invalid_argument("geometry check ids must be nonempty and unique");
        try {
            Json result;
            if (type == "depth_difference")
                result = depthCheck(mesh, check);
            else if (type == "layer_clearance")
                result = clearanceCheck(mesh, check);
            else if (type == "layer_order" || type == "mesh_integrity" || type == "body_distance" ||
                     type == "visible_path" || type == "visible_edge") {
                if (!namedParts)
                    namedParts = sceneParts(*document, nodes, mesh);
                if (type == "layer_order")
                    result = layerOrderCheck(mesh, *namedParts, check, views);
                else if (type == "visible_path" || type == "visible_edge") {
                    const auto view = referenceView(views, check.at("view"));
                    result = detail::surfaceIntegrityCheck(mesh, *namedParts, check, &view);
                } else
                    result = detail::surfaceIntegrityCheck(mesh, *namedParts, check, nullptr);
            } else if (type == "section_loops")
                result = sectionCheck(mesh, check);
            else
                throw std::invalid_argument("unknown check type: " + type);
            ok &= result.at("ok").get<bool>();
            results.push_back(std::move(result));
        } catch (const std::exception& e) {
            throw std::invalid_argument(sourceLabel + ": geometry check " + id + ": " + e.what());
        }
    }
    return {{"ok", ok}, {"applied", true}, {"checks", results}};
}
} // namespace forge
