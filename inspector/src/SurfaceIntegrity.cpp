#include "SurfaceIntegrity.hpp"
#include "TriangleSurface.hpp"
#include "forge/ClothReference.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace forge::detail {
namespace {
using Json = nlohmann::json;
using Point = std::array<double, 2>;

double finite(const Json& j) {
    if (!j.is_number() || !std::isfinite(j.get<double>()))
        throw std::invalid_argument("expected a finite number");
    return j.get<double>();
}

Json meshIntegrity(const Mesh& mesh, const AuditPart& part, const Json& check) {
    const auto expected = check.value("expected_components", Json(1));
    if (!expected.is_number_integer() || expected < 1)
        throw std::invalid_argument("expected_components must be a positive integer");
    const bool closed = check.value("require_closed", false);
    const size_t faces = (part.end - part.first) / 3;
    std::vector<size_t> parent(faces);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    // Weld only exactly coincident positions; even a small physical crack matters here.
    std::map<std::array<double, 3>, size_t> vertices;
    struct Edge {
        size_t firstFace, count;
        int balance;
    };
    std::map<std::pair<size_t, size_t>, Edge> edges;
    size_t degenerate = 0;
    for (size_t f = 0; f < faces; ++f) {
        std::array<size_t, 3> v;
        std::array<Vec3, 3> p;
        for (size_t k = 0; k < 3; ++k) {
            p[k] = mesh.positions[mesh.triangles[part.first + 3 * f + k]];
            const std::array<double, 3> key{p[k].x, p[k].y, p[k].z};
            v[k] = vertices.try_emplace(key, vertices.size()).first->second;
        }
        auto ux = p[1].x - p[0].x, uy = p[1].y - p[0].y, uz = p[1].z - p[0].z;
        auto vx = p[2].x - p[0].x, vy = p[2].y - p[0].y, vz = p[2].z - p[0].z;
        if (uy * vz == uz * vy && uz * vx == ux * vz && ux * vy == uy * vx)
            ++degenerate;
        for (size_t k = 0; k < 3; ++k) {
            const auto a = v[k], b = v[(k + 1) % 3];
            auto& edge = edges.try_emplace(std::minmax(a, b), Edge{f, 0, 0}).first->second;
            if (edge.count++)
                parent[root(f)] = root(edge.firstFace);
            edge.balance += a < b ? 1 : -1;
        }
    }
    size_t boundary = 0, nonmanifold = 0, winding = 0;
    Json edgeExamples = Json::array();
    std::vector<std::array<double, 3>> points(vertices.size());
    for (const auto& [p, i] : vertices)
        points[i] = p;
    for (const auto& [key, edge] : edges) {
        boundary += edge.count == 1;
        nonmanifold += edge.count > 2;
        winding += edge.count == 2 && edge.balance != 0;
        if (edgeExamples.size() < 8 &&
            ((closed && edge.count == 1) || edge.count > 2 || (edge.count == 2 && edge.balance))) {
            edgeExamples.push_back({{"a_m", points[key.first]},
                                    {"b_m", points[key.second]},
                                    {"incident_faces", edge.count}});
        }
    }
    std::map<size_t, size_t> faceCounts;
    for (size_t i = 0; i < faces; ++i)
        ++faceCounts[root(i)];
    const size_t components = faceCounts.size();
    Json result = check;
    result.update(Json{{"components", components},
                       {"boundary_edges", boundary},
                       {"nonmanifold_edges", nonmanifold},
                       {"inconsistent_winding_edges", winding},
                       {"degenerate_faces", degenerate},
                       {"ok", components == expected && !degenerate && !nonmanifold && !winding &&
                                  (!closed || !boundary)}});
    if (!edgeExamples.empty())
        result["edge_examples"] = std::move(edgeExamples);
    if (components != expected) {
        std::vector<std::pair<size_t, size_t>> islands(faceCounts.begin(), faceCounts.end());
        std::sort(islands.begin(), islands.end(), [](auto a, auto b) {
            return std::tie(a.second, a.first) < std::tie(b.second, b.first);
        });
        for (size_t i = 0; i < std::min<size_t>(8, islands.size()); ++i) {
            auto [face, count] = islands[i];
            auto p = mesh.positions[mesh.triangles[part.first + 3 * face]];
            result["component_examples"].push_back(
                {{"faces", count}, {"point_m", {p.x, p.y, p.z}}});
        }
    }
    return result;
}

// Face ordinals follow the named part's exported triangle order across primitives.
// Barycentric witnesses follow the same material point through a topology-preserving fit.
Json bodyDistance(const Mesh& scene, const AuditPart& part, const std::vector<AuditPart>& parts,
                  const Json& check) {
    const std::string body = check.at("body");
    const double lo = finite(check.at("min_m")), hi = finite(check.at("max_m"));
    const double tolerance = finite(check.at("max_offset_m"));
    const auto& witnesses = check.at("samples");
    if (body.empty() || lo < 0 || hi < lo || tolerance < 0 || !witnesses.is_array() ||
        witnesses.empty() || witnesses.size() > 4096)
        throw std::invalid_argument("body_distance needs a body, ordered distances, a nonnegative "
                                    "max_offset_m and 1 to 4096 samples");
    const AuditPart* collider = nullptr;
    for (const auto& candidate : parts)
        if (candidate.nodeName == body || candidate.meshName == body) {
            if (collider)
                throw std::invalid_argument("ambiguous body in body_distance");
            collider = &candidate;
        }
    Json result = check;
    if (!collider || collider == &part) {
        result.update(Json{{"ok", false}, {"reason", collider ? "self_collider" : "unknown_body"}});
        return result;
    }
    Mesh solid;
    solid.positions = scene.positions;
    solid.triangles.assign(scene.triangles.begin() + collider->first,
                           scene.triangles.begin() + collider->end);
    const proximity::TriangleSurface surface(solid);
    Json measurements = Json::array();
    size_t failed = 0;
    for (const auto& sample : witnesses) {
        const auto& ordinal = sample.at("face");
        const auto& bary = sample.at("barycentric");
        const auto& reference = sample.at("reference_m");
        if (!ordinal.is_number_integer() || ordinal < 0 || !bary.is_array() || bary.size() != 3 ||
            !reference.is_array() || reference.size() != 3)
            throw std::invalid_argument("expected a face index, barycentric triple and reference_m");
        const Vec3 expected{finite(reference[0]), finite(reference[1]), finite(reference[2])};
        const std::array<double, 3> weights{finite(bary[0]), finite(bary[1]), finite(bary[2])};
        if (std::any_of(weights.begin(), weights.end(), [](double v){ return v < 0 || v > 1; }) ||
            std::abs(std::accumulate(weights.begin(), weights.end(), 0.) - 1.) > 1e-8)
            throw std::invalid_argument("barycentric weights must be nonnegative and sum to one");
        const size_t face = ordinal.get<size_t>();
        if (face >= (part.end - part.first) / 3) {
            measurements.push_back({{"face", face}, {"ok", false}, {"reason", "missing_face"}});
            ++failed;
            continue;
        }
        Vec3 point{};
        for (size_t k = 0; k < 3; ++k) {
            const auto p = scene.positions[scene.triangles[part.first + 3 * face + k]];
            point.x += weights[k] * p.x;
            point.y += weights[k] * p.y;
            point.z += weights[k] * p.z;
        }
        const auto hit = surface.nearest(point);
        const double gap = std::sqrt(hit.squared);
        const double offset = std::hypot(point.x - expected.x, point.y - expected.y, point.z - expected.z);
        const bool ok = offset <= tolerance && gap >= lo && gap <= hi;
        failed += !ok;
        measurements.push_back({{"face", face}, {"point_m", {point.x, point.y, point.z}},
                                {"nearest_body_m", {hit.point.x, hit.point.y, hit.point.z}},
                                {"distance_m", gap}, {"reference_offset_m", offset}, {"ok", ok}});
    }
    result.update(Json{{"ok", failed == 0}, {"failed_samples", failed},
                       {"measurements", std::move(measurements)}});
    return result;
}

Json visibleEdge(const Mesh& scene, const AuditPart& part, const AuditView& view,
                 const Json& check) {
    // The edge rasterizer accepts two meshes: the selected surface and every potential occluder.
    auto extract = [&](bool selected) {
        Mesh out;
        std::vector<uint32_t> indices(scene.positions.size(), UINT32_MAX);
        auto append = [&](size_t first, size_t end) {
            for (size_t i = first; i < end; ++i) {
                const auto original = scene.triangles[i];
                auto& index = indices[original];
                if (index == UINT32_MAX) {
                    index = uint32_t(out.positions.size());
                    out.positions.push_back(scene.positions[original]);
                }
                out.triangles.push_back(index);
            }
        };
        if (selected)
            append(part.first, part.end);
        else {
            append(0, part.first);
            append(part.end, scene.triangles.size());
        }
        return out;
    };
    Json edge = check;
    edge["name"] = check.at("id");
    const std::string viewName = check.at("view");
    const Json calibration = {{"origin_px", view.origin},
                              {"pixels_per_m", view.pixelsPerMeter},
                              {"right", {view.right.x, view.right.y, view.right.z}},
                              {"down", {-view.up.x, -view.up.y, -view.up.z}}};
    Json guide = {{"version", 1}, {"views", {{viewName, calibration}}}, {"checks", Json::array({edge})}};
    const auto measurement = checkClothReference(extract(true), extract(false), guide);
    Json result = check;
    result.update(measurement.at(0));
    return result;
}

double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Json visiblePath(const Mesh& mesh, const std::vector<AuditPart>& parts,
                 const std::set<size_t>& targets, const AuditView& view, const Json& check) {
    const double step = finite(check.value("max_step_px", Json(1.0)));
    const double clearance = finite(check.value("min_clearance_m", Json(0.0)));
    if (step <= 0 || clearance < 0)
        throw std::invalid_argument("max_step_px must be positive and min_clearance_m nonnegative");
    const double jump = check.contains("max_depth_step_m")
                            ? finite(check.at("max_depth_step_m"))
                            : std::numeric_limits<double>::infinity();
    if (jump < 0)
        throw std::invalid_argument("max_depth_step_m must be nonnegative");
    const auto& path = check.at("path_px");
    if (!path.is_array() || path.size() < 2)
        throw std::invalid_argument("path_px requires at least two distinct points");
    std::vector<Point> samples;
    for (const auto& j : path) {
        if (!j.is_array() || j.size() != 2)
            throw std::invalid_argument("path_px requires pixel coordinate pairs");
        const Point next{finite(j[0]), finite(j[1])};
        if (samples.empty()) {
            samples.push_back(next);
            continue;
        }
        const auto last = samples.back();
        if (next == last)
            continue;
        const double n = std::ceil(std::hypot(next[0] - last[0], next[1] - last[1]) / step);
        if (!std::isfinite(n) || n > 65536 - samples.size())
            throw std::invalid_argument("visible_path exceeds 65536 samples");
        for (size_t k = 1; k <= size_t(n); ++k)
            samples.push_back(
                {std::lerp(last[0], next[0], k / n), std::lerp(last[1], next[1], k / n)});
    }
    if (samples.size() < 2)
        throw std::invalid_argument("path_px requires at least two distinct points");

    // Scan triangles against the path in screen space. Sorting probes along their longest
    // axis keeps the cost proportional to overlaps even on a high-resolution character.
    std::vector<size_t> order(samples.size());
    std::iota(order.begin(), order.end(), 0);
    auto span = [&](int axis) {
        auto [lo, hi] = std::minmax_element(samples.begin(), samples.end(),
                                            [&](Point a, Point b) { return a[axis] < b[axis]; });
        return (*hi)[axis] - (*lo)[axis];
    };
    const int axis = span(0) >= span(1) ? 0 : 1;
    std::sort(order.begin(), order.end(),
              [&](auto i, auto j) { return samples[i][axis] < samples[j][axis]; });
    std::vector<std::array<double, 3>> screen;
    screen.reserve(mesh.positions.size());
    for (auto p : mesh.positions)
        screen.push_back({view.origin[0] + dot(p, view.right) * view.pixelsPerMeter,
                          view.origin[1] - dot(p, view.up) * view.pixelsPerMeter,
                          dot(p, view.camera)});
    constexpr double empty = -std::numeric_limits<double>::infinity();
    struct Hit {
        double target = -std::numeric_limits<double>::infinity(), other = -std::numeric_limits<double>::infinity();
        size_t otherPart = 0;
    };
    std::vector<Hit> hits(samples.size());
    constexpr double pad = 1e-7;
    for (size_t part = 0; part < parts.size(); ++part) {
        const bool isTarget = targets.contains(part);
        for (size_t i = parts[part].first; i < parts[part].end; i += 3) {
            const auto& a = screen[mesh.triangles[i]];
            const auto& b = screen[mesh.triangles[i + 1]];
            const auto& c = screen[mesh.triangles[i + 2]];
            const double lo = std::min({a[axis], b[axis], c[axis]}) - pad;
            const double hi = std::max({a[axis], b[axis], c[axis]}) + pad;
            if (hi < samples[order.front()][axis] || lo > samples[order.back()][axis])
                continue;
            const int other = 1 - axis;
            const double lower = std::min({a[other], b[other], c[other]}) - pad;
            const double upper = std::max({a[other], b[other], c[other]}) + pad;
            const double bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0], cy = c[1] - a[1];
            const double det = bx * cy - by * cx;
            if (det == 0)
                continue;
            auto it = std::lower_bound(order.begin(), order.end(), lo,
                                       [&](size_t k, double x) { return samples[k][axis] < x; });
            for (; it != order.end() && samples[*it][axis] <= hi; ++it) {
                auto p = samples[*it];
                if (p[other] < lower || p[other] > upper)
                    continue;
                const double x = p[0] - a[0], y = p[1] - a[1];
                const double u = (x * cy - y * cx) / det, v = (bx * y - by * x) / det;
                if (u < -1e-10 || v < -1e-10 || u + v > 1 + 1e-10)
                    continue;
                const double depth = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
                auto& h = hits[*it];
                if (isTarget)
                    h.target = std::max(h.target, depth);
                else if (depth > h.other) {
                    h.other = depth;
                    h.otherPart = part;
                }
            }
        }
    }
    Json failures = Json::array(), reasons = Json::object();
    size_t failed = 0;
    bool previousVisible = false;
    double maxDepthStep = 0;
    std::optional<double> minClearance;
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto h = hits[i];
        const char* reason = nullptr;
        if (h.target == empty)
            reason = "missing_surface";
        else if (h.other >= h.target - 1e-7)
            reason = "occluded_or_coincident";
        else if (h.target - h.other < clearance)
            reason = "insufficient_clearance";
        const bool visible = !reason;
        if (h.target != empty && h.other != empty) {
            const double gap = h.target - h.other;
            if (!minClearance || gap < *minClearance)
                minClearance = gap;
        }
        if (visible && previousVisible) {
            const double delta = std::abs(h.target - hits[i - 1].target);
            maxDepthStep = std::max(maxDepthStep, delta);
            if (delta > jump)
                reason = "depth_jump";
        }
        previousVisible = visible;
        if (!reason)
            continue;
        reasons[reason] = reasons.value(reason, size_t(0)) + 1;
        ++failed;
        if (failures.size() >= 16)
            continue;
        Json sample = {{"point_px", samples[i]}, {"reason", reason}};
        if (h.target != empty)
            sample["target_depth_m"] = h.target;
        if (h.other != empty) {
            sample["other_node"] = parts[h.otherPart].nodeName;
            sample["other_mesh"] = parts[h.otherPart].meshName;
            sample["other_depth_m"] = h.other;
        }
        if (visible)
            sample["previous_depth_m"] = hits[i - 1].target;
        failures.push_back(std::move(sample));
    }
    Json result = check;
    result.update(
        Json{{"ok", failed == 0},
             {"samples", samples.size()},
             {"observed_max_depth_step_m", maxDepthStep},
             {"observed_min_clearance_m", minClearance ? Json(*minClearance) : Json(nullptr)},
             {"failed_samples", failed},
             {"failure_counts", reasons},
             {"first_failures", failures}});
    return result;
}
} // namespace

Json surfaceIntegrityCheck(const Mesh& mesh, const std::vector<AuditPart>& parts, const Json& check,
                           const AuditView* view) {
    const auto name = check.at("part").get<std::string>();
    if (name.empty())
        throw std::invalid_argument("part name must be nonempty");
    std::vector<size_t> matches;
    for (size_t i = 0; i < parts.size(); ++i)
        if (parts[i].nodeName == name || parts[i].meshName == name)
            matches.push_back(i);
    if (matches.size() != 1) {
        Json result = check;
        result.update(
            Json{{"ok", false}, {"reason", matches.empty() ? "unknown_part" : "ambiguous_part"}});
        return result;
    }
    if (check.at("type") == "body_distance")
        return bodyDistance(mesh, parts[matches.front()], parts, check);
    if (!view)
        return meshIntegrity(mesh, parts[matches.front()], check);
    if (check.at("type") == "visible_edge")
        return visibleEdge(mesh, parts[matches.front()], *view, check);
    std::set<size_t> targets{matches.front()};
    const auto alternates = check.value("optional_surface_parts", Json::array());
    if (!alternates.is_array())
        throw std::invalid_argument("optional_surface_parts must be an array of names");
    for (const auto& label : alternates) {
        const auto alternate = label.get<std::string>();
        if (alternate.empty())
            throw std::invalid_argument("empty optional_surface_parts entry");
        size_t count = 0;
        for (size_t i = 0; i < parts.size(); ++i)
            if (parts[i].nodeName == alternate || parts[i].meshName == alternate) {
                ++count;
                targets.insert(i);
            }
        if (count > 1)
            throw std::invalid_argument("ambiguous optional surface part: " + alternate);
    }
    return visiblePath(mesh, parts, targets, *view, check);
}
} // namespace forge::detail
