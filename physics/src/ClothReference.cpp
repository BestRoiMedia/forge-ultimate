#include "forge/ClothReference.hpp"
#include "forge/ClothClearance.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <manifold/manifold.h>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <stdexcept>

namespace forge {
namespace cloth_detail {
nlohmann::json measureVisibleEdge(const Mesh&, const Mesh&, Vec3, Vec3, Vec3, std::array<double, 2>,
                                  double, const std::vector<std::array<double, 2>>&,
                                  std::array<double, 2>, double, const std::vector<std::array<double, 2>>&);
}
namespace {
using Json = nlohmann::json;
using Pixel = std::array<double, 2>;

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("cloth_reference: " + message);
}

const Json& field(const Json& object, const std::string& key) {
    if (!object.is_object() || !object.contains(key))
        invalid("missing field '" + key + "'");
    return object.at(key);
}

template <size_t N> std::array<double, N> numbers(const Json& values, const std::string& name) {
    if (!values.is_array() || values.size() != N)
        invalid(name + " must contain " + std::to_string(N) + " numbers");
    std::array<double, N> out{};
    for (size_t i = 0; i < N; ++i) {
        if (!values[i].is_number() || !std::isfinite(values[i].get<double>()))
            invalid(name + " must contain finite numbers");
        out[i] = values[i].get<double>();
    }
    return out;
}

double positive(const Json& value, const std::string& name) {
    if (!value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() <= 0)
        invalid(name + " must be finite and positive");
    return value.get<double>();
}

Vec3 vector3(const Json& value, const std::string& name) {
    const auto p = numbers<3>(value, name);
    return {p[0], p[1], p[2]};
}
Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct View {
    Vec3 right, down, depth;
    Pixel origin;
    double pixelsPerMetre;

    Pixel project(Vec3 p) const {
        return {origin[0] + pixelsPerMetre * dot(right, p),
                origin[1] + pixelsPerMetre * dot(down, p)};
    }
};
using Views = std::map<std::string, View>;
const View& viewFor(const Views& views, const std::string& name) {
    auto it = views.find(name);
    if (it == views.end())
        invalid("unknown view '" + name + "'");
    return it->second;
}

Views readViews(const Json& definitions) {
    if (!definitions.is_object() || definitions.empty())
        invalid("views must name at least one calibrated projection");
    Views views;
    for (const auto& [name, json] : definitions.items()) {
        auto right = vector3(field(json, "right"), "right");
        auto down = vector3(field(json, "down"), "down");
        if (name.empty() || std::abs(dot(right, right) - 1.) > 1e-5 ||
            std::abs(dot(down, down) - 1.) > 1e-5 || std::abs(dot(right, down)) > 1e-5)
            invalid("view '" + name + "' needs orthonormal right and down axes");
        views.emplace(name, View{right, down, cross(down, right),
                                 numbers<2>(field(json, "origin_px"), "origin_px"),
                                 positive(field(json, "pixels_per_m"), "pixels_per_m")});
    }
    return views;
}

Vec3 fitDisplacement(const Views& views, Vec3 anchor, const Json& targets) {
    if (!targets.is_object() || targets.empty())
        invalid("targets_px must map at least one calibrated view to a pixel");
    // Each view contributes two calibrated coordinate constraints. Tiny
    // isotropic damping selects the minimum-motion solution for parallel views.
    std::array<std::array<double, 4>, 3> equations{};
    for (size_t i = 0; i < 3; ++i)
        equations[i][i] = 1e-10 * targets.size();
    for (const auto& [name, target] : targets.items()) {
        const auto& view = viewFor(views, name);
        const auto pixel = numbers<2>(target, "targets_px." + name);
        const auto original = view.project(anchor);
        auto addAxis = [&](Vec3 direction, double residual) {
            const std::array<double, 3> a{direction.x, direction.y, direction.z};
            for (size_t i = 0; i < 3; ++i) {
                for (size_t j = 0; j < 3; ++j)
                    equations[i][j] += a[i] * a[j];
                equations[i][3] += a[i] * residual / view.pixelsPerMetre;
            }
        };
        addAxis(view.right, pixel[0] - original[0]);
        addAxis(view.down, pixel[1] - original[1]);
    }
    for (size_t col = 0; col < 3; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row < 3; ++row)
            if (std::abs(equations[row][col]) > std::abs(equations[pivot][col]))
                pivot = row;
        std::swap(equations[pivot], equations[col]);
        const double divisor = equations[col][col];
        for (size_t j = col; j <= 3; ++j)
            equations[col][j] /= divisor;
        for (size_t row = 0; row < 3; ++row) {
            if (row == col)
                continue;
            const auto coefficient = equations[row][col];
            for (size_t j = col; j <= 3; ++j)
                equations[row][j] -= coefficient * equations[col][j];
        }
    }
    Vec3 delta{equations[0][3], equations[1][3], equations[2][3]};
    if (!std::isfinite(delta.x + delta.y + delta.z))
        invalid("unrepresentable reference fit displacement");
    return delta;
}

void fit(Mesh& mesh, const Views& views, const Json& handles) {
    if (!handles.is_array() || handles.empty() || handles.size() > 4096)
        invalid("fit needs 1–4096 local handles");
    std::vector<size_t> order(mesh.positions.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return mesh.positions[a].x < mesh.positions[b].x; });
    struct Sum {
        Vec3 delta{};
        double weight = 1.;
        bool pinned = false;
    };
    std::vector<Sum> sums(mesh.positions.size());
    std::set<std::array<double, 3>> anchors;
    for (const auto& handle : handles) {
        const auto anchor = vector3(field(handle, "anchor_m"), "anchor_m");
        if (!anchors.insert({anchor.x, anchor.y, anchor.z}).second)
            invalid("duplicate fit anchor; combine its view targets in one handle");
        const auto radius = positive(field(handle, "radius_m"), "radius_m");
        auto delta = fitDisplacement(views, anchor, field(handle, "targets_px"));
        auto start = std::lower_bound(order.begin(), order.end(), anchor.x - radius,
                                      [&](size_t i, double x) { return mesh.positions[i].x < x; });
        bool supported = false;
        for (auto it = start; it != order.end() && mesh.positions[*it].x <= anchor.x + radius;
             ++it) {
            const auto i = *it;
            const auto d = sub(mesh.positions[i], anchor);
            const double r = std::hypot(d.x, d.y, d.z) / radius;
            if (r >= 1.)
                continue;
            supported = true;
            auto& sum = sums[i];
            if (r <= 1e-12) {
                sum = {delta, 1., true};
            } else if (!sum.pinned) {
                const double influence = (1. - r) / r;
                const double weight = influence * influence;
                sum.delta = add(sum.delta, mul(delta, weight));
                sum.weight += weight;
            }
        }
        if (!supported)
            invalid("fit handle has no mesh vertices within radius_m");
    }
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        if (sums[i].weight != 1. || sums[i].pinned) {
            auto& p = mesh.positions[i];
            p = add(p, mul(sums[i].delta, 1. / sums[i].weight));
            if (!std::isfinite(p.x + p.y + p.z))
                invalid("fit produced an unrepresentable position");
        }
    }
}

double orientation(Pixel a, Pixel b, Pixel c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

bool intersect(Pixel a, Pixel b, Pixel c, Pixel d) {
    for (size_t i = 0; i < 2; ++i)
        if (std::max(a[i], b[i]) < std::min(c[i], d[i]) ||
            std::max(c[i], d[i]) < std::min(a[i], b[i]))
            return false;
    auto sign = [](double v) { return (v > 0) - (v < 0); };
    return sign(orientation(a, b, c)) * sign(orientation(a, b, d)) <= 0 &&
           sign(orientation(c, d, a)) * sign(orientation(c, d, b)) <= 0;
}

using Color = std::array<float, 3>;
Color colorOnFace(const Mesh& mesh, size_t face, Vec3 p) {
    const auto* id = mesh.triangles.data() + face * 3;
    const auto a = mesh.positions[id[0]], ab = sub(mesh.positions[id[1]], a),
               ac = sub(mesh.positions[id[2]], a);
    const auto n = cross(ab, ac), ap = sub(p, a);
    const auto denom = dot(n, n);
    if (denom == 0)
        return mesh.vertexColors[id[0]];
    double b = std::clamp(dot(cross(ap, ac), n) / denom, 0., 1.);
    double c = std::clamp(dot(cross(ab, ap), n) / denom, 0., 1.);
    const double aWeight = std::max(0., 1. - b - c);
    Color value;
    for (size_t k = 0; k < 3; k++)
        value[k] = float((aWeight * mesh.vertexColors[id[0]][k] + b * mesh.vertexColors[id[1]][k] +
                          c * mesh.vertexColors[id[2]][k]) /
                         (aWeight + b + c));
    return value;
}

void transferColors(const Mesh& source, Mesh& result, const std::string& rim) {
    if (source.vertexColors.empty())
        return;
    // Shared cut-wall corners inherit their surviving fabric color. If a depth
    // cap introduces a vertex wholly inside the cloth, use its mean source RGB.
    Color fallback{};
    for (size_t k = 0; k < 3; k++) {
        double sum = 0.;
        for (const auto& color : source.vertexColors)
            sum += color[k];
        fallback[k] = float(sum / source.vertexColors.size());
    }
    result.vertexColors.assign(result.positions.size(), fallback);
    std::vector<std::vector<uint32_t>> variants(result.positions.size());
    for (size_t f = 0; f < result.faceMaterials.size(); f++) {
        if (result.faceMaterials[f] == rim)
            continue;
        for (size_t c = 0; c < 3; c++) {
            auto& index = result.triangles[3 * f + c];
            auto value = colorOnFace(source, result.faceIDs[f], result.positions[index]);
            auto& copies = variants[index];
            if (copies.empty()) {
                result.vertexColors[index] = value;
                copies.push_back(index);
                continue;
            }
            auto existing = std::find_if(copies.begin(), copies.end(), [&](uint32_t i) {
                auto original = result.vertexColors[i];
                return std::abs(value[0] - original[0]) < 1e-5 &&
                       std::abs(value[1] - original[1]) < 1e-5 &&
                       std::abs(value[2] - original[2]) < 1e-5;
            });
            if (existing != copies.end()) {
                index = *existing;
                continue;
            }
            // A retained color discontinuity needs its own vertex at the seam.
            auto position = result.positions[index];
            index = uint32_t(result.positions.size());
            copies.push_back(index);
            result.positions.push_back(position);
            result.vertexColors.push_back(value);
        }
    }
}

// A garment can contain two micron-scale hems inside a roughly metre-sized
// character. Converting the entire shell to float inside a Boolean can merge
// unrelated remote edges; perform the operation at native double precision.
manifold::Manifold clothSolid(const Mesh& input, size_t firstFace) {
    manifold::MeshGL64 raw;
    raw.vertProperties.reserve(input.positions.size() * 3);
    for (auto p : input.positions)
        raw.vertProperties.insert(raw.vertProperties.end(), {p.x, p.y, p.z});
    raw.triVerts.assign(input.triangles.begin(), input.triangles.end());
    raw.faceID.resize(input.triangles.size() / 3);
    std::iota(raw.faceID.begin(), raw.faceID.end(), firstFace);
    raw.runOriginalID = {manifold::Manifold::ReserveIDs(1)};
    raw.runIndex = {0, raw.triVerts.size()};
    raw.Merge();
    manifold::Manifold solid(raw);
    if (solid.Status() != manifold::Manifold::Error::NoError)
        invalid("cut requires an oriented watertight garment");
    return solid;
}

Mesh subtractClothPrism(const Mesh& source, const Mesh& prism, const std::string& rim) {
    size_t originalFaces = source.triangles.size() / 3;
    auto result = clothSolid(source, 0) - clothSolid(prism, originalFaces);
    if (result.Status() != manifold::Manifold::Error::NoError)
        invalid("cloth cut Boolean failed");
    auto raw = result.GetMeshGL64();
    Mesh out;
    out.positions.reserve(raw.NumVert());
    for (size_t i = 0; i < raw.vertProperties.size(); i += raw.numProp)
        out.positions.push_back(
            {raw.vertProperties[i], raw.vertProperties[i + 1], raw.vertProperties[i + 2]});
    out.triangles.assign(raw.triVerts.begin(), raw.triVerts.end());
    out.faceIDs.assign(raw.faceID.begin(), raw.faceID.end());
    out.cutFaces.resize(out.faceIDs.size());
    out.faceMaterials.reserve(out.faceIDs.size());
    for (auto id : out.faceIDs)
        out.faceMaterials.push_back(id >= originalFaces            ? rim
                                    : source.faceMaterials.empty() ? "unassigned"
                                                                   : source.faceMaterials[id]);
    return out;
}

Mesh cut(const Mesh& mesh, const Views& views, const Json& operation) {
    const auto& name = field(operation, "view");
    if (!name.is_string())
        invalid("cut view must name a calibrated projection");
    const auto& view = viewFor(views, name.get<std::string>());
    const auto depths = numbers<2>(field(operation, "depth_m"), "depth_m");
    if (depths[0] >= depths[1])
        invalid("depth_m must be an increasing interval along down cross right");
    const auto& vertices = field(operation, "polygon_px");
    if (!vertices.is_array() || vertices.size() < 3 || vertices.size() > 4096)
        invalid("polygon_px needs 3–4096 ordered corners");
    std::vector<Pixel> polygon;
    for (const auto& v : vertices)
        polygon.push_back(numbers<2>(v, "polygon_px corner"));
    if (polygon.front() == polygon.back())
        polygon.pop_back();
    if (polygon.size() < 3)
        invalid("polygon_px needs three distinct corners");
    double area = 0.;
    for (size_t i = 0; i < polygon.size(); ++i) {
        const size_t next = (i + 1) % polygon.size();
        if (polygon[i] == polygon[next])
            invalid("polygon_px contains a zero-length edge");
        area += orientation(polygon[0], polygon[i], polygon[next]);
        for (size_t j = i + 1; j < polygon.size(); ++j) {
            const size_t k = (j + 1) % polygon.size();
            if (j == next || k == i)
                continue;
            if (intersect(polygon[i], polygon[next], polygon[j], polygon[k]))
                invalid("polygon_px must be a simple ordered outline without crossings");
        }
    }
    if (!std::isfinite(area) || std::abs(area) < 1e-10)
        invalid("polygon_px has zero area");
    // The local right-handed basis is (image right, image up, toward viewer).
    // Extrude requires a positive world-plane winding in those coordinates.
    if (area > 0)
        std::reverse(polygon.begin(), polygon.end());
    std::vector<std::vector<double>> profile;
    for (auto p : polygon)
        profile.push_back({(p[0] - view.origin[0]) / view.pixelsPerMetre,
                           (view.origin[1] - p[1]) / view.pixelsPerMetre});
    auto cutter = extrude(profile, depths[1] - depths[0]);
    for (auto& p : cutter.positions)
        p = add(add(mul(view.right, p.x), mul(view.down, -p.y)), mul(view.depth, depths[0] + p.z));
    // Preserve the exact incoming data for a missed depth slab, including
    // per-vertex attributes and pre-existing seams. The Boolean can otherwise
    // reindex even unchanged geometry.
    const auto shellBounds = meshBounds(mesh);
    const auto cutterBounds = meshBounds(cutter);
    if (shellBounds.minimum.x > cutterBounds.maximum.x ||
        shellBounds.maximum.x < cutterBounds.minimum.x ||
        shellBounds.minimum.y > cutterBounds.maximum.y ||
        shellBounds.maximum.y < cutterBounds.minimum.y ||
        shellBounds.minimum.z > cutterBounds.maximum.z ||
        shellBounds.maximum.z < cutterBounds.minimum.z)
        return mesh;
    std::string rim = "cloth_cut_edge";
    while (std::find(mesh.faceMaterials.begin(), mesh.faceMaterials.end(), rim) !=
           mesh.faceMaterials.end())
        rim += "_";
    auto result = subtractClothPrism(mesh, cutter, rim);
    if (result.triangles.empty())
        invalid("cut removes the entire selected garment");
    const bool generated = std::find(result.faceMaterials.begin(), result.faceMaterials.end(),
                                     rim) != result.faceMaterials.end();
    if (!generated) {
        // No new wall can also mean the prism swallowed an entire disconnected
        // piece. Preserve that change; return the original for a genuine miss.
        const auto before = inspect(mesh).volume;
        if (std::abs(inspect(result).volume - before) <= std::abs(before) * 1e-7)
            return mesh;
    }
    transferColors(mesh, result, rim);
    for (size_t f = 0; f < result.faceMaterials.size(); ++f) {
        if (result.faceMaterials[f] == rim) {
            result.faceMaterials[f] = "cloth_cut_edge";
            result.cutFaces[f] = 1;
        } else {
            const auto source = result.faceIDs[f];
            if (!mesh.cutFaces.empty())
                result.cutFaces[f] = mesh.cutFaces[source];
            if (!mesh.faceIDs.empty())
                result.faceIDs[f] = mesh.faceIDs[source];
        }
    }
    return result;
}
} // namespace

Mesh applyClothReference(const Mesh& input, const nlohmann::json& guide, const Mesh* collider,
                         Json* clearanceReports) {
    if (field(guide, "version") != 1)
        invalid("version must be 1");
    const auto& node = field(guide, "node");
    if (!node.is_string() || node.get<std::string>().empty())
        invalid("node must name the garment");
    const auto views = guide.contains("views") ? readViews(guide.at("views")) : Views{};
    const auto& operations = field(guide, "operations");
    if (!operations.is_array() || operations.empty())
        invalid("operations must be a nonempty array");
    if (input.positions.empty() || input.triangles.empty())
        invalid("selected garment is empty");
    if (!input.vertexColors.empty() && input.vertexColors.size() != input.positions.size())
        invalid("vertex color count mismatch");
    if (!input.cutFaces.empty() && input.cutFaces.size() != input.triangles.size() / 3)
        invalid("cut face count mismatch");
    if (!input.faceIDs.empty() && input.faceIDs.size() != input.triangles.size() / 3)
        invalid("face ID count mismatch");
    if (!input.faceMaterials.empty() && input.faceMaterials.size() != input.triangles.size() / 3)
        invalid("face material count mismatch");
    (void)meshBounds(input);
    Mesh result = input;
    for (const auto& operation : operations) {
        const auto& type = field(operation, "type");
        if (type == "fit")
            fit(result, views, field(operation, "handles"));
        else if (type == "cut")
            result = cut(result, views, operation);
        else if (type == "body_clearance") {
            if (!collider)
                invalid("body_clearance requires a collider mesh");
            Json report;
            result = fitClothClearance(result, *collider, operation,
                                       clearanceReports ? &report : nullptr);
            if (clearanceReports)
                clearanceReports->push_back(std::move(report));
        } else
            invalid("operation type must be 'fit', 'cut', or 'body_clearance'");
    }
    return result;
}

nlohmann::json checkClothReference(const Mesh& garment, const Mesh& occluders, const Json& guide) {
    if (field(guide, "version") != 1)
        invalid("version must be 1");
    Json results = Json::array();
    if (!guide.contains("checks"))
        return results;
    const auto views = readViews(field(guide, "views"));
    const auto& checks = field(guide, "checks");
    if (!checks.is_array())
        invalid("checks must be an array");
    (void)meshBounds(garment);
    (void)meshBounds(occluders);
    std::set<std::string> names;
    for (const auto& check : checks) {
        const auto& name = field(check, "name");
        const auto& camera = field(check, "view");
        if (!name.is_string() || name.get<std::string>().empty() ||
            !names.emplace(name.get<std::string>()).second)
            invalid("each check must have a unique nonempty name");
        if (!camera.is_string())
            invalid("check view must name a calibrated projection");
        const auto& view = viewFor(views, camera.get<std::string>());
        const auto& edge = field(check, "edge_px");
        if (!edge.is_array() || edge.size() < 2 || edge.size() > 8192)
            invalid("edge_px must contain 2–8192 ordered points");
        const std::string boundary = check.value("boundary", std::string("bottom"));
        if (boundary != "top" && boundary != "bottom" && boundary != "left" && boundary != "right")
            invalid("boundary must be top, bottom, left or right");
        const bool horizontal = boundary == "left" || boundary == "right";
        const bool reversed = boundary == "left" || boundary == "top";
        const int sampleAxis = horizontal ? 1 : 0;
        const char* region = horizontal ? "region_x_px" : "region_y_px";
        auto interval = numbers<2>(field(check, region), region);
        if (!(interval[1] > interval[0]))
            invalid(std::string(region) + " must be an increasing interval");
        const double sign = reversed ? -1. : 1.;
        // Transpose and/or reverse the raster axes without changing which
        // geometry is closest to the calibrated camera.
        auto transform = [&](Pixel v) -> Pixel {
            return {v[sampleAxis], sign * v[1 - sampleAxis]};
        };
        std::vector<Pixel> points;
        for (const auto& p : edge) {
            auto pixel = numbers<2>(p, "edge_px");
            if (pixel[1 - sampleAxis] < interval[0] || pixel[1 - sampleAxis] > interval[1])
                invalid(std::string("edge_px must lie within ") + region);
            points.push_back(transform(pixel));
        }
        if (reversed)
            interval = {-interval[1], -interval[0]};
        std::vector<Pixel> ranges;
        if (check.contains("sample_ranges_px")) {
            const auto& values = check.at("sample_ranges_px");
            if (!values.is_array() || values.empty())
                invalid("sample_ranges_px must contain one or more intervals");
            for (const auto& value : values) {
                auto range = numbers<2>(value, "sample_ranges_px");
                if (range[1] < range[0] || (!ranges.empty() && range[0] <= ranges.back()[1]))
                    invalid("sample_ranges_px intervals must be ordered and disjoint");
                ranges.push_back(range);
            }
        }
        auto report = cloth_detail::measureVisibleEdge(
            garment, occluders, horizontal ? view.down : view.right,
            mul(horizontal ? view.right : view.down, sign), view.depth, transform(view.origin),
            view.pixelsPerMetre, points, interval, sign, ranges);
        report["boundary"] = boundary;
        report["sample_axis"] = horizontal ? "y" : "x";
        for (const char* key : {"expected", "measured", "missing"})
            report[std::string(key) + (horizontal ? "_rows" : "_columns")] =
                report.at(std::string(key) + "_samples");
        report["name"] = name;
        report["view"] = camera;
        if (check.contains("max_mean_error_px")) {
            const auto& limit = check.at("max_mean_error_px");
            if (!limit.is_number() || !std::isfinite(limit.get<double>()) ||
                limit.get<double>() < 0)
                invalid("max_mean_error_px must be finite and nonnegative");
            report["max_mean_error_px"] = limit;
            report["ok"] = report["ok"].get<bool>() &&
                           report["mean_abs_error_px"].get<double>() <= limit.get<double>();
        }
        results.push_back(std::move(report));
    }
    return results;
}
} // namespace forge
