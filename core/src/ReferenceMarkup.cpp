#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferenceLandmarks.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;

[[noreturn]] void bad(const std::string& why) {
    throw std::invalid_argument("reference markup: " + why);
}

const std::string& text(const J& o, const char* key, bool emptyAllowed = false) {
    const auto& field = o.at(key);
    if (!field.is_string())
        bad(std::string(key) + " must be text");
    const auto& value = field.get_ref<const std::string&>();
    if ((!emptyAllowed && value.find_first_not_of(" \t\n\r") == std::string::npos) ||
        value.find('\0') != std::string::npos)
        bad(std::string("invalid ") + key);
    return value;
}

std::string identifier(const J& row) {
    const auto& value = text(row, "id");
    if (value == "." || value == ".." ||
        value.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_") !=
            std::string::npos)
        bad("invalid id '" + value + "'");
    return value;
}

const std::string& choice(const J& row, const char* key,
                          std::initializer_list<std::string_view> allowed) {
    const auto& value = text(row, key);
    if (std::find(allowed.begin(), allowed.end(), value) == allowed.end())
        bad(std::string("unknown ") + key + " '" + value + "'");
    return value;
}

const std::string& status(const J& row) {
    return choice(row, "status", {"suggested", "accepted", "rejected"});
}

double number(const J& field) {
    if (!field.is_number() || !std::isfinite(field.get<double>()))
        bad("expected a finite number");
    return field.get<double>();
}

void referencePasses(const J& passes) {
    if (!passes.is_object())
        bad("view.passes must be an object");
    for (const auto& [name, pass] : passes.items()) {
        if (name != "clay" && name != "albedo" && name != "normal" && name != "depth" &&
            name != "part_id")
            bad("unknown reference pass " + name);
        if (!pass.is_object())
            bad(name + " pass must be an object");
        const auto& image = text(pass, "image");
        const auto colon = image.find(':');
        if (image.front() == '/' || image.front() == '\\' ||
            (colon != std::string::npos && colon < image.find_first_of("/\\")))
            bad(name + " pass image must be a relative file path");
        const auto& source =
            choice(pass, "provenance", {"rendered", "captured", "estimated", "authored"});
        if (name == "normal")
            choice(pass, "space", {"camera"});
        else if (pass.contains("space"))
            bad("space applies only to a normal pass");
        if (name == "depth") {
            const auto& encoding = choice(pass, "encoding", {"relative", "linear_meters"});
            if (encoding == "linear_meters") {
                if (source != "rendered" && source != "captured")
                    bad("linear_meters requires a rendered or captured depth pass");
                if (number(pass.at("meters_per_unit")) <= 0.)
                    bad("depth meters_per_unit must be positive");
                if (pass.contains("near"))
                    bad("near polarity applies only to relative depth");
            } else {
                if (pass.contains("meters_per_unit"))
                    bad("relative depth cannot specify meters_per_unit");
                if (pass.contains("near"))
                    choice(pass, "near", {"bright", "dark"});
            }
        } else if (pass.contains("encoding") || pass.contains("meters_per_unit") ||
                   pass.contains("near"))
            bad("encoding, meters_per_unit and near apply only to a depth pass");
    }
}

template <size_t N> std::array<double, N> vector(const J& field, const std::string& name) {
    if (!field.is_array() || field.size() != N)
        bad("invalid coordinates in " + name);
    std::array<double, N> values;
    for (size_t i = 0; i < N; ++i)
        values[i] = number(field[i]);
    return values;
}

void camera(const J& spec) {
    vector<2>(spec.at("origin_px"), "camera.origin_px");
    if (number(spec.at("pixels_per_meter")) <= 0.)
        bad("camera scale must be positive");
    auto eye = vector<3>(spec.at("toward_camera"), "toward_camera");
    auto up = vector<3>(spec.at("up"), "up");
    for (auto* axis : {&eye, &up}) {
        double norm = std::hypot((*axis)[0], (*axis)[1], (*axis)[2]);
        if (!std::isfinite(norm) || norm < 1e-12)
            bad("camera axes must be nonzero");
        for (auto& c : *axis)
            c /= norm;
    }
    if (std::hypot(eye[1] * up[2] - eye[2] * up[1], eye[2] * up[0] - eye[0] * up[2],
                   eye[0] * up[1] - eye[1] * up[0]) < 1e-10)
        bad("camera up and view direction must be independent");
}

using Point = std::array<double, 2>;

std::set<Point> validatePath(const J& points, const J& view, const std::string& id,
                             size_t minPoints) {
    if (!points.is_array() || points.size() < minPoints || points.size() > 8192)
        bad("invalid point count in " + id);
    std::set<Point> distinct;
    for (const auto& v : points) {
        auto p = vector<2>(v, "points");
        if (p[0] < 0 || p[1] < 0 || p[0] > number(view.at("width")) ||
            p[1] > number(view.at("height")))
            bad("point outside view in " + id);
        distinct.insert(p);
    }
    if (distinct.size() < minPoints)
        bad("mark needs distinct image points in " + id);
    return distinct;
}

void validateMark(const J& mark, const J& view) {
    const auto& kind =
        choice(mark, "kind", {"region", "free_edge", "front_of", "fit_to", "detail", "owned_edge"});
    const size_t minPoints = kind == "region"                                ? 3
                             : (kind == "free_edge" || kind == "owned_edge") ? 2
                                                                             : 1;
    const auto id = identifier(mark);
    const auto distinct = validatePath(mark.at("points"), view, id, minPoints);
    if (kind == "owned_edge" && mark.contains("proposed_points"))
        validatePath(mark.at("proposed_points"), view, id + ".proposed_points", 2);
    if (mark.value("detail_role", std::string{}) == "visible_boundary" &&
        (kind != "detail" || distinct.size() < 2))
        bad("visible_boundary needs a detail stroke with at least two distinct image points");
    if (mark.contains("note"))
        text(mark, "note", true);
    if (mark.contains("require_frontmost") &&
        (kind != "front_of" || !mark.at("require_frontmost").is_boolean()))
        bad("require_frontmost is a boolean on front_of marks");
    if (mark.contains("edge_check")) {
        if (kind != "free_edge")
            bad("edge_check requires a free_edge mark");
        const auto& edge = mark.at("edge_check");
        const auto side = choice(edge, "boundary", {"top", "bottom", "left", "right"});
        const bool sideEdge = side == "left" || side == "right";
        const auto region =
            vector<2>(edge.at(sideEdge ? "region_x_px" : "region_y_px"), "edge scan interval");
        if (region[0] < 0 || region[1] <= region[0] ||
            region[1] > number(view.at(sideEdge ? "width" : "height")) ||
            number(edge.at("max_mean_error_px")) < 0)
            bad("invalid edge scan interval or tolerance");
        double first = INFINITY, last = -INFINITY;
        for (const auto& p : distinct) {
            const auto scan = p[sideEdge ? 0 : 1];
            if (scan < region[0] || scan > region[1])
                bad("free edge is outside its scan interval");
            first = std::min(first, p[sideEdge ? 1 : 0]);
            last = std::max(last, p[sideEdge ? 1 : 0]);
        }
        if (std::ceil(first) > std::floor(last))
            bad("free edge has no measurable scanline");
    }
}

struct ArcPath {
    std::vector<Point> points;
    std::vector<double> fractions;

    explicit ArcPath(std::vector<Point> vertices) {
        for (const auto& p : vertices) {
            double length = 0;
            if (!points.empty()) {
                auto last = points.back();
                length = fractions.back() + std::hypot(p[0] - last[0], p[1] - last[1]);
                if (length == fractions.back())
                    continue;
            }
            points.push_back(p);
            fractions.push_back(length);
        }
        const double total = fractions.back();
        for (auto& t : fractions)
            t /= total;
    }

    Point at(double t) const {
        if (t <= 0)
            return points.front();
        if (t >= 1)
            return points.back();
        auto end = std::lower_bound(fractions.begin() + 1, fractions.end(), t) - fractions.begin();
        const double u = (t - fractions[end - 1]) / (fractions[end] - fractions[end - 1]);
        return {std::lerp(points[end - 1][0], points[end][0], u),
                std::lerp(points[end - 1][1], points[end][1], u)};
    }
};

// Over an interval between vertices, displacement is linear. Integrating its
// squared length gives a vertex-density-independent RMS; its maximum is at an end.
std::pair<double, double> displacement(const ArcPath& baseline, const ArcPath& current) {
    std::vector<double> knots;
    std::set_union(baseline.fractions.begin(), baseline.fractions.end(), current.fractions.begin(),
                   current.fractions.end(), std::back_inserter(knots));
    double squaredIntegral = 0, maxPx = 0, previousT = 0;
    Point previous{};
    for (double t : knots) {
        auto a = baseline.at(t), b = current.at(t);
        Point delta{a[0] - b[0], a[1] - b[1]};
        for (size_t axis = 0; axis < 2; ++axis) {
            double p = previous[axis], q = delta[axis];
            squaredIntegral += (t - previousT) * (p * p + p * q + q * q) / 3.0;
        }
        maxPx = std::max(maxPx, std::hypot(delta[0], delta[1]));
        previous = delta;
        previousT = t;
    }
    return {std::sqrt(squaredIntegral), maxPx};
}

J edgeCorrection(const J& mark) {
    const ArcPath current(mark.at("points").get<std::vector<Point>>());
    auto vertices = mark.at("proposed_points").get<std::vector<Point>>();
    const auto forward = displacement(ArcPath(vertices), current);
    std::reverse(vertices.begin(), vertices.end());
    const auto reverse = displacement(ArcPath(vertices), current);
    const auto [rms, max] = std::min(forward, reverse);
    return {{"method", "normalized_arclength"},
            {"rms_px", rms},
            {"max_px", max},
            {"orientation_reversed", reverse < forward}};
}

J resolveSpacing(const J& mark, const std::map<std::string, const J*>& views) {
    const auto& evidence = mark.at("spacing_evidence");
    if (!evidence.is_object() || mark.at("edge_role") != "occlusion" || !mark.contains("behind"))
        bad("spacing_evidence needs an occlusion edge with an identified owner and behind part");
    const auto& kind = choice(evidence, "kind", {"design_prior", "calibrated_view"});
    text(evidence, "note");
    if (evidence.contains("part") || evidence.contains("behind")) {
        if (!evidence.contains("part") || !evidence.contains("behind") ||
            evidence.at("part") != mark.at("part") || evidence.at("behind") != mark.at("behind"))
            bad("spacing_evidence belongs to a different pair of parts");
    }
    for (const auto& [key, value] : evidence.items()) {
        if (key == "kind" || key == "note" || key == "part" || key == "behind")
            continue;
        const bool expected = kind == "design_prior"
                                  ? key == "min_mm" || key == "max_mm"
                                  : key == "view" || key == "owner_point_px" ||
                                        key == "behind_point_px" || key == "uncertainty_px";
        if (!expected)
            bad("unexpected " + key + " in " + kind + " spacing_evidence");
    }
    if (kind == "design_prior") {
        const double lo = number(evidence.at("min_mm")), hi = number(evidence.at("max_mm"));
        if (lo < 0 || hi < lo)
            bad("design spacing range must satisfy 0 <= min_mm <= max_mm");
        return {{"kind", kind}, {"min_mm", lo}, {"max_mm", hi}};
    }
    const auto& primary = *views.at(text(mark, "view"));
    const auto& witnessId = text(evidence, "view");
    if (!views.contains(witnessId) || witnessId == text(mark, "view"))
        bad("calibrated spacing requires a distinct witness view");
    const auto& witness = *views.at(witnessId);
    if (!primary.contains("camera") || !witness.contains("camera"))
        bad("calibrated spacing requires cameras on both views");
    for (auto key : {"owner_point_px", "behind_point_px"}) {
        const auto p = vector<2>(evidence.at(key), key);
        if (p[0] < 0 || p[1] < 0 || p[0] >= number(witness.at("width")) ||
            p[1] >= number(witness.at("height")))
            bad("spacing landmark outside witness image");
    }
    return measureReferenceLayerSeparation(primary.at("camera"), witness.at("camera"), evidence);
}

const char* instruction(const std::string& kind) {
    if (kind == "region")
        return "identify_part_surface";
    if (kind == "free_edge")
        return "shape_free_boundary";
    if (kind == "front_of")
        return "order_surfaces_in_view";
    if (kind == "fit_to")
        return "fit_part_to_surface";
    return "model_local_detail";
}

J compile(const J& board) {
    if (!board.at("version").is_number_integer() || board.at("version") != 1)
        bad("unsupported version");
    for (const auto& key : {"views", "parts", "marks"})
        if (!board.at(key).is_array())
            bad(std::string(key) + " must be an array");

    J result = {{"schema", "forge.reference-plan/1"},
                {"title", text(board, "title")},
                {"coordinates", "source image pixels, origin top-left, +y down"},
                {"views", board.at("views")},
                {"parts", J::array()},
                {"pending_parts", J::array()},
                {"pending", J::array()},
                {"edge_review", J::array()},
                {"surface_contract", nullptr}};
    for (auto key : {"model", "turnaround"})
        if (board.contains(key))
            result[key] = text(board, key);
    std::map<std::string, const J*> views, parts;
    std::map<std::string, size_t> accepted;
    J calibrated = J::object();
    for (const auto& view : board.at("views")) {
        const auto id = identifier(view);
        if (!views.emplace(id, &view).second)
            bad("duplicate view " + id);
        text(view, "label");
        text(view, "image");
        if (view.contains("render"))
            text(view, "render");
        if (view.contains("line_image"))
            text(view, "line_image");
        if (view.contains("passes"))
            referencePasses(view.at("passes"));
        for (auto key : {"width", "height"})
            if (!view.at(key).is_number_integer() || number(view.at(key)) <= 0 ||
                number(view.at(key)) > 2147483647.)
                bad("view dimensions must be positive pixel counts");
        if (view.contains("camera")) {
            camera(view.at("camera"));
            calibrated[id] = view.at("camera");
        }
    }
    for (const auto& part : board.at("parts")) {
        const auto id = identifier(part);
        if (!parts.emplace(id, &part).second)
            bad("duplicate part " + id);
        text(part, "label");
        if (part.contains("mesh"))
            text(part, "mesh", true);
        const auto& color = text(part, "color");
        if (color.size() != 7 || color.front() != '#' ||
            color.find_first_not_of("0123456789abcdefABCDEF", 1) != std::string::npos)
            bad("part color must be #RRGGBB");
        choice(part, "confidence", {"confident", "uncertain"});
        const auto& decision = status(part);
        if (decision == "accepted") {
            accepted[id] = result["parts"].size();
            J published = part;
            published["binding"] =
                part.value("mesh", std::string{}).empty() ? "needs_mesh" : "named_mesh";
            published["instructions"] = J::array();
            result["parts"].push_back(std::move(published));
        } else if (decision == "suggested")
            result["pending_parts"].push_back(part);
    }

    std::set<std::string> ids;
    J checks = J::array();
    std::map<std::string, std::vector<std::string>> unresolvedLandmarks;
    if (board.contains("landmarks")) {
        const J& points = board.at("landmarks");
        J review = auditReferenceLandmarks(board.at("views"), points);
        for (size_t i = 0; i < review.size(); ++i) {
            if (!points.at(i).contains("part"))
                continue;
            const auto owner = text(points.at(i), "part");
            if (!parts.contains(owner))
                bad("unknown landmark part " + owner);
            review[i]["part"] = owner;
            if (review[i].at("status") != "consistent")
                unresolvedLandmarks[owner].push_back(review[i].at("id").get<std::string>());
        }
        result["source_landmark_checks"] = std::move(review);
    }
    for (const auto& mark : board.at("marks")) {
        const auto id = identifier(mark);
        if (!ids.insert(id).second)
            bad("duplicate mark " + id);
        const auto& view = text(mark, "view");
        const auto& owner = text(mark, "part");
        if (!views.contains(view))
            bad("unknown view " + view);
        if (!parts.contains(owner))
            bad("unknown part " + owner);
        validateMark(mark, *views.at(view));
        const auto kind = text(mark, "kind");
        const bool owned = kind == "owned_edge";
        if (!owned && mark.contains("spacing_evidence"))
            bad("spacing_evidence requires an owned occlusion edge");
        std::string target;
        if (kind == "front_of" || kind == "fit_to") {
            target = text(mark, "target");
            if (!parts.contains(target) || target == owner)
                bad("invalid target on mark " + id);
        } else if (mark.contains("target") && !text(mark, "target", true).empty())
            bad("only front_of or fit_to marks take a target");

        std::string role;
        if (owned) {
            role =
                choice(mark, "edge_role", {"occlusion", "silhouette", "crease", "seam", "unknown"});
            if (mark.contains("behind")) {
                target = text(mark, "behind");
                if (role != "occlusion" || !parts.contains(target) || target == owner)
                    bad("behind must be a different board part on an occlusion edge: " + id);
            }
        } else if (mark.contains("behind") || mark.contains("edge_role")) {
            bad("behind and edge_role require an owned_edge mark: " + id);
        }
        const auto decision = status(mark);
        if (decision == "rejected" && !owned)
            continue;
        J task = mark;
        // References generated by an earlier export can be fed back to the tool.
        // Recompute bindings and check ids against this board's current decisions.
        for (auto key : {"mesh", "target_mesh", "surface_check", "requires_distinct_meshes",
                         "waiting_for", "unresolved_source_landmarks", "spacing", "modeling_policy"})
            task.erase(key);
        const bool related = !target.empty();
        task["operation"] = mark.value("detail_role", std::string{}) == "visible_boundary"
                                ? "trace_visible_boundary"
                                : instruction(kind);
        for (const auto& partId : {owner, target}) {
            auto conflict = unresolvedLandmarks.find(partId);
            if (conflict != unresolvedLandmarks.end()) {
                for (const auto& name : conflict->second)
                    task["unresolved_source_landmarks"].push_back(name);
            }
        }
        const auto mesh = parts.at(owner)->value("mesh", std::string{});
        if (!mesh.empty())
            task["mesh"] = mesh;
        const auto targetMesh =
            related ? parts.at(target)->value("mesh", std::string{}) : std::string{};
        if (!targetMesh.empty())
            task["target_mesh"] = targetMesh;
        const bool sameMesh = related && !mesh.empty() && mesh == targetMesh;
        if (sameMesh)
            task["requires_distinct_meshes"] = true;
        J waiting = J::array();
        if (decision == "suggested")
            waiting.push_back({{"mark", id}});
        if (!accepted.contains(owner))
            waiting.push_back({{"part", owner}});
        if (related && !accepted.contains(target))
            waiting.push_back({{"part", target}});
        if (owned) {
            task["operation"] = "shape_owned_edge";
            if (mark.contains("spacing_evidence")) {
                task["spacing"] = resolveSpacing(mark, views);
                if (task.at("spacing").value("order", "") == "order_conflict")
                    waiting.push_back(
                        {{"field", "spacing_evidence"}, {"reason", "order_conflict"}});
            }
            if (role == "unknown")
                waiting.push_back({{"field", "edge_role"}});
            if (role == "occlusion" && !related)
                waiting.push_back({{"field", "behind"}});
            if (role == "crease" || role == "seam")
                task["other_side"] = "same_surface";
            else if (role == "silhouette")
                task["other_side"] = "background";
            else
                task["other_side"] = related ? "part" : "unknown";
            task["disposition"] =
                decision == "accepted" && !waiting.empty() ? "unresolved" : decision;
            if (task.at("disposition") == "accepted" && (role == "occlusion" || role == "crease"))
                task["modeling_policy"] = {{"scope", "marked_stroke"},
                                           {"smoothing", role == "occlusion"
                                                             ? "disable_across_layers"
                                                             : "preserve_surface_continuity"}};
            task.erase("correction");
            if (mark.contains("proposed_points"))
                task["correction"] = edgeCorrection(mark);
        }
        if (!waiting.empty() && decision != "rejected")
            task["waiting_for"] = std::move(waiting);
        if (owned)
            result["edge_review"].push_back(task);
        if (decision == "rejected")
            continue;
        if (task.contains("waiting_for")) {
            result["pending"].push_back(std::move(task));
            continue;
        }
        // All instructions remain in view space. Only registered rays or edge scans
        // can measure an existing model without inventing the depth of a pixel.
        if (calibrated.contains(view) && !mesh.empty()) {
            J check;
            if (kind == "front_of" && !targetMesh.empty() && !sameMesh) {
                check = {{"type", "layer_order"},
                         {"layers", {mesh, targetMesh}},
                         {"points_px", mark.at("points")},
                         {"require_frontmost", mark.value("require_frontmost", false)}};
            } else if (kind == "free_edge" && mark.contains("edge_check")) {
                const auto& edge = mark.at("edge_check");
                const bool side = edge.at("boundary") == "left" || edge.at("boundary") == "right";
                const auto key = side ? "region_x_px" : "region_y_px";
                check = {{"type", "visible_edge"},
                         {"part", mesh},
                         {"edge_px", mark.at("points")},
                         {"boundary", edge.at("boundary")},
                         {key, edge.at(key)},
                         {"max_mean_error_px", edge.at("max_mean_error_px")}};
            }
            if (!check.is_null()) {
                check["id"] = id;
                check["view"] = view;
                task["surface_check"] = id;
                checks.push_back(std::move(check));
            }
        }
        result["parts"][accepted.at(owner)]["instructions"].push_back(std::move(task));
    }
    if (!checks.empty())
        result["surface_contract"] = {
            {"version", 1},
            {"geometry",
             {{"reference_views", std::move(calibrated)}, {"checks", std::move(checks)}}}};
    return result;
}
} // namespace
nlohmann::json compileReferenceMarkup(const nlohmann::json& board) {
    try {
        return compile(board);
    } catch (const nlohmann::json::exception& e) {
        bad(e.what());
    }
}
} // namespace forge
