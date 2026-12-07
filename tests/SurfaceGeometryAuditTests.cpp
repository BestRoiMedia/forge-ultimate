#include "forge/Portable.hpp"
#include "forge/GLB.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void appendBox(forge::Mesh& mesh, forge::Vec3 lo, forge::Vec3 hi, bool open = false) {
    std::array<forge::Vec3, 8> corners;
    for (size_t i = 0; i < corners.size(); ++i)
        corners[i] = {i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
    constexpr unsigned faces[][3] = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6},
                                     {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3},
                                     {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
    // Deliberately duplicate positions like a UV atlas with a seam per face.
    for (size_t i = 0; i < std::size(faces) - (open ? 2 : 0); ++i)
        for (auto k : faces[i]) {
            mesh.triangles.push_back(uint32_t(mesh.positions.size()));
            mesh.positions.push_back(corners[k]);
        }
}

Json runContract(const fs::path& dir, const Json& input) {
    auto path = dir / "contract.json";
    std::ofstream(path) << input;
    return forge::auditSurfaceGeometry((dir / "asset.glb").string(), path.string());
}

void layerClearance(const fs::path& dir) {
    // Two slabs separated along Y. Probe the triangulation diagonal from both sides.
    forge::Mesh mesh;
    appendBox(mesh, {-.1, 0., -.1}, {.1, .005, .1});
    appendBox(mesh, {-.1, .020, -.1}, {.1, .024, .1});
    const auto asset = (dir / "asset.glb").string();
    forge::writeMeshGLB(mesh, asset);
    Json check = {{"id", "under-fold"},  {"type", "layer_clearance"}, {"axis", "+y"},
                  {"point_m", {0., 0.}}, {"min_gap_m", .014},         {"max_wall_m", .006}};
    auto run = [&] {
        return runContract(dir, Json::object({{"version", 1}, {"geometry", Json::object({{"checks", Json::array({check})}})}}));
    };
    require(run().at("ok"), "thin shell with backing and open air should pass");
    check["axis"] = "-y";
    require(run().at("ok"), "rear view must read the reverse face winding");
    check["max_wall_m"] = .0045;
    require(!run().at("ok"), "thicker reverse wall must fail");
    check["max_wall_m"] = .006;
    check["min_gap_m"] = .02;
    require(!run().at("ok"), "undersized gap must fail");
    mesh = {};
    appendBox(mesh, {-.1, 0., -.1}, {.1, .024, .1});
    forge::writeMeshGLB(mesh, asset);
    check["min_gap_m"] = .001;
    require(!run().at("ok"), "a solid silhouette cannot stand in for a layered shell");
}

void namedLayers(const fs::path& dir) {
    // All three nodes instance the same non-indexed triangle, with a parent transform.
    const std::array<float, 9> points{-.3f, -.3f, 0.f, .3f, -.3f, 0.f, 0.f, .3f, 0.f};
    const auto asset = dir / "instances.gltf";
    std::ofstream bytes(dir / "triangle.bin", std::ios::binary);
    bytes.write(reinterpret_cast<const char*>(points.data()), sizeof(points));
    bytes.close();
    const Json primitive = {{"attributes", {{"POSITION", 0}}}};
    Json scene = {{"asset", {{"version", "2.0"}}},
                  {"buffers", {{{"uri", "triangle.bin"}, {"byteLength", sizeof(points)}}}},
                  {"bufferViews", {{{"buffer", 0}, {"byteLength", sizeof(points)}}}},
                  {"accessors",
                   {{{"bufferView", 0},
                     {"componentType", 5126},
                     {"count", 3},
                     {"type", "VEC3"},
                     {"min", {-.3, -.3, 0.}},
                     {"max", {.3, .3, 0.}}}}},
                  {"meshes", {{{"name", "patch"}, {"primitives", {primitive}}}}},
                  {"nodes",
                   {{{"children", {1, 2, 3}}, {"translation", {1., 0., 0.}}},
                    {{"name", "cloth"}, {"mesh", 0}, {"translation", {0., 0., .04}}},
                    {{"name", "body"}, {"mesh", 0}},
                    {{"name", "proxy"}, {"mesh", 0}, {"translation", {0., 0., .07}}}}},
                  {"scenes", {{{"nodes", {0}}}}},
                  {"scene", 0}};
    std::ofstream(asset) << scene;
    Json check = {{"id", "fold"},
                  {"type", "layer_order"},
                  {"layers", {"cloth", "body"}},
                  {"toward_camera", {.1, 0., 1.}},
                  {"points_m", {{1., 0., 0.}, {1.02, .01, 0.}}}};
    const auto contract = dir / "layers.json";
    Json views = Json::object();
    auto run = [&] {
        std::ofstream(contract) << Json{
            {"version", 1}, {"geometry", {{"checks", Json::array({check})}, {"reference_views", views}}}};
        return forge::auditSurfaceGeometry(asset.string(), contract.string()).at("checks").at(0);
    };
    auto report = run();
    require(report.at("ok") && report["rays"].size() == 2, "oblique overlap across all samples");
    auto depths = report["rays"][0]["depths_m"];
    require(depths[0].get<double>() > depths[1].get<double>() + .04,
            "requested parts measured at actual transformed positions on oblique ray");
    const auto original = check;
    views["quarter"] = {{"origin_px", {10, 80}},
                        {"pixels_per_meter", 200},
                        {"toward_camera", {.1, 0., 1.}},
                        {"up", {0, 1, 0}}};
    check.erase("toward_camera");
    check.erase("points_m");
    check["view"] = "quarter";
    check["points_px"] = {{10 + 200. / std::sqrt(1.01), 80},
                          {10 + 200. * 1.02 / std::sqrt(1.01), 78}};
    auto projected = run();
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j)
            require(std::abs(projected["rays"][i]["depths_m"][j].get<double>() -
                             report["rays"][i]["depths_m"][j].get<double>()) < 1e-8,
                    "oblique reference pixels must hit the same depths as world-space probes");
    require(std::abs(projected["rays"][1]["point_m"][1].get<double>() - .01) < 1e-8,
            "screen Y must point downward");
    auto shouldReject = [&] {
        try {
            run();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const auto pathCheck = check;
    check = {{"id", "gap"}, {"type", "body_distance"}, {"part", "cloth"}, {"body", "body"},
             {"min_m", .039}, {"max_m", .041}, {"max_offset_m", .001},
             {"samples", {{{"face", 0}, {"barycentric", {.25, .25, .5}},
                           {"reference_m", {1., 0., .04}}}}}};
    auto physical = run();
    require(physical.at("ok") && std::abs(physical["measurements"][0]["distance_m"].get<double>() - .04) < 1e-7,
            "named barycentric cloth witness must use true transformed triangle distance");
    check["max_m"] = .0395;
    require(!run().at("ok"), "body distance must reject excessive clearance");
    check["max_m"] = .041;
    check["samples"][0]["reference_m"] = {1.2, 0., .04};
    require(!run().at("ok"), "a displaced witness must fail even with correct body distance");
    check["samples"][0]["face"] = 1;
    require(!run().at("ok"), "removed material point must fail explicitly");
    check["samples"][0]["barycentric"] = {1., 0., 1.};
    require(shouldReject(), "barycentric weights must sum to one");
    check = pathCheck;
    check["points_m"] = {{0, 1, 0}};
    require(shouldReject(), "mixed world and pixel sample definitions accepted");
    check.erase("points_m");
    views["quarter"]["up"] = {.1, 0., 1.};
    require(shouldReject(), "parallel view axes accepted");
    check = original;
    check["toward_camera"] = {0., 0., -1.};
    require(run()["rays"][0]["reason"] == "reversed_layer_order", "reverse view must flip order");
    check["layers"] = {"body", "cloth"};
    require(run().at("ok"), "reverse order should pass from the rear");
    check["layers"] = {"cloth", "body"};
    check["toward_camera"] = {0., 0., 1.};
    check["min_separation_m"] = .05;
    require(run()["rays"][0]["reason"] == "insufficient_separation", "minimum depth difference");
    check.erase("min_separation_m");
    check["require_frontmost"] = true;
    report = run();
    require(!report.at("ok") && report["rays"][0]["other_occluders"][0]["node"] == "proxy",
            "unlisted occluder was not reported");
    check["layers"] = {"proxy"};
    require(run().at("ok"), "single visible part landmark should pass");
    check["layers"] = {"body"};
    require(!run().at("ok"), "hidden single part landmark should fail");
    check["layers"] = {"cloth", "body"};
    check["ignore_parts"] = {"proxy"};
    require(run().at("ok"), "explicitly hidden proxy should be ignored");
    check["points_m"].push_back({0., 0., 0.});
    report = run();
    require(!report.at("ok") && report["rays"][2]["reason"] == "ray_missed_named_part" &&
                report["rays"][2]["depths_m"][0].is_null(),
            "miss cannot establish overlap");
    check["layers"] = {"patch", "body"};
    require(run().at("reason") == "ambiguous_part", "shared mesh name must identify ambiguity");
    check["layers"] = {"missing", "body"};
    require(run().at("reason") == "unknown_part", "unknown name needs actionable reason");
    views["quarter"]["up"] = {0, 1, 0};
    check = {{"id", "coverage"},
             {"type", "visible_path"},
             {"part", "cloth"},
             {"view", "quarter"},
             {"path_px", {{202, 80}, {210, 80}}}};
    report = run();
    require(!report.at("ok") && report["first_failures"][0]["other_node"] == "proxy",
            "a foreground part must be reported along the protected path");
    check["optional_surface_parts"] = {"proxy", "alternate-not-in-this-export"};
    require(run().at("ok"), "optional named pieces may form the same visible surface");
    check["min_clearance_m"] = .09;
    require(!run().at("ok"), "surfaces closer than the specified clearance must fail");
}

void surfaceIntegrity(const fs::path& dir) {
    forge::Mesh mesh;
    appendBox(mesh, {-.2, -.1, 0}, {-.01, .1, .01});
    appendBox(mesh, {.01, -.1, 0}, {.2, .1, .01});
    const auto asset = dir / "asset.glb";
    forge::writeMeshGLB(mesh, asset.string());
    Json topology = {{"id", "seams"},
                     {"type", "mesh_integrity"},
                     {"part", "asset"},
                     {"expected_components", 1},
                     {"require_closed", true}};
    Json path = {{"id", "hem"},     {"type", "visible_path"},           {"view", "front"},
                 {"part", "asset"}, {"path_px", {{-8., 0.}, {8., 0.}}}, {"max_step_px", .25}};
    Json views = {{"front",
                   {{"origin_px", {0, 0}},
                    {"up", {0, 1, 0}},
                    {"toward_camera", {0, 0, 1}},
                    {"pixels_per_meter", 100}}}};
    auto run = [&] {
        return runContract(
                   dir, {{"version", 1},
                         {"geometry", {{"reference_views", views}, {"checks", {topology, path}}}}})
            .at("checks");
    };
    auto checks = run();
    require(!checks[0].at("ok") && checks[0].at("components") == 2 &&
                checks[0].at("boundary_edges") == 0,
            "a detached closed island behind UV seams");
    require(!checks[1].at("ok") && checks[1].at("samples") == 65 &&
                checks[1].at("failure_counts").contains("missing_surface"),
            "a break between valid path endpoints must fail");
    topology["expected_components"] = 2;
    path["path_px"] = {{1.1, 0}, {8, 0}};
    checks = run();
    require(checks[0].at("ok") && checks[1].at("ok"),
            "intentional separate cloth pieces and UV seams");
    mesh = {};
    appendBox(mesh, {-.2, -.1, 0}, {.2, .1, .01}, true);
    appendBox(mesh, {-.02, -.03, .04}, {.02, .03, .05});
    forge::writeMeshGLB(mesh, asset.string());
    path["path_px"] = {{0, -8}, {0, 8}};
    path["max_depth_step_m"] = .015;
    checks = run();
    require(checks[0].at("boundary_edges") == 4 && !checks[0].at("ok"),
            "missing wall must fail a closed part");
    require(checks[1].at("failure_counts").at("depth_jump") == 2,
            "a fused mesh with an abrupt step must fail depth continuity in both directions");
    topology["require_closed"] = false;
    path["max_depth_step_m"] = .06;
    checks = run();
    require(checks[0].at("ok") && checks[1].at("ok"), "intentional open walls and allowed relief");
    const auto protectedPath = path;
    path = {{"id", "hem contour"},
            {"type", "visible_edge"},
            {"view", "front"},
            {"part", "asset"},
            {"edge_px", {{-7., 10.}, {7., 10.}}},
            {"region_y_px", {-15., 15.}},
            {"max_mean_error_px", .5}};
    auto hem = run().at(1);
    require(hem.at("ok") && hem.at("measured_samples") == 15,
            "check assembled hem in original image pixels");
    path["edge_px"] = {{-7., 5.}, {7., 5.}};
    require(!run().at(1).at("ok"), "a wrongly trimmed but connected hem must fail");
    path = protectedPath;
    path["max_step_px"] = 0;
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("zero step must be rejected");
}

void exercise(const fs::path& dir) {
    forge::Mesh mesh;
    appendBox(mesh, {-1.1, -.3, -.15}, {-.9, .3, .15});
    appendBox(mesh, {.9, -.3, -.15}, {1.1, .3, .27});
    forge::writeMeshGLB(mesh, (dir / "asset.glb").string());
    const Json section = {{"id", "separate"}, {"type", "section_loops"},           {"axis", "y"},
                          {"at_m", .075},     {"roi_m", {{-1.2, -.2}, {1.2, .3}}}, {"count", 2}};
    const Json depth = {{"id", "front-relief"},  {"type", "depth_difference"}, {"axis", "+z"},
                        {"feature_m", {1., 0.}}, {"neighbor_m", {-1., 0.}},    {"min_m", .119},
                        {"max_m", .121}};
    auto reverse = depth;
    reverse["axis"] = "-z";
    reverse["id"] = "back-flat";
    reverse["min_m"] = -.001;
    reverse["max_m"] = .001;
    Json contract = Json::object({{"version", 1}, {"geometry", Json::object({{"checks", Json::array({section, depth, reverse})}})}});
    auto report = runContract(dir, contract);
    require(report.at("ok"), "separate seamed contours and measured relief must pass");
    require(report["checks"][0].at("observed_count") == 2, "two complete contours expected");
    require(report["checks"][0]["loop_areas_m2"].size() == 2, "section areas must be available");

    auto narrow = section; // key by key: unambiguous on every compiler
    narrow["roi_m"] = Json::array({Json::array({.85, -.2}), Json::array({1.2, .29})});
    narrow["count"] = 1;
    narrow["min_area_m2"] = .08;
    contract["geometry"]["checks"] = Json::array({narrow});
    require(runContract(dir, contract).at("ok"),
            "only the complete contour inside the requested ROI counts");

    auto axisX = depth;
    axisX["axis"] = "+x";
    axisX["feature_m"] = Json::array({0., .2});
    axisX["neighbor_m"] = Json::array({0., 0.});
    axisX["min_m"] = -.001;
    axisX["max_m"] = .001;
    contract["geometry"]["checks"] = Json::array({axisX});
    require(runContract(dir, contract).at("ok"), "normal X must read coordinates in Y,Z order");
    axisX["feature_m"] = {0., .6};
    contract["geometry"]["checks"] = Json::array({axisX});
    auto missed = runContract(dir, contract);
    require(!missed.at("ok") && missed["checks"][0]["reason"] == "ray_missed_surface",
            "a missed feature ray must fail explicitly");

    mesh = {};
    appendBox(mesh, {-1.1, -.3, -.15}, {1.1, .3, .15});
    forge::writeMeshGLB(mesh, (dir / "asset.glb").string());
    contract["geometry"]["checks"] = {section, depth};
    auto fused = runContract(dir, contract);
    require(!fused.at("ok") && !fused["checks"][0].at("ok") && !fused["checks"][1].at("ok"),
            "fused outlines and painted-flat relief must both fail");

    mesh = {};
    appendBox(mesh, {-1.1, -.3, -.15}, {-.9, .3, .15}, true);
    appendBox(mesh, {.9, -.3, -.15}, {1.1, .3, .27});
    forge::writeMeshGLB(mesh, (dir / "asset.glb").string());
    auto one = section;
    one["count"] = 1;
    contract["geometry"]["checks"] = Json::array({one});
    auto open = runContract(dir, contract);
    require(!open.at("ok") && open["checks"][0]["observed_count"] == 1 &&
                open["checks"][0]["open_or_branched_contours"] == 1,
            "an open contour must fail even if another closed loop meets the count");

    mesh = {};
    appendBox(mesh, {-.16, -.3, -.15}, {.06, .3, .15});
    appendBox(mesh, {-.07, -.3, -.1}, {.14, .3, .19});
    forge::writeMeshGLB(mesh, (dir / "asset.glb").string());
    auto separated = section;
    separated["min_gap_m"] = .006;
    contract["geometry"]["checks"] = Json::array({separated});
    auto overlap = runContract(dir, contract);
    require(!overlap.at("ok") && overlap["checks"][0]["insufficient_gap_pairs"] == 1,
            "two different meshes intersecting in a slice are not separated fingers");

    auto broken = one;
    broken["roi_m"] = {{1., 2.}, {0., 0.}};
    contract["geometry"]["checks"] = Json::array({broken});
    bool rejected = false;
    try {
        runContract(dir, contract);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "inverted ROI must be rejected");
    auto skipped = runContract(dir, Json{{"version", 1}, {"uv", Json::object()}});
    require(skipped.at("ok") && !skipped.at("applied"),
            "standalone UV contracts must skip geometry");
}
} // namespace

int main() {
    auto dir = fs::temp_directory_path() /
               ("forge-surface-geometry-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(forge::processId()));
    try {
        fs::create_directory(dir);
        exercise(dir);
        layerClearance(dir);
        namedLayers(dir);
        surfaceIntegrity(dir);
        fs::remove_all(dir);
        std::cout
            << "Surface depth, signed axes, separated contours, seams and open cuts verified\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\nTest artifacts in " << dir << '\n';
        return 1;
    }
}
