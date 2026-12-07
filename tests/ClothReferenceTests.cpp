#include "forge/ClothLayer.hpp"
#include "forge/ClothReference.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using Json = nlohmann::json;
void check(bool condition, const std::string& message) {
    if (!condition)
        throw std::runtime_error(message);
}
void close(double a, double b, double epsilon, const std::string& message) {
    check(std::abs(a - b) <= epsilon, message);
}
template <class F> void rejects(F run, const char* term) {
    try {
        run();
    } catch (const std::invalid_argument& e) {
        check(std::string(e.what()).find(term) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error(std::string("accepted invalid ") + term);
}
Json guide(const Json& operation) {
    Json front = {
        {"right", {1, 0, 0}}, {"down", {0, -1, 0}}, {"origin_px", {0, 0}}, {"pixels_per_m", 100.}};
    Json side = {
        {"right", {0, 0, -1}}, {"down", {0, -1, 0}}, {"origin_px", {9, 7}}, {"pixels_per_m", 200.}};
    return {{"version", 1},
            {"node", "apron"},
            {"views", {{"front", front}, {"side", side}}},
            {"operations", Json::array({operation})}};
}

void fitHandles() {
    Json sheet = {{"version", 1},
                  {"rows", {{{0, 0, 0}, {.20, 0, 0}}, {{0, .20, 0}, {.20, .20, 0}}}},
                  {"along_steps", 4},
                  {"across_steps", 4},
                  {"thickness_m", .004}};
    auto mesh = forge::painted(forge::makeClothLayer(sheet), "indigo");
    mesh.vertexColors.assign(mesh.positions.size(), {.32f, .22f, .51f});
    const auto a = mesh.positions.front();
    const Json frontPixel = {100 * (a.x + .011), -100 * (a.y - .025)};
    const Json sidePixel = {9. - 200 * (a.z + .007), 7. - 200 * (a.y - .025)};
    Json handle = {{"anchor_m", {a.x, a.y, a.z}},
                   {"radius_m", .1},
                   {"targets_px", {{"side", sidePixel}, {"front", frontPixel}}}};
    auto spec = guide({{"type", "fit"}, {"handles", Json::array({handle})}});
    auto out = forge::applyClothReference(mesh, spec);
    close(out.positions[0].x - a.x, .011, 1e-9, "front-guided lateral displacement");
    close(out.positions[0].z - a.z, .007, 1e-9, "side-guided depth");
    close(out.positions[0].y - a.y, -.025, 1e-9, "consistent multiview height");
    close(out.positions[1].y - mesh.positions[1].y, -.0125, 1e-9, "half-radius compact weight");
    check(out.positions[2].x == mesh.positions[2].x && out.positions[2].y == mesh.positions[2].y,
          "support must end at radius");
    check(out.triangles == mesh.triangles && out.faceMaterials == mesh.faceMaterials &&
              out.vertexColors == mesh.vertexColors && out.faceIDs == mesh.faceIDs &&
              out.cutFaces == mesh.cutFaces,
          "a fit must preserve indices and all source attributes");
    spec["operations"][0]["handles"][0]["targets_px"].erase("side");
    auto one = forge::applyClothReference(mesh, spec);
    close(one.positions[0].z, a.z, 1e-12, "a single view must preserve depth");
    spec["operations"][0]["handles"].push_back(spec["operations"][0]["handles"][0]);
    rejects([&] { forge::applyClothReference(mesh, spec); }, "duplicate");
    spec["operations"][0]["handles"].erase(1);
    spec["operations"][0]["handles"][0]["anchor_m"] = {99, 99, 99};
    rejects([&] { forge::applyClothReference(mesh, spec); }, "within radius");
}

void cutOpening() {
    const auto panel = forge::painted(forge::box({.20, .20, .01}), "wool");
    const auto back = forge::transformed(panel, {0, 0, -.15});
    const auto pair = forge::combineDisjointMeshes({panel, back});
    // A V cut from the bottom garment edge. The lower two corners lie outside the sheet.
    Json op = {{"type", "cut"},
               {"view", "front"},
               {"depth_m", {-.02, .02}},
               {"polygon_px", {{-4, 12}, {-4, 10}, {0, 2}, {4, 10}, {4, 12}}}};
    auto spec = guide(op);
    auto cut = forge::applyClothReference(pair, spec);
    auto m = forge::inspect(cut);
    check(m.watertight && m.components == 2,
          "cut through the near sheet must close its rim, preserving the rear sheet");
    close(forge::inspect(pair).volume - m.volume, .5 * .08 * .08 * .01, 1e-8,
          "exact removed triangular opening volume");
    check(std::find(cut.faceMaterials.begin(), cut.faceMaterials.end(), "cloth_cut_edge") !=
              cut.faceMaterials.end(),
          "generated rim needs provenance");
    for (size_t i = 0; i < cut.faceMaterials.size(); ++i)
        if (cut.faceMaterials[i] != "cloth_cut_edge")
            check(cut.faceMaterials[i] == "wool" && cut.faceIDs[i] < pair.triangles.size() / 3,
                  "retained faces need original provenance");
    auto colored = panel;
    for (auto point : colored.positions)
        colored.vertexColors.push_back({float(point.x + 0.5), float(point.y + 0.5), .75f});
    colored.faceIDs.assign(colored.triangles.size() / 3, 42);
    auto paintedCut = forge::applyClothReference(colored, spec);
    check(paintedCut.vertexColors.size() == paintedCut.positions.size(),
          "every cut corner needs a color");
    for (size_t f = 0; f < paintedCut.faceMaterials.size(); f++) {
        if (paintedCut.faceMaterials[f] == "cloth_cut_edge")
            continue;
        check(paintedCut.faceIDs[f] == 42, "caller IDs are independent of ordinal transfer IDs");
        for (size_t k = 0; k < 3; k++) {
            auto idx = paintedCut.triangles[f * 3 + k];
            auto p = paintedCut.positions[idx];
            auto color = paintedCut.vertexColors[idx];
            close(color[0], p.x + 0.5, 1e-6, "interpolated red channel");
            close(color[1], p.y + 0.5, 1e-6, "interpolated green channel");
        }
    }
    // Keep two sides distinct even when the model-space origin makes their
    // separation smaller than a float ULP. The compositor uses doubles here.
    auto thin = panel;
    for (auto& point : thin.positions)
        point.z = 1.5 + point.z * .000006;
    auto thinGuide = spec;
    thinGuide["operations"][0]["depth_m"] = {1.499, 1.501};
    auto precise = forge::applyClothReference(thin, thinGuide);
    auto extent = forge::meshBounds(precise);
    close(extent.maximum.z - extent.minimum.z, .00000006, 1e-12,
          "sub-ULP opposing faces survive the cut");
    auto reversed = spec;
    std::reverse(reversed["operations"][0]["polygon_px"].begin(),
                 reversed["operations"][0]["polygon_px"].end());
    close(forge::inspect(forge::applyClothReference(pair, reversed)).volume, m.volume, 1e-10,
          "either trace winding must remove the same region");
    auto miss = spec;
    miss["operations"][0]["depth_m"] = {.5, .6};
    auto untouched = forge::applyClothReference(panel, miss);
    check(untouched.triangles == panel.triangles && untouched.faceIDs == panel.faceIDs,
          "a missed cut must preserve exact topology and attributes");
    close(forge::inspect(untouched).volume, forge::inspect(panel).volume, 1e-9,
          "depth slab cannot remove another layer");
    auto bad = spec;
    bad["operations"][0]["polygon_px"] = {{0, 0}, {2, 3}, {0, 3}, {2, 0}};
    rejects([&] { forge::applyClothReference(pair, bad); }, "crossings");
    bad = spec;
    bad["views"]["front"]["down"] = {1, 0, 0};
    rejects([&] { forge::applyClothReference(pair, bad); }, "orthonormal");
}
void verifyVisibleEdge() {
    auto plate = forge::box({.20, .20, .01});
    Json reportGuide = guide({{"type", "fit"}});
    reportGuide["checks"] = Json::array({{{"name", "hem"},
                                          {"view", "front"},
                                          {"edge_px", {{-5., 10.}, {5., 10.}}},
                                          {"region_y_px", {-15., 14.}},
                                          {"max_mean_error_px", 0.}}});
    auto empty = forge::Mesh{};
    auto pass = forge::checkClothReference(plate, empty, reportGuide).at(0);
    check(pass.at("ok") == true && pass["expected_columns"] == 11 &&
              pass["mean_abs_error_px"] == 0.,
          "rasterized near edge in source pixels");
    auto partialTrace = reportGuide;
    partialTrace["checks"][0]["sample_ranges_px"] = {{-5, -3}, {2, 5}};
    auto disjoint = forge::checkClothReference(plate, empty, partialTrace).at(0);
    check(disjoint.at("ok") && disjoint.at("expected_samples") == 7,
          "pooled reference errors must only count specified visible intervals");
    auto blocker = forge::transformed(forge::box({.24, .3, .02}), {0., -.16, .04});
    auto blocked = forge::checkClothReference(plate, blocker, reportGuide).at(0);
    check(blocked.at("ok") == false && blocked["missing_columns"] == 0 &&
              blocked["mean_signed_error_px"] < 0.,
          "foreground occluder must mask the bottom of the garment");
    blocker = forge::transformed(forge::box({.24, .3, .02}), {0., 0., .04});
    blocked = forge::checkClothReference(plate, blocker, reportGuide).at(0);
    check(blocked["missing_columns"] == 11 && blocked["mean_abs_error_px"].is_null() &&
              blocked["ok"] == false,
          "empty evidence must not pass the error threshold");
    reportGuide["checks"][0]["region_y_px"] = {-15., 10.};
    auto truncated = forge::checkClothReference(plate, empty, reportGuide).at(0);
    check(truncated.at("ok") == false && truncated["missing_columns"] == 11,
          "ROI border is not a visible free edge");
    Json directional = guide({{"type", "fit"}});
    directional["checks"] = Json::array({{{"name", "rim left"},
                                          {"view", "front"},
                                          {"boundary", "left"},
                                          {"edge_px", {{-8., -4.}, {-8., 4.}}},
                                          {"region_x_px", {-15., 15.}}},
                                         {{"name", "rim right"},
                                          {"view", "front"},
                                          {"boundary", "right"},
                                          {"edge_px", {{10., -3.}, {10., 3.}}},
                                          {"region_x_px", {-15., 15.}}},
                                         {{"name", "rim top"},
                                          {"view", "front"},
                                          {"boundary", "top"},
                                          {"edge_px", {{-4., -8.}, {4., -8.}}},
                                          {"region_y_px", {-15., 15.}}}});
    auto edges = forge::checkClothReference(plate, empty, directional);
    check(edges[0]["expected_rows"] == 9 && edges[0]["measured_samples"] == 9 &&
              edges[0]["sample_axis"] == "y",
          "a steep left edge samples original rows");
    close(edges[0]["mean_signed_error_px"], -2., 1e-6,
          "left residual remains in original image coordinates");
    close(edges[1]["mean_abs_error_px"], 0., 1e-6,
          "right rim measured at correct source coordinate");
    close(edges[2]["mean_signed_error_px"], -2., 1e-6,
          "top residual in original vertical coordinates");
    // A foreground occluder still wins after an x/y transposition.
    auto rightOccluder = forge::transformed(forge::box({.1, .3, .02}), {.10, 0., .02});
    auto partial = forge::checkClothReference(plate, rightOccluder, directional);
    close(partial[1]["mean_signed_error_px"], -5., .25,
          "right occlusion uses the original camera depth");
}
} // namespace
int main() {
    try {
        fitHandles();
        cutOpening();
        verifyVisibleEdge();
        std::cout << "cloth reference tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
