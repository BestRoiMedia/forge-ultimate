#include "forge/ReferenceCheckpoints.hpp"
#include "forge/ReferenceEdgeEvidence.hpp"
#include "forge/ReferenceLandmarks.hpp"
#include "forge/ReferenceLines.hpp"
#include "forge/ReferencePairRegistration.hpp"
#include "forge/ReferencePairs.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using J = nlohmann::json;
using Pixel = std::array<uint8_t, 3>;
constexpr int w = 84, h = 76;
template <class F> std::vector<uint8_t> image(F value) {
    std::vector<uint8_t> rgb;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const auto p = value(x, y);
            rgb.insert(rgb.end(), p.begin(), p.end());
        }
    return rgb;
}
void require(bool v, const char* why) {
    if (!v)
        throw std::runtime_error(why);
}
void testLandmarks() {
    auto view = [](const char* id, J normal, double density) {
        return J{{"id", id},
                 {"camera",
                  {{"origin_px", {100., 200.}},
                   {"toward_camera", normal},
                   {"up", {0., 1., 0.}},
                   {"pixels_per_meter", density}}}};
    };
    const double rootHalf = std::sqrt(.5);
    J views = {view("a", {0, 0, 1}, 100), view("profile", {1, 0, 0}, 80),
               view("three-quarter", {rootHalf, 0, rootHalf}, 110)};
    const J observations = {
        {{"view", "a"}, {"point_px", {120., 170.}}},
        {{"view", "profile"}, {"point_px", {68., 176.}}},
        {{"view", "three-quarter"}, {"point_px", {100. - 22. * rootHalf, 167.}}}};
    J mark = {{"id", "feature"},
              {"label", "Feature"},
              {"observations", observations},
              {"tolerance_px", 1.}};
    auto check = [&]() { return forge::auditReferenceLandmarks(views, J::array({mark})).at(0); };
    auto exact = check();
    require(exact.at("status") == "consistent" && exact.at("max_error_px").get<double>() < 1.e-8,
            "registered landmark across differently scaled views was not recovered");
    mark["observations"][2]["point_px"][0] = 121.;
    auto wrong = check();
    require(wrong.at("status") == "inconsistent" &&
                wrong.at("held_out")[2].at("error_px").get<double>() > 35.,
            "landmark prediction included the test observation or missed a mismatch");
    mark["observations"] = observations;
    views[2] = view("three-quarter", {1.e-4, 0., 1.}, 110.);
    auto parallel = check();
    require(parallel.at("held_out")[1].at("status") == "unobservable" &&
                !parallel.at("held_out")[1].contains("predicted_px"),
            "near-parallel views gave false depth");
    views[2].erase("camera");
    auto partial = check();
    require(partial.at("status") == "unobservable" && partial.at("max_error_px").is_null(),
            "two calibrated views falsely reported held-out accuracy");
}
void testCheckpoints() {
    J mark = {
        {"id", "plate"}, {"view", "side"}, {"kind", "detail"}, {"points", {{30, 3}, {30, 19}}}};
    J trace = {
        {"status", "proposed"}, {"reason", "edge_supported"}, {"points", {{28, 3}, {28, 19}}},
        {"radius_px", 6},       {"max_shift_px", 2},          {"mean_shift_px", 2}};
    J feature = {
        {"mark_id", "plate"}, {"view", "side"}, {"points", {{28, 10}}}, {"tolerance_px", 2}};
    auto good = trace;
    forge::checkReferenceLine(good, mark, J::array({feature}), 40, 30);
    require(good.at("status") == "proposed" &&
                good.at("checkpoint_checks")[0].at("candidate_mean_px") == 0.,
            "a matching source checkpoint blocked a good contour");
    feature["points"] = {{10, 10}};
    forge::checkReferenceLine(trace, mark, J::array({feature}), 40, 30);
    require(trace.at("reason") == "needs_semantic_retrace" &&
                trace.at("points") == mark.at("points") &&
                trace.at("checkpoint_checks")[0].at("candidate_max_px") == 18.,
            "a nearby edge was accepted despite the observed plate lying outside the search band");
}
void testEdgePasses() {
    const J edge = {{8., 0.}, {8., 16.}};
    J depth = {{"image", "depth.png"},
               {"encoding", "linear_meters"},
               {"meters_per_unit", .001},
               {"provenance", "captured"}};
    forge::ReferenceDataPass depthData{16, 16, 1, 16, std::vector<uint16_t>(256, 258), {}};
    for (int y = 0; y < 16; ++y)
        for (int x = 8; x < 16; ++x)
            depthData.values[y * 16 + x] = 259;
#ifdef __APPLE__
    const auto fixture =
        std::filesystem::path(__FILE__).parent_path() / "fixtures/reference-edge-depth16.png";
    depthData = forge::loadReferenceDataPNG(fixture.string(), 16, 16, false);
    require(depthData.bits == 16 && depthData.values[0] == 258 && depthData.values[8] == 259 &&
                !depthData.valid[3 * 16],
            "native PNG decoding changed raw 16-bit samples or alpha");
#endif
    auto measure = [&] { return forge::measureReferenceEdgePass(depthData, depth, edge); };
    require(std::abs(measure().at("median_abs_depth_delta_m").get<double>() - .001) < 1.e-9,
            "a single raw 16-bit depth step was lost");
    depth = {{"image", "depth.png"},
             {"encoding", "relative"},
             {"provenance", "estimated"},
             {"near", "bright"}};
    auto relative = measure();
    require(!relative.contains("median_abs_depth_delta_m") &&
                std::abs(relative.at("median_abs_depth_delta_fraction").get<double>() -
                         1. / 65535) < 1.e-9,
            "estimated depth was treated as a metric distance");
    depth["no_data"] = 258;
    require(measure().at("valid_count") == 0 &&
                measure().at("median_abs_depth_delta_fraction").is_null(),
            "excluded depth samples gave a measurement");
    forge::ReferenceDataPass normals{16, 16, 3, 8, std::vector<uint16_t>(3 * 256, 128), {}};
    const J normalSpec = {
        {"image", "normals.png"}, {"provenance", "estimated"}, {"space", "camera"}};
    for (int i = 0; i < 256; ++i)
        normals.values[3 * i + 2] = 255;
    auto angular = [&] { return forge::measureReferenceEdgePass(normals, normalSpec, edge); };
    require(angular().at("median_normal_angle_deg").get<double>() < 1.e-4,
            "flat normals showed a crease");
    for (int y = 0; y < 16; ++y)
        for (int x = 8; x < 16; ++x) {
            normals.values[3 * (y * 16 + x)] = 255;
            normals.values[3 * (y * 16 + x) + 2] = 128;
        }
    require(std::abs(angular().at("median_normal_angle_deg").get<double>() - 90.) < .5,
            "quarter turn in camera normals did not give 90 degrees");
    std::fill(normals.values.begin(), normals.values.end(), 128);
    require(angular().at("coverage") == 0. && angular().at("median_normal_angle_deg").is_null(),
            "undefined normals were interpreted as a flat plane");
}
void run() {
    testEdgePasses();
    testCheckpoints();
    testLandmarks();
    auto solid = image([](int, int) { return Pixel{88, 88, 88}; });
    const J rough = {{38.1, 8.}, {38.1, 65.}};
    auto trace = [&](const auto& img, const J& line, bool closed = false, double radius = 8.) {
        return forge::traceReferenceLine(img, w, h, line, closed, radius);
    };
    auto weak = trace(solid, rough);
    require(weak.at("status") == "uncertain" && weak.at("points") == rough &&
                weak.at("supported_fraction") == 0.,
            "flat color should preserve the supplied line");
    auto chroma =
        image([](int x, int) { return x < 34 ? Pixel{178, 64, 64} : Pixel{54, 101, 64}; });
    auto line = trace(chroma, rough);
    require(line.at("status") == "proposed", "same-luminance chromatic edge was missed");
    for (auto& p : line.at("points"))
        require(std::abs(p[0].get<double>() - 34.) < .45, "inaccurate color boundary");
    auto dense = trace(chroma, {{38.1, 8.}, {38.1, 9.}, {38.1, 29.}, {38.1, 62.}, {38.1, 65.}});
    require(std::abs(line.at("mean_shift_px").get<double>() -
                     dense.at("mean_shift_px").get<double>()) < 1e-5,
            "sampling changed with collinear input vertices");
    auto twin = image([](int x, int) {
        uint8_t c = x >= 33 && x < 43 ? 202 : 39;
        return Pixel{c, c, c};
    });
    auto ambiguous = trace(twin, rough);
    require(ambiguous.at("status") == "uncertain" && ambiguous.at("reason") == "competing_edges" &&
                ambiguous.at("points") == rough,
            "two equally plausible contours must stay unresolved");
    auto plate = forge::referenceLineInk(chroma, w, h);
    require(plate.size() == size_t(w * h), "registered trace changed raster dimensions");
    for (int y : {4, 25, h - 7}) {
        auto row = plate.begin() + y * w;
        require(*std::max_element(row, row + w) > 100 &&
                    std::abs((std::max_element(row, row + w) - row) - 34) <= 1,
                "native trace missed a visible chromatic boundary");
    }
    auto blank = forge::referenceLineInk(solid, w, h);
    require(std::all_of(blank.begin(), blank.end(), [](uint8_t v) { return v == 0; }),
            "flat field produced invented ink");
    auto falseInk = forge::traceReferenceLine(solid, w, h, rough, false, 8, plate);
    require(falseInk.at("status") == "uncertain" && falseInk.at("points") == rough,
            "a plausible stroke on an unrelated line plate moved a flat source");
    std::vector<uint8_t> chosen(w * h);
    for (int y = 0; y < h; ++y)
        chosen[y * w + 32] = chosen[y * w + 33] = 255;
    auto disambiguated = forge::traceReferenceLine(twin, w, h, rough, false, 8, chosen);
    require(disambiguated.at("status") == "proposed" &&
                disambiguated.at("paired_support_fraction").get<double>() > .95 &&
                std::abs(disambiguated.at("points")[2][0].get<double>() - 33) < .7,
            "registered line ink failed to disambiguate a source-supported stroke");
    auto grain = image([](int x, int y) {
        uint8_t c = (x + y) % 2 ? 180 : 35;
        return Pixel{c, c, c};
    });
    require(trace(grain, rough).at("status") == "uncertain", "checker texture became an outline");
    auto box = image([](int x, int y) {
        uint8_t c = x >= 22 && x < 59 && y >= 19 && y < 58 ? 200 : 36;
        return Pixel{c, c, c};
    });
    // Keep geometrically registered corner guides; displace the long side midpoints.
    J outline = {{22., 19.}, {40., 16.5}, {59., 19.}, {61., 39.},
                 {59., 58.}, {40., 60.},  {22., 58.}, {19.5, 38.}};
    auto boxInk = forge::referenceLineInk(box, w, h);
    auto registration = forge::auditReferencePairRegistration(box, boxInk, w, h);
    require(registration.at("usable"), "aligned edge map failed registration");
    std::vector<uint8_t> shifted(w * h);
    for (int y = 0; y < h - 6; ++y)
        for (int x = 0; x < w - 8; ++x)
            shifted[(y + 6) * w + x + 8] = boxInk[y * w + x];
    auto wrongPair = forge::auditReferencePairRegistration(box, shifted, w, h);
    auto offset = wrongPair.at("best_source_offset_px");
    require(wrongPair.at("status") == "shift_suspected" &&
                std::abs(offset[0].get<int>() + 8) <= 2 && std::abs(offset[1].get<int>() + 6) <= 2,
            "same-size but translated trace passed registration");
    require(!forge::auditReferencePairRegistration(solid, boxInk, w, h).at("usable").get<bool>(),
            "flat source accepted unrelated ink");
    auto loop = trace(box, outline, true);
    require(loop.at("status") == "proposed",
            "closed rectangle with definite boundaries was rejected");
    for (auto corner : std::array<Pixel, 4>{{{22, 19, 0}, {59, 19, 0}, {59, 58, 0}, {22, 58, 0}}}) {
        double nearest = 100.;
        for (const auto& p : loop.at("points"))
            nearest = std::min(nearest, std::hypot(p[0].get<double>() - corner[0],
                                                   p[1].get<double>() - corner[1]));
        require(nearest < 1.4, "corner was discarded");
    }
    auto occluded = image([](int x, int y) {
        uint8_t c = y >= 25 && y <= 31 ? 100 : x < 34 ? 40 : 210;
        return Pixel{c, c, c};
    });
    auto partial = trace(occluded, rough);
    require(partial.at("status") == "proposed" && !partial.at("unresolved_spans").empty(),
            "small weak interval was hidden");
    for (const auto& p : partial.at("points"))
        if (p[1].get<double>() > 27 && p[1].get<double>() < 29.)
            require(std::abs(p[0].get<double>() - 38.1) < 1.e-8, "unsupported interval moved");
    auto border = trace(solid, {{double(w), 0.}, {double(w), double(h)}});
    require(border.at("status") == "uncertain", "outside crop created a contrast edge");
    bool rejected = false;
    try {
        trace(chroma, {{-1., 12.}, {4., 25.}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid source coordinates accepted");
}
} // namespace
int main() {
    try {
        run();
        std::cout << "Reference line contracts passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
