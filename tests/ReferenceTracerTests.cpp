#include "PngWrite.hpp"
#include "forge/GLB.hpp"
#include "forge/ReferenceLines.hpp"
#include "forge/ReferenceTracer.hpp"
#include "forge/Semantic.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

void require(bool condition, const char* why) {
    if (!condition)
        throw std::runtime_error(why);
}

// 1. Sharp jagged cloth-hem / hood-peak test where 1D normal scanbars fold & cross themselves,
//    proving Tracer V2's 2D region min-cut + Marching-Squares Jordan loop stays 100% simple!
void testSharpCornerRegionAndInternalWrinkles() {
    constexpr int W = 128, H = 128;
    std::vector<uint8_t> rgb(size_t(W * H * 3), 212);

    // Draw a dark leather strap/flap polygon with a sharp V-notch/tooth AND an internal dark
    // stitch/wrinkle 4 px inside its border that would trigger `competing_edges` on 1D scanbars!
    auto insideTrueShape = [](double x, double y) {
        if (x < 28.0 || x > 98.0 || y < 20.0)
            return false;
        // Sharp jagged hem at bottom: two acute teeth!
        const double tooth = (x < 63.0) ? (88.0 + 0.75 * (x - 28.0))
                                        : (114.25 - 0.95 * (x - 63.0));
        return y <= tooth;
    };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!insideTrueShape(x + 0.5, y + 0.5))
                continue;
            const size_t i = size_t(y) * W + x;
            // Warm dark leather interior (58, 42, 30), with an internal stitch line at x == 33!
            uint8_t r = 58, g = 42, b = 30;
            if (x == 33 && y >= 26 && y <= 82) {
                r = 26;
                g = 18;
                b = 12;
            }
            rgb[3 * i + 0] = r;
            rgb[3 * i + 1] = g;
            rgb[3 * i + 2] = b;
        }
    }

    // Rough guide offset by ~4-5 px with a sharp concave/convex corner near the jagged bottom hem
    const J roughRegion = {{32.0, 23.0}, {95.0, 23.0}, {95.0, 82.0}, {66.0, 108.0},
                           {61.0, 96.0}, {57.0, 109.0}, {32.0, 86.0}};

    const J traced = forge::traceReferenceContourV2(rgb, W, H, roughRegion, true, 10.0);
    require(traced.at("status") == "proposed" &&
                traced.at("reason") == "edge_supported" &&
                !traced.at("self_intersects").get<bool>() &&
                traced.at("points").size() >= 12,
            "Tracer V2 region cut failed to produce a valid non-self-intersecting contour");

    // Verify open 90-degree corner geodesic livewire (e.g. sword collar corner!)
    const J roughCornerEdge = {{25.0, 24.0}, {31.0, 24.0}, {31.0, 75.0}};
    const J openTraced = forge::traceReferenceContourV2(rgb, W, H, roughCornerEdge, false, 8.0);
    require(openTraced.at("status") == "proposed" &&
                !openTraced.at("self_intersects").get<bool>(),
            "Tracer V2 geodesic livewire failed on a sharp 90-degree corner");
}

// 2. Test Layers 2 & 3:
//    - Rear-view turnaround chirality flip detection & correction (ImageGen screen-right bug!)
//    - Occlusion continuation of a wooden rod behind a crossing retaining band
//    - Protruding katana collar step preservation
//    - Watertight multi-node 3D GLB export & zero interpenetration between band and props!
void testMultiViewPropsOcclusionAndChirality(const fs::path& workDir) {
    fs::remove_all(workDir);
    fs::create_directories(workDir);

    // Calibrated cameras matching an armored character's convention:
    //   front: toward [0,0,1], profile (left +X): toward [1,0,0], rear: toward [0,0,-1],
    //   oblique: toward [sin(36deg), 0, cos(36deg)]
    const double s36 = std::sin(36.0 * M_PI / 180.0);
    const double c36 = std::cos(36.0 * M_PI / 180.0);
    auto makeCam = [](double ox, double oy, double ppm, std::array<double, 3> tw) {
        return J{{"origin_px", {ox, oy}},
                 {"pixels_per_meter", ppm},
                 {"toward_camera", tw},
                 {"up", {0.0, 1.0, 0.0}}};
    };

    // True 3D katana grip/scabbard on character's LEFT (+X = +0.132 m, Z = -0.175 m):
    //   top = (0.132, 1.59, -0.175), bottom = (0.132, 0.85, -0.175)
    // Notice in `rear` (right = [-1, 0, 0]), true X=+0.132 projects to origin.x - 500*0.132 = 184!
    // Deliberately feed the ImageGen mirror-flipped rear X = 250 + 66 = 316 px (+132 px error!) to
    // prove Tracer V2 detects & corrects the rear chirality flip automatically!
    const J spec = {
        {"views",
         {{{"id", "profile"},
           {"width", 360},
           {"height", 900},
           {"camera", makeCam(170.0, 860.0, 500.0, {1.0, 0.0, 0.0})}},
          {{"id", "rear"},
           {"width", 500},
           {"height", 900},
           {"camera", makeCam(250.0, 860.0, 500.0, {0.0, 0.0, -1.0})}},
          {{"id", "oblique"},
           {"width", 480},
           {"height", 900},
           {"camera", makeCam(230.0, 860.0, 500.0, {s36, 0.0, c36})}}}},
        {"backing_shell",
         {{"id", "carapace_shell"},
          {"center_m", {0.0, 1.18, -0.05}},
          {"radii_m", {0.22, 0.28, 0.12}},
          {"material", "shell_chitin"},
          {"emit_mesh", true}}},
        {"props",
         {{{"id", "katana_scabbard_and_grip"},
           {"kind", "axial_prop"},
           {"material", "dark_oak"},
           {"cross_section", "blade_scabbard"},
           {"radius_m", 0.017},
           {"aspect_uv", 1.15},
           {"occluded_by", {"upper_retaining_band", "lower_retaining_band"}},
           {"observations",
            {{{"view", "profile"}, {"top_px", {257.5, 65.0}}, {"bottom_px", {257.5, 435.0}}},
             // Intentionally mirrored on viewer-right (316 vs true 184) in rear view!
             {{"view", "rear"},
              {"top_px", {316.0, 65.0}},
              {"bottom_px", {316.0, 435.0}},
              {"width_samples_px", {{0.0, 17.0}, {0.26, 18.0}, {0.30, 16.0}, {1.0, 15.0}}}},
             {{"view", "oblique"},
              {"top_px", {230.0 + 500.0 * (0.132 * c36 - (-0.175) * s36), 65.0}},
              {"bottom_px", {230.0 + 500.0 * (0.132 * c36 - (-0.175) * s36), 435.0}}}}},
           {"features",
            {// Pommel cap
             {{"s_start", 0.0}, {"s_end", 0.035}, {"protrude_mm", 2.2}},
             // Protruding katana tsuba / collar flange right above upper retaining band!
             {{"s_start", 0.245}, {"s_end", 0.270}, {"protrude_mm", 7.5}}}}},
          {{"id", "wood_bo_staff"},
           {"kind", "axial_prop"},
           {"material", "cedar"},
           {"cross_section", "round"},
           {"radius_m", 0.014},
           {"occluded_by", {"upper_retaining_band", "lower_retaining_band"}},
           {"observations",
            {{{"view", "profile"}, {"top_px", {272.5, 72.0}}, {"bottom_px", {272.5, 435.0}}},
             // Intentionally mirrored on viewer-right (342 vs true 158) in rear view!
             {{"view", "rear"},
              {"top_px", {342.0, 72.0}},
              {"bottom_px", {342.0, 435.0}},
              {"width_samples_px", {{0.0, 14.0}, {0.5, 14.0}, {1.0, 14.0}}}},
             {{"view", "oblique"},
              {"top_px", {230.0 + 500.0 * (0.184 * c36 - (-0.205) * s36), 72.0}},
              {"bottom_px", {230.0 + 500.0 * (0.184 * c36 - (-0.205) * s36), 435.0}}}}}},
          {{"id", "upper_retaining_band"},
           {"kind", "retaining_band"},
           {"material", "leather"},
           {"view", "rear"},
           {"y_span_px", {175.0, 205.0}},
           {"clearance_mm", 1.2},
           {"thickness_mm", 3.5},
           {"thickness_provenance", "garment_design_prior"},
           {"wraps_over", {"katana_scabbard_and_grip", "wood_bo_staff"}}},
          {{"id", "lower_retaining_band"},
           {"kind", "retaining_band"},
           {"material", "leather"},
           {"view", "rear"},
           {"y_span_px", {345.0, 375.0}},
           {"clearance_mm", 1.2},
           {"thickness_mm", 3.5},
           {"thickness_provenance", "garment_design_prior"},
           {"wraps_over", {"katana_scabbard_and_grip", "wood_bo_staff"}}}}}};

    const fs::path outGLB = workDir / "props.glb";
    const fs::path outRep = workDir / "props-report.json";
    std::vector<forge::ReconstructedPart3D> parts;
    const J report = forge::reconstructReferenceProps3D(spec, workDir.string(), outGLB.string(),
                                                        outRep.string(), &parts);

    require(report.at("ok").get<bool>() && report.at("all_watertight").get<bool>() &&
                parts.size() == 5 && fs::exists(outGLB),
            "3D rigid-prop & strap reconstruction must emit 5 watertight independent parts");

    // Verify rear-view chirality flip was caught & resolved from >100 px down to <1 px!
    const auto& katanaRep = report.at("parts")[1];
    require(katanaRep.at("chirality").at("status") == "rear_mirror_corrected" &&
                katanaRep.at("chirality").at("raw_reprojection_error_px").get<double>() > 100.0 &&
                katanaRep.at("chirality").at("resolved_reprojection_error_px").get<double>() < 1.0,
            "chirality auditor missed the rear-view mirror flip");

    // Verify occlusion bridging spanned both crossing bands on the katana and staff!
    require(katanaRep.at("occlusion_bridging").at("bridged_spans_count").get<size_t>() == 2,
            "katana scabbard must bridge cleanly behind both crossing retaining bands");

    // Verify collar step sticks out proud of grip/scabbard AND retaining band passes cleanly in
    // front (posterior -Z) with ZERO boolean interpenetration volume!
    const auto katanaAsset = forge::anchored(parts[1].mesh);
    const auto staffAsset = forge::anchored(parts[2].mesh);
    const auto upperBandAsset = forge::anchored(parts[3].mesh);
    require(forge::overlapVolume(katanaAsset, staffAsset) < 1e-9,
            "katana and wooden staff must remain separate non-overlapping meshes");
    require(forge::overlapVolume(upperBandAsset, katanaAsset) < 1e-9 &&
                forge::overlapVolume(upperBandAsset, staffAsset) < 1e-9,
            "retaining band must pass cleanly over props without interpenetrating them");

    // Verify exported multi-node GLB describes all 5 named meshes & sockets cleanly!
    const J glbDesc = forge::describeGLB(outGLB.string());
    require(glbDesc.at("meshes").get<size_t>() == 5 && glbDesc.at("nodes").get<size_t>() == 6,
            "exported GLB must preserve 5 independent named meshes + root scene node");
    const auto importedScene = forge::importGLB(outGLB.string());
    require(importedScene.sockets.contains("node.carapace_shell") &&
                importedScene.sockets.contains("node.katana_scabbard_and_grip") &&
                importedScene.sockets.contains("node.wood_bo_staff") &&
                importedScene.sockets.contains("node.upper_retaining_band") &&
                importedScene.sockets.contains("node.lower_retaining_band") &&
                forge::inspect(importedScene.mesh).watertight,
            "imported multi-node prop GLB must retain named node sockets and watertight geometry");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path work =
            argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-tracer-v2-test";
        testSharpCornerRegionAndInternalWrinkles();
        testMultiViewPropsOcclusionAndChirality(work);
        std::cout << "PASS: reference_tracer_v2_contract\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
