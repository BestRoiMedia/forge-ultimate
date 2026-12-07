#include "PngWrite.hpp"
#include "forge/ReferenceDecompose.hpp"
#include "forge/ReferenceEdgeEvidence.hpp"
#include "forge/ReferenceLineReview.hpp"
#include "forge/ReferenceLines.hpp"
#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferencePairs.hpp"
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

void writeRGBPNG(const fs::path& file, int w, int h, const std::vector<uint8_t>& rgb) {
    fs::create_directories(file.parent_path());
    const auto bytes = forge::detail::png(size_t(w), size_t(h), 3, 8, rgb);
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!out)
        throw std::runtime_error("could not write synthetic fixture PNG");
}

void testRimThicknessMetrology() {
    const J cam = {{"origin_px", {100., 200.}},
                   {"pixels_per_meter", 500.},
                   {"toward_camera", {1., 0., 0.}},
                   {"up", {0., 1., 0.}}};
    // 2.0 px rim span at 500 px/m = 4.0 mm apparent span.
    const auto unverified = forge::measureReferenceRimThicknessUpperBound(
        cam, {{"outer_face_px", {80., 120.}},
              {"inner_face_px", {82., 120.}},
              {"uncertainty_px", 0.25}});
    require(unverified.at("measurement_kind") == "calibrated_two_face_rim_upper_bound" &&
                std::abs(unverified.at("apparent_rim_span_mm").get<double>() - 4.0) < 1e-9 &&
                std::abs(unverified.at("normal_thickness_upper_bound_mm").get<double>() - 5.0) <
                    1e-9 &&
                unverified.at("min_slant_adjusted_thickness_mm").get<double>() < 2.0,
            "slanted rim must report an upper bound rather than exact normal thickness");

    const auto edgeOn = forge::measureReferenceRimThicknessUpperBound(
        cam, {{"outer_face_px", {80., 120.}},
              {"inner_face_px", {82., 120.}},
              {"uncertainty_px", 0.25},
              {"edge_on_verified", true}});
    require(edgeOn.at("measurement_kind") == "calibrated_two_face_rim_thickness" &&
                edgeOn.at("edge_on_verified").get<bool>(),
            "edge-on verified two-face rim must be distinguished cleanly");

    bool rejectedEstimatedDepth = false;
    try {
        (void)forge::measureReferenceRimThicknessUpperBound(
            cam, {{"outer_face_px", {80., 120.}},
                  {"inner_face_px", {82., 120.}},
                  {"depth_provenance", "estimated"}});
    } catch (const std::invalid_argument&) {
        rejectedEstimatedDepth = true;
    }
    require(rejectedEstimatedDepth,
            "estimated depth must never establish millimeter cloth thickness");
}

void testDecomposeAndDarkFoldRecovery(const fs::path& workDir) {
    fs::remove_all(workDir);
    fs::create_directories(workDir / "views");

    // Build a synthetic finished reference view (160x160):
    // - Neutral light studio backdrop (214,214,214)
    // - Dark charcoal cloth subject [x in 28..132, y in 20..144] with base sRGB ~18..22
    // - Subtle dark 3D vertical fold ridge around x=66 (sRGB 17 -> 26: raw contrast < 10, so raw
    //   optical line tracing marks it weak_edge!)
    // - Bright painted scarf chromaticity stripe around x=104 (reddish-tan stripe with same dark
    //   shading envelope -> chromaticity jump without geometric fold!)
    // - Fine high-frequency micro-cracks in y in [95..125] for Stage-3 finisher recovery!
    constexpr int W = 160, H = 160;
    std::vector<uint8_t> rgb(size_t(W * H * 3), 214);
    for (int y = 20; y < 144; ++y) {
        for (int x = 28; x < 132; ++x) {
            const size_t i = size_t(y) * W + x;
            // Smooth dark charcoal cloth base + dark fold step at x=66
            float base = (x < 66) ? 16.f : 25.f;
            // Subtle bevel transition at x=65..67
            if (x == 66)
                base = 21.f;
            // Fine micro-weave/crack grid in lower torso for Stage-3 Original-Ref Finisher
            float micro = 0.f;
            if (y >= 96 && y <= 126 && x >= 44 && x <= 88 && ((x + y) % 4 == 0))
                micro = 5.f;

            float r = base + micro, g = base + micro, b = base + micro;
            // Painted reddish-ochre stripe at x in [100..108] (strong chromaticity jump!)
            if (x >= 100 && x <= 108 && y >= 36 && y <= 88) {
                r = base * 2.5f + 22.f;
                g = base * 1.1f + 4.f;
                b = base * 0.5f;
            }
            rgb[3 * i + 0] = uint8_t(std::clamp(std::lround(r), 0l, 255l));
            rgb[3 * i + 1] = uint8_t(std::clamp(std::lround(g), 0l, 255l));
            rgb[3 * i + 2] = uint8_t(std::clamp(std::lround(b), 0l, 255l));
        }
    }
    const fs::path frontPath = workDir / "views/front.png";
    writeRGBPNG(frontPath, W, H, rgb);

    // 1. Verify raw finished-image trace on the subtle dark charcoal fold (x ~ 66, guide at x=68)
    //    is initially too dark/weak (`status == "uncertain"`, `reason == "weak_edge"`).
    const J darkFoldGuide = {{68.0, 36.0}, {68.0, 86.0}};
    const auto rawTrace = forge::traceReferenceLine(rgb, W, H, darkFoldGuide, false, 6.0);
    require(rawTrace.at("status") == "uncertain" && rawTrace.at("reason") == "weak_edge",
            "expected subtle dark charcoal fold to be weak on raw finished RGB");

    // 2. Run single-image decomposeReferenceImage (deterministic local mode without needing external
    //    CoreML model files so CTest is 100% self-contained).
    forge::ReferenceDecomposeOptions opts;
    opts.outDirectory = (workDir / "single").string();
    opts.prefix = "hero_test";
    opts.depthModel = "none";
    opts.lineModel = "builtin";
    opts.writeFinisherPasses = true;

    const J single = forge::decomposeReferenceImage(frontPath.string(), opts);
    require(single.at("ok").get<bool>() &&
                single.at("schema") == "forge.reference-decompose/1" &&
                single.at("passes").at("depth").at("provenance") == "estimated" &&
                single.at("passes").at("depth").at("encoding") == "relative" &&
                !single.at("passes").at("depth").contains("meters_per_unit"),
            "decomposed depth must remain strictly relative/estimated");
    require(single.at("disentanglement").at("chromatic_stripe_pixels").get<size_t>() > 20 &&
                single.at("disentanglement").at("dark_fold_boosted_pixels").get<size_t>() > 20 &&
                single.at("original_reference_finisher")
                        .at("recovered_micro_detail_pixels")
                        .get<size_t>() > 20,
            "decomposer must detect chromatic stripes, boost dark folds, and recover Stage-3 "
            "original-reference micro-detail");

    // Verify 16-bit normal & depth PNGs decode bit-exact via loadReferenceDataPNG!
    const auto normalPass = forge::loadReferenceDataPNG(
        single.at("passes").at("normal").at("image").get<std::string>(), W, H, true);
    const auto depthPass = forge::loadReferenceDataPNG(
        single.at("passes").at("depth").at("image").get<std::string>(), W, H, false);
    require(normalPass.bits == 16 && normalPass.components == 3 && depthPass.bits == 16 &&
                depthPass.components == 1,
            "normal and depth passes must decode as native 16-bit rasters");

    // Check that clay suppressed the painted scarf stripe relative to raw RGB while boosting the
    // dark fold at x=66!
    int cw = 0, ch = 0;
    const auto clayRGB = forge::loadReferenceRGB(
        single.at("passes").at("clay").at("image").get<std::string>(), cw, ch);
    const auto clayTrace = forge::traceReferenceLine(clayRGB, cw, ch, darkFoldGuide, false, 6.0);
    require(clayTrace.at("status") == "proposed" && clayTrace.at("reason") == "edge_supported",
            "Weber-boosted clay pass must recover the dark charcoal fold for the line tracer");

    const J stripeBorderGuide = {{100.5, 42.0}, {100.5, 82.0}};
    const auto rawStripeTrace =
        forge::traceReferenceLine(rgb, W, H, stripeBorderGuide, false, 4.0);
    const auto clayStripeTrace =
        forge::traceReferenceLine(clayRGB, cw, ch, stripeBorderGuide, false, 4.0);
    require(rawStripeTrace.at("status") == "proposed" &&
                clayStripeTrace.at("status") == "uncertain",
            "painted chromaticity stripe must not masquerade as a 3D crease in the clay pass");

    // 3. Test full board upgrade (`decomposeReferenceBoard`), ensuring pre-existing rendered/captured
    //    ground-truth passes are NEVER overwritten!
    const fs::path renderedDepthPath = workDir / "views/gt-depth.png";
    fs::copy_file(single.at("passes").at("depth").at("image").get<std::string>(),
                  renderedDepthPath, fs::copy_options::overwrite_existing);

    const J board = {
        {"version", 1},
        {"title", "Dark cloth & painted stripe study"},
        {"views",
         {{{"id", "front"},
           {"label", "Front"},
           {"image", "views/front.png"},
           {"width", W},
           {"height", H},
           {"passes",
            {{"depth",
              {{"image", "views/gt-depth.png"},
               {"provenance", "rendered"},
               {"encoding", "linear_meters"},
               {"meters_per_unit", 0.001}}}}}}}},
        {"parts",
         {{{"id", "hood"},
           {"label", "Hood"},
           {"mesh", "hood_mesh"},
           {"color", "#445566"},
           {"confidence", "confident"},
           {"status", "accepted"}}}},
        {"marks",
         {{{"id", "hood-dark-crease"},
           {"view", "front"},
           {"part", "hood"},
           {"kind", "owned_edge"},
           {"edge_role", "crease"},
           {"points", darkFoldGuide},
           {"status", "suggested"}}}}};

    const fs::path srcBoardPath = workDir / "board.json";
    {
        std::ofstream out(srcBoardPath);
        out << board.dump(2) << '\n';
    }
    const fs::path upgradedBoardPath = workDir / "board-decomposed.json";
    const J boardRes = forge::decomposeReferenceBoard(
        srcBoardPath.string(), upgradedBoardPath.string(), (workDir / "passes").string(), opts);
    require(boardRes.at("ok").get<bool>() && fs::exists(upgradedBoardPath),
            "board decomposition failed");

    J upgraded;
    {
        std::ifstream in(upgradedBoardPath);
        upgraded = J::parse(in);
    }
    // Rendered ground-truth depth pass must be preserved untouched!
    const auto& frontPasses = upgraded.at("views")[0].at("passes");
    require(frontPasses.at("depth").at("provenance") == "rendered" &&
                frontPasses.at("depth").at("encoding") == "linear_meters" &&
                frontPasses.at("clay").at("provenance") == "estimated" &&
                frontPasses.at("normal").at("provenance") == "estimated" &&
                frontPasses.at("albedo").at("provenance") == "estimated",
            "rendered ground-truth pass was overwritten or estimated passes missing");

    // Run reviewReferenceLines on the upgraded board and verify it adopts clay + line plate and
    // proposes the dark fold cleanly!
    const J reviewed = forge::reviewReferenceLines(upgraded, upgradedBoardPath.string(), "", 6.0);
    require(reviewed.at("ok").get<bool>() && reviewed.at("marks").size() == 1 &&
                reviewed.at("marks")[0].at("status") == "proposed" &&
                reviewed.at("marks")[0].at("cross_edge").contains("normal") &&
                reviewed.at("marks")[0].at("cross_edge").contains("depth"),
            "upgraded board must feed clay, normal, and depth evidence directly into "
            "reviewReferenceLines");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path work =
            argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-ref-decompose-test";
        testRimThicknessMetrology();
        testDecomposeAndDarkFoldRecovery(work);
        std::cout << "PASS: reference_decompose_contract\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
