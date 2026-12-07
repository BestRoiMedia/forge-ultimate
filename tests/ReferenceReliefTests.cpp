#include "forge/GLB.hpp"
#include "forge/Preview.hpp"
#include "forge/Recipe.hpp"
#include "forge/ReferenceLightSweep.hpp"
#include "forge/ReferenceRelief.hpp"
#include "forge/ReferenceTracer.hpp"
#include "forge/StdLib.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

void writeTestGrayPNG(const fs::path& dest, const std::vector<uint8_t>& gray, int w, int h) {
    std::vector<uint8_t> rgba(size_t(w) * h * 4, 255);
    for (size_t i = 0; i < gray.size(); ++i)
        rgba[4 * i] = rgba[4 * i + 1] = rgba[4 * i + 2] = gray[i];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), w, h, 8, size_t(w) * 4, cs,
        CGBitmapInfo(kCGImageAlphaPremultipliedLast) | CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    CGImageRef im = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(dest.c_str()), dest.string().size(), false);
    CGImageDestinationRef out =
        CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(out, im, nullptr);
    require(CGImageDestinationFinalize(out), "failed writing synthetic facade PNG");
    CFRelease(out);
    CFRelease(url);
    CGImageRelease(im);
    CGContextRelease(ctx);
}

fs::path testProvenanceGuardAndRelief(const fs::path& workDir) {
    fs::remove_all(workDir);
    fs::create_directories(workDir);

    const J propSpec = {
        {"views",
         {{{"id", "rear"},
           {"width", 488},
           {"height", 887},
           {"camera",
            {{"origin_px", {250.0, 863.0}},
             {"pixels_per_meter", 470.7865},
             {"toward_camera", {0.0, 0.0, -1.0}},
             {"up", {0.0, 1.0, 0.0}}}}}}},
        {"backing_shell",
         {{"id", "shell_crown"},
          {"center_m", {0.0, 1.32, -0.05}},
          {"radii_m", {0.24, 0.28, 0.18}},
          {"material", "stone"},
          {"emit_mesh", true}}},
        {"props",
         {{{"id", "upper_retaining_band"},
           {"kind", "retaining_band"},
           {"material", "leather"},
           {"view", "rear"},
           {"y_span_px", {228.0, 252.0}},
           {"x_span_m", {-0.20, -0.09}},
           {"clearance_mm", 2.2},
           {"thickness_mm", 4.0},
           {"thickness_provenance", "garment_design_prior"}}}}};

    const fs::path baseGLB = workDir / "base-shell.glb";
    const auto baseRep =
        forge::reconstructReferenceProps3D(propSpec, workDir.string(), baseGLB.string());
    require(baseRep.at("ok").get<bool>() && fs::exists(baseGLB),
            "base shell + strap GLB should build cleanly");

    // Verify estimated_depth provenance is strictly rejected
    const J badGuide = {
        {"views", propSpec.at("views")},
        {"contours",
         {{{"id", "bad_scute"},
           {"kind", "scute_plate"},
           {"view", "rear"},
           {"provenance", "estimated_depth"},
           {"polygon_px", {{210.0, 175.0}, {290.0, 175.0}, {282.0, 213.0}, {218.0, 213.0}}}}}}};
    bool rejectedEstimated = false;
    try {
        (void)forge::applyReferenceReliefGLB(baseGLB.string(), "auto", badGuide,
                                             (workDir / "bad.glb").string(), workDir.string());
    } catch (const std::invalid_argument&) {
        rejectedEstimated = true;
    }
    require(rejectedEstimated, "reference-relief must reject estimated_depth provenance");

    const fs::path contractPath = workDir / "integrity.json";
    {
        std::ofstream out(contractPath);
        out << J{{"version", 1},
                 {"geometry",
                  {{"checks",
                    {{{"id", "shell_crown_closed"},
                      {"type", "mesh_integrity"},
                      {"part", "shell_crown"},
                      {"require_closed", true},
                      {"expected_components", 1}}}}}}}
                   .dump(2);
    }

    // Test scene-wide `--mesh auto` + exclude_meshes + tiled adjacent scutes (no double stacking!)
    const J reliefGuide = {
        {"views", propSpec.at("views")},
        {"exclude_meshes", {"upper_retaining_band"}},
        {"subdivide_max_edge_mm", 4.0},
        {"respect_occluders", true},
        {"occluder_clearance_mm", 2.0},
        {"contours",
         {{{"id", "upper_center_scute"},
           {"kind", "scute_plate"},
           {"view", "rear"},
           {"provenance", "design_prior"},
           {"polygon_px", {{208.0, 170.0}, {292.0, 170.0}, {282.0, 211.0}, {218.0, 211.0}}},
           {"profile",
            {{"groove_depth_mm", 5.2},
             {"groove_half_width_mm", 4.2},
             {"plate_lift_mm", 10.8},
             {"lip_crown_mm", 3.8},
             {"lip_width_mm", 7.2},
             {"dome_crown_mm", 1.2},
             {"adjacent_bolster", "auto"}}}},
          {{"id", "lower_center_scute"},
           {"kind", "scute_plate"},
           {"view", "rear"},
           {"provenance", "design_prior"},
           {"polygon_px", {{218.0, 215.0}, {282.0, 215.0}, {288.0, 258.0}, {212.0, 258.0}}},
           {"profile",
            {{"groove_depth_mm", 5.2},
             {"groove_half_width_mm", 4.2},
             {"plate_lift_mm", 10.8},
             {"lip_crown_mm", 3.8},
             {"lip_width_mm", 7.2},
             {"dome_crown_mm", 1.2},
             {"adjacent_bolster", "auto"}}}}}},
        {"depth_probes",
         {{{"id", "shared_seam_53_rays"},
           {"resolution", {768, 704}},
           {"ortho_width_m", 1.040},
           {"center_m", {0.0, 1.32, 0.0}},
           {"toward_camera", {0.0, 0.0, -1.0}},
           {"up", {0.0, 1.0, 0.0}},
           {"columns", {370, 422}},
           {"rows", {292, 320}},
           {"min_median_mm", 13.5},
           {"max_median_mm", 21.0}}}}};

    const fs::path sculptedGLB = workDir / "sculpted-shell.glb";
    const J reliefRep = forge::applyReferenceReliefGLB(
        baseGLB.string(), "auto", reliefGuide, sculptedGLB.string(), workDir.string(),
        contractPath.string());

    require(reliefRep.at("ok").get<bool>() && reliefRep.at("output_written").get<bool>() &&
                reliefRep.at("edited_mesh_count").get<size_t>() == 1,
            "scene-wide --mesh auto must sculpt shell_crown, skip excluded strap, and pass checks");
    // Confirm tiled_plates combiner did NOT double-stack the two 14.6 mm plates to ~29 mm!
    const double maxOutward =
        reliefRep.at("edited_meshes")[0].at("sculpt").at("max_outward_lift_mm").get<double>();
    require(maxOutward > 11.0 && maxOutward < 17.5,
            "tiled scute plates must partition cleanly without double-stacking outward lift");
    return sculptedGLB;
}

void testRakingLightSweep(const fs::path& workDir, const fs::path& sculptedGLB) {
    forge::RakingLightSweepOptions sweepOpts;
    sweepOpts.glbPath = sculptedGLB.string();
    sweepOpts.outVideoPath = (workDir / "sweep.mp4").string();
    sweepOpts.outStripPath = (workDir / "sweep-strip.png").string();
    sweepOpts.centerM = {0.0, 1.32, 0.0};
    sweepOpts.towardCamera = {0.0, 0.0, -1.0};
    sweepOpts.orthoWidthM = 1.040;
    sweepOpts.width = 384;
    sweepOpts.height = 352;
    sweepOpts.frames = 20;
    sweepOpts.fps = 24;
    sweepOpts.hasProbeROI = true;
    sweepOpts.probeROIPx = {185, 145, 211, 161};

    const J sweepRep = forge::renderRakingLightClaySweep(sweepOpts);
    require(sweepRep.at("ok").get<bool>() && fs::exists(sweepOpts.outVideoPath) &&
                fs::exists(sweepOpts.outStripPath),
            "Metal raking-light sweep must emit MP4 video and 5-panel contact strip PNG");
    require(sweepRep.at("peak_lip_to_groove_contrast_lum").get<double>() > 20.0 &&
                sweepRep.at("highlight_vertical_travel_px").get<int>() >= 2,
            "rotating light across tiled scute seam must show highlight travel and groove shadow");
}

void testArchitecturalFacadeRecipeAndAutoDiscovery(const fs::path& workDir) {
    // 1. Test automatic interior cell discovery on a 2x2 paneled architectural reference image
    const int iw = 240, ih = 180;
    std::vector<uint8_t> img(size_t(iw) * ih, 195);
    // Outer background frame (220) + dark mortar grid lines (25) forming 4 interior stone blocks
    for (int y = 0; y < ih; ++y) {
        for (int x = 0; x < iw; ++x) {
            if (x < 16 || x >= iw - 16 || y < 16 || y >= ih - 16)
                img[size_t(y) * iw + x] = 220;
            else if (std::abs(x - 16) <= 2 || std::abs(x - (iw - 17)) <= 2 ||
                     std::abs(y - 16) <= 2 || std::abs(y - (ih - 17)) <= 2 ||
                     std::abs(x - iw / 2) <= 3 || std::abs(y - ih / 2) <= 3)
                img[size_t(y) * iw + x] = 25;
        }
    }
    const fs::path facadePNG = workDir / "facade_panels.png";
    writeTestGrayPNG(facadePNG, img, iw, ih);

    const J autoGuide = forge::discoverReferenceReliefGuide(
        facadePNG.string(), {{"width_m", 2.4}, {"center_m", {0.0, 0.9, 0.0}}},
        {{"view", "front"}, {"preset", "ashlar_masonry"}, {"depth_mm", 14.0}});
    require(autoGuide.at("discovered_cells").get<size_t>() == 4,
            "discoverReferenceReliefGuide must extract all 4 interior masonry cells");

    // 2. Test declarative .forge `contour_relief` on a 12-triangle architectural wall box!
    const fs::path forgeFile = workDir / "ashlar_wall.forge";
    {
        std::ofstream out(forgeFile);
        out << R"(asset ashlar_temple_wall {
    raw_wall = ground(box([2.4m, 1.8m, 0.36m], material: "granite"))
    coursed  = contour_relief(raw_wall, pattern: "running_bond", preset: "ashlar_masonry",
                              view: "front", rows: 4, ratio: PHI, depth: 16mm,
                              joint_width: 16mm, bevel: 10mm, margin: 8cm)
    crowned  = contour_relief(coursed, pattern: "ogee_cornice", preset: "ogee_molding",
                              view: "front", depth: 18mm, margin: 12cm)
    show crowned
}
)";
    }

    const auto res = forge::buildRecipe(forgeFile.string(), (workDir / ".cache").string());
    require(res.report.at("spatial_pass").get<bool>(),
            "ashlar_wall.forge must compile and build cleanly");
    const auto& wallMesh = res.assets.at("crowned").mesh;
    const auto met = forge::inspect(wallMesh);
    // Started as a 12-triangle box -> must adaptively subdivide into thousands of watertight tris!
    require(met.watertight && met.triangles > 800,
            "12-triangle architectural box must adaptively refine into a watertight masonry mesh");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path work =
            argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-relief-test";
        const fs::path sculptedGLB = testProvenanceGuardAndRelief(work);
        testArchitecturalFacadeRecipeAndAutoDiscovery(work);
        if (!forge::gpu::supportsRaytracing()) {
            std::cout << "SKIP: reference_relief_and_light_sweep_contract non-RT relief, "
                         "provenance, and architectural facade contracts passed; Metal hardware "
                         "ray tracing unavailable for renderRakingLightClaySweep\n";
            return 77;
        }
        testRakingLightSweep(work, sculptedGLB);
        std::cout << "PASS: reference_relief_and_light_sweep_contract\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
