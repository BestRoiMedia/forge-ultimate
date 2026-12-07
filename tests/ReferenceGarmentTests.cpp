#include "forge/GLB.hpp"
#ifdef __APPLE__
#include "forge/Preview.hpp"
#endif
#include "forge/Recipe.hpp"
#include "forge/ReferenceGarment.hpp"
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using J = nlohmann::json;
namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "ReferenceGarmentTests FAILED: " << msg << "\n";
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge_garment_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);

    // 1. Build a synthetic character with a fused boxy skirt-pelvis block + detached hip accessory
    const forge::Mesh upperTorso = forge::transformed(forge::box({0.52, 0.56, 0.34}), {0.0, 1.18, 0.0});
    const forge::Mesh fusedSkirtBlock =
        forge::transformed(forge::box({0.54, 0.42, 0.38}), {0.0, 0.72, 0.03});
    const forge::Mesh leftShin =
        forge::transformed(forge::box({0.18, 0.52, 0.18}, 0.03), {0.18, 0.26, 0.01});
    const forge::Mesh rightShin =
        forge::transformed(forge::box({0.18, 0.52, 0.18}, 0.03), {-0.18, 0.26, 0.01});
    const forge::Mesh mainFused = forge::booleanOp(
        forge::booleanOp(upperTorso, fusedSkirtBlock, "union"),
        forge::booleanOp(leftShin, rightShin, "union"), "union");
    // Detached belt-hung accessory (must never be excised!)
    const forge::Mesh detachedStick =
        forge::transformed(forge::box({0.035, 0.22, 0.035}, 0.008), {-0.16, 0.84, 0.23});
    const forge::Mesh fullInput = forge::combineDisjointMeshes({mainFused, detachedStick});

    const fs::path rawGlb = work / "fused_character.glb";
    forge::writeMeshGLB(fullInput, rawGlb.string(), true);

    // 2. Test standalone two-sided watertight panel before & with fray
    const J views = {{"views",
                      J::array({{{"id", "front"},
                                 {"camera",
                                  {{"origin_px", {250.0, 864.0}},
                                   {"pixels_per_meter", 470.0},
                                   {"toward_camera", {0.0, 0.0, 1.0}},
                                   {"up", {0.0, 1.0, 0.0}}}}}})}};
    const J flapNoFray = {
        {"id", "center_tunic_flap"},
        {"view", "front"},
        {"thickness_mm", 3.2},
        {"curl_side", "right"},
        {"curl_mm", 15.0},
        {"point_curl_mm", 10.0},
        {"outline_px",
         J::array({{206.0, 424.0},
                   {298.0, 424.0},
                   {294.0, 496.0},
                   {282.0, 558.0},
                   {272.0, 540.0},
                   {252.0, 574.0},
                   {226.0, 602.0},
                   {206.0, 556.0},
                   {204.0, 492.0}})},
        {"edge_roles",
         J::array({"attached", "slit", "slit", "free_hem", "free_hem", "free_hem", "free_hem",
                   "slit", "slit"})}};
    J pDiag;
    const forge::Mesh cleanFlap = forge::buildGarmentPanelMesh(flapNoFray, views, nullptr, "", &pDiag);
    check(pDiag.at("watertight").get<bool>(), "Two-sided garment panel shell must be watertight");
    check(pDiag.at("free_hem_rim_faces").get<size_t>() > 0, "Free hem faces must be tagged");
    check(pDiag.at("attached_rim_faces").get<size_t>() > 0, "Attached belt seam faces must be tagged");

    // 3. Test end-to-end GLB underbody separation + multi-panel hanging + inline fray
    J flapWithFray = flapNoFray;
    flapWithFray["fray"] = {{"enabled", true}, {"spacing_m", 0.012}, {"seed", 42}};

    const J sidePanel = {
        {"id", "left_hip_panel"},
        {"view", "front"},
        {"thickness_mm", 3.0},
        {"curl_side", "left"},
        {"curl_mm", 12.0},
        {"point_curl_mm", 6.0},
        {"outline_px",
         J::array({{298.0, 426.0},
                   {374.0, 438.0},
                   {386.0, 508.0},
                   {350.0, 526.0},
                   {318.0, 538.0},
                   {296.0, 548.0},
                   {297.0, 488.0}})},
        {"edge_roles",
         J::array({"attached", "free_hem", "free_hem", "free_hem", "free_hem", "slit", "slit"})}};

    const J garmentGuide = {
        {"body_mesh", "mesh"},
        {"views", views.at("views")},
        {"underbody",
         {{"enabled", true},
          {"belt_bottom_y_m", 0.925},
          {"crotch_arch_y_m", 0.785},
          {"knee_top_y_m", 0.500},
          {"max_hip_half_width_m", 0.305},
          {"gather_above_knee_mm", 13.0}}},
        {"panels", J::array({flapWithFray, sidePanel})}};

    const fs::path guidePath = work / "garment_guide.json";
    {
        std::ofstream out(guidePath);
        out << garmentGuide.dump(2) << "\n";
    }

    const fs::path dressedGlb = work / "dressed_character.glb";
    const J gRep = forge::applyReferenceGarmentGLB(rawGlb.string(), garmentGuide,
                                                   dressedGlb.string(), work.string());
    check(gRep.at("ok").get<bool>(), "applyReferenceGarmentGLB ok");
    check(gRep.at("underbody").at("crotch_open_below_arch").get<bool>(),
          "Fused crotch shelf must be opened below pelvic arch");
    check(gRep.at("underbody").at("protected_accessory_vertices").get<size_t>() >=
              detachedStick.positions.size(),
          "Detached belt accessory component must be 100% preserved");
    check(gRep.at("panel_count").get<size_t>() == 2, "Two independent panels built");

    // 4. Test declarative .forge garment_panels(...) operator (non-RT; runs on all GPUs)
    const fs::path recipePath = work / "banner_curtain.forge";
    {
        std::ofstream out(recipePath);
        out << "asset banner_curtain {\n"
            << "    frame = transform(box([0.52m, 0.50m, 0.20m]), translation: [0m, 0.72m, 0m])\n"
            << "    draped = garment_panels(frame, guides: \"garment_guide.json\", material: \"linen\")\n"
            << "    show draped\n"
            << "}\n";
    }
    const auto built = forge::buildRecipe(recipePath.string());
    check(built.report.at("spatial_pass").get<bool>(), "Declarative garment_panels spatial_pass");

    // 5. Test Metal gray-clay parallax & 40-deg knee-lift articulation gate (hardware RT)
#ifdef __APPLE__
    if (!forge::gpu::supportsRaytracing()) {
        std::cout << "SKIP: reference_garment_and_knee_lift_contract non-RT panel, underbody, "
                     "fray, and declarative recipe contracts passed; Metal hardware ray tracing "
                     "unavailable for renderGarmentArticulationCheck\n";
        return 77;
    }
    forge::GarmentCheckOptions copts;
    copts.glbPath = dressedGlb.string();
    copts.beforeGlbPath = rawGlb.string();
    copts.outStripPath = (work / "garment_check_strip.png").string();
    copts.outVideoPath = (work / "garment_check.mp4").string();
    copts.outPosedGlbPath = (work / "garment_lifted.glb").string();
    copts.liftSide = "left";
    copts.liftAngleDeg = 40.0;
    copts.width = 360;
    copts.height = 380;
    copts.frames = 18;
    copts.fps = 24;

    const J cRep = forge::renderGarmentArticulationCheck(copts);
    check(cRep.at("ok").get<bool>(), "renderGarmentArticulationCheck ok");
    check(cRep.at("independent_panel_components").get<bool>(),
          "Panels must remain topologically independent from thighs");
    check(cRep.at("slit_parallax").at("parallax_delta_rays").get<long>() > 0,
          "Slit parallax must reveal differing trouser area as model turns");
    check(cRep.at("knee_lift_articulation").at("panel_free_corner_lift_mm").get<double>() > 12.0,
          "Free corner must lift away when knee rises");
    check(cRep.at("knee_lift_articulation").at("max_belt_seam_drift_mm").get<double>() < 0.05,
          "Attached belt seam must stay pinned");
    check(cRep.at("knee_lift_articulation").at("max_thigh_penetration_mm").get<double>() < 1.5,
          "Panels must stay clear of lifted thigh collider");
    check(fs::exists(copts.outStripPath) && fs::file_size(copts.outStripPath) > 4000,
          "Gray-clay comparison strip PNG must be written");
    check(fs::exists(copts.outVideoPath) && fs::file_size(copts.outVideoPath) > 4000,
          "Gray-clay articulation MP4 must be written");
#endif

    std::cout << "ReferenceGarmentTests: all contracts passed!\n";
    return 0;
}
