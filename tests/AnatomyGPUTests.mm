#include "forge/anatomy/AnatomyCLI.hpp"
#include "forge/anatomy/AnatomyGPU.hpp"
#include "forge/anatomy/AnatomyModel.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace forge::anatomy;
namespace fs = std::filesystem;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ANATOMY GPU/VIDEO FAILURE: " + msg);
    }
}

int main() {
    fs::path repoForge = FORGE_SOURCE_DIR;
    fs::path tmpOut = fs::temp_directory_path() / "forge-fana-gpu-tests";
    fs::remove_all(tmpOut);
    fs::create_directories(tmpOut);

    // 1. Verify CPU double-precision vs Metal GPU float32 continuous field & gradient parity!
    auto headRec =
        loadFanaRecipeFile((repoForge / "core/specs/anatomy-v1/humanoid_head_g2.fana_recipe").string());
    headRec.runReferenceSolve = false;
    auto headScene = instantiateAnatomyScene(headRec);

    std::vector<Vec3d> samplePts;
    AABB3d hb = headScene.worldBounds;
    for (int ix = 0; ix < 6; ix++) {
        for (int iy = 0; iy < 6; iy++) {
            for (int iz = 0; iz < 6; iz++) {
                samplePts.push_back({hb.lo.x + (hb.hi.x - hb.lo.x) * (ix + 0.5) / 6.0,
                                     hb.lo.y + (hb.hi.y - hb.lo.y) * (iy + 0.5) / 6.0,
                                     hb.lo.z + (hb.hi.z - hb.lo.z) * (iz + 0.5) / 6.0});
            }
        }
    }
    auto parity = verifyCPUGPUFieldParity(headScene, samplePts, false);
    check(parity.parityPass, "CPU/GPU field parity failed: " + parity.toJSON().dump());

    // 2. Verify canonical multiview diagnostics, macro crops, and sagittal/axial field slices!
    FanaInspectCmd ic;
    ic.views = {"front", "left_profile", "three_quarter", "back", "top", "under_jaw"};
    ic.modes = {"clay", "normal", "regions", "uncertainty"};
    ic.crops = {"eyes", "nose_lips", "mouth_jaw", "ear_L"};
    ic.outDir = (tmpOut / "inspect").string();
    auto inspRep = inspectAnatomySceneGPU(headScene, ic);

    check(fs::exists(tmpOut / "inspect/multiview_clay.png") &&
              fs::exists(tmpOut / "inspect/multiview_normal.png") &&
              fs::exists(tmpOut / "inspect/multiview_regions.png") &&
              fs::exists(tmpOut / "inspect/multiview_uncertainty.png") &&
              fs::exists(tmpOut / "inspect/crops_contact_sheet.png") &&
              fs::exists(tmpOut / "inspect/sagittal_axial_slices.png") &&
              fs::exists(tmpOut / "inspect/inspect_report.json"),
          "inspectAnatomySceneGPU missing expected diagnostic sheet or slice");

    // 3. Verify Native AVFoundation H.264 MP4 Video Capture with decoupled fixed sim_dt!
    FanaCaptureCmd cc;
    cc.sequence = "head_turntable_blink_jaw";
    cc.durationS = 0.75;
    cc.simDtS = 1.0 / 120.0;
    cc.fps = 16;
    cc.width = 256;
    cc.height = 256;
    cc.outPath = (tmpOut / "turntable.mp4").string();
    auto capRep = captureAnatomyVideoGPU(headRec, cc);
    check(fs::exists(tmpOut / "turntable.mp4") && fs::file_size(tmpOut / "turntable.mp4") > 2048 &&
              capRep["polygon_free_core"] == true && capRep["frames"].get<int>() >= 12 &&
              capRep["total_sim_substeps"].get<int>() >= 80,
          "captureAnatomyVideoGPU failed producing valid H.264 MP4 with decoupled sim_dt");

    fs::remove_all(tmpOut);
    std::cout
        << "PASS: FANA 0.1 Gates G1-G6 Metal GPU & Video contract (CPU/GPU field parity maxDiff="
        << parity.maxAbsValueDiffM << "m, 6-view clay/normal/region/uncertainty sheets, "
        << "sagittal/axial field slices, macro crops, and native AVFoundation H.264 video)\n";
    return 0;
}
