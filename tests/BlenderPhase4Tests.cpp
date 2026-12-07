#include "forge/Animate.hpp"
#include "forge/Core.hpp"
#include "forge/GLB.hpp"
#include "forge/Language.hpp"
#include "forge/Recipe.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/Rigging.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/ClothHairSimBake.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/MotionClipsLayers.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include "GlbEdit.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace forge;
using namespace forge::blender;

namespace {

void requireTrue(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

json humanoidSkinSpec() {
    return json::parse(R"({
        "nodes": [
            {"id": "hips", "pos": [0.0, 0.92, 0.0], "radius": 0.125},
            {"id": "chest", "pos": [0.0, 1.34, 0.0], "radius": 0.145},
            {"id": "neck", "pos": [0.0, 1.50, 0.0], "radius": 0.065},
            {"id": "head", "pos": [0.0, 1.72, 0.02], "radius": 0.105},
            {"id": "l_sh", "pos": [0.19, 1.40, 0.0], "radius": 0.072},
            {"id": "l_el", "pos": [0.44, 1.40, -0.01], "radius": 0.056},
            {"id": "l_wr", "pos": [0.68, 1.40, 0.0], "radius": 0.046},
            {"id": "l_hand", "pos": [0.80, 1.40, 0.01], "radius": 0.040},
            {"id": "r_sh", "pos": [-0.19, 1.40, 0.0], "radius": 0.072},
            {"id": "r_el", "pos": [-0.44, 1.40, -0.01], "radius": 0.056},
            {"id": "r_wr", "pos": [-0.68, 1.40, 0.0], "radius": 0.046},
            {"id": "r_hand", "pos": [-0.80, 1.40, 0.01], "radius": 0.040},
            {"id": "l_hip", "pos": [0.10, 0.88, 0.0], "radius": 0.082},
            {"id": "l_kn", "pos": [0.10, 0.48, 0.02], "radius": 0.064},
            {"id": "l_an", "pos": [0.10, 0.08, 0.0], "radius": 0.052},
            {"id": "l_toe", "pos": [0.10, 0.04, 0.14], "radius": 0.046},
            {"id": "r_hip", "pos": [-0.10, 0.88, 0.0], "radius": 0.082},
            {"id": "r_kn", "pos": [-0.10, 0.48, 0.02], "radius": 0.064},
            {"id": "r_an", "pos": [-0.10, 0.08, 0.0], "radius": 0.052},
            {"id": "r_toe", "pos": [-0.10, 0.04, 0.14], "radius": 0.046}
        ],
        "edges": [
            ["hips", "chest"], ["chest", "neck"], ["neck", "head"],
            ["chest", "l_sh"], ["l_sh", "l_el"], ["l_el", "l_wr"], ["l_wr", "l_hand"],
            ["chest", "r_sh"], ["r_sh", "r_el"], ["r_el", "r_wr"], ["r_wr", "r_hand"],
            ["hips", "l_hip"], ["l_hip", "l_kn"], ["l_kn", "l_an"], ["l_an", "l_toe"],
            ["hips", "r_hip"], ["r_hip", "r_kn"], ["r_kn", "r_an"], ["r_toe", "r_an"]
        ]
    })");
}

std::array<float, 4> axisAngleQuat(double ax, double ay, double az, double deg) {
    const double len = std::sqrt(ax * ax + ay * ay + az * az);
    if (len < 1e-12) return {0.f, 0.f, 0.f, 1.f};
    const double half = 0.5 * deg * 3.14159265358979323846 / 180.0;
    const double s = std::sin(half) / len;
    return {float(ax * s), float(ay * s), float(az * s), float(std::cos(half))};
}

std::array<float, 4> qMulF(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    return {
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    };
}

// Append a separate skinned `skirt_front` panel mesh layer onto an animated humanoid GLB
void appendSkirtFrontLayerToGLB(const std::string& inGlb, const std::string& outGlb) {
    glbedit::Editor ed(inGlb);
    json& js = ed.json;
    const size_t skinIdx = 0;
    uint16_t hipsJointIdx = 0;
    for (size_t j = 0; j < js["skins"][skinIdx]["joints"].size(); ++j) {
        const size_t ni = js["skins"][skinIdx]["joints"][j].get<size_t>();
        if (js["nodes"][ni].value("name", "") == "Hips") {
            hipsJointIdx = uint16_t(j);
            break;
        }
    }

    const int cols = 8, rows = 8;
    const double x0 = -0.14, x1 = 0.14;
    const double yTop = 0.90, yBot = 0.56;
    const double zFront = 0.168;

    std::vector<float> pos, nrm, uv;
    std::vector<uint16_t> jnt;
    std::vector<float> wgt;
    std::vector<uint32_t> idx;

    for (int r = 0; r <= rows; ++r) {
        const double v = double(r) / double(rows);
        const double y = yTop + (yBot - yTop) * v;
        for (int c = 0; c <= cols; ++c) {
            const double u = double(c) / double(cols);
            const double x = x0 + (x1 - x0) * u;
            const double curveZ = zFront + 0.018 * std::cos((u - 0.5) * 3.14159);
            pos.insert(pos.end(), {float(x), float(y), float(curveZ)});
            nrm.insert(nrm.end(), {0.f, 0.f, 1.f});
            uv.insert(uv.end(), {float(u), float(v)});
            jnt.insert(jnt.end(), {hipsJointIdx, 0, 0, 0});
            wgt.insert(wgt.end(), {1.f, 0.f, 0.f, 0.f});
        }
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const uint32_t a = uint32_t(r * (cols + 1) + c);
            const uint32_t b = a + 1;
            const uint32_t d = uint32_t((r + 1) * (cols + 1) + c);
            const uint32_t e = d + 1;
            idx.insert(idx.end(), {a, d, b, b, d, e});
        }
    }

    const size_t posAcc = ed.addFloats(pos, "VEC3", 34962, true);
    const size_t nrmAcc = ed.addFloats(nrm, "VEC3", 34962, false);
    const size_t uvAcc = ed.addFloats(uv, "VEC2", 34962, false);
    glbedit::Stream jStream;
    jStream.type = "VEC4";
    jStream.components = 4;
    jStream.componentType = 5123; // UNSIGNED_SHORT
    jStream.count = jnt.size() / 4;
    jStream.values.assign(jnt.begin(), jnt.end());
    const size_t jntAcc = ed.add(jStream, 34962);
    const size_t wgtAcc = ed.addFloats(wgt, "VEC4", 34962, false);
    const size_t idxAcc = ed.addIndices(idx, pos.size() / 3);

    const size_t matIdx = js.contains("materials") && !js["materials"].empty() ? 0 : [&]() -> size_t {
        js["materials"] = json::array({{{"name", "cloth_mat"},
                                        {"doubleSided", true},
                                        {"pbrMetallicRoughness", {{"baseColorFactor", {0.22, 0.24, 0.28, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.85}}}}});
        return 0;
    }();

    const size_t meshIdx = js["meshes"].size();
    js["meshes"].push_back({
        {"name", "skirt_front"},
        {"primitives", json::array({{
            {"attributes", {{"POSITION", posAcc}, {"NORMAL", nrmAcc}, {"TEXCOORD_0", uvAcc}, {"JOINTS_0", jntAcc}, {"WEIGHTS_0", wgtAcc}}},
            {"indices", idxAcc},
            {"material", matIdx},
            {"mode", 4}
        }})}
    });
    const size_t nodeIdx = js["nodes"].size();
    js["nodes"].push_back({{"name", "skirt_front"}, {"mesh", meshIdx}, {"skin", skinIdx}});
    if (js.contains("scenes") && !js["scenes"].empty()) {
        const size_t rootContainer = js["scenes"][0]["nodes"][0].get<size_t>();
        if (js["nodes"][rootContainer].contains("children")) {
            js["nodes"][rootContainer]["children"].push_back(nodeIdx);
        } else {
            js["scenes"][0]["nodes"].push_back(nodeIdx);
        }
    }
    ed.write(outGlb);
}

int runCli(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    auto rc = blenderCliCommand(int(argv.size()), argv.data());
    requireTrue(rc.has_value(), "CLI verb not recognized: " + args[1]);
    return *rc;
}

} // namespace

int main(int argc, char** argv) {
    ensureBlenderRecipeHooksRegistered();
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge_blender_phase4_test";
    fs::remove_all(work);
    fs::create_directories(work);

    // -------------------------------------------------------------------------
    // 0. Build Rigged Humanoid + Walk + Sword Attack + Hanging `skirt_front`
    // -------------------------------------------------------------------------
    const fs::path rawHumanGlb = work / "human_raw.glb";
    {
        SkinMeshOptions sopts;
        sopts.subdivideLevels = 1;
        sopts.autoRig = false;
        const json srep = buildSkinMesh(humanoidSkinSpec(), rawHumanGlb.string(), sopts);
        requireTrue(srep.value("ok", false), "skin_mesh failed");
    }
    const fs::path tplGlb = work / "human_tpl.glb";
    {
        RigTemplateOptions topts;
        topts.archetype = "human";
        const json trep = buildTemplateRigGLB(rawHumanGlb.string(), tplGlb.string(), topts);
        requireTrue(trep.value("ok", false), "rig-template failed");
    }

    RiggedModel rig = loadRiggedGLB(tplGlb.string());
    GaitOptions gopts;
    gopts.style = "walk";
    gopts.speedMps = 1.35;
    gopts.durationSeconds = 1.2;
    gopts.loop = true;
    auto gaitRes = synthesizeProceduralGait(rig, gopts);
    RigAnimationClip walkClip = gaitRes.clip;
    walkClip.name = "walk_forward";

    // Build a 25-frame upper-body sword slash clip (`sword_attack`) and a noisy clip (`noisy_walk`)
    RigAnimationClip slashClip = walkClip;
    slashClip.name = "sword_attack";
    int rArmIdx = -1, rForeIdx = -1, chestIdx = -1;
    for (size_t j = 0; j < gaitRes.rig.joints.size(); ++j) {
        if (gaitRes.rig.joints[j].name == "RightArm") rArmIdx = int(j);
        else if (gaitRes.rig.joints[j].name == "RightForeArm") rForeIdx = int(j);
        else if (gaitRes.rig.joints[j].name == "Spine2" || gaitRes.rig.joints[j].name == "Chest") chestIdx = int(j);
    }
    requireTrue(rArmIdx >= 0 && rForeIdx >= 0, "missing RightArm / RightForeArm");
    for (size_t f = 0; f < slashClip.frames.size(); ++f) {
        const double u = double(f) / double(std::max<size_t>(1, slashClip.frames.size() - 1));
        const double swing = std::sin(u * 3.14159265358979323846);
        slashClip.frames[f].localRotations[size_t(rArmIdx)] =
            qMulF(gaitRes.rig.joints[size_t(rArmIdx)].localRotation, axisAngleQuat(1.0, 0.25, 0.4, -68.0 * swing));
        slashClip.frames[f].localRotations[size_t(rForeIdx)] =
            qMulF(gaitRes.rig.joints[size_t(rForeIdx)].localRotation, axisAngleQuat(0.0, 1.0, 0.2, -42.0 * swing));
        if (chestIdx >= 0) {
            slashClip.frames[f].localRotations[size_t(chestIdx)] =
                qMulF(gaitRes.rig.joints[size_t(chestIdx)].localRotation, axisAngleQuat(0.0, 1.0, 0.0, 22.0 * swing));
        }
    }

    RigAnimationClip noisyClip = walkClip;
    noisyClip.name = "noisy_walk";
    for (size_t f = 0; f < noisyClip.frames.size(); ++f) {
        const double buzz = (f % 2 == 0 ? 1.0 : -1.0) * 9.5;
        const double spike = (f == 14) ? 58.0 : 0.0;
        auto q = qMulF(noisyClip.frames[f].localRotations[size_t(rArmIdx)],
                       axisAngleQuat(0.0, 0.0, 1.0, buzz + spike));
        if (f == 9) q = {-q[0], -q[1], -q[2], -q[3]}; // antipodal flip!
        noisyClip.frames[f].localRotations[size_t(rArmIdx)] = q;
    }

    const fs::path baseMotionGlb = work / "human_motion_base.glb";
    {
        const fs::path preFlipGlb = work / "human_motion_preflip.glb";
        writeSkinnedGLB(gaitRes.rig, preFlipGlb.string(), {walkClip, slashClip, noisyClip}, true);
        // Inject a true raw glTF quaternion hemisphere flip (`-q`) on `noisy_walk` channel 0 frame 9
        glbedit::Editor ed(preFlipGlb.string());
        json& anim = ed.json["animations"][2];
        for (json& ch : anim["channels"]) {
            if (ch["target"].value("path", "") == "rotation") {
                json& sp = anim["samplers"][ch["sampler"].get<size_t>()];
                auto s = ed.read(sp["output"].get<size_t>());
                if (s.values.size() >= 40) {
                    for (int k = 0; k < 4; ++k) s.values[9 * 4 + k] = -s.values[9 * 4 + k];
                    std::vector<float> vf(s.values.size());
                    for (size_t i = 0; i < s.values.size(); ++i) vf[i] = float(s.values[i]);
                    sp["output"] = ed.addFloats(vf, "VEC4", 0, false);
                }
                break;
            }
        }
        ed.write(baseMotionGlb.string());
        fs::remove(preFlipGlb);
    }

    const fs::path skirtMotionGlb = work / "human_skirt_motion.glb";
    appendSkirtFrontLayerToGLB(baseMotionGlb.string(), skirtMotionGlb.string());

    // -------------------------------------------------------------------------
    // 1. Card 1: `curves` — F-curve fitting, hold edit, export `.curves.json`
    // -------------------------------------------------------------------------
    {
        ClipCurvesOptions copts;
        copts.clipName = "walk_forward";
        copts.rotToleranceDeg = 0.75;
        copts.posToleranceMm = 1.5;
        copts.edits = json::array({{{"op", "hold"}, {"at_s", 0.4}, {"hold_s", 0.15}}});
        copts.exportCurvesPath = (work / "walk.curves.json").string();
        copts.pictureDir = (work / "pics_curves").string();
        const fs::path outCurves = work / "human_curves.glb";
        const json rep = fitAndEditClipCurvesGLB(baseMotionGlb.string(), outCurves.string(), copts);
        requireTrue(rep.value("ok", false), "curves failed: " + rep.dump());
        requireTrue(rep.value("visual_approval", true) == false, "curves visual_approval must be false");
        requireTrue(rep.value("max_rot_fit_error_deg", 99.0) <= 0.75 + 1e-3, "curves rot error exceeded tolerance");
        requireTrue(rep.value("duration_after_s", 0.0) > rep.value("duration_before_s", 0.0) + 0.10, "curves hold edit did not extend clip");
        requireTrue(fs::exists(copts.exportCurvesPath), "curves did not export .curves.json");
        requireTrue(fs::exists(work / "pics_curves" / "curves-before.png") &&
                        fs::exists(work / "pics_curves" / "curves-after.png"),
                    "curves review pictures missing");
    }

    // -------------------------------------------------------------------------
    // 2. Card 2: `clip-filter` — Euler flip fix, Butterworth, decimate, clean, relax, push, breakdown
    // -------------------------------------------------------------------------
    {
        const fs::path eulerOut = work / "filtered_euler.glb";
        ClipFilterOptions eopts;
        eopts.op = "euler_filter";
        eopts.clipName = "noisy_walk";
        const json erep = filterAnimationClipGLB(baseMotionGlb.string(), eulerOut.string(), eopts);
        requireTrue(erep.value("ok", false), "euler_filter failed");
        requireTrue(erep.value("antipodal_flips_fixed", size_t(0)) >= 1, "euler_filter missed injected antipodal flip");

        const fs::path bwOut = work / "filtered_bw.glb";
        ClipFilterOptions bopts;
        bopts.op = "butterworth";
        bopts.clipName = "noisy_walk";
        bopts.jointGroup = "arms";
        bopts.cutoffHz = 4.5;
        bopts.pictureDir = (work / "pics_filter").string();
        const json brep = filterAnimationClipGLB(eulerOut.string(), bwOut.string(), bopts);
        requireTrue(brep.value("ok", false), "butterworth failed");
        requireTrue(brep.value("rms_jerk_after", 1e9) < brep.value("rms_jerk_before", 0.0),
                    "butterworth did not reduce RMS rotational jerk: " + brep.dump());
        requireTrue(brep.value("max_angular_jump_after_deg", 1e9) < brep.value("max_angular_jump_before_deg", 0.0),
                    "butterworth did not reduce spike jump");
        requireTrue(fs::exists(work / "pics_filter" / "clip-filter-butterworth-after.png"),
                    "clip-filter picture missing");

        for (const std::string subOp : {"decimate", "clean", "relax", "push", "breakdown"}) {
            ClipFilterOptions sopts;
            sopts.op = subOp;
            sopts.clipName = "walk_forward";
            const fs::path subOut = work / ("filtered_" + subOp + ".glb");
            const json srep = filterAnimationClipGLB(baseMotionGlb.string(), subOut.string(), sopts);
            requireTrue(srep.value("ok", false), "clip-filter " + subOp + " failed");
        }
    }

    // -------------------------------------------------------------------------
    // 3. Card 3: `layers` (NLA) — Upper-body sword slash layered on walk (< 10 mm foot slip!)
    // -------------------------------------------------------------------------
    const fs::path layeredGlb = work / "human_layered.glb";
    {
        NlaLayerOptions lopts;
        lopts.baseClip = "walk_forward";
        lopts.addClip = "sword_attack";
        lopts.outputClipName = "walk_sword_attack";
        lopts.mask = "upper_body";
        lopts.mode = "replace";
        lopts.blendInSeconds = 0.12;
        lopts.blendOutSeconds = 0.12;
        lopts.pictureDir = (work / "pics_layers").string();
        const json lrep = blendNlaClipLayersGLB(baseMotionGlb.string(), layeredGlb.string(), lopts);
        requireTrue(lrep.value("ok", false), "layers failed: " + lrep.dump());
        requireTrue(lrep.value("foot_slip_after_mm", 999.0) < 10.0,
                    "layered clip foot slip >= 10 mm: " + lrep.dump());
        requireTrue(fs::exists(work / "pics_layers" / "layers-after.png"), "layers picture missing");
    }

    // -------------------------------------------------------------------------
    // 4. Card 4: `mirror-clip` + `pose-library`
    // -------------------------------------------------------------------------
    {
        MirrorClipOptions mopts;
        mopts.clipName = "walk_sword_attack";
        mopts.outputClipName = "walk_sword_attack_mirrored";
        mopts.pictureDir = (work / "pics_mirror").string();
        const fs::path mirrorGlb = work / "human_mirrored.glb";
        const json mrep = mirrorAnimationClipGLB(layeredGlb.string(), mirrorGlb.string(), mopts);
        requireTrue(mrep.value("ok", false), "mirror-clip failed: " + mrep.dump());
        requireTrue(mrep.value("passed_motion_check", false), "mirrored clip failed motion-check: " + mrep.dump());

        // Double-check directly via `auditGLBMotion` (`motion-check`)!
        const json mc = auditGLBMotion(mirrorGlb.string(), "walk_sword_attack_mirrored", 120.0);
        requireTrue(mc.value("valid", false), "auditGLBMotion rejected mirrored clip: " + mc.dump());

        // Pose library: save -> list -> apply -> blend + export `animate` PoseKey JSON
        const fs::path libPath = work / "poses.json";
        const fs::path keyPath = work / "slash_apex_key.json";
        PoseLibraryOptions psave;
        psave.op = "save";
        psave.libraryPath = libPath.string();
        psave.poseName = "slash_apex";
        psave.clipName = "walk_sword_attack";
        psave.timeSeconds = 0.55;
        psave.exportPoseKeyPath = keyPath.string();
        const json srep = managePoseLibraryGLB(layeredGlb.string(), (work / "pose_saved.glb").string(), psave);
        requireTrue(srep.value("ok", false), "pose-library save failed");
        requireTrue(fs::exists(libPath) && fs::exists(keyPath), "pose-library files missing");

        AnimateOptions aopts;
        const auto loadedKeys = loadPoseKeys(keyPath.string(), aopts);
        requireTrue(!loadedKeys.empty(), "exported PoseKey JSON could not be read by loadPoseKeys");

        PoseLibraryOptions plist;
        plist.op = "list";
        plist.libraryPath = libPath.string();
        const json lrep = managePoseLibraryGLB(layeredGlb.string(), "", plist);
        requireTrue(lrep.value("pose_count", size_t(0)) == 1, "pose-library list count mismatch");

        PoseLibraryOptions pblend;
        pblend.op = "blend";
        pblend.libraryPath = libPath.string();
        pblend.poseName = "slash_apex";
        pblend.clipName = "walk_forward";
        pblend.weight = 0.5;
        pblend.mask = "upper_body";
        pblend.mirrored = true;
        pblend.pictureDir = (work / "pics_pose").string();
        const json brep = managePoseLibraryGLB(baseMotionGlb.string(), (work / "pose_blended.glb").string(), pblend);
        requireTrue(brep.value("ok", false), "pose-library blend failed: " + brep.dump());
    }

    // -------------------------------------------------------------------------
    // 5. Card 5: `xpbd` — Graph-colored XPBD cloth over walk clip (0 body penetrations!)
    // -------------------------------------------------------------------------
    const fs::path xpbdGlb = work / "human_xpbd.glb";
    {
        XpbdClothOptions xopts;
        xopts.clipName = "walk_forward";
        xopts.clothMeshes = {"skirt_front"};
        xopts.vertexCacheDir = (work / "xpbd_cache").string();
        xopts.videoPath = (work / "xpbd_walk.mp4").string();
        xopts.pictureDir = (work / "pics_xpbd").string();
        const json xrep = simulateXpbdClothClipGLB(skirtMotionGlb.string(), xpbdGlb.string(), xopts);
        requireTrue(xrep.value("ok", false), "xpbd failed: " + xrep.dump());
        requireTrue(xrep.value("body_penetrations", size_t(99)) == 0,
                    "xpbd left body penetrations: " + xrep.dump());
        requireTrue(xrep.value("max_hem_swing_mm", 0.0) > 2.0,
                    "xpbd skirt did not swing: " + xrep.dump());
        requireTrue(xrep.value("shell_drift_mm", 99.0) == 0.0, "xpbd drifted dorsal shell");
#if defined(__APPLE__) || defined(_WIN32) // MP4: AVFoundation on macOS, Media Foundation on Windows
        requireTrue(fs::exists(xopts.videoPath) && fs::file_size(xopts.videoPath) > 1000,
                    "xpbd walk MP4 video missing or empty");
#endif
        requireTrue(fs::exists(work / "pics_xpbd" / "xpbd-strip.png"), "xpbd strip picture missing");
    }

    // -------------------------------------------------------------------------
    // 6. Card 6: `hair` — Guide strands, clumped children, Cosserat rod relaxation & cards
    // -------------------------------------------------------------------------
    {
        HairRodsOptions hopts;
        hopts.attachBone = "Head";
        hopts.guideCount = 14;
        hopts.childrenPerGuide = 3;
        hopts.segments = 6;
        hopts.lengthM = 0.20;
        hopts.strandsOutPath = (work / "hair.strands.json").string();
        hopts.pictureDir = (work / "pics_hair").string();
        const fs::path hairGlb = work / "human_hair.glb";
        const json hrep = buildAndSimulateHairGLB(baseMotionGlb.string(), hairGlb.string(), hopts);
        requireTrue(hrep.value("ok", false), "hair failed: " + hrep.dump());
        requireTrue(hrep.value("head_penetrations", size_t(99)) == 0,
                    "hair penetrated head collider: " + hrep.dump());
        requireTrue(hrep.value("total_strands", size_t(0)) == 14 * 4, "hair total_strands mismatch");
        requireTrue(fs::exists(hopts.strandsOutPath), "hair .strands.json missing");
        requireTrue(fs::exists(work / "pics_hair" / "hair-after.png"), "hair review picture missing");
    }

    // -------------------------------------------------------------------------
    // 7. Card 7: `bake-sim` — Bone keyframes + VAT + content-hash cache hit
    // -------------------------------------------------------------------------
    {
        BakeSimOptions bopts;
        bopts.mode = "bones";
        bopts.clipName = "walk_forward";
        bopts.fps = 30.0;
        bopts.cacheDir = (work / "sim_cache").string();
        bopts.pictureDir = (work / "pics_bake_sim").string();
        const fs::path bakedBonesGlb = work / "baked_bones.glb";
        const json b1 = bakeSimulationToKeysOrVatGLB(xpbdGlb.string(), bakedBonesGlb.string(), bopts);
        requireTrue(b1.value("ok", false), "bake-sim bones first run failed: " + b1.dump());
        requireTrue(b1.value("cache_hit", true) == false, "first bake-sim run should not be cache_hit");

        const fs::path bakedBonesGlb2 = work / "baked_bones_2.glb";
        const json b2 = bakeSimulationToKeysOrVatGLB(xpbdGlb.string(), bakedBonesGlb2.string(), bopts);
        requireTrue(b2.value("ok", false) && b2.value("cache_hit", false) == true,
                    "second bake-sim run did not hit content cache: " + b2.dump());

        BakeSimOptions vopts;
        vopts.mode = "vat";
        vopts.clipName = "walk_forward";
        vopts.fps = 30.0;
        vopts.maxTriangles = 3000;
        const fs::path vatDir = work / "vat_out";
        const json vrep = bakeSimulationToKeysOrVatGLB(baseMotionGlb.string(), vatDir.string(), vopts);
        requireTrue(vrep.value("ok", false), "bake-sim vat failed: " + vrep.dump());
        requireTrue(fs::exists(vatDir / "vat_out.crowd.json"), "bake-sim vat missing vat_out.crowd.json");
    }

    // -------------------------------------------------------------------------
    // 8. Session verbs, CLI exit-code-2 gate, and `.forge` recipe + `require` checks
    // -------------------------------------------------------------------------
    {
        // Session verb check
        const auto sres = blenderSessionCommand({
            {"cmd", "mirror_clip"},
            {"in", baseMotionGlb.string()},
            {"out", (work / "session_mirror.glb").string()},
            {"clip", "walk_forward"},
        });
        requireTrue(sres.has_value() && sres->value("ok", false), "session mirror_clip failed");

        // CLI exit-code-2 gate check (must keep existing target file intact!)
        const fs::path guardedOut = work / "guarded_out.glb";
        fs::copy_file(baseMotionGlb, guardedOut, fs::copy_options::overwrite_existing);
        const auto sizeBefore = fs::file_size(guardedOut);
        const int badRc = runCli({
            "forge-ultimate", "layers",
            baseMotionGlb.string(), guardedOut.string(),
            "--base", "walk_forward",
            "--add", "sword_attack",
            "--max-slip-mm", "-1.0"
        });
        requireTrue(badRc == 2, "failed CLI gate must exit with code 2, got " + std::to_string(badRc));
        requireTrue(fs::file_size(guardedOut) == sizeBefore, "failed CLI gate overwrote pre-existing output");

        // `.forge` recipe + all 4 Phase 4 `require` checks
        const fs::path recipePath = work / "phase4_pipeline.forge";
        {
            std::ofstream rf(recipePath);
            rf << "asset phase4_character {\n"
               << "  let body_rig = rig_template(\"" << rawHumanGlb.generic_string() << "\", archetype: \"human\")\n"
               << "  let walk = gait(body_rig, style: \"walk\", speed: 1.3, duration: 1.0s)\n"
               << "  let trot = gait(body_rig, style: \"trot\", speed: 2.0, duration: 1.0s)\n"
               << "  let curved = clip_curves(walk, degrees: 0.8deg, pos_tol: 2mm, hold_at: 0.3s, hold_duration: 0.08s)\n"
               << "  let smooth_walk = clip_filter(curved, mode: \"butterworth\", group: \"arms\", cutoff_hz: 6.0)\n"
               << "  let blended = nla_layer(smooth_walk, target: trot, mask: \"upper_body\", blend: 0.1s)\n"
               << "  let mirrored = mirror_clip(blended)\n"
               << "  let posed = pose_library(mirrored, mode: \"save\", name: \"stride\")\n"
               << "  let haired = hair_strands(posed, joint: \"Head\", count: 10, children: 2, height: 18cm, width: 8mm)\n"
               << "  let sim_skirt = xpbd_cloth(\"" << skirtMotionGlb.generic_string() << "\", clip: \"walk_forward\", cloth_mesh: \"skirt_front\", margin: 7.5mm)\n"
               << "  let baked = bake_sim(mirrored, mode: \"bones\", fps: 30)\n"
               << "  require foot_slip(blended) <= 15mm\n"
               << "  require clip_pop_deg(smooth_walk) <= 45deg\n"
               << "  require cloth_penetrations(sim_skirt) <= 0\n"
               << "  require cloth_penetrations(haired) <= 0\n"
               << "  require sim_decode_error(baked) <= 10mm\n"
               << "  show sim_skirt\n"
               << "}\n";
        }
        const auto built = buildRecipe(recipePath.string(), (work / ".forge-cache").string());
        requireTrue(built.report.value("spatial_pass", false),
                    "Phase 4 .forge recipe assertions failed: " + built.report.dump(2));
    }

    std::cout << "PASS: blender_phase4_contract (all 7 motion/sim cards + CLI/session/recipe gates)\n";
    return 0;
}
