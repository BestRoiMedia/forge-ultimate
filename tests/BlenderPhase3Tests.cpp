#include "forge/CharacterPackage.hpp"
#include "forge/Core.hpp"
#include "forge/GLB.hpp"
#include "forge/Language.hpp"
#include "forge/Recipe.hpp"
#include "forge/Rigging.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/HeatWeightsOps.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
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
            {"id": "hips", "pos": [0.0, 0.92, 0.0], "radius": 0.13},
            {"id": "chest", "pos": [0.0, 1.34, 0.0], "radius": 0.15},
            {"id": "neck", "pos": [0.0, 1.50, 0.0], "radius": 0.065},
            {"id": "head", "pos": [0.0, 1.72, 0.02], "radius": 0.105},
            {"id": "l_sh", "pos": [0.19, 1.40, 0.0], "radius": 0.075},
            {"id": "l_el", "pos": [0.44, 1.40, -0.01], "radius": 0.058},
            {"id": "l_wr", "pos": [0.68, 1.40, 0.0], "radius": 0.048},
            {"id": "l_hand", "pos": [0.80, 1.40, 0.01], "radius": 0.042},
            {"id": "r_sh", "pos": [-0.19, 1.40, 0.0], "radius": 0.075},
            {"id": "r_el", "pos": [-0.44, 1.40, -0.01], "radius": 0.058},
            {"id": "r_wr", "pos": [-0.68, 1.40, 0.0], "radius": 0.048},
            {"id": "r_hand", "pos": [-0.80, 1.40, 0.01], "radius": 0.042},
            {"id": "l_hip", "pos": [0.10, 0.88, 0.0], "radius": 0.088},
            {"id": "l_kn", "pos": [0.10, 0.48, 0.02], "radius": 0.068},
            {"id": "l_an", "pos": [0.10, 0.08, 0.0], "radius": 0.055},
            {"id": "l_toe", "pos": [0.10, 0.04, 0.14], "radius": 0.048},
            {"id": "r_hip", "pos": [-0.10, 0.88, 0.0], "radius": 0.088},
            {"id": "r_kn", "pos": [-0.10, 0.48, 0.02], "radius": 0.068},
            {"id": "r_an", "pos": [-0.10, 0.08, 0.0], "radius": 0.055},
            {"id": "r_toe", "pos": [-0.10, 0.04, 0.14], "radius": 0.048}
        ],
        "edges": [
            ["hips", "chest"], ["chest", "neck"], ["neck", "head"],
            ["chest", "l_sh"], ["l_sh", "l_el"], ["l_el", "l_wr"], ["l_wr", "l_hand"],
            ["chest", "r_sh"], ["r_sh", "r_el"], ["r_el", "r_wr"], ["r_wr", "r_hand"],
            ["hips", "l_hip"], ["l_hip", "l_kn"], ["l_kn", "l_an"], ["l_an", "l_toe"],
            ["hips", "r_hip"], ["r_hip", "r_kn"], ["r_kn", "r_an"], ["r_an", "r_toe"]
        ]
    })");
}

json quadrupedSkinSpec() {
    return json::parse(R"({
        "nodes": [
            {"id": "pelvis", "pos": [0.0, 0.72, -0.36], "radius": 0.16},
            {"id": "belly", "pos": [0.0, 0.72, 0.0], "radius": 0.18},
            {"id": "chest", "pos": [0.0, 0.76, 0.36], "radius": 0.17},
            {"id": "neck", "pos": [0.0, 0.96, 0.52], "radius": 0.10},
            {"id": "head", "pos": [0.0, 1.04, 0.72], "radius": 0.11},
            {"id": "snout", "pos": [0.0, 0.96, 0.90], "radius": 0.065},
            {"id": "l_ear", "pos": [0.08, 1.24, 0.68], "radius": 0.035},
            {"id": "r_ear", "pos": [-0.08, 1.24, 0.68], "radius": 0.035},
            {"id": "tail1", "pos": [0.0, 0.70, -0.56], "radius": 0.045},
            {"id": "tail2", "pos": [0.0, 0.52, -0.68], "radius": 0.030},
            {"id": "fl_sh", "pos": [0.13, 0.66, 0.34], "radius": 0.075},
            {"id": "fl_kn", "pos": [0.13, 0.36, 0.34], "radius": 0.052},
            {"id": "fl_hf", "pos": [0.13, 0.04, 0.36], "radius": 0.048},
            {"id": "fr_sh", "pos": [-0.13, 0.66, 0.34], "radius": 0.075},
            {"id": "fr_kn", "pos": [-0.13, 0.36, 0.34], "radius": 0.052},
            {"id": "fr_hf", "pos": [-0.13, 0.04, 0.36], "radius": 0.048},
            {"id": "bl_hp", "pos": [0.13, 0.66, -0.34], "radius": 0.082},
            {"id": "bl_hk", "pos": [0.13, 0.36, -0.36], "radius": 0.055},
            {"id": "bl_hf", "pos": [0.13, 0.04, -0.34], "radius": 0.048},
            {"id": "br_hp", "pos": [-0.13, 0.66, -0.34], "radius": 0.082},
            {"id": "br_hk", "pos": [-0.13, 0.36, -0.36], "radius": 0.055},
            {"id": "br_hf", "pos": [-0.13, 0.04, -0.34], "radius": 0.048}
        ],
        "edges": [
            ["pelvis", "belly"], ["belly", "chest"], ["chest", "neck"], ["neck", "head"], ["head", "snout"],
            ["head", "l_ear"], ["head", "r_ear"],
            ["pelvis", "tail1"], ["tail1", "tail2"],
            ["chest", "fl_sh"], ["fl_sh", "fl_kn"], ["fl_kn", "fl_hf"],
            ["chest", "fr_sh"], ["fr_sh", "fr_kn"], ["fr_kn", "fr_hf"],
            ["pelvis", "bl_hp"], ["bl_hp", "bl_hk"], ["bl_hk", "bl_hf"],
            ["pelvis", "br_hp"], ["br_hp", "br_hk"], ["br_hk", "br_hf"]
        ]
    })");
}

json birdSkinSpec() {
    return json::parse(R"({
        "nodes": [
            {"id": "pelvis", "pos": [0.0, 0.42, -0.10], "radius": 0.10},
            {"id": "chest", "pos": [0.0, 0.52, 0.10], "radius": 0.12},
            {"id": "head", "pos": [0.0, 0.68, 0.24], "radius": 0.075},
            {"id": "tail", "pos": [0.0, 0.38, -0.30], "radius": 0.05},
            {"id": "lw1", "pos": [0.22, 0.54, 0.08], "radius": 0.045},
            {"id": "lw2", "pos": [0.48, 0.56, 0.04], "radius": 0.035},
            {"id": "lw3", "pos": [0.72, 0.55, 0.0], "radius": 0.025},
            {"id": "rw1", "pos": [-0.22, 0.54, 0.08], "radius": 0.045},
            {"id": "rw2", "pos": [-0.48, 0.56, 0.04], "radius": 0.035},
            {"id": "rw3", "pos": [-0.72, 0.55, 0.0], "radius": 0.025},
            {"id": "ll1", "pos": [0.07, 0.24, -0.02], "radius": 0.035},
            {"id": "ll2", "pos": [0.07, 0.03, 0.02], "radius": 0.028},
            {"id": "rl1", "pos": [-0.07, 0.24, -0.02], "radius": 0.035},
            {"id": "rl2", "pos": [-0.07, 0.03, 0.02], "radius": 0.028}
        ],
        "edges": [
            ["pelvis", "chest"], ["chest", "head"], ["pelvis", "tail"],
            ["chest", "lw1"], ["lw1", "lw2"], ["lw2", "lw3"],
            ["chest", "rw1"], ["rw1", "rw2"], ["rw2", "rw3"],
            ["pelvis", "ll1"], ["ll1", "ll2"],
            ["pelvis", "rl1"], ["rl1", "rl2"]
        ]
    })");
}

int runCliVec(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    const auto rc = blenderCliCommand(int(argv.size()), argv.data());
    requireTrue(rc.has_value(), "CLI command not recognized: " + (args.size() > 1 ? args[1] : ""));
    return *rc;
}

} // namespace

int main(int argc, char** argv) {
    ensureBlenderRecipeHooksRegistered();
    const fs::path workDir = argc > 1 ? fs::path(argv[1]) : (fs::temp_directory_path() / "forge_blender_phase3_tests");
    fs::remove_all(workDir);
    fs::create_directories(workDir);

    // Build synthetic humanoid, quadruped, and bird base meshes
    const fs::path humUnrigged = workDir / "human_unrigged.glb";
    const fs::path quadUnrigged = workDir / "quad_unrigged.glb";
    const fs::path birdUnrigged = workDir / "bird_unrigged.glb";
    {
        SkinMeshOptions sopts;
        sopts.subdivideLevels = 2;
        sopts.radialSegments = 8;
        sopts.autoRig = false;
        buildSkinMesh(humanoidSkinSpec(), humUnrigged.string(), sopts);
        buildSkinMesh(quadrupedSkinSpec(), quadUnrigged.string(), sopts);
        buildSkinMesh(birdSkinSpec(), birdUnrigged.string(), sopts);
    }

    // -------------------------------------------------------------------------
    // 1. Card 5: `rig-template` (`human`, `quadruped`, `bird`)
    // -------------------------------------------------------------------------
    const fs::path humRigged = workDir / "human_template.glb";
    {
        RigTemplateOptions ropts;
        ropts.archetype = "human";
        ropts.includeFingers = true;
        ropts.includeTwistBones = true;
        ropts.includeJaw = true;
        ropts.useHeatWeights = true;
        ropts.pictureDir = (workDir / "pics_human_template").string();
        const json rep = buildTemplateRigGLB(humUnrigged.string(), humRigged.string(), ropts);
        requireTrue(rep.value("ok", false), "rig-template human ok");
        requireTrue(rep.value("has_jaw", false), "rig-template human must include Jaw bone");
        requireTrue(rep.value("has_twist_bones", false), "rig-template human must include twist bones");
        requireTrue(rep.value("has_oblique_thumb", false), "rig-template human must include oblique thumb");
        requireTrue(rep.value("unweighted_vertices", size_t(99)) == 0, "rig-template human 0 unweighted");
        requireTrue(fs::exists(workDir / "pics_human_template" / "rig-template-human-walk.png") &&
                        fs::exists(workDir / "pics_human_template" / "rig-template-human-rest.png"),
                    "rig-template human pictures written");

        const RiggedModel rm = loadRiggedGLB(humRigged.string());
        std::set<std::string> jnames;
        for (const auto& j : rm.joints) jnames.insert(j.name);
        requireTrue(jnames.contains("Jaw"), "loaded human rig contains Jaw");
        requireTrue(jnames.contains("SpineTwist"), "loaded human rig contains SpineTwist");
        requireTrue(jnames.contains("LeftForeArmTwist") && jnames.contains("RightForeArmTwist"),
                    "loaded human rig contains ForeArmTwist bones");
        requireTrue(jnames.contains("LeftThumb1") && jnames.contains("RightThumb1"),
                    "loaded human rig contains oblique Thumb1 bones");
        requireTrue(!rm.constraintsJSON.empty(), "loaded human rig carries default twist-share constraints");
    }

    const fs::path quadRigged = workDir / "quad_template.glb";
    {
        RigTemplateOptions ropts;
        ropts.archetype = "quadruped";
        ropts.pictureDir = (workDir / "pics_quad_template").string();
        const json rep = buildTemplateRigGLB(quadUnrigged.string(), quadRigged.string(), ropts);
        requireTrue(rep.value("ok", false), "rig-template quadruped ok");
        requireTrue(rep.value("joint_count", 0) >= 24, "quadruped template joint count >= 24");
        requireTrue(rep.value("unweighted_vertices", size_t(99)) == 0, "quadruped 0 unweighted");
        requireTrue(fs::exists(workDir / "pics_quad_template" / "rig-template-quadruped-walk.png"),
                    "quadruped walk picture written");
    }

    const fs::path birdRigged = workDir / "bird_template.glb";
    {
        RigTemplateOptions ropts;
        ropts.archetype = "bird";
        const json rep = buildTemplateRigGLB(birdUnrigged.string(), birdRigged.string(), ropts);
        requireTrue(rep.value("ok", false), "rig-template bird ok");
        requireTrue(rep.value("joint_count", 0) >= 18, "bird template joint count >= 18");
        requireTrue(rep.value("unweighted_vertices", size_t(99)) == 0, "bird 0 unweighted");
    }

    // -------------------------------------------------------------------------
    // 2. Card 1: `weights --heat` (Bone-Heat Solver + Stretch Reduction)
    // -------------------------------------------------------------------------
    const fs::path stepWeightedGlb = workDir / "human_harsh_weights.glb";
    {
        // Create harsh nearest-joint 1-bone rigid weights so joint bends stretch sharply
        ForgeScene sc = ForgeScene::loadGLB(humRigged.string());
        RiggedModel rm = loadRiggedGLB(humRigged.string());
        auto& body = sc.layers[0].mesh;
        for (size_t vi = 0; vi < body.positions.size(); ++vi) {
            const Vec3 p = body.positions[vi];
            double bestD = 1e30;
            uint16_t bestJ = 0;
            for (size_t j = 0; j < rm.joints.size(); ++j) {
                const Vec3 jp = rm.joints[j].restWorldPos;
                const double d = std::sqrt((p.x - jp.x) * (p.x - jp.x) +
                                           (p.y - jp.y) * (p.y - jp.y) +
                                           (p.z - jp.z) * (p.z - jp.z));
                if (d < bestD) {
                    bestD = d;
                    bestJ = uint16_t(j);
                }
            }
            body.skinJoints[vi] = {bestJ, 0, 0, 0};
            body.skinWeights[vi] = {1.0f, 0.0f, 0.0f, 0.0f};
        }
        body.modified = true;
        sc.saveGLB(stepWeightedGlb.string());
    }
    const fs::path heatOutGlb = workDir / "human_heat.glb";
    {
        BoneHeatOptions hopts;
        hopts.mirrorX = true;
        hopts.forceHeat = false;
        hopts.pictureDir = (workDir / "pics_heat").string();
        const json rep = computeBoneHeatWeightsGLB(stepWeightedGlb.string(), heatOutGlb.string(), hopts);
        requireTrue(rep.value("ok", false), "weights --heat ok");
        requireTrue(rep.value("unweighted_vertices", size_t(99)) == 0, "heat 0 unweighted vertices");
        requireTrue(rep.value("parting_seam_leaks", size_t(99)) == 0, "heat 0 parting seam leaks");
        requireTrue(rep.value("max_weight_sum_error", 1.0) < 1e-4, "heat normalized weights");
        requireTrue(rep.value("stretch_99th_after", 99.0) < rep.value("stretch_99th_before", 0.0),
                    "weights --heat lowered 99th-percentile stretch on harsh rig");
        requireTrue(fs::exists(workDir / "pics_heat" / "weights-heat-after.png"),
                    "weights --heat review picture written");
    }

    // -------------------------------------------------------------------------
    // 3. Card 2: `weights` Ops (`normalize`, `limit`, `clean`, `smooth`, `mirror`, `proximity`, `gradient`)
    // -------------------------------------------------------------------------
    {
        const fs::path limitGlb = workDir / "w_limit.glb";
        WeightEditOptions lopts;
        lopts.op = "limit";
        lopts.maxInfluences = 2;
        const json rLimit = applyWeightEditOpGLB(heatOutGlb.string(), limitGlb.string(), lopts);
        requireTrue(rLimit.value("ok", false), "weights limit ok");
        requireTrue(rLimit.value("max_influences_per_vertex", 99) <= 2, "limit capped to <= 2 influences");

        const fs::path cleanGlb = workDir / "w_clean.glb";
        WeightEditOptions copts;
        copts.op = "clean";
        copts.threshold = 0.05;
        const json rClean = applyWeightEditOpGLB(heatOutGlb.string(), cleanGlb.string(), copts);
        requireTrue(rClean.value("ok", false), "weights clean ok");
        requireTrue(rClean.value("max_weight_sum_error", 1.0) < 1e-5, "weights clean renormalized");

        const fs::path smoothGlb = workDir / "w_smooth.glb";
        WeightEditOptions sopts;
        sopts.op = "smooth";
        sopts.rings = 3;
        sopts.strength = 0.65;
        const json rSmooth = applyWeightEditOpGLB(stepWeightedGlb.string(), smoothGlb.string(), sopts);
        requireTrue(rSmooth.value("ok", false), "weights smooth ok");
        requireTrue(rSmooth.value("affected_vertices", size_t(0)) > 10, "weights smooth affected vertices");
        requireTrue(rSmooth.value("stretch_99th_after", 99.0) < rSmooth.value("stretch_99th_before", 0.0),
                    "weights smooth reduced stretch on harsh rig");

        const fs::path mirrorGlb = workDir / "w_mirror.glb";
        WeightEditOptions mopts;
        mopts.op = "mirror";
        const json rMirror = applyWeightEditOpGLB(smoothGlb.string(), mirrorGlb.string(), mopts);
        requireTrue(rMirror.value("ok", false), "weights mirror ok");
        requireTrue(rMirror.value("affected_vertices", size_t(0)) > 0, "weights mirror mirrored -X vertices");

        const fs::path normGlb = workDir / "w_norm.glb";
        WeightEditOptions nopts;
        nopts.op = "normalize";
        const json rNorm = applyWeightEditOpGLB(mirrorGlb.string(), normGlb.string(), nopts);
        requireTrue(rNorm.value("ok", false) && rNorm.value("max_weight_sum_error", 1.0) < 1e-5,
                    "weights normalize ok");

        // `proximity` against an external box mesh near the chest
        const fs::path proxTargetGlb = workDir / "prox_target.glb";
        writeMeshGLB(box({0.25, 0.25, 0.25}), proxTargetGlb.string(), true);
        const fs::path proxGlb = workDir / "w_prox.glb";
        WeightEditOptions popts;
        popts.op = "proximity";
        popts.jointName = "Hips";
        popts.targetGlb = proxTargetGlb.string();
        popts.minDistMm = 5.0;
        popts.maxDistMm = 1200.0;
        popts.strength = 0.5;
        const json rProx = applyWeightEditOpGLB(normGlb.string(), proxGlb.string(), popts);
        requireTrue(rProx.value("ok", false) && rProx.value("affected_vertices", size_t(0)) > 0,
                    "weights proximity ok");

        // `gradient` along Y
        const fs::path gradGlb = workDir / "w_grad.glb";
        WeightEditOptions gopts;
        gopts.op = "gradient";
        gopts.jointName = "Spine1";
        gopts.axis = "y";
        gopts.fromM = 0.8;
        gopts.toM = 1.5;
        gopts.strength = 0.35;
        const json rGrad = applyWeightEditOpGLB(normGlb.string(), gradGlb.string(), gopts);
        requireTrue(rGrad.value("ok", false) && rGrad.value("affected_vertices", size_t(0)) > 0,
                    "weights gradient ok");
    }

    // -------------------------------------------------------------------------
    // 4. Card 3: `constraints` (8 Constraint Families + DLS IK + Engine Export)
    // -------------------------------------------------------------------------
    const fs::path constrainedGlb = workDir / "human_constrained.glb";
    {
        RigConstraintsOptions copts;
        copts.bakeToKeys = true;
        copts.pictureDir = (workDir / "pics_constraints").string();
        copts.constraints = json::array({
            {{"type", "damped_track"}, {"bone", "Head"}, {"target_pos", {0.25, 1.72, 1.20}}, {"track_axis", "+Z"}, {"influence", 0.85}},
            {{"type", "limit_rotation"}, {"bone", "Neck"}, {"min_deg", {-25.0, -35.0, -20.0}}, {"max_deg", {25.0, 35.0, 20.0}}, {"influence", 1.0}},
            {{"type", "copy_rotation"}, {"bone", "LeftForeArmTwist"}, {"target", "LeftHand"}, {"axes", "y"}, {"influence", 0.5}},
            {{"type", "ik"}, {"bone", "LeftHand"}, {"chain_length", 2}, {"target_pos", {0.52, 1.44, 0.22}}, {"pole_pos", {0.42, 1.25, -0.35}}, {"influence", 1.0}},
            {{"type", "transform_remap"}, {"bone", "Jaw"}, {"target", "Head"}, {"from_axis", "x"}, {"to_axis", "x"}, {"scale", 0.25}, {"influence", 1.0}},
            {{"type", "spline_ik"}, {"bone", "Spine2"}, {"chain_length", 3}, {"control_points", {{0.0, 0.92, 0.0}, {0.0, 1.15, 0.02}, {0.0, 1.38, 0.01}}}, {"influence", 0.5}},
        });
        const json rep = applyRigConstraintsGLB(heatOutGlb.string(), constrainedGlb.string(), copts);
        requireTrue(rep.value("ok", false), "constraints solver ok");
        requireTrue(rep.value("constraints_count", size_t(0)) >= 6, "constraints count >= 6");
        requireTrue(rep.value("max_error_mm", 999.0) < 5.0,
                    "DLS IK + constraints max error < 5mm (got " + std::to_string(rep.value("max_error_mm", -1.0)) + ")");
        requireTrue(fs::exists(workDir / "pics_constraints" / "constraints-after.png"),
                    "constraints picture written");

        // Verify round-trip through `loadRiggedGLB` -> `packCharacter` -> `manifest["constraints"]`
        const RiggedModel loaded = loadRiggedGLB(constrainedGlb.string());
        requireTrue(!loaded.constraintsJSON.empty(), "loadRiggedGLB preserved constraintsJSON");
        GaitOptions gopts;
        gopts.durationSeconds = 0.6;
        const auto gaitRes = synthesizeProceduralGait(loaded, gopts);
        const CharacterPackage pkg = packCharacter(loaded, {{"walk", &gaitRes.clip, &loaded}});
        requireTrue(pkg.manifest.contains("constraints") && pkg.manifest["constraints"].is_array(),
                    "CharacterPackage manifest contains constraints array");
        requireTrue(pkg.manifest["constraints"].size() >= 6,
                    "CharacterPackage manifest preserved all constraints");
    }

    // -------------------------------------------------------------------------
    // 5. Card 4: `corrective-shapes` (PSD Blendshapes + Volume Preservation)
    // -------------------------------------------------------------------------
    const fs::path psdGlb = workDir / "human_psd.glb";
    {
        CorrectiveShapesOptions popts;
        popts.bendAngleDeg = 75.0;
        popts.deltaThresholdMm = 0.3;
        popts.deltaMushIterations = 14;
        popts.pictureDir = (workDir / "pics_psd").string();
        const json rep = buildCorrectiveShapesGLB(heatOutGlb.string(), psdGlb.string(), popts);
        requireTrue(rep.value("ok", false), "corrective-shapes ok");
        requireTrue(rep.value("shapes_built", size_t(0)) >= 4, "corrective-shapes built >= 4 PSD targets");
        requireTrue(rep.value("mean_volume_loss_after_pct", 99.0) < rep.value("mean_volume_loss_before_pct", 0.0),
                    "corrective-shapes reduced joint bend volume loss");
        requireTrue(fs::exists(workDir / "pics_psd" / "corrective-shapes-after.png"),
                    "corrective-shapes picture written");

        const RiggedModel rm = loadRiggedGLB(psdGlb.string());
        requireTrue(rm.morphTargets.size() >= 4, "loadRiggedGLB loaded PSD morph targets");
    }

    // -------------------------------------------------------------------------
    // 6. Card 6: `skeleton` Edits (`roll`, `subdivide`, `align`, `symmetrize`, `rename_sides`)
    // -------------------------------------------------------------------------
    {
        const fs::path rollGlb = workDir / "sk_roll.glb";
        SkeletonEditOptions ropts;
        ropts.op = "roll";
        ropts.bendAxis = "x";
        const json rRoll = editSkeletonGLB(heatOutGlb.string(), rollGlb.string(), ropts);
        requireTrue(rRoll.value("ok", false) && rRoll.value("unweighted_vertices", size_t(99)) == 0,
                    "skeleton roll ok");

        const fs::path subGlb = workDir / "sk_subdivide.glb";
        SkeletonEditOptions sopts;
        sopts.op = "subdivide";
        sopts.boneName = "LeftArm";
        sopts.cuts = 1;
        const json rSub = editSkeletonGLB(rollGlb.string(), subGlb.string(), sopts);
        requireTrue(rSub.value("ok", false), "skeleton subdivide ok");
        requireTrue(rSub.value("joints_after", size_t(0)) == rSub.value("joints_before", size_t(0)) + 1,
                    "skeleton subdivide added 1 joint");
        requireTrue(rSub.value("unweighted_vertices", size_t(99)) == 0,
                    "skeleton subdivide partitioned weights with 0 unweighted");

        const fs::path symGlb = workDir / "sk_symmetrize.glb";
        SkeletonEditOptions symOpts;
        symOpts.op = "symmetrize";
        const json rSym = editSkeletonGLB(subGlb.string(), symGlb.string(), symOpts);
        requireTrue(rSym.value("ok", false), "skeleton symmetrize ok");
        requireTrue(rSym.value("joints_after", size_t(0)) >= rSub.value("joints_after", size_t(0)) + 1,
                    "skeleton symmetrize mirrored LeftArm_sub1 -> RightArm_sub1");

        const fs::path renGlb = workDir / "sk_rename.glb";
        SkeletonEditOptions renOpts;
        renOpts.op = "rename_sides";
        const json rRen = editSkeletonGLB(symGlb.string(), renGlb.string(), renOpts);
        requireTrue(rRen.value("ok", false), "skeleton rename_sides ok");
    }

    // -------------------------------------------------------------------------
    // 7. `.forge` Recipe Ops + `require` Gates + `character_package` Constraints
    // -------------------------------------------------------------------------
    {
        const fs::path recipePath = workDir / "phase3_pipeline.forge";
        const std::string src = R"(asset phase3_character {
  let tpl = rig_template("quad_unrigged.glb", archetype: "quadruped")
  let hw = heat_weights(tpl, mirror_x: true, rings: 2)
  let sm = weight_edit(hw, mode: "smooth", rings: 2, strength: 0.45)
  let sk = skeleton_edit(sm, mode: "roll", axis: "x")
  let walk = gait(sk, style: "walk", speed: 1.2, duration: 0.8s, time: 0.2s)
  let cst = rig_constraints(walk, constraint_type: "copy_rotation", bone: "Neck1", joint: "Spine2", influence: 0.35)
  let psd = corrective_shapes(cst, degrees: 65deg, iterations: 10)
  let pkg = character_package(cst, name: "quad_hero")
  require unweighted_vertices(hw) <= 0
  require joint_stretch(sm) <= 3.5
  require constraint_error(cst) <= 5mm
  show pkg
  show psd
}
)";
        {
            std::ofstream out(recipePath);
            out << src;
        }
        const RecipeResult built = buildRecipe(recipePath.string(), (workDir / "cache").string());
        requireTrue(built.report.value("spatial_pass", false),
                    ".forge Phase 3 recipe passed all assertions: " + built.report.dump());
        const auto& pkgAsset = built.assets.at("pkg");
        requireTrue(pkgAsset.package != nullptr, "character_package built");
        requireTrue(pkgAsset.package->manifest.contains("constraints") &&
                        !pkgAsset.package->manifest["constraints"].empty(),
                    ".forge character_package manifest includes constraints");
    }

    // -------------------------------------------------------------------------
    // 8. CLI Exit-Code-2 Gate & Session Verbs
    // -------------------------------------------------------------------------
    {
        const fs::path gateProtectedOut = workDir / "gate_protected.glb";
        fs::copy_file(heatOutGlb, gateProtectedOut, fs::copy_options::overwrite_existing);
        const auto sizeBefore = fs::file_size(gateProtectedOut);

        // Deliberately impossible `--max-stretch 0.50` must return exit code 2 and preserve existing output!
        const int rcFail = runCliVec({
            "forge-ultimate", "weights", stepWeightedGlb.string(), gateProtectedOut.string(),
            "--op", "normalize", "--max-stretch", "0.50",
        });
        requireTrue(rcFail == 2, "failed weights gate must return exit code 2");
        requireTrue(fs::file_size(gateProtectedOut) == sizeBefore,
                    "failed weights gate must leave pre-existing output GLB untouched");

        // Passing session command
        const fs::path sessOut = workDir / "sess_weights.glb";
        const auto sessRes = blenderSessionCommand({
            {"cmd", "weights"},
            {"in", stepWeightedGlb.string()},
            {"out", sessOut.string()},
            {"heat", true},
        });
        requireTrue(sessRes.has_value() && sessRes->value("ok", false) && fs::exists(sessOut),
                    "session verb weights --heat succeeded");
    }

    std::cout << "PASS: blender_phase3_contract all checks passed!\n";
    return 0;
}
