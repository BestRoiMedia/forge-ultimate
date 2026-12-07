#include "forge/anatomy/AnatomyCharts.hpp"
#include "forge/anatomy/AnatomyCLI.hpp"
#include "forge/anatomy/AnatomyModel.hpp"
#include "forge/anatomy/AnatomyRegistry.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace forge::anatomy;
namespace fs = std::filesystem;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ANATOMY GATE FAILURE: " + msg);
    }
}

int main() {
    fs::path repoForge = FORGE_SOURCE_DIR;
    fs::path specDir = repoForge / "core/specs/anatomy-v1";

    auto atlas = (specDir / "references.tsv").string();
    auto coverage = runAnatomyCLICommand({"audit-coverage", atlas, "--require-full-body"});
    check(!coverage.at("ok").get<bool>() && !coverage.at("valid").get<bool>(),
          "incomplete full-body coverage must fail the CLI check");
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"audit-coverage", atlas, "--require-full-bdy"},
             {"parse-registry", "unused", "--families"},
             {"run", "unused", "--out", "--cache"},
             {"diff", "one", "two", "--typo"}}) {
        bool rejected = false;
        try {
            runAnatomyCLICommand(args);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "unknown or incomplete anatomy CLI option was accepted");
    }

    const std::string narrow = "FANA_RECIPE 0.1; subject sample { cranial_width 150mm; }";
    auto narrowRec = parseFanaRecipe(narrow);
    auto wideRec = parseFanaRecipe("FANA_RECIPE 0.1; subject sample { cranial_width 170mm; }");
    auto garmentRec = parseFanaRecipe(narrow + " fit_garment robe { ease 14mm; }");
    auto poseRec = parseFanaRecipe(narrow + " pose hand.L { curl 0.4; }");
    check(narrowRec.totalRecipeHash != wideRec.totalRecipeHash &&
              narrowRec.nodeHashes.at("subject") != wideRec.nodeHashes.at("subject"),
          "an edited cranial width must identify a new subject revision");
    check(garmentRec.totalRecipeHash != narrowRec.totalRecipeHash &&
              poseRec.totalRecipeHash != narrowRec.totalRecipeHash &&
              garmentRec.nodeHashes.contains("fit_garment.robe") &&
              poseRec.nodeHashes.contains("pose.hand.L"),
          "garment and joint edits must have addressable scene nodes");
    auto removed = diffAnatomyScenes(garmentRec, {}, narrowRec, {});
    check(removed.at("changed_dag_nodes") == nlohmann::json::array({"fit_garment.robe"}),
          "removing a garment must appear in the anatomy diff");
    check(parseFanaRecipe(narrow + "\n# comment\n measure q cranial_width();").totalRecipeHash ==
              narrowRec.totalRecipeHash,
          "inspection-only edits must keep the scene identity");

    // =========================================================================
    // GATE G0: Registry Grammar, Unique IDs, 206-Bone Blueprint, Unbound Slot
    //          Preservation, Dimensional Type Safety & Rear Coverage Audit!
    // =========================================================================
    auto reg = loadFanaRegistryFile((specDir / "registry.fana").string(),
                                    (specDir / "FAMILIES.tsv").string());
    check(reg.version == "0.1", "expected FANA_REGISTRY version 0.1");
    check(reg.features.size() == 1312, "expected 1312 features in registry.fana");
    check(reg.boneBlueprintCount == 206, "expected 206 standard bone_volume blueprint instances");
    check(reg.unresolvedSlots.size() >= 1312, "expected all UNBOUND slots preserved on parse");
    check(!reg.aliasToCanonicalOwner.empty(), "expected shared spinal/eyelid owner aliases");

    // Parsing unbound registry succeeds, while instantiating without bindings MUST fail!
    auto unboundGate = validateBindingsForInstantiation(reg, {});
    check(!unboundGate.ok && unboundGate.unresolvedMandatory.size() > 500,
          "instantiation without mandatory bindings must fail and list unresolved features");

    // Duplicate feature ID must fail
    bool caughtDup = false;
    try {
        parseFanaRegistry("FANA_REGISTRY 0.1;\n"
                          "feature skin.head.scalp : skin_chart { frame frame.skull; inputs [a.b]; "
                          "tier hero; evidence UNBOUND; }\n"
                          "feature skin.head.scalp : skin_chart { frame frame.skull; inputs [a.b]; "
                          "tier hero; evidence UNBOUND; }\n");
    } catch (const AnatomyError&) {
        caughtDup = true;
    }
    check(caughtDup, "duplicate feature ID in FANA_REGISTRY did not fail");

    // Missing bilateral .R. counterpart must fail
    bool caughtMissingR = false;
    try {
        parseFanaRegistry("FANA_REGISTRY 0.1;\n"
                          "feature eye.L.globe : eye_layer { frame frame.L.eye; inputs "
                          "[measure.eye]; tier hero; evidence UNBOUND; }\n");
    } catch (const AnatomyError&) {
        caughtMissingR = true;
    }
    check(caughtMissingR, "missing bilateral .R. partner did not fail");

    // Dimensional type safety: Length supplied to Angle slot or unitless world literal MUST fail!
    bool caughtUnitMismatch = false;
    try {
        auto len = parseTypedScalar("12cm", {"test", 1, 1});
        (void)len.require(Dimension::Angle, "jaw_open");
    } catch (const AnatomyError&) {
        caughtUnitMismatch = true;
    }
    check(caughtUnitMismatch, "passing Length(cm) to Angle(rad) slot did not fail");

    bool caughtUnitlessLength = false;
    try {
        auto bare = parseTypedScalar("1.75", {"test", 1, 1});
        (void)bare.require(Dimension::Length, "stature");
    } catch (const AnatomyError&) {
        caughtUnitlessLength = true;
    }
    check(caughtUnitlessLength, "unitless literal supplied to Length slot did not fail");

    // Rear Coverage Audit (SPEC.txt G0):
    // 1) 8 anterior/lateral/detail panels alone MUST report rear_missing!
    auto all9Refs = loadReferencesTSVFile((specDir / "references.tsv").string());
    check(all9Refs.size() == 9, "expected 9 rows in references.tsv");
    std::vector<ReferenceViewDecl> only8(all9Refs.begin(), all9Refs.begin() + 8);
    auto cov8 = auditReferenceCoverage(only8);
    check(!cov8.headRearPresent, "8 front/detail panels falsely claimed rear coverage");
    bool hasRearMissingFlag = false;
    for (const auto& m : cov8.missingCoverage) {
        if (m.find("rear_missing") != std::string::npos)
            hasRearMissingFlag = true;
    }
    check(hasRearMissingFlag, "8-panel audit did not report rear_missing");

    // 2) A view named 'back' with a front-facing camera (0, 0, -1) MUST fail coverage!
    auto spoofedRefs = only8;
    ReferenceViewDecl badBack;
    badBack.id = "back";
    badBack.role = "proposed_posterior_design";
    badBack.cameraPositionDir = {0.0, 0.0, -1.0}; // front-facing camera spoofed as 'back'!
    badBack.hasExplicitCamera = true;
    spoofedRefs.push_back(badBack);
    auto covSpoof = auditReferenceCoverage(spoofedRefs);
    check(!covSpoof.valid && !covSpoof.headRearPresent,
          "front-facing camera mislabeled 'back' must fail rear coverage check");

    // 3) Full 9-panel set with true posterior +Z camera passes head rear coverage while marking
    // proposed posterior provenance!
    auto cov9 = auditReferenceCoverage(all9Refs);
    check(cov9.valid && cov9.headRearPresent && cov9.posteriorIsProposedDesign &&
              !cov9.bodyMeasuredOrObserved,
          "9-panel audit failed head rear coverage or failed to distinguish proposed posterior / "
          "unmeasured body");

    // =========================================================================
    // GATE G1: Analytic Primitives, Exact vs Conservative Distance, Clearance
    //          Offset Sign, Negative-Det Mirror Rejection & Seam Continuity!
    // =========================================================================
    // 1) Negative-determinant mirror basis MUST be rejected; reflectFrameBilateralProper keeps det
    // == +1!
    bool caughtNegDet = false;
    try {
        (void)SE3Transform::fromProperBasis({0, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, 0, 1});
    } catch (const AnatomyError&) {
        caughtNegDet = true;
    }
    check(caughtNegDet, "negative-determinant mirror matrix was not rejected");

    SE3Transform leftTest{{0.12, 1.4, -0.05}, Quatd::fromSwingTwist(0.2, -0.3, 0.4)};
    SE3Transform rightReflected = reflectFrameBilateralProper(leftTest);
    auto m3 = rightReflected.rotation.toMatrix3x3();
    double detR = m3[0] * (m3[4] * m3[8] - m3[5] * m3[7]) -
                  m3[1] * (m3[3] * m3[8] - m3[5] * m3[6]) + m3[2] * (m3[3] * m3[7] - m3[4] * m3[6]);
    check(std::abs(detR - 1.0) < 1e-9 && std::abs(rightReflected.translation.x + 0.12) < 1e-9,
          "reflectFrameBilateralProper failed det == +1 proper rotation check");

    // 2) Authoritative Clearance Offset Sign (SPEC.txt Section 1 line 33 & Section 8 line 285):
    //    d(x) > 0 outside tissue => clearance shell at c = 10mm outside r=50mm sphere is at r =
    //    60mm!
    FieldSample sphereAt60{0.010, {1, 0, 0}, 1.0, DistanceKind::ExactSDF, 1, AnatomyMaterial::Skin};
    FieldSample clearAt60 =
        fieldExactClearanceShell(sphereAt60, 0.010, 0.001, 70, AnatomyMaterial::KimonoCloth);
    check(std::abs(clearAt60.value - (-0.001)) < 1e-9,
          "clearance shell sign error: d_clear(x) must use d_body(x) - c, never + c");

    // 3) ClosedSectionLoft: C2 spline + Bishop parallel transport (even on straight segments!) +
    // <0.1mm SDF accuracy
    ClosedSectionLoft straightBone("bone.test.femur",
                                   {{0, 0, 0}, {0, 0.14, 0}, {0, 0.28, 0}, {0, 0.42, 0}},
                                   {{0.0, 0.024, 0.0, {0.08, 0, 0, 0}, {0, 0, 0, 0}},
                                    {0.5, 0.019, 0.0, {-0.05, 0.03, 0, 0}, {0.02, 0, 0, 0}},
                                    {1.0, 0.026, 0.0, {0.10, 0, 0, 0}, {0, 0, 0, 0}}});
    check(std::abs(straightBone.centerlineLengthM() - 0.42) < 1e-3,
          "ClosedSectionLoft centerline arc length inaccurate");
    Vec3d surfPt = straightBone.evalSurfaceWorld(0.5, 0.7);
    FieldSample onSurf = straightBone.evalClosestPointSDF(surfPt);
    check(std::abs(onSurf.value) < 1e-4,
          "ClosedSectionLoft closest-point SDF exceeded 0.1 mm tolerance on surface");
    FieldSample insideLoft = straightBone.evalClosestPointSDF({0.0, 0.21, 0.0});
    FieldSample outsideLoft = straightBone.evalClosestPointSDF({0.08, 0.21, 0.0});
    check(insideLoft.value < -0.01 && outsideLoft.value > 0.04,
          "ClosedSectionLoft inside/outside sign convention violated (must be <0 inside, >0 "
          "outside)");

    // Verify analytic/closest-point gradient matches numerical central difference!
    Vec3d testQ{0.045, 0.22, -0.03};
    FieldSample qs = straightBone.evalClosestPointSDF(testQ);
    Vec3d numG = numericGradientCentral(
        [&](Vec3d p) { return straightBone.evalClosestPointSDF(p).value; }, testQ, 1e-5);
    check(dot3(qs.unitNormal(), normalize3(numG)) > 0.998,
          "ClosedSectionLoft gradient direction disagrees with numerical derivative");

    // 4) TrimmedBicubicPatch G0 + G1 Seam Stitching & Aperture Preservation
    TrimmedBicubicPatch patchA, patchB;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            patchA.controlNet[size_t(i)][size_t(j)] = {double(i) * 0.02, double(j) * 0.02,
                                                       0.004 * std::sin(i + j)};
            patchB.controlNet[size_t(i)][size_t(j)] = {
                0.062 + double(i) * 0.02, double(j) * 0.02 + 0.002, -0.005 * std::cos(i)};
        }
    }
    patchA.hasApertureHole = true;                // e.g., nostril/palpebral aperture!
    stitchBicubicPatchesG1(patchA, 3, patchB, 2); // stitch u=1 of A to u=0 of B
    auto seamRep = measureSeamContinuity(patchA, 3, patchB, 2, 1e-6, 0.03);
    check(seamRep.g0Pass && seamRep.g1Pass,
          "stitchBicubicPatchesG1 failed G0 positional or G1 tangent-plane continuity");
    check(patchA.isTrimmedOut(0.5, 0.5), "chart stitching erased interior aperture trim hole");

    // =========================================================================
    // GATE G2: Samurai Head — Spherical Lids/Globe Contact, Blink Seal, Open
    //          Cavities (Nostrils, Oral/TMJ, Ear Canal) & Held-Out View Fit!
    // =========================================================================
    auto headRec =
        loadFanaRecipeFile((repoForge / "core/specs/anatomy-v1/humanoid_head_g2.fana_recipe").string());
    auto headScene = instantiateAnatomyScene(headRec);
    auto headAsserts = evaluateAssertions(headRec, headScene);
    check(headAsserts.allPassed,
          "samurai_head_g2 failed G2 assertions: " + headAsserts.checks.dump());
    check(headScene.fitSummary.executed && headScene.fitSummary.heldOutThreeQuarterIoU >= 0.78,
          "held-out three-quarter silhouette IoU failed independent likeness threshold");

    // Verify open pupil optical aperture is distinct from sclera/iris!
    bool hitPupilAperture = false;
    if (!headScene.eyes.empty()) {
        Vec3d eyeOrig = headScene.eyes[0].spec.orbitalFrameWorld.translation;
        auto eyeHit = headScene.traceRay(eyeOrig + Vec3d{0, 0, -0.06}, {0, 0, 1}, 0.12, false);
        hitPupilAperture = eyeHit.hit && (eyeHit.material == AnatomyMaterial::PupilAperture ||
                                          eyeHit.material == AnatomyMaterial::CorneaRefractive);
    }
    check(hitPupilAperture, "anterior optical ray did not hit pupil aperture / cornea");

    // Verify TMJ coupled jaw opening increases mouth aperture & exposes dental/oral cavity!
    CompiledFanaRecipe openJawRec = headRec;
    openJawRec.runReferenceSolve = false;
    openJawRec.head = headScene.head;
    openJawRec.head.jawOpenRad = 0.40; // ~23 deg jaw open
    auto openJawScene = instantiateAnatomyScene(openJawRec);
    Vec3d mouthCenter = headScene.sockets.at("socket.body.mouth_opening").worldFrame.translation;
    auto closedHit = headScene.traceRay(mouthCenter + Vec3d{0, 0, -0.08}, {0, 0, 1}, 0.25, false);
    auto openHit =
        openJawScene.traceRay(mouthCenter + Vec3d{0, -0.008, -0.08}, {0, 0, 1}, 0.25, false);
    double closedDepth = closedHit.hit ? closedHit.t : 0.25;
    double openDepth = openHit.hit ? openHit.t : 0.25;
    check(openDepth > closedDepth + 0.006,
          "TMJ jaw opening did not deepen oral cavity vestibule as expected (closed=" +
              std::to_string(closedDepth) + ", open=" + std::to_string(openDepth) + ")");

    // =========================================================================
    // GATES G3, G4 & G5: 20-Digit Body, Rigid Bone Conservation, Muscle det(F)
    //                    Quadrature, Tendon Pulleys, Head Preservation & Cloth!
    // =========================================================================
    auto bodyRec = loadFanaRecipeFile(
        (repoForge / "core/specs/anatomy-v1/humanoid_full_body_g5.fana_recipe").string());
    auto guardScene = instantiateAnatomyScene(bodyRec);
    auto bodyAsserts = evaluateAssertions(bodyRec, guardScene);
    check(bodyAsserts.allPassed,
          "samurai_full_body_g5 failed G3-G5 assertions: " + bodyAsserts.checks.dump());
    check(guardScene.nails.size() == 20, "expected 10 fingernails + 10 toenails attached");

    // Verify tendon pulley routing has zero bone intersection & non-negative tension!
    check(!guardScene.tendons.empty(), "expected routed digital flexor tendons");
    for (const auto& tr : guardScene.tendons) {
        check(!tr.intersectsBone && tr.tensionN >= 0.0 && tr.strain >= 0.0,
              "routed tendon intersected bone pulley or produced compressive force");
    }

    // Compare bone lengths & garment clearances across 3 poses: a_pose, deep_crouch,
    // iaijutsu_lunge!
    CompiledFanaRecipe aPoseRec = bodyRec;
    aPoseRec.runReferenceSolve = false;
    aPoseRec.head = guardScene.head;
    aPoseRec.pose = makeCanonicalPosePreset("a_pose");
    auto aPoseScene = instantiateAnatomyScene(aPoseRec);

    for (const char* poseName : {"deep_crouch", "iaijutsu_lunge"}) {
        CompiledFanaRecipe pRec = aPoseRec;
        pRec.pose = makeCanonicalPosePreset(poseName);
        auto pScene = instantiateAnatomyScene(pRec);

        for (const auto& [boneId, restLen] : aPoseScene.boneLengthsM) {
            double posedLen = pScene.boneLengthsM.at(boneId);
            check(std::abs(posedLen - restLen) < 1e-6, "rigid bone length violated in pose '" +
                                                           std::string(poseName) + "' on " +
                                                           boneId);
        }
        check(pScene.minMuscleDetJacobian > 0.05 && pScene.maxMuscleVolumeRelError < 0.005,
              "muscle deformation inverted det(F) or exceeded 0.5% volume error in " +
                  std::string(poseName));
        check(pScene.minClothBodyClearanceM >= 0.002,
              "garment penetrated body obstacle in pose '" + std::string(poseName) + "'");
        for (size_t g = 0; g < pScene.garments.size(); g++) {
            check(std::abs(pScene.garments[g].restPatternAreaM2 -
                           aPoseScene.garments[g].restPatternAreaM2) < 1e-9,
                  "garment rest pattern area mutated across poses");
        }
    }

    // Verify Agent Edit Transaction & Immutable Diff (jaw +8mm + stature 1.80m preserves head
    // eyes/nose!)
    auto editRec = loadFanaRecipeFile(
        (repoForge / "core/specs/anatomy-v1/humanoid_jaw_edit_refit.fana_recipe").string());
    auto editScene = instantiateAnatomyScene(editRec);
    auto diffJson = diffAnatomyScenes(bodyRec, guardScene, editRec, editScene);
    check(diffJson["head_identity_invariants_preserved"] == true &&
              std::abs(diffJson["metric_deltas"]["jaw_width"]["delta"].get<double>() - 0.008) <
                  1e-6,
          "agent jaw-widen + body-refit transaction failed to preserve orbital/nasal invariants");

    std::cout << "PASS: FANA 0.1 Gates G0-G5 CPU mathematical contract (1312-feature registry, "
                 "206-bone blueprint, rear-coverage & spoof rejection, det=+1 bilateral frames, "
                 "d_clear=d_body-c sign, C2 Fourier lofts, G1 bicubic seams, globe-contact lids, "
                 "TMJ oral/nostril/ear cavities, held-out three-quarter IoU, 20 digits + 20 nails, "
                 "Gauss-quadrature muscle volume, pulley tendons, and multi-pose samurai cloth)\n";
    return 0;
}
