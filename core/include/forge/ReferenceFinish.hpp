#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace forge {

// Pre-rig structural & surface passes (operate on painted static or rigged GLBs).
nlohmann::json applyScuteRelief(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyLayeredStraps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyPouchFlaps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                               const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applySurfaceCalibration(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                       const nlohmann::json& spec, const std::string& outputGlb);

// Rig-aware detail, overlap, multi-view carry & material-depth passes (preserve skeleton, skin weights, and animations).
nlohmann::json applyHoodOpenings(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                 const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyLimbWraps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                              const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyConformingFolds(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                    const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyCarriedAssemblies(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyCarrierFaces(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                 const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyPlateFacets(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                const nlohmann::json& spec, const std::string& outputGlb);

nlohmann::json applyMaterialDepth(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& spec, const std::string& outputGlb);

// Unseen-side projection seam repair (transfers clean skin tone from observed side while protecting intentional scars/masks,
// and registers same-limb front/rear sleeve courses across unseen lateral sectors).
nlohmann::json applyProjectionSeamRepair(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                         const nlohmann::json& spec, const std::string& outputGlb);

// Source-backed glTF MASK pinhole cutouts on detached cloth panels where enclosed dark openings have worn rims in the drawing.
nlohmann::json applyClothPinholeMasks(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& spec, const std::string& outputGlb);

// Clean zero-volume coincident decimation hem pairs on hanging cloth panels and draw excessive rest standoff gently toward body.
nlohmann::json fitAndCleanClothPanels(const std::string& inputGlb, const std::string& outputGlb,
                                      const nlohmann::json& spec = nlohmann::json::object());

// Sweep all authored animation key times via LBS, measure unique-edge elongation + 5-ray cloth penetration, and optimize
// per-side cloth body-support weights subject to a hard zero-stretch-regression gate.
nlohmann::json optimizePosedClothBindings(const std::string& inputGlb, const std::string& outputGlb,
                                          const nlohmann::json& spec = nlohmann::json::object());

// Evaluate all authored animation key times via LBS and verify skin-weight validity + unique-edge elongation per clip.
nlohmann::json evaluateRigPoseAndStretch(const std::string& glbPath);

// Tracked joint-closure repair (derives upper-arm skin volume restoration & equipment-plane pins from geometry, or runs explicit fixture).
nlohmann::json applyJointClosureRepair(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                       const nlohmann::json& spec, const std::string& outputGlb);

// Verification & diagnostic checks:
// 1. Visibility, axial segments, occluder attribution, and mount contact cross-sections.
nlohmann::json auditPartVisibility(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                   const nlohmann::json& spec, const std::string& outDir = "");

// 2. Overlap order verification (frontmost ownership & ray clearance across crossings and foreground parts).
nlohmann::json auditLayerOverlaps(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& spec);

// 3. Matched & reversed-light material glare and physical relief diagnostics.
nlohmann::json diagnoseMaterialAndReliefLight(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                              const std::string& outDir, const nlohmann::json& spec = nlohmann::json::object());

// 4. Registered 3-pass (lit / unlit / gray) projection-seam vs. joint-closure classifier, lowered/raised arm audit, and cloth clipping tracker.
nlohmann::json diagnoseSeamsClosuresAndCloth(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                             const std::string& outDir, const nlohmann::json& spec = nlohmann::json::object(),
                                             const std::string& baselineGlbPath = "");

// 5. Reopen-and-inspect close-up feature gate (11-slice round-handle cross-sections + normal-map ripple check +
//    closest-camera material & swept-light neutral-gray close-ups for flaps, hood recess, shin wraps, and cloth hems).
nlohmann::json inspectCloseUpFeatures(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& spec = nlohmann::json::object(), const std::string& outDir = "");

// 6. Targeted part-level close-up repair (rebuilds flattened round handles with stepped ferrules & open swivel connector,
//    reinforces flat gray pouch flaps + box gussets + studs, deepens shallow hood cheek recesses, steps flat limb wraps,
//    and fairs acute spiky cloth boundary kinks).
nlohmann::json repairCloseUpFeatures(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                     const nlohmann::json& spec, const nlohmann::json& inspectionReport,
                                     const std::string& outputGlb);

// 7. Closed-loop reopen -> inspect -> targeted repair -> re-export -> re-verify delivery gate.
//    Keeps `delivery_stage = "draft"` until every required close-up feature passes inspection on the reopened GLB.
nlohmann::json enforceCloseUpDeliveryGate(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                          const nlohmann::json& planDoc, const std::string& outputGlb,
                                          const std::string& outDir, int maxRepairPasses = 2);

// Every mesh gets one consistent, outward triangle winding (index order only). Used on every delivered model.
nlohmann::json rewindGlbConsistently(const std::string& inputGlb, const std::string& outputGlb);

} // namespace forge
