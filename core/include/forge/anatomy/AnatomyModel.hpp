#pragma once
#include "forge/anatomy/AnatomyCharts.hpp"
#include "forge/anatomy/AnatomyRegistry.hpp"
#include <map>
#include "forge/anatomy/ReferenceVolume.hpp"
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace forge::anatomy {

// Semantic Region Codes (consistent across CPU & Metal GPU shader!)
enum class RegionCode : uint32_t {
    None = 0,
    HeadScalp = 1,
    HeadForeheadGlabella = 2,
    HeadCheekZygoma = 3,
    HeadNoseBridgeTip = 4,
    HeadAlarNostrilRim = 5,
    HeadLipsPhiltrum = 6,
    HeadMandibleChin = 7,
    HeadUnderChin = 8,
    HeadOcciput = 9,
    NeckAnteriorThroat = 10,
    NeckPosteriorNape = 11,
    EyeSclera = 12,
    EyeCornea = 13,
    EyeIris = 14,
    EyePupilAperture = 15,
    EyeUpperLid = 16,
    EyeLowerLid = 17,
    EarPinna = 18,
    EarCanalCavity = 19,
    NostrilCavity = 20,
    OralCavity = 21,
    OralTeeth = 22,
    OralTonguePalate = 23,
    TrunkThoraxPectoral = 30,
    TrunkScapularBack = 31,
    TrunkAbdomenWaist = 32,
    TrunkPelvisGluteal = 33,
    UpperLimbDeltoid = 40,
    UpperLimbArm = 41,
    UpperLimbForearm = 42,
    HandPalmDorsum = 43,
    HandThumb = 44,
    HandFinger2 = 45,
    HandFinger3 = 46,
    HandFinger4 = 47,
    HandFinger5 = 48,
    HandNail = 49,
    LowerLimbThigh = 50,
    LowerLimbKneePatella = 51,
    LowerLimbCalfShin = 52,
    FootArchHeel = 53,
    FootToe1 = 54,
    FootToe2 = 55,
    FootToe3 = 56,
    FootToe4 = 57,
    FootToe5 = 58,
    FootNail = 59,
    GarmentKimono = 70,
    GarmentHakama = 71,
    GarmentObi = 72,
    GarmentRigidArmor = 73,
    PropKatanaHilt = 74
};

// Identity-controlled Samurai Head Parameters (strictly metric SI meters & radians in frame.skull!)
// Survives ANY body proportion refit with 0.000 mm drift when preserve [head.*] is active!
struct HeadIdentityParams {
    double skullHeightM{0.236};      // chin (gnathion) to vertex (crown)
    double cranialWidthM{0.156};     // euryon-to-euryon biparietal breadth
    double bizygomaticWidthM{0.146}; // malar cheekbone breadth
    double bigonialJawWidthM{0.118}; // mandibular angle breadth (editable!)
    double cranialLengthM{0.196};    // glabella to opisthocranion (occiput)
    double neckRadiusM{0.061};       // cervical column radius
    double neckLengthM{0.115};

    // Samurai facial structure (calibrated against
    // front/side/under-chin/eyes/nose-lips/mouth-jaw/ear/back)
    double browProjectionM{0.0068};
    double glabellaFurrowDepthM{0.0024};
    double foreheadCreaseAmpM{0.00045};
    double interpupillaryDistM{0.064};
    double eyeSetbackFromBridgeM{0.013};
    double canthalTiltRad{0.085};    // ~4.9 deg lateral upward tilt
    double palpebralHeightM{0.0076}; // intense focused squint
    double supratarsalFoldDepthM{0.0016};
    double infraorbitalBagAmpM{0.0013};

    double nasalBridgeProjM{0.021};
    double nasalTipProjM{0.029};
    double alarWidthM{0.037};
    double nostrilRadiusM{0.0044};

    double mouthWidthM{0.051};
    double upperLipProjM{0.012};
    double lowerLipProjM{0.010};
    double chinProjM{0.011};
    double underChinSetbackM{0.044}; // recessed mylohyoid floor under jaw!
    double occiputProtuberanceM{0.008};
    double napeConcavityM{0.011};

    double earHeightM{0.065};
    double earWidthM{0.035};
    double earProtrusionM{0.019};
    double facialAsymmetryM{0.0008}; // explicit right-left natural delta

    // Dynamic head expression / articulation state
    double blinkL{0.0};
    double blinkR{0.0};
    double jawOpenRad{0.0}; // TMJ coupled rotation + anterior condylar glide!
    double gazeYawRad{0.0};
    double gazePitchRad{0.0};
    double postSolveJawDeltaM{0.0}; // explicit semantic jaw edit applied after reference solve!
};

// Whole-Body Proportions — explicitly tagged DESIGN_PRIOR (never claimed as head-derived facts!)
struct BodyDesignPriors {
    double statureM{1.75};
    double shoulderBreadthM{0.43};
    double chestWidthM{0.32};
    double chestDepthM{0.23};
    double waistWidthM{0.275};
    double pelvisWidthM{0.31};
    double upperArmLengthM{0.31};
    double forearmLengthM{0.265};
    double handLengthM{0.192};
    double thighLengthM{0.425};
    double shankLengthM{0.405};
    double footLengthM{0.262};
    double muscularity{0.62};  // [0, 1]
    double adiposeRatio{0.16}; // [0, 1]
    bool includeFullBody{true};
    bool holdPracticeKatanaHilt{false};
};

// Joint Coordinate State (all rotations via proper swing/twist or axis-angle; zero Euler
// ambiguity!)
struct JointPoseCoords {
    Vec3d swingTwistRad{0.0, 0.0, 0.0}; // (rx pitch/flexion, ry yaw/abduction, rz axial twist)
    Vec3d translationOffsetM{0.0, 0.0, 0.0};
};

struct PoseState {
    std::string presetName{"a_pose"};
    SE3Transform pelvisWorld;
    std::map<std::string, JointPoseCoords> joints;
    double fingerFlexionL{0.12}; // [0 = open, 1 = full sword grasp curl]
    double fingerFlexionR{0.12};
    double thumbOppositionL{0.18};
    double thumbOppositionR{0.18};
    double toeCurl{0.05};
};

PoseState makeCanonicalPosePreset(const std::string& presetName);

struct GarmentSpec {
    std::string id;
    std::string pattern{"kimono_gi"}; // "kimono_gi", "hakama", "obi", "sode_armor"
    double easeM{0.014};              // rest pattern clearance ease (> 0)
    double visibleThicknessM{0.0022};
    double collisionClearanceM{0.0025};
    int layerOrder{0}; // 0 = inner kimono, 1 = hakama, 2 = outer obi, 3 = rigid armor
    bool isRigidArmor{false};
    double restPatternAreaM2{0.0}; // preserved across body edits!
};

// Packed GPU-compatible capsule/tapered-Fourier segment for O(1) exact CPU & Metal parity!
struct AnalyticCapsuleSegment {
    Vec3d a{0, 0, 0};
    Vec3d b{0, 1, 0};
    Vec3d e1{1, 0, 0}; // transported transverse X-like axis (det == +1 with tangent & e2!)
    Vec3d e2{0, 0, 1}; // transported transverse Z-like axis
    double rA{0.05};
    double rB{0.05};
    // Elliptical / Fourier aspect modifiers in (e1, e2): r(theta) = rBase * (1 + c2*cos(2*th) +
    // c1s*sin(th) + c3s*sin(3*th))
    double c2Cos{0.0}; // coronal-vs-sagittal flattening (e.g., wide thorax/palm/foot!)
    double c1Sin{
        0.0}; // anterior-posterior asymmetry (e.g., calf gastrocnemius, gluteal, nose/chin!)
    double blendRadiusM{0.018};
    uint32_t regionCode{1};
    AnatomyMaterial material{AnatomyMaterial::Skin};
    EvidenceKind evidence{EvidenceKind::DESIGN_PRIOR};
    bool flatEnds{false}; // clipped loft ends, rather than spherical capsule caps
    bool subtractive{false}; // true for cavities (nostrils, oral vestibule, ear canals)!
};

struct AttachmentSocketInstance {
    std::string id;
    std::string parentFrame;
    SE3Transform worldFrame; // +Z normal outward, +X tangent
    double circumferenceM{0.0};
    std::string semanticRole;
};

struct ReferenceFitSummary {
    bool executed{false};
    std::vector<std::string> fittedViews;
    std::string heldOutView{"three-quarter"};
    double frontSilhouetteIoU{0.0};
    double sideSilhouetteIoU{0.0};
    double backSilhouetteIoU{0.0};
    double heldOutThreeQuarterIoU{
        0.0}; // Independent held-out validation (SPEC.txt Section 7 & G2!)
    double meanLandmarkPxResidual{0.0};
};

// Complete Instantiated Continuous Polygon-Free Anatomy Scene (Zero Meshes!)
struct EvaluatedAnatomyScene {
    std::string subjectId{"samurai"};
    std::string recipeVersion{"0.1"};
    uint64_t sceneHash{0};

    std::shared_ptr<const ReferenceVolume> referenceHead;
    HeadIdentityParams head;
    BodyDesignPriors body;
    PoseState pose;
    std::vector<GarmentSpec> garments;

    std::map<std::string, SE3Transform> worldFrames;
    std::map<std::string, AttachmentSocketInstance> sockets;
    std::map<std::string, BindingRecord> bindings;

    // Continuous mathematical primitives evaluated identically by CPU & Metal GPU:
    std::vector<AnalyticCapsuleSegment> tissueSegments;
    std::vector<AnalyticCapsuleSegment> cavitySegments;
    std::vector<EyeAndLidComplex> eyes;
    std::vector<AuricularChart> ears;
    std::vector<NailPlateSpec> nails;
    std::vector<DeformableMuscleBundle> muscles;
    std::vector<TendonRouteResult> tendons;
    std::vector<AnalyticCapsuleSegment> garmentSegments;

    // Skeletal invariance & biomechanical health diagnostics
    std::map<std::string, double> boneLengthsM;
    double minScapulaThoraxClearanceM{0.0};
    double minFootGroundErrorM{0.0};
    double minClothBodyClearanceM{1e9};
    double maxMuscleVolumeRelError{0.0};
    double minMuscleDetJacobian{1.0};

    ReferenceCoverageReport coverage;
    ReferenceFitSummary fitSummary;
    AABB3d worldBounds;

    // Evaluate continuous polygon-free field at any 3D world point (includeGarments=true/false)
    FieldSample evalBodyField(Vec3d worldP) const;
    FieldSample evalSceneField(Vec3d worldP, bool includeGarments = true) const;
    EvidenceKind regionEvidence(uint32_t regionCode) const;

    // Raymarch against continuous field using certified conservative Lipschitz stepping (ZERO
    // triangles!)
    struct RayHit {
        bool hit{false};
        double t{0.0};
        Vec3d pos{0, 0, 0};
        Vec3d normal{0, 1, 0};
        uint32_t regionCode{0};
        AnatomyMaterial material{AnatomyMaterial::None};
        int steps{0};
    };
    RayHit traceRay(Vec3d rayOrigin, Vec3d rayDir, double maxDistM = 6.0,
                    bool includeGarments = true) const;

    double queryMetric(const std::string& metricName, const std::string& target = "") const;
    nlohmann::json reportJSON() const;
};

// Executable FANA_RECIPE 0.1 AST & Compiler
struct FanaAssertion {
    std::string metric;
    std::string target;
    std::string op{"<="};
    TypedScalar tolerance;
    SourceSpan span;
};

struct FanaInspectCmd {
    std::vector<std::string> views;
    std::vector<std::string> modes;
    std::vector<std::string> crops;
    std::string outDir;
};

struct FanaCaptureCmd {
    std::string sequence{"turntable_and_blink"};
    double durationS{2.0};
    double simDtS{1.0 / 120.0};
    int fps{24};
    int width{640};
    int height{640};
    std::string outPath;
};

struct CompiledFanaRecipe {
    std::string version{"0.1"};
    std::string subjectId{"samurai"};
    std::string registryPath;
    std::string referencesTsvPath;
    HeadIdentityParams head;
    BodyDesignPriors body;
    PoseState pose;
    std::set<std::string> preservedGroups;
    bool runReferenceSolve{false};
    std::string heldOutView{"three-quarter"};
    std::vector<GarmentSpec> garments;
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> measurements;
    std::vector<FanaAssertion> assertions;
    std::vector<FanaInspectCmd> inspects;
    std::vector<FanaCaptureCmd> captures;
    std::map<std::string, PresenceState> explicitPresence;
    std::map<std::string, uint64_t> nodeHashes;
    uint64_t totalRecipeHash{0};
};

CompiledFanaRecipe parseFanaRecipe(const std::string& source,
                                   const std::string& filename = "recipe.fana_recipe");
CompiledFanaRecipe loadFanaRecipeFile(const std::string& path);

// Calibrate & fit HeadIdentityParams to non-held-out reference silhouettes, then evaluate held-out
// IoU!
ReferenceFitSummary fitSamuraiHeadToReferences(HeadIdentityParams& headInOut,
                                               const std::vector<ReferenceViewDecl>& refs,
                                               const std::string& heldOutViewId = "three-quarter");

EvaluatedAnatomyScene instantiateAnatomyScene(const CompiledFanaRecipe& recipe,
                                              const std::string& cacheDir = "");

struct AssertionCheckResult {
    bool allPassed{true};
    nlohmann::json checks = nlohmann::json::array();
};
AssertionCheckResult evaluateAssertions(const CompiledFanaRecipe& recipe,
                                        const EvaluatedAnatomyScene& scene);

nlohmann::json diffAnatomyScenes(const CompiledFanaRecipe& recA,
                                 const EvaluatedAnatomyScene& sceneA,
                                 const CompiledFanaRecipe& recB,
                                 const EvaluatedAnatomyScene& sceneB);

} // namespace forge::anatomy
