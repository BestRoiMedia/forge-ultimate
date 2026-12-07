#pragma once
#include "forge/anatomy/AnatomyTypes.hpp"
#include <array>
#include <string>
#include <vector>

namespace forge::anatomy {

// Semantic Material Roles for polygon-free shading & diagnostics
enum class AnatomyMaterial : uint32_t {
    None = 0,
    Skin = 1,
    LipsMucosa = 2,
    OralCavityInterior = 3,
    ToothEnamel = 4,
    Sclera = 5,
    CorneaRefractive = 6,
    IrisOptical = 7,
    PupilAperture = 8,
    EyelidWetMargin = 9,
    NailKeratin = 10,
    HairFiber = 11,
    BoneCortical = 12,
    MuscleTissue = 13,
    TendonCollagen = 14,
    KimonoCloth = 15,
    HakamaCloth = 16,
    ObiSash = 17,
    RigidArmor = 18
};

struct FieldSample {
    double value{1e6};          // > 0 outside tissue, < 0 inside tissue
    Vec3d gradient{0, 1, 0};    // outward normal direction when normalized
    double lipschitzBound{1.0}; // certified local upper bound L >= ||grad value||
    DistanceKind distKind{DistanceKind::ConservativeLowerBound};
    uint32_t regionCode{0};
    AnatomyMaterial material{AnatomyMaterial::Skin};

    double conservativeStepM(double safety = 0.78) const {
        double L = std::max(1.0, lipschitzBound);
        return safety * (value / L);
    }
    Vec3d unitNormal() const { return normalize3(gradient, {0.0, 1.0, 0.0}); }
};

// Smooth C2 polynomial boolean combinators with propagated Lipschitz bounds (SPEC.txt Section 6!)
FieldSample fieldSmoothUnion(const FieldSample& a, const FieldSample& b, double blendRadiusM);
FieldSample fieldSmoothSubtract(const FieldSample& base, const FieldSample& cavity,
                                double rimBlendRadiusM);
FieldSample fieldExactClearanceShell(const FieldSample& exactBodySDF, double clearanceM,
                                     double shellHalfThicknessM, uint32_t regionCode,
                                     AnatomyMaterial mat);

// ============================================================================
// 3.1 Closed Section Loft (bone_volume / organ_volume / continuous limb-trunk lofts)
// ============================================================================
struct FourierSectionKnot {
    double s{0.0};                          // [0, 1] along centerline
    double rRefM{0.05};                     // strictly positive reference radius (meters)
    double a0{0.0};                         // dimensionless log-scale offset
    std::array<double, 4> ak{{0, 0, 0, 0}}; // cos(k*theta), k=1..4
    std::array<double, 4> bk{{0, 0, 0, 0}}; // sin(k*theta), k=1..4
};

class ClosedSectionLoft {
  public:
    std::string id;
    uint32_t regionCode{1};
    AnatomyMaterial material{AnatomyMaterial::Skin};
    SE3Transform worldFromLocal;

    ClosedSectionLoft() = default;
    ClosedSectionLoft(std::string featureId, const std::vector<Vec3d>& controlPointsLocal,
                      const std::vector<FourierSectionKnot>& sectionKnots,
                      Vec3d initialNormalHint = {1.0, 0.0, 0.0}, double capRoundnessStart = 1.0,
                      double capRoundnessEnd = 1.0);

    // Evaluate C2 cubic B-spline centerline & parallel-transport Bishop frame at s in [0, 1]
    void evalFrameLocal(double s, Vec3d& centerOut, Vec3d& tangentOut, Vec3d& e1Out,
                        Vec3d& e2Out) const;
    double evalRadius(double s, double theta) const;
    Vec3d evalSurfaceLocal(double s, double theta) const;
    Vec3d evalSurfaceWorld(double s, double theta) const;

    // Certified conservative field sample (fast for raymarching) & bounded closest-point SDF
    FieldSample evalConservative(Vec3d worldP) const;
    FieldSample evalClosestPointSDF(Vec3d worldP) const;

    double centerlineLengthM() const { return totalArcLengthM_; }
    double corticalThicknessM{0.003};
    AABB3d worldBounds() const;

    const std::vector<Vec3d>& controlPoints() const { return ctrlPts_; }
    const std::vector<FourierSectionKnot>& sections() const { return sections_; }

  private:
    struct TransportSample {
        double s{0.0};
        Vec3d pos, tan, e1, e2;
    };
    std::vector<Vec3d> ctrlPts_;
    std::vector<FourierSectionKnot> sections_;
    std::vector<TransportSample> frames_;
    double capStart_{1.0}, capEnd_{1.0};
    double totalArcLengthM_{0.0};
    double maxRadiusM_{0.05};
    double maxFourierLipschitz_{1.25};
    AABB3d localBounds_;
};

// ============================================================================
// 3.2 Trimmed Bicubic Patch & G0/G1 Seam Stitching (skin_chart / surface_patch)
// ============================================================================
class TrimmedBicubicPatch {
  public:
    std::string id;
    uint32_t regionCode{1};
    AnatomyMaterial material{AnatomyMaterial::Skin};
    SE3Transform worldFromLocal;
    std::array<std::array<Vec3d, 4>, 4>
        controlNet{};             // Bezier/Hermite 4x4 control lattice in local frame
    double halfThicknessM{0.002}; // > 0 finite tissue thickness
    // Optional elliptical aperture trim hole in (u,v) (e.g. palpebral, oral, or nostril opening!)
    bool hasApertureHole{false};
    double holeU{0.5}, holeV{0.5}, holeRadU{0.15}, holeRadV{0.10};

    void evalPatchLocal(double u, double v, Vec3d& posOut, Vec3d& duOut, Vec3d& dvOut,
                        Vec3d& normalOut) const;
    Vec3d evalWorld(double u, double v) const;
    Vec3d evalNormalWorld(double u, double v) const;
    bool isTrimmedOut(double u, double v) const;

    FieldSample evalShellSDF(Vec3d worldP) const;
    AABB3d worldBounds() const;
};

struct SeamContinuityReport {
    double maxG0GapM{0.0};
    double maxG1AngleRad{0.0};
    bool g0Pass{false};
    bool g1Pass{false};
};

// Edge index: 0 = (u, v=0), 1 = (u, v=1), 2 = (u=0, v), 3 = (u=1, v)
void stitchBicubicPatchesG1(TrimmedBicubicPatch& a, int edgeA, TrimmedBicubicPatch& b, int edgeB);
SeamContinuityReport measureSeamContinuity(const TrimmedBicubicPatch& a, int edgeA,
                                           const TrimmedBicubicPatch& b, int edgeB,
                                           double g0TolM = 1e-4, double g1TolRad = 0.05);

// ============================================================================
// 3.3 Eye Globe + Optical Aperture + Spherical-Contact Eyelid Bands
// ============================================================================
struct EyeComplexSpec {
    std::string side{"L"}; // "L" (+X) or "R" (-X)
    SE3Transform orbitalFrameWorld;
    double globeRadiusM{0.0122};          // ~12.2 mm adult human eyeball radius
    double corneaRadiusM{0.0078};         // anterior refractive corneal cap radius
    double corneaCenterOffsetZM{-0.0056}; // shifted toward -Z (anterior)
    double irisRadiusM{0.0058};           // ~11.6 mm iris diameter
    double pupilRadiusM{0.0021};          // OPEN optical aperture (NOT a black solid ball!)
    // Canthus directions in orbital local frame (look = -Z, medial = -X for L / +X for R, up = +Y)
    Vec3d innerCanthusDir{-0.80, -0.05, -0.59};
    Vec3d outerCanthusDir{0.82, 0.04, -0.57};
    double restUpperApexY{0.34}; // rest opening height on unit sphere
    double restLowerApexY{-0.30};
    double lidThicknessM{0.0021}; // positive tarsal lid thickness
    double blink{0.0};            // [0 = open, 1 = sealed blink contact]
    double gazeYawRad{0.0};
    double gazePitchRad{0.0};
    uint32_t regionBaseCode{100};
};

class EyeAndLidComplex {
  public:
    EyeComplexSpec spec;

    explicit EyeAndLidComplex(const EyeComplexSpec& s) : spec(s) {}

    double surfaceRadiusAlongDirLocal(Vec3d unitDirWithGaze) const;
    // Lid margin curves C(t) projected directly onto the actual globe/cornea surface (t in [0,1]):
    Vec3d evalUpperLidMarginWorld(double t) const;
    Vec3d evalLowerLidMarginWorld(double t) const;

    // Quantitative G2 checks:
    double maxCanthusMismatchM() const;
    double maxLidGlobeContactErrorM() const;
    double maxBlinkSealGapM() const; // evaluated when blink == 1.0

    FieldSample evalGlobeAndOptics(Vec3d worldP, bool* outInsidePupilAperture = nullptr) const;
    FieldSample evalEyelidBands(Vec3d worldP) const;
    AABB3d worldBounds() const;
};

// ============================================================================
// 3.2b Auricular Relief Chart + Open Concha & Canal (ear_patch + cavity)
// ============================================================================
struct AuricularSpec {
    std::string side{"L"};          // "L" (+X) or "R" (-X)
    SE3Transform earRootFrameWorld; // origin at ear root on temporal skull, +X lateral outward (for
                                    // L), +Y up, +Z posterior
    double heightM{0.064};
    double widthM{0.035};
    double protrusionM{0.019};
    double cartilageThicknessM{0.0032};
    double canalRadiusM{0.0042};
    double canalDepthM{0.016};
    uint32_t regionCode{140};
};

class AuricularChart {
  public:
    AuricularSpec spec;
    explicit AuricularChart(const AuricularSpec& s) : spec(s) {}

    FieldSample evalPinna(Vec3d worldP) const;
    FieldSample evalCanalCavity(Vec3d worldP) const;
    AABB3d worldBounds() const;
};

// ============================================================================
// 3.4 & 3.5 Muscle Bundle (Jacobian Volume Quadrature) & Pulley-Routed Tendon
// ============================================================================
struct MuscleBundleSpec {
    std::string id;
    Vec3d originWorld{0, 0, 0};
    Vec3d insertionWorld{0, -0.25, 0};
    double restLengthM{0.25};
    double bellyRadiusRestM{0.028};
    double tendonFractionStart{0.12};
    double tendonFractionEnd{0.16};
    double activation{0.0}; // [0, 1]
    uint32_t regionCode{300};
};

struct MuscleSolveMetrics {
    double restVolumeM3{0.0};
    double deformedVolumeM3{0.0};
    double relativeVolumeError{0.0};
    double minDetJacobian{1.0};
    double solvedBulgeScale{1.0};
    bool valid{true};
};

class DeformableMuscleBundle {
  public:
    MuscleBundleSpec spec;
    MuscleSolveMetrics metrics;

    explicit DeformableMuscleBundle(const MuscleBundleSpec& s);
    FieldSample eval(Vec3d worldP) const;
    AABB3d worldBounds() const;

  private:
    double bulgeScale_{1.0};
    double currentLengthM_{0.25};
    Vec3d axis_{0, -1, 0};
    Vec3d e1_{1, 0, 0}, e2_{0, 0, 1};
    void solveIsochoricQuadrature();
};

struct PulleySphereObstacle {
    std::string id;
    Vec3d centerWorld{0, 0, 0};
    double radiusM{0.02};
};

struct RoutedTendonSpec {
    std::string id;
    Vec3d originWorld{0, 0, 0};
    Vec3d insertionWorld{0, -0.15, 0};
    std::vector<PulleySphereObstacle> pulleys;
    double sheathClearanceM{0.002};
    double slackLengthM{0.15};
    double radiusM{0.003};
    double stiffnessN{4500.0};
    uint32_t regionCode{400};
};

struct TendonRouteResult {
    std::vector<Vec3d> waypointsWorld;
    double totalLengthM{0.0};
    double strain{0.0};   // >= 0 tension-only!
    double tensionN{0.0}; // >= 0 never compressive!
    double minObstacleClearanceM{1e9};
    bool intersectsBone{false};
};

TendonRouteResult solveRoutedTendon(const RoutedTendonSpec& spec);
FieldSample evalRoutedTendonField(const TendonRouteResult& route, double radiusM,
                                  uint32_t regionCode);

// ============================================================================
// 3.6 Curved Nail Plate & Dental Crown/Root Socket
// ============================================================================
struct NailPlateSpec {
    std::string id;
    SE3Transform
        distalBedFrameWorld; // origin at nail bed center, +Y dorsal outward, -Z distal tip!
    double lengthM{0.012};
    double widthM{0.011};
    double thicknessM{0.00055};
    double transverseArchCurvature{28.0}; // 1/m curvature across nail bed
    double freeEdgeFraction{0.16};
    uint32_t regionCode{500};
};

FieldSample evalNailPlateSDF(const NailPlateSpec& nail, Vec3d worldP);

// Numerical central-difference gradient verifier for G1 unit tests
Vec3d numericGradientCentral(const std::function<double(Vec3d)>& fn, Vec3d p, double h = 1e-5);

} // namespace forge::anatomy
