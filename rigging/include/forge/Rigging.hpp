#pragma once
#include "forge/Morphs.hpp"
#include "forge/Semantic.hpp"
#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>
namespace forge {
struct RigJoint {
    std::string name;
    int parent{-1};
    Vec3 restWorldPos{};
    Vec3 localTranslation{};
    std::array<float, 4> localRotation{0.0f, 0.0f, 0.0f, 1.0f};
    std::array<float, 3> localScale{1.0f, 1.0f, 1.0f};
    std::array<float, 16> inverseBindMatrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};

struct RigIntegrityReport {
    size_t unweightedVertices{};
    size_t nonFiniteVertices{};
    size_t collapsedTriangles{};
    size_t extremeStretchEdges{};
    double maxEdgeStretchRatio{1.0};
    int posesTested{5};
    size_t violationCount{};
    bool valid{true};
    std::string hint;
};

struct RigAnimationFrame {
    double timeSeconds{};
    Vec3 rootTranslation{};
    std::vector<std::array<float, 4>> localRotations;
};

struct RigAnimationClip {
    std::string name;
    double durationSeconds{};
    std::vector<RigAnimationFrame> frames;
};

struct RiggedModel {
    Mesh mesh;
    std::string archetype{"humanoid"};
    bool articulatedHands{false};
    std::vector<RigJoint> joints;
    std::vector<std::array<uint16_t, 4>> skinJoints;
    std::vector<std::array<float, 4>> skinWeights;
    RigIntegrityReport integrity;
    std::vector<MorphTarget> morphTargets;
    MorphIntegrityReport morphIntegrity;
    std::string sourceGLB; // the file an imported character came from, for its texture and UVs
    std::string constraintsJSON; // optional JSON array of declarative Phase 3 rig constraints
};

struct GripQualityReport {
    size_t fingersCurled{};
    size_t contactFingers{};
    double maxPenetrationM{};
    double meanClearanceM{};
    bool valid{true};
    std::string hint;
};

struct GripResult {
    RiggedModel rig;
    Asset posed;
    GripQualityReport quality;
};

struct GaitOptions {
    std::string style{"walk"}; // walk, trot, gallop, crawl, flap
    double speedMps{1.4};
    double durationSeconds{1.2};
    double sampleTimeSeconds{0.3};
    bool loop{true};
};

struct GaitQualityReport {
    double maxFloorPenetrationM{};
    double strideLengthM{};
    size_t activeLimbChains{};
    bool valid{true};
    std::string hint;
};

struct GaitResult {
    RiggedModel rig;
    RigAnimationClip clip;
    Asset posedSample;
    GaitQualityReport quality;
};

void bindGeodesicVoxelWeights(RiggedModel& model,
                              const std::vector<std::pair<Vec3, Vec3>>& boneSegs);

RiggedModel autoRigHumanoid(const Mesh& input, double targetHeight = 0.0);
RiggedModel autoRig(const Mesh& input, const std::string& archetype = "humanoid",
                    double targetHeight = 0.0, bool articulatedHands = false);

GripResult solveHandGrip(const RiggedModel& rig, const Mesh* optionalTargetProp,
                         const std::string& hand = "right", const std::string& style = "power");

GaitResult synthesizeProceduralGait(const RiggedModel& rig, const GaitOptions& opts = {});

RiggedModel loadRiggedGLB(const std::string& glbPath, double targetHeight = 0.0,
                          const std::string& forwardAxis = "");
size_t rigMotionRoot(const RiggedModel& rig);
// Resize a rigged model about the origin: mesh, skeleton, bind matrices and morphs.
void scaleRig(RiggedModel& rig, double factor);
std::vector<std::array<float, 16>>
computeRigWorldMatrices(const RiggedModel& rig,
                        const std::vector<std::array<float, 4>>& localRotations,
                        Vec3 rootTranslation);
std::array<float, 4> rotationFromRigMatrix(const float* matrix);
Asset evaluateRigPose(const RiggedModel& rig,
                      const std::vector<std::array<float, 4>>& localRotations,
                      Vec3 rootTranslation);
RigIntegrityReport checkRigCalisthenics(const RiggedModel& rig);
void writeSkinnedGLB(const RiggedModel& rig, const std::string& path,
                     const std::vector<RigAnimationClip>& clips = {}, bool replace = true);
nlohmann::json rigToJSON(const RiggedModel& rig);
RiggedModel rigFromJSON(const nlohmann::json& j);
} // namespace forge
