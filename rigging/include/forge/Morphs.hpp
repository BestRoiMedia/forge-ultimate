#pragma once
#include "forge/Core.hpp"
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

struct RiggedModel;

struct MorphTarget {
    std::string name;
    std::vector<uint32_t> sparseIndices;
    std::vector<Vec3> positionDeltas;
    std::vector<Vec3> normalDeltas;
    float defaultWeight{0.0f};
};

struct MorphIntegrityReport {
    size_t targetCount{};
    size_t emptyTargets{};
    size_t nonFiniteDeltas{};
    size_t rigidLeakVertices{};
    size_t invertedTriangles{};
    size_t violationCount{};
    bool valid{true};
    std::string hint;
};

struct FacialMorphSet {
    Mesh refinedBaseMesh;
    std::vector<MorphTarget> targets;
    MorphIntegrityReport integrity;
};

bool isRigidFacialMaterial(const std::string& matName);

FacialMorphSet synthesizeFacialMorphs(const Mesh& inputMesh,
                                      const std::string& preset = "expressions",
                                      RiggedModel* optionalRigToSync = nullptr);

Mesh evaluateMorphTargets(const Mesh& baseMesh, const std::vector<MorphTarget>& targets,
                          const std::string& activeName, double weight = 1.0);

MorphIntegrityReport checkMorphIntegrity(const Mesh& baseMesh,
                                         const std::vector<MorphTarget>& targets);

nlohmann::json morphTargetsToJSON(const std::vector<MorphTarget>& targets,
                                  const MorphIntegrityReport& integrity);
std::pair<std::vector<MorphTarget>, MorphIntegrityReport>
morphTargetsFromJSON(const nlohmann::json& j);

} // namespace forge
