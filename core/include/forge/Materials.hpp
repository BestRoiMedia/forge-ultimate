#pragma once
#include "forge/Core.hpp"
#include "forge/StdLib.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

struct LayeredMaterialDef {
    std::string name;
    std::string substrate{"stone"};
    std::string pattern{
        "auto"}; // auto, wood, metal, stone, woven, damascus, scales, hammered, ashlar, lacquer
    float scale{6.0f};
    float bump{0.018f};
    float seamWear{0.15f};
    float cavityPatina{0.25f};
    float roughness{-1.0f}; // < 0 means inherit from substrate
    float metallic{-1.0f};  // < 0 means inherit from substrate
    bool hasCustomAlbedo{false};
    std::array<float, 3> albedo{0.5f, 0.5f, 0.5f};
    std::array<float, 3> patinaColor{0.16f, 0.22f, 0.14f};
    std::array<float, 3> emissive{0.0f, 0.0f, 0.0f};
};

struct PBRValidationReport {
    size_t materialsChecked{};
    size_t darkAlbedoViolations{};
    size_t brightDielectricViolations{};
    size_t muddyMetallicViolations{};
    size_t outOfRangeRoughness{};
    size_t violationCount{};
    uint32_t recommendedAtlasResolution{1024};
    double surfaceAreaM2{};
    bool valid{true};
    std::string hint;
};

struct SourceTexturedMesh {
    std::vector<Vec3> positions;
    std::vector<std::array<float, 2>> uvs;
    std::vector<uint32_t> indices;
    std::vector<uint8_t> encodedImageBytes; // Embedded PNG/JPEG baseColor image from GLB
    std::array<float, 4> baseColorFactor{1.0f, 1.0f, 1.0f, 1.0f};
    // glTF sampler wrap modes; 10497 is REPEAT.
    int wrapS{10497}, wrapT{10497};
    bool hasTexture() const {
        return !encodedImageBytes.empty() && !uvs.empty() && !indices.empty();
    }
};

std::vector<std::array<float, 3>> sampleBaseColorAtVertices(const SourceTexturedMesh& surface);

MaterialSpec
resolveEffectiveMaterial(const std::string& materialName,
                         const std::map<std::string, LayeredMaterialDef>& customMaterials = {});

int patternKindCode(const std::string& pattern, const std::string& surfaceCategory);

double computeMeshSurfaceArea(const Mesh& mesh);

uint32_t computeAutoBakeResolution(const Mesh& mesh, double texelDensityPxPerM = 512.0,
                                   uint32_t minRes = 512, uint32_t maxRes = 4096);

PBRValidationReport
validatePBRMaterials(const Mesh& mesh,
                     const std::map<std::string, LayeredMaterialDef>& customMaterials = {},
                     double texelDensityPxPerM = 512.0);

nlohmann::json layeredMaterialToJSON(const LayeredMaterialDef& def);
LayeredMaterialDef layeredMaterialFromJSON(const nlohmann::json& j);

} // namespace forge
