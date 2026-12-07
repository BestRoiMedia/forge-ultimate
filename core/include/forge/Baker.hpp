#pragma once
#include "forge/Materials.hpp"
#include "forge/UV.hpp"
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
struct BakedTextures {
    uint32_t resolution{};
    std::string baseColorPath;
    std::string normalPath;
    std::string ormPath;
    std::string emissivePath;
    std::vector<uint8_t> baseColorPNG;
    std::vector<uint8_t> normalPNG;
    std::vector<uint8_t> ormPNG;
    std::vector<uint8_t> emissivePNG;
    double meanAO{1.0};
    double elapsedMs{};
    std::string gpu;
    nlohmann::json report;
};

uint32_t effectiveBakeResolution(const Mesh& mesh, uint32_t requested, double texelDensityPxPerM);

BakedTextures
bakeRaytracedPBR(const UnwrappedMesh& unwrapped, const Mesh& occluderScene,
                 const std::string& outDirectory, uint32_t resolution = 1024, int aoSamples = 64,
                 const std::map<std::string, LayeredMaterialDef>& customMaterials = {},
                 const SourceTexturedMesh* reprojectSource = nullptr,
                 double texelDensityPxPerM = 512.0);
} // namespace forge
