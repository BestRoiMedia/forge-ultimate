#pragma once
#include "forge/Recipe.hpp"
#include <nlohmann/json.hpp>
#include <string>
namespace forge {
Mesh simplifyMeshLOD(const Mesh& input, double targetRatio, double targetError,
                     float* outError = nullptr);

struct BundleBuild {
    nlohmann::json manifest;
    RecipeResult base;
};
BundleBuild exportBundleWithBase(const std::string& recipePath, const std::string& outDirectory,
                                 const std::string& cacheDirectory, bool buildAllVariants,
                                 const std::map<std::string, std::string>& paramOverrides = {});
nlohmann::json exportBundle(const std::string& recipePath, const std::string& outDirectory,
                            const std::string& cacheDirectory = "", bool buildAllVariants = true);
} // namespace forge
