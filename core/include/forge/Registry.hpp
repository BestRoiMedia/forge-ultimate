#pragma once
#include "forge/Recipe.hpp"
#include <nlohmann/json.hpp>
#include <string>
namespace forge {
struct RegistryQuery {
    std::string role;
    std::string style;
    std::string tag;
    std::string socket;
    std::string text;
    size_t maxTriangles{};
};

nlohmann::json indexAssetInRegistry(const std::string& recipePath, const std::string& registryDir,
                                    const std::string& thumbnailPath = "");
nlohmann::json indexAssetInRegistry(const RecipeResult& built, const std::string& recipePath,
                                    const std::string& registryDir, const std::string& thumbnailPath);

void validateRegistry(const std::string& registryDir);
nlohmann::json queryRegistry(const std::string& registryDir, const RegistryQuery& query = {});
} // namespace forge
