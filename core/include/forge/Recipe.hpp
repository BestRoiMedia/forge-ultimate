#pragma once
#include "forge/Semantic.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
namespace forge {
struct RecipeResult {
    std::map<std::string, Asset> assets;
    std::vector<std::string> outputs;
    nlohmann::json report;
    nlohmann::json recipe;
};
RecipeResult buildRecipe(const std::string& path, const std::string& cacheDirectory = "",
                         std::optional<double> sampleSeconds = {},
                         const std::map<std::string, std::string>& paramOverrides = {},
                         bool forceLoop = false);
void exportRecipe(const RecipeResult& result, const std::string& directory);
nlohmann::json diffRecipes(const RecipeResult& before, const RecipeResult& after);
nlohmann::json assetJSON(const Asset& asset);
} // namespace forge
