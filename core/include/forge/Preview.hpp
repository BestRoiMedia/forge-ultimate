#pragma once
#include "forge/Recipe.hpp"
#include <functional>
namespace forge {
namespace gpu {
bool supportsRaytracing();
}
nlohmann::json inspectVisual(const RecipeResult& result, const std::string& directory,
                             const std::vector<std::string>& modes = {});
nlohmann::json capturePreview(const RecipeResult& result, const std::string& path, int frames,
                              int fps, const std::string& mode = "turntable",
                              std::function<RecipeResult(double)> frameSource = {},
                              bool follow = false);
nlohmann::json diffVisual(const RecipeResult& before, const RecipeResult& after,
                          const std::string& directory);
nlohmann::json renderImpostorAtlas(const RecipeResult& result, const std::string& directory,
                                   int grid = 4, int cellSize = 256);
} // namespace forge
