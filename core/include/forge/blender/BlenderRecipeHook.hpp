#pragma once
#include "forge/Semantic.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge::blender {

using RecipeOpHookFn = bool (*)(const std::string& op,
                                const nlohmann::json& node,
                                const std::vector<const Asset*>& inputAssets,
                                const std::string& baseDir,
                                Asset& outAsset);

using RecipeRequireHookFn = bool (*)(const std::string& checkType,
                                     const nlohmann::json& spec,
                                     const Asset* a,
                                     const Asset* b,
                                     double& outMeasured,
                                     nlohmann::json& outDetails);

void setBlenderRecipeHooks(RecipeOpHookFn opHook, RecipeRequireHookFn reqHook);
RecipeOpHookFn getBlenderRecipeOpHook();
RecipeRequireHookFn getBlenderRecipeRequireHook();

} // namespace forge::blender
