#pragma once
#include <nlohmann/json.hpp>
#include <string>

// Hook so model-from-sheet (reference-review library) can use the ZBrush-plan tools (blender library) without a
// circular link: the blender library registers the function at start-up.
//   mode "build": IN = hull GLB, OUT = GLB whose layer `layer` is a clean quad base with subdivision levels, the top
//                 level fitted to the hull (shape and colour). Options: top_edge_mm, levels.
//   mode "store": IN = the levels GLB from "build", OUT = same with the sculpted surface from options.detailed
//                 projected into every level (broad forms low, detail high).
namespace forge {
using SculptLevelsHookFn = nlohmann::json (*)(const std::string& mode, const std::string& in, const std::string& out,
                                              const std::string& layer, const nlohmann::json& options);
void setSculptLevelsHook(SculptLevelsHookFn fn);
SculptLevelsHookFn getSculptLevelsHook();
} // namespace forge
