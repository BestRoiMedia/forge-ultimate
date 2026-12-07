#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// `shadow-lift`: take painted-in shadow out of a model's colour maps.
//
// A colour map made from lit drawings carries their shadows: the dark under a skirt, the dim side
// of a leg. A game engine then adds its own shadows on top and the model goes muddy. This finds
// areas that are darker than the same material around them over a wide stretch, and brightens
// them towards it. Fine dark lines (seams, creases) and real colour changes are left alone.
// Only base-colour images change; shape, layout and every other map stay as they were.
namespace forge {
struct ShadowLiftOptions {
    std::vector<std::string> meshes; // parts whose colour maps to treat; empty means all
    double strength{1.0};            // 0 leaves the colour alone, 1 lifts shadow fully to its surroundings
    double maxGain{2.5};             // never brighten by more than this factor
    double localShare{.025};         // size of "this spot", as a share of the image width
    double wideShare{.14};           // size of "its surroundings"
};
nlohmann::json liftPaintedShadow(const std::string& inputGLB, const std::string& outputGLB, const ShadowLiftOptions& options = {});
} // namespace forge
