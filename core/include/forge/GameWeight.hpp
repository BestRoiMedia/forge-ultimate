#pragma once
#include <map>
#include <nlohmann/json.hpp>
#include <string>

// `game-weight`: a lighter copy of a finished, layered GLB for use in a game.
//
// Every part keeps its own node, name, material, textures and texture layout; only the triangle
// count changes. Skin weights, when present, are carried along. The source file is never changed.
// The result is then drawn beside the source from eight directions and the difference measured.
namespace forge {
struct GameWeightOptions {
    size_t triangles{60000};                 // budget for the whole model
    std::map<std::string, size_t> partBudget; // mesh name -> triangles, overriding its share
    double maxErrorFraction{.02};            // how far a part's surface may move, of that part's size
    size_t partFloor{300};                   // no part is cut below this (or its own count)
};
nlohmann::json makeGameWeight(const std::string& inputGLB, const std::string& outputGLB, const GameWeightOptions& options = {});
} // namespace forge
