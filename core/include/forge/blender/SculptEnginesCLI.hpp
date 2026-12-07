#pragma once
#include <optional>

// Command-line entry for the ZBrush-plan engines (tessimate, density, density-remesh).
namespace forge::blender {
std::optional<int> sculptEnginesCommand(int argc, char** argv);
// Lets model-from-sheet build and fill subdivision levels (see forge/SculptLevelsHook.hpp).
void registerSculptLevelsHook();
} // namespace forge::blender
