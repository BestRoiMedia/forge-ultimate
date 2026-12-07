#pragma once
#include <nlohmann/json.hpp>
#include <string>

// `surface-check` and `paint-gaps`: no holes and no blank patches on a finished character.
//
// A character can look whole from the four drawn sides and still have faults that show the moment
// it moves or is seen from below: a hole in the surface, or a patch of surface whose colour map was
// never painted (between the legs, under a shell) and shows the map's blank background instead.
// `surface-check` finds both. `paint-gaps` fills the blank patches with the colour of the painted
// surface around them, spread across the model's surface rather than across the flat map, so the
// fill crosses the map's seams.
namespace forge {
// Reads a model and reports, per part: rims of open surface (and which look like holes), and how
// much of the surface has no paint. Changes nothing.
nlohmann::json checkSurface(const std::string& glbPath);
// Writes a copy with the unpainted patches of every colour map filled in.
nlohmann::json paintGaps(const std::string& inputGLB, const std::string& outputGLB);
} // namespace forge
