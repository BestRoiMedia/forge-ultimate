#pragma once
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// `reference-panel`: make a piece of cloth the drawing shows into a real, separate part.
//
// When a critique finds cloth that exists in a drawing but only as paint on the model (a torn
// skirt panel, a hanging strap end), the agent points at it: its outline, traced roughly,
// or a spot on it and a box round it. The outline is pulled onto the edges actually drawn, holes
// seen through the cloth are cut, and built as a thin sheet hung just in front of the surface already there, coloured
// from the drawing. It is a part of its own, so `layer-rig --cloth` can let it swing.
namespace forge {
struct PanelOptions {
    std::string view;                         // which drawing
    std::string name{"cloth_panel"};          // name of the new part
    std::vector<std::array<double, 2>> outline; // the cloth's outline as the agent sees it, in the sheet's pixels;
                                                // it is pulled onto the nearest drawn edge
    std::vector<std::array<double, 2>> seeds; // or: spots on the cloth, for cloth whose colour differs from what is behind it
    std::array<double, 4> within{{0, 0, 0, 0}}; // box round the cloth, in the sheet's pixels
    double tolerance{30};                     // how far a colour may be from the spots' colour (0-255 scale)
    double offsetMm{8};                       // gap between the panel and the surface behind it
    double thicknessMm{3};
    double snapPx{5};                         // how far the outline may move to reach a drawn edge
    bool hangs{true};                         // the panel hangs plumb from its top instead of hugging what is behind it
    double keepHolesAboveMm2{60};             // smaller gaps in the cloth are filled as drawing noise
};
nlohmann::json buildPanelFromReference(const std::string& inputGLB, const nlohmann::json& views, const std::string& baseDirectory,
                                       const std::string& outputGLB, const PanelOptions& options);
} // namespace forge
