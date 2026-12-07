#pragma once
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// `reference-views` and `reference-hull`: from a turnaround sheet to a first whole-body model,
// with nothing written by hand for the character.
//
// `reference-views` finds the figures on a sheet, measures each one's scale and floor line from
// the stated height, and works out where the body's centre line sits in each view by trying
// positions and keeping the one where the views agree most.
// `reference-hull` carves the space that lies inside every outline at once, rounds each limb and
// the torso (outlines alone give boxes), smooths the result into one closed surface and colours
// it from whichever drawing faces each spot most squarely.
//
// The result is a starting model: one fused surface with the right outline from every drawn side
// and the right colours, no layers, and no detail finer than the outline. The finishing tools
// (reference-emboss, reference-critique, reference-panel, layer-rig) take it from there.
namespace forge {
struct SheetViewsOptions {
    std::vector<std::string> roles; // one per figure, left to right: front, profile, rear, three-quarter, or a yaw in degrees
    double heightM{1.78};
    std::vector<int> splits;        // optional: x pixels where one figure ends and the next begins
};
nlohmann::json viewsFromSheet(const std::string& sheetPath, const SheetViewsOptions& options);

struct HullOptions {
    double voxelMm{4};
    double limbRoundness{1.25}; // how deep a limb may be compared with its width
    std::string name{"body"};
    bool roundLimbs{true};      // false for hard objects and buildings, whose corners are meant to be square
};
nlohmann::json buildHullFromReference(const nlohmann::json& views, const std::string& baseDirectory, const std::string& outputGLB, const HullOptions& options = {});

// Measure near-horizontal shelf bands (`|n_y| > 0.985`) across the central trunk (`|x| < 0.19 * height`, height fraction 0.56..0.83).
nlohmann::json computeTorsoShelfDiagnostic(const std::string& glbPath, const std::string& bodyMeshName = "body");

// `reference-paint`: give every part that has no colour map one, painted from the drawings.
// Each part is unwrapped, and each texel takes the drawing that faces it most squarely and can
// see it; what no drawing shows keeps the part's own point colours. Colour then no longer
// depends on how many triangles the part has, so it survives `game-weight`.
struct PaintOptions {
    int size{2048};
    // A fuller-detail copy of the same model. Its surface directions are baked into a normal map,
    // so the lighter model is lit as if it still had that detail.
    std::string detailFrom;
    // Part name -> what it is made of: metal, wood, leather, cloth, skin, bone. Sets how rough and
    // how metallic the part is. Parts not named are judged texel by texel from their colour.
    std::map<std::string, std::string> material;
    // A multi-part model of the same character in the same place (e.g. the guide a learned shape was sculpted from):
    // each texel takes the roughness and metal of the guide part nearest to it, instead of guessing them from its
    // colour (which reads olive skin under warm light as brass).
    std::string materialFrom;
    // How strongly the best-facing, agreeing drawing wins a texel over the others (0: plain weighted average). 8 is
    // the Three.js build's setting: crisp single-drawing colour, soft only where drawings agree.
    double sharpen{8};
    // Fine bump from the drawings' own shading (luma minus its average over bumpRadiusPx): how far the surface leans
    // per unit of luma change per drawing pixel. 0 turns it off.
    double shadingBump{0};
    double bumpRadiusPx{4};
};
nlohmann::json paintFromReference(const std::string& inputGLB, const nlohmann::json& views, const std::string& baseDirectory,
                                  const std::string& outputGLB, const PaintOptions& options = {});
// Apply reviewed, visible drawing polygons to the metallic/roughness atlas of an existing GLB.
nlohmann::json applyReferenceMaterialRegions(const std::string& inputGLB, const nlohmann::json& views, const std::string& baseDirectory,
                                           const std::string& outputGLB);
} // namespace forge
