#pragma once
#include "forge/Core.hpp"
#include <array>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// `reference-emboss`: turn detail that is only painted on a model into real shape.
//
// Where `reference-agreement` reports drawn edges as "painted only" (wraps, seams and folds that
// exist in the colour but not in the surface), this refines the surface there and pushes it in
// and out by a few millimetres, following the light and dark of the calibrated drawings. Every
// drawing that faces a spot contributes; a spot no drawing faces can borrow from its mirror
// image. Outline, texture layout, materials and every other part are left alone.
namespace forge {
struct EmbossOptions {
    std::vector<std::string> meshes;  // parts to work on; empty means every part
    std::vector<std::string> regions; // named regions of the views file; empty means everywhere
    double depthMm{3.5};              // furthest the surface moves, in or out
    double detailMm{3.0};             // triangle edges are refined to this length
    double fineSigmaPx{1.0};          // drawn detail finer than this is treated as noise
    double coarseSigmaPx{10.0};       // light and dark broader than this is treated as lighting
    double contrast{.3};              // relative brightness change that reaches full depth
    double ignoreBelow{.25};          // share of `contrast` below which a change is left as paint
    bool mirrorUnseen{true};          // a spot no drawing faces borrows from its mirror image (x -> -x)
    size_t maxTriangles{2500000};     // refuse to grow one part beyond this
    // Set by reference-raise: which points to work on and how far each moves along its normal
    // (metres), in place of reading light and dark from the drawings.
    std::function<bool(Vec3)> choose;
    std::function<double(Vec3 point, Vec3 normal)> moveBy;
};
nlohmann::json embossFromReference(const std::string& inputGLB, const nlohmann::json& views, const std::string& baseDirectory,
                                   const std::string& outputGLB, const EmbossOptions& options = {});

// `reference-raise`: make a region stand proud as a solid form.
//
// Embossing engraves edges a few millimetres deep. A pouch, a plate or a belt is not an engraved
// outline: the whole thing stands out from what is behind it. The agent traces the region on one
// drawing and says how far it stands out; the surface inside the outline, as seen from that
// drawing, is pushed out by that much, with a rounded shoulder at the edge. A negative height
// presses a region in.
struct RaiseOptions {
    std::string view;
    std::vector<std::array<double, 2>> outline; // in the sheet's pixels
    double heightMm{12};
    double shoulderMm{5};  // how wide the rounded edge is
    double detailMm{3};
    std::vector<std::string> meshes;
};
nlohmann::json raiseFromReference(const std::string& inputGLB, const nlohmann::json& views, const std::string& baseDirectory,
                                  const std::string& outputGLB, const RaiseOptions& options);
} // namespace forge
