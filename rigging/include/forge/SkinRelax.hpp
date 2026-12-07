#pragma once
#include <nlohmann/json.hpp>
#include <string>
namespace forge {
// Auto-rigged characters often have weight cliffs: neighbouring points on the surface that
// follow different bones, typically where an arm rested against the body in the rest pose.
// A cliff tears the mesh when the limb moves away. This finds those edges, smooths the
// weights across them and a few rings around them, and writes a copy of the GLB with only
// its skin weights changed. Points that mostly follow short bones (fingers, toes) are left
// alone so they stay crisp.
struct SkinRelaxOptions {
    double cliff{0.45};        // weight difference across one edge that counts as a cliff (0..2)
    int rings{2};              // neighbours around a cliff that are smoothed with it
    int iterations{8};
    int rounds{3};             // find and smooth again while cliffs remain
    double fineBoneFraction{0.04}; // bones shorter than this share of the height are fine detail
};
nlohmann::json relaxSkinWeightsGLB(const std::string& inputGLB, const std::string& outputGLB,
                                   const SkinRelaxOptions& options = {});
} // namespace forge
