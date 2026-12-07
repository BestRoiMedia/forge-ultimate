#pragma once
#include "forge/Core.hpp"
#include <cstdint>
#include <string>

namespace forge {

struct DisplaceOptions {
    std::string field{"reaction_diffusion"}; // reaction_diffusion, strata_erosion, fluted,
                                             // tsuka_wrap, cellular_cracks
    double amplitudeM{0.006};
    double frequency{12.0};
    int octaves{3};
    int lobes{12}; // for fluted / tsuka_wrap angular periodicity
    uint32_t seed{7};
};

Mesh displaceByMathematicalField(const Mesh& input, const DisplaceOptions& opts = {});

} // namespace forge
