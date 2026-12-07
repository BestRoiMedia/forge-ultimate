#pragma once
#include "forge/Core.hpp"
#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>

namespace forge::detail {
struct FloorFootprint {
    double x, z, halfX, halfZ;
};

// The support plane is implemented as a finite Jolt slab. Cover the simulated
// geometry wherever it was authored, with room around it for horizontal motion.
inline FloorFootprint floorFootprint(std::span<const Mesh> meshes, double margin) {
    double minX = std::numeric_limits<double>::infinity(), minZ = minX;
    double maxX = -minX, maxZ = -minZ;
    for (const auto& mesh : meshes) {
        for (const auto& p : mesh.positions) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            minZ = std::min(minZ, p.z);
            maxZ = std::max(maxZ, p.z);
        }
    }
    if (maxX < minX)
        throw std::invalid_argument("floor simulation needs nonempty geometry");
    return {(maxX + minX) * .5, (maxZ + minZ) * .5, (maxX - minX) * .5 + margin,
            (maxZ - minZ) * .5 + margin};
}
} // namespace forge::detail
