#pragma once
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace forge {
// Black stroke opacity in source pixel order. This tracer needs no model or network.
std::vector<uint8_t> referenceLineInk(const std::vector<uint8_t>& rgb, int width, int height);

// macOS. RGB8 in upright, top-to-bottom source coordinates.
std::vector<uint8_t> loadReferenceRGB(const std::string& sourceImage, int& width, int& height);

// macOS. Decode in display orientation and write a full-resolution transparent PNG atomically.
// Empty modelPath selects the installed local model if present. "builtin" selects native contours.
nlohmann::json generateReferencePair(const std::string& sourceImage, const std::string& linePNG,
                                     const std::string& modelPath = {});
} // namespace forge
