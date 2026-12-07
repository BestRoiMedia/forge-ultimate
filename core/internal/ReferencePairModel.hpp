#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace forge {
std::vector<uint8_t> predictReferenceInk(const std::vector<uint8_t>& rgb, int width, int height,
                                         const std::string& modelPath);
}
