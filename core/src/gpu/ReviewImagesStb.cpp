// Portable image decoding for the reference review pipeline (non-Apple builds; macOS uses ImageIO in
// ReferenceReviewImages.mm). stb_image (public domain / MIT), straight (non-premultiplied) RGBA 8-bit.
#include "forge/ReferenceReview.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_GIF
#define STBI_NO_PSD
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "stb_image.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace forge {
bool decodeReviewImage(const uint8_t* bytes, size_t size, ReviewImage& out) {
    int w = 0, h = 0, n = 0;
    unsigned char* px = stbi_load_from_memory(bytes, int(size), &w, &h, &n, 4);
    if (!px) return false;
    out.width = w;
    out.height = h;
    out.rgba.assign(px, px + size_t(w) * size_t(h) * 4);
    stbi_image_free(px);
    return true;
}

ReviewImage loadReviewImage(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("Cannot open image " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    ReviewImage image;
    if (bytes.empty() || !decodeReviewImage(bytes.data(), bytes.size(), image)) throw std::invalid_argument("Cannot decode image " + path);
    return image;
}
} // namespace forge
