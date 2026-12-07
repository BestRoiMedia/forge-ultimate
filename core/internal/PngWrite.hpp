#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <zlib.h>
namespace forge::detail {
// A PNG with no colour-management chunks, so every engine reads the stored numbers as they are.
inline std::vector<uint8_t> png(size_t width, size_t height, int channels, int bits, const std::vector<uint8_t>& samples) {
    const size_t rowBytes = width * size_t(channels) * size_t(bits / 8);
    std::vector<uint8_t> raw((rowBytes + 1) * height);
    for (size_t y = 0; y < height; ++y)
        std::memcpy(&raw[y * (rowBytes + 1) + 1], &samples[y * rowBytes], rowBytes);
    uLongf packedSize = compressBound(uLong(raw.size()));
    std::vector<uint8_t> packed(packedSize);
    if (compress2(packed.data(), &packedSize, raw.data(), uLong(raw.size()), 6) != Z_OK)
        throw std::runtime_error("crowd_bake could not compress a texture");
    packed.resize(packedSize);
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        const uint32_t n = uint32_t(data.size());
        const uint8_t length[4] = {uint8_t(n >> 24), uint8_t(n >> 16), uint8_t(n >> 8), uint8_t(n)};
        out.insert(out.end(), length, length + 4);
        std::vector<uint8_t> body(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        out.insert(out.end(), body.begin(), body.end());
        const uint32_t c = uint32_t(crc32(0, body.data(), uInt(body.size())));
        const uint8_t check[4] = {uint8_t(c >> 24), uint8_t(c >> 16), uint8_t(c >> 8), uint8_t(c)};
        out.insert(out.end(), check, check + 4);
    };
    std::vector<uint8_t> header(13);
    for (int k = 0; k < 4; ++k) {
        header[size_t(k)] = uint8_t(width >> (24 - 8 * k));
        header[size_t(4 + k)] = uint8_t(height >> (24 - 8 * k));
    }
    header[8] = uint8_t(bits);
    header[9] = channels == 4 ? 6 : 2; // RGBA or RGB
    chunk("IHDR", header);
    chunk("IDAT", packed);
    chunk("IEND", {});
    return out;
}
} // namespace forge::detail
