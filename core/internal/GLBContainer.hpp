#pragma once
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include "forge/Portable.hpp"
#include <vector>

namespace forge::detail {
inline bool writeEmbeddedGLB(const nlohmann::json& document, const std::vector<uint8_t>& data,
                             const std::string& path,
                             const std::function<bool(const std::string&)>& validate = {}) {
    std::string json = document.dump();
    while (json.size() % 4)
        json.push_back(' ');
    std::vector<uint8_t> bin = data;
    while (bin.size() % 4)
        bin.push_back(0);
    std::filesystem::path destination(path), staging = destination;

    if (destination.has_parent_path())
        std::filesystem::create_directories(destination.parent_path());
    if (28ull + json.size() + bin.size() > UINT32_MAX)
        throw std::length_error("GLB exceeds its 32-bit length limit");
    auto pattern = destination.string() + ".XXXXXX";
    if (!forge::makeUniqueFile(pattern))
        throw std::runtime_error("cannot stage GLB beside " + path);
    staging = pattern;
    try {
        std::ofstream out(staging, std::ios::binary | std::ios::trunc);
        auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
        u32(0x46546C67);
        u32(2);
        u32(uint32_t(12 + 8 + json.size() + 8 + bin.size()));
        u32(uint32_t(json.size()));
        u32(0x4E4F534A);
        out.write(json.data(), std::streamsize(json.size()));
        u32(uint32_t(bin.size()));
        u32(0x004E4942);
        out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
        out.close();
        if (!out)
            throw std::runtime_error("cannot write '" + path + "'");
        if (validate && !validate(staging.string())) {
            std::filesystem::remove(staging);
            return false;
        }
        forge::renameReplacing(staging, destination);
        return true;
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(staging, ec);
        throw;
    }
}

} // namespace forge::detail
