#pragma once
#include "RigMath.hpp"
#include <nlohmann/json.hpp>

namespace forge::detail {
inline std::vector<Vec3> clothVertexNormals(const Mesh& mesh) {
    using namespace rigmath;
    std::vector<Vec3> normals(mesh.positions.size());
    for (size_t f = 0; f < mesh.triangles.size(); f += 3) {
        auto a = mesh.triangles[f], b = mesh.triangles[f + 1], c = mesh.triangles[f + 2];
        auto n =
            cross(mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[a]);
        for (auto i : {a, b, c})
            normals[i] = normals[i] + n;
    }
    return normals;
}

template <typename T>
size_t appendClothAccessor(nlohmann::json& doc, std::vector<uint8_t>& bin,
                           const std::vector<T>& values, size_t width, bool indices = false) {
    while (bin.size() % 4)
        bin.push_back(0);
    auto offset = bin.size(), bytes = values.size() * sizeof(T);
    auto* ptr = reinterpret_cast<const uint8_t*>(values.data());
    bin.insert(bin.end(), ptr, ptr + bytes);
    auto& views = doc.at("bufferViews");
    views.push_back({{"buffer", 0},
                     {"byteOffset", offset},
                     {"byteLength", bytes},
                     {"target", indices ? 34963 : 34962}});
    const char* kinds[] = {"", "SCALAR", "VEC2", "VEC3", "VEC4"};
    auto& accessors = doc.at("accessors");
    accessors.push_back({{"componentType", indices ? 5125 : 5126},
                         {"type", kinds[width]},
                         {"count", values.size() / width},
                         {"bufferView", views.size() - 1}});
    return accessors.size() - 1;
}

} // namespace forge::detail
