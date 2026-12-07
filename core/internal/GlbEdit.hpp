#pragma once
// Editing a self-contained .glb in place of its JSON: read attribute streams, add new ones,
// swap images, and write the file back with everything that is no longer used left out.
// Everything a tool does not touch (nodes, names, materials, extras, extensions) is carried
// across exactly as it was.
#include "forge/Portable.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::glbedit {
using J = nlohmann::json;

inline int componentsOf(const std::string& type) {
    if (type == "SCALAR") return 1;
    if (type == "VEC2") return 2;
    if (type == "VEC3") return 3;
    if (type == "VEC4") return 4;
    if (type == "MAT4") return 16;
    throw std::invalid_argument("Cannot carry a glTF accessor of type " + type);
}
inline size_t bytesOf(int componentType) {
    switch (componentType) {
    case 5120:
    case 5121: return 1;
    case 5122:
    case 5123: return 2;
    case 5125:
    case 5126: return 4;
    }
    throw std::invalid_argument("Unknown glTF component type " + std::to_string(componentType));
}

// One accessor as numbers, with enough kept to write it back in its own format.
struct Stream {
    int componentType{5126}, components{3};
    bool normalized{};
    std::string type{"VEC3"};
    size_t count{};
    std::vector<double> values; // count * components; normalised integers are already 0..1
    double& at(size_t element, int component) { return values[element * size_t(components) + size_t(component)]; }
    double at(size_t element, int component) const { return values[element * size_t(components) + size_t(component)]; }
};

using Matrix = std::array<double, 16>; // column-major, as glTF stores it

inline Matrix identity() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }
inline Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix out{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            double sum = 0;
            for (int k = 0; k < 4; ++k) sum += a[size_t(k * 4 + r)] * b[size_t(c * 4 + k)];
            out[size_t(c * 4 + r)] = sum;
        }
    return out;
}
inline Matrix localMatrix(const J& node) {
    if (node.contains("matrix")) {
        Matrix m;
        for (size_t i = 0; i < 16; ++i) m[i] = node["matrix"][i].get<double>();
        return m;
    }
    double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
    if (node.contains("translation"))
        for (size_t i = 0; i < 3; ++i) t[i] = node["translation"][i].get<double>();
    if (node.contains("rotation"))
        for (size_t i = 0; i < 4; ++i) q[i] = node["rotation"][i].get<double>();
    if (node.contains("scale"))
        for (size_t i = 0; i < 3; ++i) s[i] = node["scale"][i].get<double>();
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    return {(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0,
            2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0,
            2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0,
            t[0], t[1], t[2], 1};
}

class Editor {
  public:
    J json;

    Editor() {
        json = {
            {"asset", {{"version", "2.0"}, {"generator", "Forge Ultimate"}}},
            {"scene", 0},
            {"scenes", J::array({J::object({{"nodes", J::array()}})})},
            {"nodes", J::array()},
            {"meshes", J::array()},
            {"accessors", J::array()},
            {"bufferViews", J::array()},
            {"buffers", J::array()},
        };
        oldViews = J::array();
    }

    explicit Editor(const std::string& path) : source(path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::invalid_argument("Cannot open " + path);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto u32 = [&](size_t at) {
            if (at + 4 > bytes.size()) throw std::invalid_argument(path + " is cut short");
            uint32_t v;
            std::memcpy(&v, &bytes[at], 4);
            return v;
        };
        if (bytes.size() < 20 || u32(0) != 0x46546C67) throw std::invalid_argument(path + " is not a binary glTF (.glb) file");
        size_t at = 12;
        while (at + 8 <= bytes.size()) {
            const uint32_t size = u32(at), type = u32(at + 4);
            if (at + 8 + size > bytes.size()) throw std::invalid_argument(path + " is cut short");
            if (type == 0x4E4F534A) json = J::parse(bytes.begin() + std::ptrdiff_t(at + 8), bytes.begin() + std::ptrdiff_t(at + 8 + size));
            else if (type == 0x004E4942) old.assign(bytes.begin() + std::ptrdiff_t(at + 8), bytes.begin() + std::ptrdiff_t(at + 8 + size));
            at += 8 + size;
        }
        if (!json.is_object()) throw std::invalid_argument(path + " has no JSON part");
        for (const auto& buffer : json.value("buffers", J::array()))
            if (buffer.contains("uri")) throw std::invalid_argument(path + " points at outside files; a self-contained .glb is needed");
        if (json.contains("extensionsRequired"))
            for (const auto& extension : json["extensionsRequired"])
                if (extension == "KHR_draco_mesh_compression" || extension == "EXT_meshopt_compression")
                    throw std::invalid_argument("Cannot read compressed geometry (" + extension.get<std::string>() + ")");
        oldViews = json.value("bufferViews", J::array());
        if (!json.contains("accessors")) json["accessors"] = J::array();
    }

    Stream read(size_t accessorIndex) const {
        const J& accessor = json.at("accessors").at(accessorIndex);
        if (fresh.count(accessorIndex)) throw std::logic_error("reading an accessor added in this edit");
        if (accessor.contains("sparse") || !accessor.contains("bufferView")) throw std::invalid_argument("sparse accessors are not supported");
        Stream stream;
        stream.componentType = accessor.at("componentType");
        stream.type = accessor.at("type").get<std::string>();
        stream.components = componentsOf(stream.type);
        stream.normalized = accessor.value("normalized", false);
        stream.count = accessor.at("count");
        const J& view = oldViews.at(accessor["bufferView"].get<size_t>());
        const size_t width = bytesOf(stream.componentType), element = width * size_t(stream.components);
        const size_t stride = view.value("byteStride", size_t(0)) ? view["byteStride"].get<size_t>() : element;
        const size_t start = view.value("byteOffset", size_t(0)) + accessor.value("byteOffset", size_t(0));
        if (stream.count && start + (stream.count - 1) * stride + element > old.size()) throw std::invalid_argument("an accessor runs past the file");
        stream.values.resize(stream.count * size_t(stream.components));
        for (size_t i = 0; i < stream.count; ++i)
            for (int c = 0; c < stream.components; ++c) {
                const uint8_t* p = &old[start + i * stride + size_t(c) * width];
                double value = 0;
                switch (stream.componentType) {
                case 5120: value = stream.normalized ? std::max(-1.0, int8_t(*p) / 127.0) : int8_t(*p); break;
                case 5121: value = stream.normalized ? *p / 255.0 : *p; break;
                case 5122: {
                    int16_t v;
                    std::memcpy(&v, p, 2);
                    value = stream.normalized ? std::max(-1.0, v / 32767.0) : v;
                    break;
                }
                case 5123: {
                    uint16_t v;
                    std::memcpy(&v, p, 2);
                    value = stream.normalized ? v / 65535.0 : v;
                    break;
                }
                case 5125: {
                    uint32_t v;
                    std::memcpy(&v, p, 4);
                    value = v;
                    break;
                }
                default: {
                    float v;
                    std::memcpy(&v, p, 4);
                    value = v;
                }
                }
                stream.values[i * size_t(stream.components) + size_t(c)] = value;
            }
        return stream;
    }

    // Adds an accessor holding `stream` in its own component type. `target` is 34962 for vertex
    // data, 34963 for indices, 0 for anything else.
    size_t add(const Stream& stream, int target, bool bounds = false) {
        const size_t width = bytesOf(stream.componentType), element = width * size_t(stream.components);
        std::vector<uint8_t> packed(stream.count * element);
        for (size_t i = 0; i < stream.count * size_t(stream.components); ++i) {
            uint8_t* p = &packed[i * width];
            const double v = stream.values[i];
            switch (stream.componentType) {
            case 5120: *p = uint8_t(int8_t(std::lround(stream.normalized ? std::clamp(v, -1.0, 1.0) * 127 : v))); break;
            case 5121: *p = uint8_t(std::lround(stream.normalized ? std::clamp(v, 0.0, 1.0) * 255 : v)); break;
            case 5122: {
                const int16_t s = int16_t(std::lround(stream.normalized ? std::clamp(v, -1.0, 1.0) * 32767 : v));
                std::memcpy(p, &s, 2);
                break;
            }
            case 5123: {
                const uint16_t s = uint16_t(std::lround(stream.normalized ? std::clamp(v, 0.0, 1.0) * 65535 : v));
                std::memcpy(p, &s, 2);
                break;
            }
            case 5125: {
                const uint32_t s = uint32_t(std::llround(v));
                std::memcpy(p, &s, 4);
                break;
            }
            default: {
                const float s = float(v);
                std::memcpy(p, &s, 4);
            }
            }
        }
        J accessor = {{"bufferView", addView(packed.data(), packed.size(), target)}, {"componentType", stream.componentType},
                      {"count", stream.count}, {"type", stream.type}};
        if (stream.normalized) accessor["normalized"] = true;
        if (bounds && stream.count) {
            std::vector<double> low(size_t(stream.components), 1e300), high(size_t(stream.components), -1e300);
            for (size_t i = 0; i < stream.count; ++i)
                for (int c = 0; c < stream.components; ++c) {
                    // Bounds must match what is stored, so float data is rounded to float first.
                    const double v = stream.componentType == 5126 ? double(float(stream.at(i, c))) : stream.at(i, c);
                    low[size_t(c)] = std::min(low[size_t(c)], v);
                    high[size_t(c)] = std::max(high[size_t(c)], v);
                }
            accessor["min"] = low;
            accessor["max"] = high;
        }
        json["accessors"].push_back(accessor);
        fresh.insert(json["accessors"].size() - 1);
        return json["accessors"].size() - 1;
    }
    size_t addIndices(const std::vector<uint32_t>& indices, size_t vertexCount) {
        Stream stream;
        stream.type = "SCALAR";
        stream.components = 1;
        stream.componentType = vertexCount <= 65535 ? 5123 : 5125;
        stream.count = indices.size();
        stream.values.assign(indices.begin(), indices.end());
        return add(stream, 34963);
    }
    size_t addFloats(const std::vector<float>& values, const std::string& type, int target = 0, bool bounds = false) {
        Stream stream;
        stream.type = type;
        stream.components = componentsOf(type);
        stream.componentType = 5126;
        stream.count = values.size() / size_t(stream.components);
        stream.values.assign(values.begin(), values.end());
        return add(stream, target, bounds);
    }

    // The stored bytes of an embedded image (PNG, JPEG...).
    std::vector<uint8_t> imageBytes(size_t image) const {
        const J& entry = json.at("images").at(image);
        if (freshImages.count(image)) return freshImages.at(image);
        if (!entry.contains("bufferView")) throw std::invalid_argument("image " + std::to_string(image) + " is not stored inside the file");
        const J& view = oldViews.at(entry["bufferView"].get<size_t>());
        const size_t offset = view.value("byteOffset", size_t(0)), size = view.at("byteLength");
        if (offset + size > old.size()) throw std::invalid_argument("an image runs past the file");
        return {old.begin() + std::ptrdiff_t(offset), old.begin() + std::ptrdiff_t(offset + size)};
    }
    void replaceImage(size_t image, std::vector<uint8_t> bytes, const std::string& mimeType) {
        json.at("images").at(image)["mimeType"] = mimeType;
        freshImages[image] = std::move(bytes);
    }

    // World matrix of every node (parents applied).
    std::vector<Matrix> worldMatrices() const {
        const J& nodes = json.value("nodes", J::array());
        std::vector<int> parent(nodes.size(), -1);
        for (size_t n = 0; n < nodes.size(); ++n)
            for (const auto& child : nodes[n].value("children", J::array())) parent[child.get<size_t>()] = int(n);
        std::vector<Matrix> world(nodes.size());
        std::vector<uint8_t> done(nodes.size(), 0);
        for (size_t n = 0; n < nodes.size(); ++n) {
            std::vector<size_t> chain;
            for (int at = int(n); at >= 0 && !done[size_t(at)]; at = parent[size_t(at)]) chain.push_back(size_t(at));
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const Matrix local = localMatrix(nodes[*it]);
                world[*it] = parent[*it] >= 0 ? multiply(world[size_t(parent[*it])], local) : local;
                done[*it] = 1;
            }
        }
        return world;
    }

    // Writes the file, leaving out every accessor, view and byte nothing refers to any more.
    void write(const std::string& path) {
        if (!source.empty() && std::filesystem::exists(path) && std::filesystem::equivalent(source, path))
            throw std::invalid_argument("Will not overwrite the source file; choose another output path");
        std::vector<J*> references;
        if (json.contains("meshes"))
            for (auto& mesh : json["meshes"])
                for (auto& primitive : mesh["primitives"]) {
                    for (auto it = primitive["attributes"].begin(); it != primitive["attributes"].end(); ++it) references.push_back(&it.value());
                    if (primitive.contains("indices")) references.push_back(&primitive["indices"]);
                    if (primitive.contains("targets"))
                        for (auto& target : primitive["targets"])
                            for (auto it = target.begin(); it != target.end(); ++it) references.push_back(&it.value());
                }
        if (json.contains("skins"))
            for (auto& skin : json["skins"])
                if (skin.contains("inverseBindMatrices")) references.push_back(&skin["inverseBindMatrices"]);
        if (json.contains("animations"))
            for (auto& animation : json["animations"])
                for (auto& sampler : animation["samplers"]) {
                    references.push_back(&sampler["input"]);
                    references.push_back(&sampler["output"]);
                }
        if (json.contains("nodes"))
            for (auto& node : json["nodes"])
                if (node.contains("extensions") && node["extensions"].contains("EXT_mesh_gpu_instancing"))
                    for (auto it = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"].begin();
                         it != node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"].end(); ++it)
                        references.push_back(&it.value());
        // Views made in this edit come first in `views`; carried ones are appended after them.
        std::map<size_t, size_t> accessorMove, viewMove;
        J keptAccessors = J::array();
        auto carryView = [&](size_t index) {
            if (auto found = viewMove.find(index); found != viewMove.end()) return found->second;
            const J& view = oldViews.at(index);
            const size_t offset = view.value("byteOffset", size_t(0)), size = view.at("byteLength");
            if (offset + size > old.size()) throw std::invalid_argument("a buffer view runs past the file");
            const size_t moved = addView(&old[offset], size, view.value("target", 0));
            if (view.contains("byteStride")) views[moved]["byteStride"] = view["byteStride"];
            return viewMove[index] = moved;
        };
        for (J* reference : references) {
            const size_t index = reference->get<size_t>();
            if (!accessorMove.count(index)) {
                J accessor = json["accessors"].at(index);
                if (!fresh.count(index)) {
                    if (accessor.contains("bufferView")) accessor["bufferView"] = carryView(accessor["bufferView"].get<size_t>());
                    if (accessor.contains("sparse")) {
                        accessor["sparse"]["indices"]["bufferView"] = carryView(accessor["sparse"]["indices"]["bufferView"].get<size_t>());
                        accessor["sparse"]["values"]["bufferView"] = carryView(accessor["sparse"]["values"]["bufferView"].get<size_t>());
                    }
                }
                accessorMove[index] = keptAccessors.size();
                keptAccessors.push_back(accessor);
            }
            *reference = accessorMove[index];
        }
        json["accessors"] = keptAccessors;
        if (json.contains("images"))
            for (size_t i = 0; i < json["images"].size(); ++i) {
                J& image = json["images"][i];
                if (freshImages.count(i)) {
                    image.erase("uri");
                    image["bufferView"] = addView(freshImages[i].data(), freshImages[i].size(), 0);
                } else if (image.contains("bufferView"))
                    image["bufferView"] = carryView(image["bufferView"].get<size_t>());
            }
        json["bufferViews"] = views;
        while (bin.size() % 4) bin.push_back(0);
        json["buffers"] = J::array({{{"byteLength", bin.size()}}});

        std::string text = json.dump();
        while (text.size() % 4) text.push_back(' ');
        const uint32_t total = uint32_t(12 + 8 + text.size() + 8 + bin.size());
        const std::string temporary = path + ".writing";
        {
            std::ofstream out(temporary, std::ios::binary);
            if (!out) throw std::runtime_error("Cannot write " + path);
            auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
            u32(0x46546C67), u32(2), u32(total);
            u32(uint32_t(text.size())), u32(0x4E4F534A);
            out.write(text.data(), std::streamsize(text.size()));
            u32(uint32_t(bin.size())), u32(0x004E4942);
            out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
        }
        forge::renameReplacing(temporary, path);
    }

  private:
    std::string source;
    std::vector<uint8_t> old, bin;
    J oldViews, views = J::array();
    std::set<size_t> fresh;
    std::map<size_t, std::vector<uint8_t>> freshImages;

    size_t addView(const uint8_t* data, size_t size, int target) {
        while (bin.size() % 4) bin.push_back(0);
        J view = {{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", size}};
        if (target) view["target"] = target;
        bin.insert(bin.end(), data, data + size);
        views.push_back(view);
        return views.size() - 1;
    }
};

// A mesh takes the name of the node that shows it, since that is what the builder named.
inline std::string meshNameOf(const J& json, size_t mesh) {
    for (const auto& node : json.value("nodes", J::array()))
        if (node.contains("mesh") && node["mesh"].get<size_t>() == mesh && node.contains("name")) return node["name"].get<std::string>();
    return json["meshes"][mesh].value("name", "mesh " + std::to_string(mesh));
}
inline int nodeOfMesh(const J& json, size_t mesh) {
    const J& nodes = json.value("nodes", J::array());
    for (size_t n = 0; n < nodes.size(); ++n)
        if (nodes[n].contains("mesh") && nodes[n]["mesh"].get<size_t>() == mesh) return int(n);
    return -1;
}
// Edges that belong to one triangle only, after joining points that share a place: the rim of a
// hole or of an open sheet. Returns how many, and their total length.
template <typename Point>
inline size_t countOpenEdges(const std::vector<Point>& points, const std::vector<uint32_t>& triangles, double* totalLength = nullptr) {
    std::map<std::array<int64_t, 3>, uint32_t> place;
    std::vector<uint32_t> pointOf(points.size());
    for (size_t v = 0; v < points.size(); ++v) {
        const std::array<int64_t, 3> key{std::llround(points[v].x * 2e5), std::llround(points[v].y * 2e5), std::llround(points[v].z * 2e5)};
        pointOf[v] = place.try_emplace(key, uint32_t(place.size())).first->second;
    }
    std::map<std::pair<uint32_t, uint32_t>, std::pair<int, double>> edges;
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
        const uint32_t p[3] = {pointOf[triangles[t]], pointOf[triangles[t + 1]], pointOf[triangles[t + 2]]};
        if (p[0] == p[1] || p[1] == p[2] || p[0] == p[2]) continue;
        for (int k = 0; k < 3; ++k) {
            const auto& a = points[triangles[t + size_t(k)]];
            const auto& b = points[triangles[t + size_t((k + 1) % 3)]];
            auto& edge = edges[std::minmax(p[k], p[(k + 1) % 3])];
            ++edge.first;
            edge.second = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
        }
    }
    size_t open = 0;
    double length = 0;
    for (const auto& [key, edge] : edges)
        if (edge.first == 1) ++open, length += edge.second;
    if (totalLength) *totalLength = length;
    return open;
}
} // namespace forge::glbedit
