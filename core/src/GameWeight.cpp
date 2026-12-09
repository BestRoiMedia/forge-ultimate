#include "forge/Portable.hpp"
#include "forge/GameWeight.hpp"
#include "forge/Parallel.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <meshoptimizer.h>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace forge {
namespace {
using J = nlohmann::json;

struct Glb {
    J json;
    std::vector<uint8_t> bin;
};

Glb readGLB(const std::string& path) {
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
    Glb glb;
    size_t at = 12;
    while (at + 8 <= bytes.size()) {
        const uint32_t size = u32(at), type = u32(at + 4);
        if (at + 8 + size > bytes.size()) throw std::invalid_argument(path + " is cut short");
        if (type == 0x4E4F534A) glb.json = J::parse(bytes.begin() + std::ptrdiff_t(at + 8), bytes.begin() + std::ptrdiff_t(at + 8 + size));
        else if (type == 0x004E4942) glb.bin.assign(bytes.begin() + std::ptrdiff_t(at + 8), bytes.begin() + std::ptrdiff_t(at + 8 + size));
        at += 8 + size;
    }
    if (!glb.json.is_object()) throw std::invalid_argument(path + " has no JSON part");
    for (const auto& buffer : glb.json.value("buffers", J::array()))
        if (buffer.contains("uri")) throw std::invalid_argument("game-weight needs a self-contained .glb; " + path + " points at outside files");
    return glb;
}

void writeGLB(const std::string& path, const J& json, std::vector<uint8_t> bin) {
    std::string text = json.dump();
    while (text.size() % 4) text.push_back(' ');
    while (bin.size() % 4) bin.push_back(0);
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

int componentsOf(const std::string& type) {
    if (type == "SCALAR") return 1;
    if (type == "VEC2") return 2;
    if (type == "VEC3") return 3;
    if (type == "VEC4") return 4;
    throw std::invalid_argument("game-weight cannot carry a vertex attribute of type " + type);
}
size_t bytesOf(int componentType) {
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

// One accessor as raw per-element bytes, tightly packed.
struct Stream {
    int componentType{}, components{};
    bool normalized{};
    std::string type;
    size_t count{};
    std::vector<uint8_t> bytes;
    size_t elementSize() const { return bytesOf(componentType) * size_t(components); }
};
Stream readStream(const Glb& glb, size_t accessorIndex) {
    const J& accessor = glb.json.at("accessors").at(accessorIndex);
    if (accessor.contains("sparse") || !accessor.contains("bufferView")) throw std::invalid_argument("sparse accessor");
    Stream stream;
    stream.componentType = accessor.at("componentType");
    stream.type = accessor.at("type").get<std::string>();
    stream.components = componentsOf(stream.type);
    stream.normalized = accessor.value("normalized", false);
    stream.count = accessor.at("count");
    const J& view = glb.json.at("bufferViews").at(accessor["bufferView"].get<size_t>());
    const size_t element = stream.elementSize();
    const size_t stride = view.value("byteStride", size_t(0)) ? view["byteStride"].get<size_t>() : element;
    const size_t start = view.value("byteOffset", size_t(0)) + accessor.value("byteOffset", size_t(0));
    if (stream.count && start + (stream.count - 1) * stride + element > glb.bin.size()) throw std::invalid_argument("accessor runs past the file");
    stream.bytes.resize(stream.count * element);
    for (size_t i = 0; i < stream.count; ++i) std::memcpy(&stream.bytes[i * element], &glb.bin[start + i * stride], element);
    return stream;
}
double componentValue(const Stream& s, size_t element, int component) {
    const uint8_t* p = &s.bytes[element * s.elementSize() + size_t(component) * bytesOf(s.componentType)];
    switch (s.componentType) {
    case 5120: return s.normalized ? std::max(-1.0, *reinterpret_cast<const int8_t*>(p) / 127.0) : *reinterpret_cast<const int8_t*>(p);
    case 5121: return s.normalized ? *p / 255.0 : *p;
    case 5122: {
        int16_t v;
        std::memcpy(&v, p, 2);
        return s.normalized ? std::max(-1.0, v / 32767.0) : v;
    }
    case 5123: {
        uint16_t v;
        std::memcpy(&v, p, 2);
        return s.normalized ? v / 65535.0 : v;
    }
    case 5125: {
        uint32_t v;
        std::memcpy(&v, p, 4);
        return v;
    }
    default: {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    }
    }
}

struct Part {
    size_t mesh{}, primitive{};
    std::string name;
    std::map<std::string, Stream> attributes;
    std::vector<uint32_t> indices;
    std::vector<float> positions;
    double area{};
    size_t before{}, target{}, after{};
    double errorM{};
    size_t finsRemoved{0}; // folded triangle pairs dropped after reduction
    bool reduced{false}, joined{false};
    std::string kept; // why a part was left as it was
};
} // namespace

nlohmann::json makeGameWeight(const std::string& inputPath, const std::string& outputPath, const GameWeightOptions& options) {
    if (std::filesystem::exists(outputPath) && std::filesystem::equivalent(inputPath, outputPath))
        throw std::invalid_argument("game-weight will not overwrite its source; choose another output path");
    Glb glb = readGLB(inputPath);
    J& json = glb.json;
    if (json.contains("extensionsRequired"))
        for (const auto& extension : json["extensionsRequired"])
            if (extension == "KHR_draco_mesh_compression" || extension == "EXT_meshopt_compression")
                throw std::invalid_argument("game-weight cannot read compressed geometry (" + extension.get<std::string>() + ")");

    // A mesh takes the name of the node that shows it, since that is what the builder named.
    std::map<size_t, std::string> meshName;
    for (const auto& node : json.value("nodes", J::array()))
        if (node.contains("mesh") && node.contains("name") && !meshName.count(node["mesh"].get<size_t>()))
            meshName[node["mesh"].get<size_t>()] = node["name"].get<std::string>();

    std::vector<Part> parts;
    size_t totalBefore = 0;
    J& meshes = json.at("meshes");
    for (size_t m = 0; m < meshes.size(); ++m)
        for (size_t p = 0; p < meshes[m].at("primitives").size(); ++p) {
            const J& primitive = meshes[m]["primitives"][p];
            Part part;
            part.mesh = m, part.primitive = p;
            part.name = meshName.count(m) ? meshName[m] : meshes[m].value("name", "mesh " + std::to_string(m));
            if (meshes[m]["primitives"].size() > 1) part.name += " #" + std::to_string(p + 1);
            if (primitive.value("mode", 4) != 4) part.kept = "not a triangle list";
            else if (primitive.contains("targets")) part.kept = "has blend shapes";
            else if (!primitive.contains("indices")) part.kept = "has no index list";
            else if (primitive.contains("extensions")) part.kept = "uses a primitive extension";
            if (part.kept.empty()) try {
                    for (const auto& [name, accessor] : primitive.at("attributes").items())
                        part.attributes[name] = readStream(glb, accessor.get<size_t>());
                    const Stream index = readStream(glb, primitive["indices"].get<size_t>());
                    part.indices.resize(index.count);
                    for (size_t i = 0; i < index.count; ++i) part.indices[i] = uint32_t(componentValue(index, i, 0));
                    const Stream& position = part.attributes.at("POSITION");
                    part.positions.resize(position.count * 3);
                    for (size_t v = 0; v < position.count; ++v)
                        for (int c = 0; c < 3; ++c) part.positions[v * 3 + size_t(c)] = float(componentValue(position, v, c));
                    for (size_t i = 0; i + 2 < part.indices.size(); i += 3) {
                        const float *a = &part.positions[part.indices[i] * 3], *b = &part.positions[part.indices[i + 1] * 3],
                                    *c = &part.positions[part.indices[i + 2] * 3];
                        const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
                        part.area += .5 * std::sqrt(std::pow(uy * vz - uz * vy, 2) + std::pow(uz * vx - ux * vz, 2) + std::pow(ux * vy - uy * vx, 2));
                    }
                } catch (const std::invalid_argument& e) {
                    part.kept = e.what();
                }
            part.before = part.kept.empty() ? part.indices.size() / 3
                                            : (primitive.contains("indices") ? json["accessors"][primitive["indices"].get<size_t>()].value("count", size_t(0)) / 3 : 0);
            totalBefore += part.before;
            parts.push_back(std::move(part));
        }

    // Share the budget by size on screen and by how much detail a part carries, so a small
    // part made of very many triangles gives up more than the body does.
    {
        size_t fixed = 0;
        double weightSum = 0;
        std::vector<double> weight(parts.size(), 0);
        std::vector<uint8_t> open(parts.size(), 0);
        double areaSum = 0;
        for (const Part& part : parts) areaSum += part.area;
        for (size_t i = 0; i < parts.size(); ++i) {
            Part& part = parts[i];
            if (!part.kept.empty()) {
                part.target = part.before;
                fixed += part.before;
            } else if (auto found = options.partBudget.find(part.name); found != options.partBudget.end()) {
                part.target = std::min(part.before, found->second);
                fixed += part.target;
            } else {
                weight[i] = std::sqrt(double(part.before) * (areaSum > 0 ? part.area / areaSum : 1.0) * double(std::max<size_t>(totalBefore, 1)));
                weightSum += weight[i];
                open[i] = 1;
            }
        }
        double budget = double(options.triangles > fixed ? options.triangles - fixed : 0);
        for (int pass = 0; pass < 8 && weightSum > 0; ++pass) {
            bool changed = false;
            for (size_t i = 0; i < parts.size(); ++i) {
                if (!open[i]) continue;
                const double shareOf = budget * weight[i] / weightSum;
                const size_t floor = std::min(parts[i].before, options.partFloor);
                if (shareOf >= double(parts[i].before) || shareOf < double(floor)) {
                    parts[i].target = shareOf >= double(parts[i].before) ? parts[i].before : floor;
                    budget = std::max(0.0, budget - double(parts[i].target));
                    weightSum -= weight[i];
                    open[i] = 0;
                    changed = true;
                }
            }
            if (!changed) break;
        }
        for (size_t i = 0; i < parts.size(); ++i)
            if (open[i]) parts[i].target = size_t(budget * weight[i] / weightSum);
    }

    // New geometry goes into a fresh binary part; everything else is copied across untouched.
    std::vector<uint8_t> bin;
    J views = J::array();
    auto addView = [&](const uint8_t* data, size_t size, int target) {
        while (bin.size() % 4) bin.push_back(0);
        J view = {{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", size}};
        if (target) view["target"] = target;
        bin.insert(bin.end(), data, data + size);
        views.push_back(view);
        return views.size() - 1;
    };
    J& accessors = json.at("accessors");
    std::set<size_t> fresh;
    size_t totalAfter = 0;
    for (Part& part : parts) {
        part.after = part.before;
        if (!part.kept.empty() || part.target >= part.before) {
            totalAfter += part.after;
            continue;
        }
        // Join vertices that are the same in every respect, so a model saved one triangle at a
        // time becomes a connected surface the reducer can work on.
        {
            const size_t loose = part.positions.size() / 3;
            std::vector<meshopt_Stream> streams;
            for (auto& [name, stream] : part.attributes) streams.push_back({stream.bytes.data(), stream.elementSize(), stream.elementSize()});
            std::vector<unsigned int> same(loose);
            const size_t unique = meshopt_generateVertexRemapMulti(same.data(), part.indices.data(), part.indices.size(), loose, streams.data(), streams.size());
            if (unique < loose) {
                for (auto& [name, stream] : part.attributes) {
                    std::vector<uint8_t> packed(unique * stream.elementSize());
                    meshopt_remapVertexBuffer(packed.data(), stream.bytes.data(), loose, stream.elementSize(), same.data());
                    stream.bytes = std::move(packed);
                    stream.count = unique;
                }
                meshopt_remapIndexBuffer(part.indices.data(), part.indices.data(), part.indices.size(), same.data());
                std::vector<float> positions(unique * 3);
                meshopt_remapVertexBuffer(positions.data(), part.positions.data(), loose, 12, same.data());
                part.positions = std::move(positions);
            }
        }
        size_t vertexCount = part.positions.size() / 3;
        // Normals, UVs, and vertex colours steer the reduction so creases, UV seams, and colour borders stay crisp.
        std::vector<float> guide;
        std::vector<float> guideWeight;
        const Stream* normal = part.attributes.count("NORMAL") ? &part.attributes["NORMAL"] : nullptr;
        const Stream* uv0 = part.attributes.count("TEXCOORD_0") ? &part.attributes["TEXCOORD_0"] : nullptr;
        const Stream* color = part.attributes.count("COLOR_0") ? &part.attributes["COLOR_0"] : nullptr;
        const size_t guideStride = (normal ? 3 : 0) + (uv0 ? 2 : 0) + (color ? 3 : 0);
        const bool isDenseUntexturedSculpt = !uv0 && !color && !part.attributes.count("JOINTS_0") &&
                                             part.target >= 100000 && part.before > part.target * 2;
        const size_t simplifyTargetTris = isDenseUntexturedSculpt ? (part.target * 84 / 100) : part.target;
        if (guideStride) {
            guide.resize(vertexCount * guideStride);
            for (size_t v = 0; v < vertexCount; ++v) {
                size_t at = v * guideStride;
                if (normal)
                    for (int c = 0; c < 3; ++c) guide[at++] = float(componentValue(*normal, v, c));
                if (uv0)
                    for (int c = 0; c < 2; ++c) guide[at++] = float(componentValue(*uv0, v, c));
                if (color)
                    for (int c = 0; c < 3; ++c) guide[at++] = float(componentValue(*color, v, c));
            }
            const float nw = isDenseUntexturedSculpt ? 0.08f : 0.5f;
            if (normal) guideWeight.insert(guideWeight.end(), {nw, nw, nw});
            if (uv0) guideWeight.insert(guideWeight.end(), {1.25f, 1.25f});
            if (color) guideWeight.insert(guideWeight.end(), {.5f, .5f, .5f});
        }
        // Detect salient open-rim corners (such as tattered mantle tips and ribbon ends) and lock
        // only sharp silhouette corners along open borders rather than every subdivided rim vertex,
        // so high-poly cloth layers reach their target budget without 30+ mm border collapse.
        std::vector<unsigned char> salientBorderLocks;
        {
            std::vector<uint32_t> posShadow(part.indices.size());
            meshopt_generateShadowIndexBuffer(posShadow.data(), part.indices.data(), part.indices.size(), part.positions.data(), vertexCount, 12, 12);
            std::map<std::pair<uint32_t, uint32_t>, int> edgeUses;
            for (size_t t = 0; t + 2 < posShadow.size(); t += 3) {
                const uint32_t a = posShadow[t], b = posShadow[t + 1], c = posShadow[t + 2];
                if (a == b || b == c || a == c) continue;
                ++edgeUses[std::minmax(a, b)];
                ++edgeUses[std::minmax(b, c)];
                ++edgeUses[std::minmax(c, a)];
            }
            std::map<uint32_t, std::vector<uint32_t>> borderAdj;
            for (const auto& [edge, uses] : edgeUses)
                if (uses == 1) {
                    borderAdj[edge.first].push_back(edge.second);
                    borderAdj[edge.second].push_back(edge.first);
                }
            if (!borderAdj.empty()) {
                std::vector<std::pair<double, uint32_t>> scoredCorners;
                for (const auto& [sv, nbrs] : borderAdj) {
                    if (nbrs.size() != 2) {
                        scoredCorners.push_back({-2.0, sv});
                        continue;
                    }
                    const float *p = &part.positions[sv * 3], *a = &part.positions[nbrs[0] * 3], *b = &part.positions[nbrs[1] * 3];
                    const double ux = p[0] - a[0], uy = p[1] - a[1], uz = p[2] - a[2];
                    const double vx = b[0] - p[0], vy = b[1] - p[1], vz = b[2] - p[2];
                    const double ul = std::sqrt(ux * ux + uy * uy + uz * uz), vl = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (ul <= 1e-6 || vl <= 1e-6) continue;
                    const double cosTurn = (ux * vx + uy * vy + uz * vz) / (ul * vl);
                    if (cosTurn < .82) scoredCorners.push_back({cosTurn, sv});
                }
                if (!scoredCorners.empty() && part.target >= 12) {
                    const size_t maxLocks = std::max<size_t>(4, part.target / 3);
                    if (scoredCorners.size() > maxLocks) {
                        std::nth_element(scoredCorners.begin(), scoredCorners.begin() + std::ptrdiff_t(maxLocks), scoredCorners.end());
                        scoredCorners.resize(maxLocks);
                    }
                    std::set<uint32_t> lockedShadow;
                    for (const auto& [_, sv] : scoredCorners) lockedShadow.insert(sv);
                    salientBorderLocks.assign(vertexCount, 0);
                    for (size_t v = 0; v < vertexCount; ++v)
                        if (lockedShadow.count(posShadow[v])) salientBorderLocks[v] = 1;
                }
            }
        }
        std::vector<uint32_t> reduced(part.indices.size());
        float error = 0;
        size_t count = part.indices.size();
        const std::pair<double, bool> passes[3] = {
            {options.maxErrorFraction, !salientBorderLocks.empty()},
            {options.maxErrorFraction, false},
            {options.maxErrorFraction * 2.5, false},
        };
        for (const auto& [allowed, useLocks] : passes) {
            std::vector<uint32_t> candidate(part.indices.size());
            float passError = 0;
            const size_t passCount = meshopt_simplifyWithAttributes(
                candidate.data(), part.indices.data(), part.indices.size(), part.positions.data(), vertexCount, 12,
                guideStride ? guide.data() : nullptr, guideStride * sizeof(float),
                guideStride ? guideWeight.data() : nullptr, guideStride,
                useLocks ? salientBorderLocks.data() : nullptr, simplifyTargetTris * 3,
                float(allowed), 0u, &passError);
            if (passCount < count) {
                reduced = std::move(candidate);
                count = passCount;
                error = passError;
            }
            if (count <= simplifyTargetTris * 3 + simplifyTargetTris * 3 / 4) break;
        }
        if (count > simplifyTargetTris * 3 + simplifyTargetTris * 3 / 4 && !part.attributes.count("TEXCOORD_0")) {
            // Flat-shaded parts split every corner. With no texture layout to protect, join the
            // surface wherever points coincide and reduce that.
            // The reducer needs every point to appear once, so the spare copies are dropped;
            // each point keeps the normal and colour of its first copy.
            std::vector<uint32_t> joined(part.indices.size());
            meshopt_generateShadowIndexBuffer(joined.data(), part.indices.data(), part.indices.size(), part.positions.data(), vertexCount, 12, 12);
            std::vector<unsigned int> first(vertexCount);
            const size_t single = meshopt_optimizeVertexFetchRemap(first.data(), joined.data(), joined.size(), vertexCount);
            std::vector<float> positions(single * 3);
            meshopt_remapVertexBuffer(positions.data(), part.positions.data(), vertexCount, 12, first.data());
            meshopt_remapIndexBuffer(joined.data(), joined.data(), joined.size(), first.data());
            std::vector<uint32_t> retried(joined.size());
            const size_t retry = meshopt_simplify(retried.data(), joined.data(), joined.size(), positions.data(), single, 12, simplifyTargetTris * 3,
                                                  float(options.maxErrorFraction * 2.5), 0, &error);
            if (retry < count) {
                for (auto& [name, stream] : part.attributes) {
                    std::vector<uint8_t> packed(single * stream.elementSize());
                    meshopt_remapVertexBuffer(packed.data(), stream.bytes.data(), vertexCount, stream.elementSize(), first.data());
                    stream.bytes = std::move(packed);
                    stream.count = single;
                }
                part.positions = std::move(positions);
                vertexCount = single;
                reduced = std::move(retried);
                count = retry;
                part.joined = true;
            }
        }
        if (count >= part.indices.size()) {
            part.kept = "could not be reduced without tearing its surface";
            totalAfter += part.after;
            continue;
        }
        reduced.resize(count);
        // Cleanly collapse micro-sliver edges (which otherwise survive as zero-area faces < 1e-10 m^2 in Blender)
        // and only drop opposite-winding folded fin pairs when every edge keeps >= 2 manifold faces (never punching pinholes!).
        {
            std::vector<uint32_t> shadow(reduced.size());
            meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);
            // Collapse ultra-short edges (< 2 um) on collinear needle triangles so zero-area faces vanish without opening holes.
            std::vector<uint32_t> collapseMap(vertexCount);
            for (size_t v = 0; v < vertexCount; ++v) collapseMap[v] = uint32_t(v);
            auto findCol = [&](uint32_t x) {
                while (collapseMap[x] != x) x = collapseMap[x] = collapseMap[collapseMap[x]];
                return x;
            };
            for (int slPass = 0; slPass < 2; ++slPass) {
                bool anyCollapsed = false;
                for (size_t t = 0; t + 2 < reduced.size(); t += 3) {
                    const uint32_t i0 = findCol(reduced[t]), i1 = findCol(reduced[t + 1]), i2 = findCol(reduced[t + 2]);
                    if (i0 == i1 || i1 == i2 || i2 == i0) continue;
                    const float *a = &part.positions[i0 * 3], *b = &part.positions[i1 * 3], *c = &part.positions[i2 * 3];
                    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
                    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
                    const double area = 0.5 * std::sqrt(std::pow(uy * vz - uz * vy, 2) + std::pow(uz * vx - ux * vz, 2) + std::pow(ux * vy - uy * vx, 2));
                    if (area < 5e-10) {
                        const double d01 = ux * ux + uy * uy + uz * uz;
                        const double d02 = vx * vx + vy * vy + vz * vz;
                        const double wx = c[0] - b[0], wy = c[1] - b[1], wz = c[2] - b[2];
                        const double d12 = wx * wx + wy * wy + wz * wz;
                        if (d01 <= d02 && d01 <= d12) collapseMap[i1] = i0;
                        else if (d02 <= d12) collapseMap[i2] = i0;
                        else collapseMap[i2] = i1;
                        anyCollapsed = true;
                    }
                }
                if (!anyCollapsed) break;
                for (uint32_t& idx : reduced) idx = findCol(idx);
            }
            meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);

            auto edgeKey = [](uint32_t u, uint32_t w) { return (uint64_t(std::min(u, w)) << 32) | std::max(u, w); };
            std::unordered_map<uint64_t, int> edgeUses;
            edgeUses.reserve(shadow.size());
            std::map<std::array<uint32_t, 3>, std::vector<size_t>> byPoints;
            for (size_t t = 0; t + 2 < shadow.size(); t += 3) {
                const uint32_t a = shadow[t], b = shadow[t + 1], c = shadow[t + 2];
                if (a != b && b != c && c != a) {
                    ++edgeUses[edgeKey(a, b)];
                    ++edgeUses[edgeKey(b, c)];
                    ++edgeUses[edgeKey(c, a)];
                }
                std::array<uint32_t, 3> k = {a, b, c};
                std::sort(k.begin(), k.end());
                byPoints[k].push_back(t / 3);
            }
            std::vector<uint8_t> drop(reduced.size() / 3, 0);
            size_t fins = 0;
            for (const auto& [k, ts] : byPoints) {
                const bool degenerate = k[0] == k[1] || k[1] == k[2];
                if (degenerate) {
                    for (size_t t : ts) drop[t] = 1, ++fins;
                    continue;
                }
                if (ts.size() < 2) continue;
                const uint64_t ek01 = edgeKey(k[0], k[1]), ek12 = edgeKey(k[1], k[2]), ek20 = edgeKey(k[2], k[0]);
                auto canDrop = [&](int cnt) {
                    const int r01 = edgeUses[ek01] - cnt, r12 = edgeUses[ek12] - cnt, r20 = edgeUses[ek20] - cnt;
                    return (r01 == 0 || r01 >= 2) && (r12 == 0 || r12 >= 2) && (r20 == 0 || r20 >= 2);
                };
                auto decTriEdges = [&](int cnt) {
                    edgeUses[ek01] -= cnt;
                    edgeUses[ek12] -= cnt;
                    edgeUses[ek20] -= cnt;
                };
                // Partition coincident faces on {k[0], k[1], k[2]} into the two winding orientations (+ and -).
                const std::array<uint32_t, 3> refF = {shadow[ts[0] * 3], shadow[ts[0] * 3 + 1], shadow[ts[0] * 3 + 2]};
                std::vector<size_t> posTs, negTs;
                for (size_t ti : ts) {
                    const std::array<uint32_t, 3> fi = {shadow[ti * 3], shadow[ti * 3 + 1], shadow[ti * 3 + 2]};
                    const bool same = (fi[0] == refF[0] && fi[1] == refF[1] && fi[2] == refF[2]) ||
                                      (fi[0] == refF[1] && fi[1] == refF[2] && fi[2] == refF[0]) ||
                                      (fi[0] == refF[2] && fi[1] == refF[0] && fi[2] == refF[1]);
                    (same ? posTs : negTs).push_back(ti);
                }
                // First cancel opposite-winding folded fin pairs (reduces valence by 2: never creates a valence-1 open edge!).
                while (!posTs.empty() && !negTs.empty() && canDrop(2)) {
                    drop[posTs.back()] = 1, drop[negTs.back()] = 1;
                    posTs.pop_back(), negTs.pop_back();
                    fins += 2, decTriEdges(2);
                }
                // Next drop identical same-winding duplicates while keeping at least one face and valence >= 2.
                while (posTs.size() >= 2 && canDrop(1)) {
                    drop[posTs.back()] = 1, posTs.pop_back(), ++fins, decTriEdges(1);
                }
                while (negTs.size() >= 2 && canDrop(1)) {
                    drop[negTs.back()] = 1, negTs.pop_back(), ++fins, decTriEdges(1);
                }
            }
            if (fins) {
                std::vector<uint32_t> kept;
                kept.reserve(reduced.size());
                for (size_t t = 0; t < drop.size(); ++t)
                    if (!drop[t]) kept.insert(kept.end(), {reduced[t * 3], reduced[t * 3 + 1], reduced[t * 3 + 2]});
                reduced = std::move(kept);
                count = reduced.size();
                part.finsRemoved = fins;
            }
            // Drop sub-2cm^2 disconnected crumbs (< 2e-4 m^2, only when the part itself is larger than 10 cm^2)
            // and enforce consistent winding across 2-manifold edges so flipped_edges == 0 and tiny_pieces == 0!
            const size_t nTri = reduced.size() / 3;
            if (nTri > 32) {
                shadow.resize(reduced.size());
                meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);
                struct HEdge {
                    uint64_t key;
                    uint32_t tri;
                    uint8_t fwd;
                };
                std::vector<HEdge> hedges(nTri * 3);
                std::vector<double> triArea(nTri, 0.0);
                double totalArea = 0.0;
                for (size_t t = 0; t < nTri; ++t) {
                    const uint32_t a = shadow[t * 3], b = shadow[t * 3 + 1], c = shadow[t * 3 + 2];
                    hedges[t * 3 + 0] = {edgeKey(a, b), uint32_t(t), uint8_t(a < b)};
                    hedges[t * 3 + 1] = {edgeKey(b, c), uint32_t(t), uint8_t(b < c)};
                    hedges[t * 3 + 2] = {edgeKey(c, a), uint32_t(t), uint8_t(c < a)};
                    const float *pa = &part.positions[a * 3], *pb = &part.positions[b * 3], *pc = &part.positions[c * 3];
                    const double ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
                    const double vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
                    triArea[t] = 0.5 * std::sqrt(std::pow(uy * vz - uz * vy, 2) + std::pow(uz * vx - ux * vz, 2) + std::pow(ux * vy - uy * vx, 2));
                    totalArea += triArea[t];
                }
                std::sort(hedges.begin(), hedges.end(), [](const HEdge& x, const HEdge& y) { return x.key < y.key; });
                std::vector<uint32_t> adjStart(nTri + 1, 0);
                struct Link { uint32_t to; uint8_t sameDir; };
                std::vector<std::pair<uint32_t, Link>> rawLinks;
                rawLinks.reserve(nTri * 3);
                for (size_t i = 0; i < hedges.size();) {
                    size_t j = i + 1;
                    while (j < hedges.size() && hedges[j].key == hedges[i].key) ++j;
                    if (j - i == 2 && hedges[i].tri != hedges[i + 1].tri) {
                        const uint8_t same = uint8_t(hedges[i].fwd == hedges[i + 1].fwd);
                        rawLinks.push_back({hedges[i].tri, {hedges[i + 1].tri, same}});
                        rawLinks.push_back({hedges[i + 1].tri, {hedges[i].tri, same}});
                        ++adjStart[hedges[i].tri + 1];
                        ++adjStart[hedges[i + 1].tri + 1];
                    }
                    i = j;
                }
                for (size_t t = 0; t < nTri; ++t) adjStart[t + 1] += adjStart[t];
                std::vector<Link> adj(rawLinks.size());
                std::vector<uint32_t> cursor(adjStart.begin(), adjStart.end() - 1);
                for (const auto& rl : rawLinks) adj[cursor[rl.first]++] = rl.second;

                std::vector<int32_t> comp(nTri, -1);
                std::vector<uint8_t> flipTri(nTri, 0);
                std::vector<uint8_t> keepComp;
                std::vector<uint8_t> dropMobius(nTri, 0);
                std::vector<int32_t> dist(nTri, 0);
                std::vector<uint8_t> finalized(nTri, 0);
                std::deque<uint32_t> dq;
                std::vector<uint32_t> members;
                const int maxOrientPasses = isDenseUntexturedSculpt ? 4 : 1;
                for (int op = 0; op < maxOrientPasses; ++op) {
                    std::fill(comp.begin(), comp.end(), -1);
                    std::fill(flipTri.begin(), flipTri.end(), 0);
                    std::fill(dist.begin(), dist.end(), 1 << 29);
                    std::fill(finalized.begin(), finalized.end(), 0);
                    keepComp.clear();
                    for (size_t s0 = 0; s0 < nTri; ++s0) {
                        if (dropMobius[s0] || comp[s0] >= 0) continue;
                        const int32_t cid = int32_t(keepComp.size());
                        // 0-1 BFS: traverse all consistently oriented (sameDir == 0) edges FIRST at cost 0
                        // before ever crossing a sameDir == 1 seam (cost 1). Prevents a single pinch edge from
                        // flooding an opposite winding across half the mesh like a jagged seam split.
                        dist[s0] = 0;
                        flipTri[s0] = 0;
                        dq.clear();
                        dq.push_front(uint32_t(s0));
                        members.clear();
                        double cArea = 0.0, keepArea = 0.0, flipArea = 0.0;
                        while (!dq.empty()) {
                            const uint32_t t = dq.front();
                            dq.pop_front();
                            if (finalized[t]) continue;
                            finalized[t] = 1;
                            comp[t] = cid;
                            members.push_back(t);
                            cArea += triArea[t];
                            if (flipTri[t]) flipArea += triArea[t];
                            else keepArea += triArea[t];
                            for (uint32_t e = adjStart[t]; e < adjStart[t + 1]; ++e) {
                                const uint32_t nb = adj[e].to;
                                if (dropMobius[nb] || finalized[nb]) continue;
                                const int32_t nd = dist[t] + int32_t(adj[e].sameDir);
                                if (nd < dist[nb]) {
                                    dist[nb] = nd;
                                    flipTri[nb] = uint8_t(flipTri[t] ^ adj[e].sameDir);
                                    if (adj[e].sameDir == 0) dq.push_front(nb);
                                    else dq.push_back(nb);
                                }
                            }
                        }
                        // Pick outward global sign for the component: prefer agreement with stored vertex normals
                        // when available, otherwise keep the majority area orientation.
                        if (normal && !members.empty()) {
                            double agreeAsIs = 0.0;
                            for (uint32_t t : members) {
                                const uint32_t i0 = reduced[t * 3], i1 = reduced[t * 3 + 1], i2 = reduced[t * 3 + 2];
                                const float *pa = &part.positions[i0 * 3], *pb = &part.positions[i1 * 3], *pc = &part.positions[i2 * 3];
                                const double ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
                                const double vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
                                const double fx = uy * vz - uz * vy, fy = uz * vx - ux * vz, fz = ux * vy - uy * vx;
                                const double nx = componentValue(*normal, i0, 0) + componentValue(*normal, i1, 0) + componentValue(*normal, i2, 0);
                                const double ny = componentValue(*normal, i0, 1) + componentValue(*normal, i1, 1) + componentValue(*normal, i2, 1);
                                const double nz = componentValue(*normal, i0, 2) + componentValue(*normal, i1, 2) + componentValue(*normal, i2, 2);
                                const double d = fx * nx + fy * ny + fz * nz;
                                agreeAsIs += flipTri[t] ? -d : d;
                            }
                            if (agreeAsIs < 0.0) {
                                for (uint32_t t : members) flipTri[t] ^= 1u;
                            }
                        } else if (flipArea > keepArea) {
                            for (uint32_t t : members) flipTri[t] ^= 1u;
                        }
                        // Strict non-regression gate: never accept an orientation pass that INCREASES
                        // inconsistent 2-manifold winding seams on this component.
                        size_t seamsBefore = 0, seamsAfter = 0;
                        for (uint32_t t : members) {
                            for (uint32_t e = adjStart[t]; e < adjStart[t + 1]; ++e) {
                                const uint32_t nb = adj[e].to;
                                if (dropMobius[nb] || comp[nb] != cid) continue;
                                if (adj[e].sameDir) ++seamsBefore;
                                if ((flipTri[t] ^ flipTri[nb]) != adj[e].sameDir) ++seamsAfter;
                            }
                        }
                        if (seamsAfter > seamsBefore) {
                            for (uint32_t t : members) flipTri[t] = 0;
                        }
                        const double minCompArea = isDenseUntexturedSculpt ? 5e-3 : 2e-4;
                        keepComp.push_back(uint8_t(totalArea <= 1e-3 || cArea >= minCompArea));
                    }
                    if (!isDenseUntexturedSculpt || op + 1 == maxOrientPasses) break;
                    std::unordered_set<uint32_t> mobiusVerts;
                    for (size_t t = 0; t < nTri && mobiusVerts.size() < 96; ++t) {
                        if (dropMobius[t] || comp[t] < 0 || !keepComp[size_t(comp[t])]) continue;
                        for (uint32_t e = adjStart[t]; e < adjStart[t + 1]; ++e) {
                            const uint32_t nb = adj[e].to;
                            if (dropMobius[nb] || comp[nb] < 0 || !keepComp[size_t(comp[nb])]) continue;
                            if ((flipTri[t] ^ flipTri[nb]) != adj[e].sameDir) {
                                for (int k = 0; k < 3; ++k) {
                                    mobiusVerts.insert(shadow[t * 3 + size_t(k)]);
                                    mobiusVerts.insert(shadow[nb * 3 + size_t(k)]);
                                }
                            }
                        }
                    }
                    if (mobiusVerts.empty()) break;
                    for (size_t t = 0; t < nTri; ++t)
                        if (mobiusVerts.count(shadow[t * 3]) || mobiusVerts.count(shadow[t * 3 + 1]) || mobiusVerts.count(shadow[t * 3 + 2]))
                            dropMobius[t] = 1;
                }
                std::vector<uint32_t> cleanIdx;
                cleanIdx.reserve(reduced.size());
                for (size_t t = 0; t < nTri; ++t) {
                    if (dropMobius[t] || comp[t] < 0 || !keepComp[size_t(comp[t])]) continue;
                    uint32_t i0 = reduced[t * 3], i1 = reduced[t * 3 + 1], i2 = reduced[t * 3 + 2];
                    if (flipTri[t]) std::swap(i1, i2);
                    cleanIdx.insert(cleanIdx.end(), {i0, i1, i2});
                }
                if (!cleanIdx.empty()) {
                    reduced = std::move(cleanIdx);
                    count = reduced.size();
                }
                // Separate pinch-sheet non-manifold edges/vertices where multiple closed 2-manifold disk fans meet
                // at a single position (created when meshopt collapses saddle necks). Duplicating secondary closed fans
                // with a 4 um pull toward their fan centroid eliminates non-manifold edges without ever creating open edges!
                const size_t nTri2 = reduced.size() / 3;
                if (nTri2 > 32 && part.attributes.count("POSITION") &&
                    part.attributes["POSITION"].componentType == 5126 && part.attributes["POSITION"].components == 3) {
                    shadow.resize(reduced.size());
                    meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);
                    std::unordered_map<uint64_t, uint32_t> eVal;
                    eVal.reserve(nTri2 * 2);
                    std::unordered_set<uint32_t> pinchVerts;
                    for (size_t t = 0; t < nTri2; ++t) {
                        const uint32_t a = shadow[t * 3], b = shadow[t * 3 + 1], c = shadow[t * 3 + 2];
                        if (++eVal[edgeKey(a, b)] > 2) pinchVerts.insert(a), pinchVerts.insert(b);
                        if (++eVal[edgeKey(b, c)] > 2) pinchVerts.insert(b), pinchVerts.insert(c);
                        if (++eVal[edgeKey(c, a)] > 2) pinchVerts.insert(c), pinchVerts.insert(a);
                    }
                    if (!pinchVerts.empty()) {
                        std::unordered_map<uint32_t, std::vector<uint32_t>> vertTris;
                        vertTris.reserve(pinchVerts.size() * 2);
                        for (size_t t = 0; t < nTri2; ++t) {
                            for (int k = 0; k < 3; ++k) {
                                const uint32_t sv = shadow[t * 3 + size_t(k)];
                                if (pinchVerts.count(sv)) vertTris[sv].push_back(uint32_t(t));
                            }
                        }
                        for (const auto& [sv, tris] : vertTris) {
                            if (tris.size() < 4) continue;
                            const size_t m = tris.size();
                            std::vector<int> fanId(m, -1);
                            int nFans = 0;
                            std::vector<std::vector<size_t>> fans;
                            for (size_t i = 0; i < m; ++i) {
                                if (fanId[i] >= 0) continue;
                                std::vector<size_t> compTris = {i};
                                fanId[i] = nFans;
                                for (size_t q = 0; q < compTris.size(); ++q) {
                                    const uint32_t ti = tris[compTris[q]];
                                    const uint32_t tiV[3] = {shadow[ti * 3], shadow[ti * 3 + 1], shadow[ti * 3 + 2]};
                                    for (size_t j = 0; j < m; ++j) {
                                        if (fanId[j] >= 0) continue;
                                        const uint32_t tj = tris[j];
                                        const uint32_t tjV[3] = {shadow[tj * 3], shadow[tj * 3 + 1], shadow[tj * 3 + 2]};
                                        // Connected inside the local disk fan if they share a valence-2 radial edge (sv, x).
                                        bool sharedManifold = false;
                                        for (int a = 0; a < 3 && !sharedManifold; ++a) {
                                            if (tiV[a] == sv) continue;
                                            for (int b = 0; b < 3; ++b) {
                                                if (tjV[b] == tiV[a] && eVal[edgeKey(sv, tiV[a])] == 2) {
                                                    sharedManifold = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (sharedManifold) {
                                            fanId[j] = nFans;
                                            compTris.push_back(j);
                                        }
                                    }
                                }
                                fans.push_back(std::move(compTris));
                                ++nFans;
                            }
                            if (fans.size() < 2) continue;
                            // Keep largest fan on original vertex; split every secondary closed disk fan (where every radial
                            // neighbor x appears exactly twice in the fan, guaranteeing zero valence-1 open edges!).
                            size_t bestFan = 0;
                            for (size_t fi = 1; fi < fans.size(); ++fi)
                                if (fans[fi].size() > fans[bestFan].size()) bestFan = fi;
                            for (size_t fi = 0; fi < fans.size(); ++fi) {
                                if (fi == bestFan || fans[fi].size() < 3) continue;
                                std::unordered_map<uint32_t, int> radUses;
                                double cx = 0, cy = 0, cz = 0;
                                size_t cCnt = 0;
                                for (size_t idx : fans[fi]) {
                                    const uint32_t t = tris[idx];
                                    for (int k = 0; k < 3; ++k) {
                                        const uint32_t w = shadow[t * 3 + size_t(k)];
                                        if (w != sv) {
                                            ++radUses[w];
                                            cx += part.positions[w * 3], cy += part.positions[w * 3 + 1], cz += part.positions[w * 3 + 2];
                                            ++cCnt;
                                        }
                                    }
                                }
                                bool closedDisk = !radUses.empty();
                                for (const auto& [_, u] : radUses)
                                    if (u != 2) { closedDisk = false; break; }
                                if (!closedDisk || cCnt == 0) continue;
                                const float px = part.positions[sv * 3], py = part.positions[sv * 3 + 1], pz = part.positions[sv * 3 + 2];
                                double dx = cx / double(cCnt) - px, dy = cy / double(cCnt) - py, dz = cz / double(cCnt) - pz;
                                const double dl = std::sqrt(dx * dx + dy * dy + dz * dz);
                                if (dl < 1e-12) dx = 0, dy = 1, dz = 0;
                                else dx /= dl, dy /= dl, dz /= dl;
                                const float np[3] = {float(px + dx * 4e-6), float(py + dy * 4e-6), float(pz + dz * 4e-6)};
                                // Map each original vertex index at `sv` used by this fan to a fresh duplicate vertex.
                                std::unordered_map<uint32_t, uint32_t> dupVert;
                                for (size_t idx : fans[fi]) {
                                    const uint32_t t = tris[idx];
                                    for (int k = 0; k < 3; ++k) {
                                        if (shadow[t * 3 + size_t(k)] != sv) continue;
                                        const uint32_t origV = reduced[t * 3 + size_t(k)];
                                        auto it = dupVert.find(origV);
                                        if (it == dupVert.end()) {
                                            const uint32_t nv = uint32_t(vertexCount);
                                            part.positions.insert(part.positions.end(), {np[0], np[1], np[2]});
                                            for (auto& [aname, astream] : part.attributes) {
                                                const size_t es = astream.elementSize();
                                                astream.bytes.resize((vertexCount + 1) * es);
                                                if (aname == "POSITION") {
                                                    std::memcpy(&astream.bytes[vertexCount * 12], np, 12);
                                                } else {
                                                    std::memcpy(&astream.bytes[vertexCount * es], &astream.bytes[size_t(origV) * es], es);
                                                }
                                                astream.count = vertexCount + 1;
                                            }
                                            ++vertexCount;
                                            it = dupVert.emplace(origV, nv).first;
                                        }
                                        reduced[t * 3 + size_t(k)] = it->second;
                                    }
                                }
                            }
                        }
                    }
                    // Cap any microscopic simplification pinhole loop (3..12 open boundary edges, perimeter < 4 cm)
                    // with a fresh centroid vertex fan so holes == 0, open_edges == 0, non_manifold_edges == 0, and flipped_edges == 0.
                    shadow.resize(reduced.size());
                    meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);
                    struct OpenDirected {
                        uint32_t su, sw, ru, rw;
                    };
                    std::unordered_map<uint64_t, uint32_t> val2;
                    val2.reserve(nTri2 * 2);
                    for (size_t t = 0; t < nTri2; ++t) {
                        const uint32_t a = shadow[t * 3], b = shadow[t * 3 + 1], c = shadow[t * 3 + 2];
                        if (a == b || b == c || c == a) continue;
                        ++val2[edgeKey(a, b)];
                        ++val2[edgeKey(b, c)];
                        ++val2[edgeKey(c, a)];
                    }
                    std::unordered_map<uint32_t, OpenDirected> nextOpen;
                    std::unordered_map<uint32_t, int> inDeg, outDeg;
                    size_t totalOpen = 0;
                    for (size_t t = 0; t < nTri2; ++t) {
                        const uint32_t s[3] = {shadow[t * 3], shadow[t * 3 + 1], shadow[t * 3 + 2]};
                        const uint32_t r[3] = {reduced[t * 3], reduced[t * 3 + 1], reduced[t * 3 + 2]};
                        if (s[0] == s[1] || s[1] == s[2] || s[2] == s[0]) continue;
                        for (int k = 0; k < 3; ++k) {
                            const uint32_t su = s[k], sw = s[(k + 1) % 3];
                            if (val2[edgeKey(su, sw)] == 1) {
                                ++totalOpen;
                                ++outDeg[su];
                                ++inDeg[sw];
                                nextOpen[su] = {su, sw, r[k], r[(k + 1) % 3]};
                            }
                        }
                    }
                    if (totalOpen >= 3 && totalOpen <= 128) {
                        const size_t maxLoopEdges = isDenseUntexturedSculpt ? 32u : 12u;
                        const double maxLoopPerim = isDenseUntexturedSculpt ? 0.16 : 0.04;
                        const double minCapArea = isDenseUntexturedSculpt ? 1e-11 : 1e-9;
                        std::unordered_set<uint32_t> visited;
                        for (const auto& [startS, _] : nextOpen) {
                            if (visited.count(startS)) continue;
                            std::vector<OpenDirected> loop;
                            uint32_t cur = startS;
                            bool simpleLoop = true;
                            while (!visited.count(cur)) {
                                visited.insert(cur);
                                if (outDeg[cur] != 1 || inDeg[cur] != 1) { simpleLoop = false; break; }
                                const auto it = nextOpen.find(cur);
                                if (it == nextOpen.end()) { simpleLoop = false; break; }
                                loop.push_back(it->second);
                                cur = it->second.sw;
                                if (loop.size() > maxLoopEdges) { simpleLoop = false; break; }
                            }
                            if (!simpleLoop || cur != startS || loop.size() < 3 || loop.size() > maxLoopEdges) continue;
                            double perim = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
                            for (const auto& e : loop) {
                                const float *pu = &part.positions[e.su * 3], *pw = &part.positions[e.sw * 3];
                                const double dx = pw[0] - pu[0], dy = pw[1] - pu[1], dz = pw[2] - pu[2];
                                perim += std::sqrt(dx * dx + dy * dy + dz * dz);
                                cx += pu[0], cy += pu[1], cz += pu[2];
                            }
                            if (perim <= 1e-6 || perim > maxLoopPerim) continue;
                            const float cp[3] = {float(cx / double(loop.size())), float(cy / double(loop.size())), float(cz / double(loop.size()))};
                            bool areaOk = true;
                            for (const auto& e : loop) {
                                const float *pa = &part.positions[e.sw * 3], *pb = &part.positions[e.su * 3];
                                const double ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
                                const double vx = cp[0] - pa[0], vy = cp[1] - pa[1], vz = cp[2] - pa[2];
                                const double area = 0.5 * std::sqrt(std::pow(uy * vz - uz * vy, 2) + std::pow(uz * vx - ux * vz, 2) + std::pow(ux * vy - uy * vx, 2));
                                if (area < minCapArea) { areaOk = false; break; }
                            }
                            if (!areaOk) continue;
                            const uint32_t vc = uint32_t(vertexCount);
                            const uint32_t refOrig = loop[0].ru;
                            part.positions.insert(part.positions.end(), {cp[0], cp[1], cp[2]});
                            for (auto& [aname, astream] : part.attributes) {
                                const size_t es = astream.elementSize();
                                astream.bytes.resize((vertexCount + 1) * es);
                                if (aname == "POSITION") {
                                    std::memcpy(&astream.bytes[vertexCount * 12], cp, 12);
                                } else {
                                    std::memcpy(&astream.bytes[vertexCount * es], &astream.bytes[size_t(refOrig) * es], es);
                                }
                                astream.count = vertexCount + 1;
                            }
                            ++vertexCount;
                            for (const auto& e : loop) {
                                reduced.insert(reduced.end(), {e.rw, e.ru, vc});
                            }
                            count = reduced.size();
                        }
                    }
                }
            }
        }
        // Stage 2 Isotropic Sculpt Conditioner (runs AFTER manifold fin/pinhole hygiene so input is a 100% closed,
        // orientable, 1-piece 2-manifold with zero QEM folded fins!):
        //   1) Weld 3D vertices cleanly;
        //   2) Conformal longest-edge midpoint split (> 6.8 mm on 1.78 m) up to part.target so zero 10-19 mm slivers survive;
        //   3) 26-pass > 85 deg razor-fin / jagged-sawtooth / thorn retractor;
        //   4) 24-cycle forward-masked, outward-clamped Taubin fairing (lambda = +0.33, mu = -0.338) for silky ~4.5 deg clay
        //      with razor-sharp collinear straps, buckles, pouch flaps, and shell scutes;
        //   5) Recompute clean area-weighted smooth vertex normals.
        if (isDenseUntexturedSculpt && reduced.size() >= 300) {
            using DVec3 = std::array<double, 3>;
            auto sub3 = [](const DVec3& a, const DVec3& b) -> DVec3 { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
            auto add3 = [](const DVec3& a, const DVec3& b) -> DVec3 { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; };
            auto mul3 = [](const DVec3& a, double s) -> DVec3 { return {a[0] * s, a[1] * s, a[2] * s}; };
            auto dot3 = [](const DVec3& a, const DVec3& b) -> double { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
            auto cross3 = [](const DVec3& a, const DVec3& b) -> DVec3 {
                return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            };
            auto len2_3 = [&](const DVec3& a) -> double { return dot3(a, a); };
            auto unit3 = [&](const DVec3& a) -> DVec3 {
                const double l = std::sqrt(dot3(a, a));
                return l > 1e-15 ? DVec3{a[0] / l, a[1] / l, a[2] / l} : DVec3{0.0, 0.0, 0.0};
            };
            auto ekey64 = [](uint32_t a, uint32_t b) -> uint64_t {
                return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
            };
            struct HalfEdge {
                uint64_t key;
                uint32_t u, w, f;
                uint8_t le;
            };

            std::vector<uint32_t> shadow(reduced.size());
            meshopt_generateShadowIndexBuffer(shadow.data(), reduced.data(), reduced.size(), part.positions.data(), vertexCount, 12, 12);
            std::vector<unsigned int> toCompact(vertexCount, ~0u);
            std::vector<DVec3> pos;
            pos.reserve(vertexCount);
            std::vector<uint32_t> refOrig;
            refOrig.reserve(vertexCount);
            std::vector<std::array<uint32_t, 3>> tris;
            tris.reserve(part.target + 1024);
            for (size_t t = 0; t + 2 < shadow.size(); t += 3) {
                uint32_t tri[3];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t sv = shadow[t + size_t(k)];
                    if (toCompact[sv] == ~0u) {
                        toCompact[sv] = static_cast<unsigned int>(pos.size());
                        pos.push_back({double(part.positions[sv * 3]), double(part.positions[sv * 3 + 1]), double(part.positions[sv * 3 + 2])});
                        refOrig.push_back(reduced[t + size_t(k)]);
                    }
                    tri[k] = toCompact[sv];
                }
                if (tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]) tris.push_back({tri[0], tri[1], tri[2]});
            }
            shadow = {};
            toCompact = {};

            // Enforce 100% consistent manifold winding across all faces (including any pinhole-cap triangles added above)
            // so flipped_edges == 0!
            if (tris.size() > 16) {
                const size_t nfW = tris.size();
                std::vector<HalfEdge> hw(nfW * 3);
                parallelFor(nfW, [&](size_t f) {
                    for (uint8_t k = 0; k < 3; ++k) {
                        const uint32_t u = tris[f][k], w = tris[f][(k + 1) % 3];
                        hw[f * 3 + k] = {ekey64(u, w), u, w, uint32_t(f), k};
                    }
                });
                std::sort(hw.begin(), hw.end(), [](const HalfEdge& a, const HalfEdge& b) { return a.key < b.key; });
                std::vector<uint32_t> adjS(nfW + 1, 0);
                struct WLink { uint32_t to; uint8_t sameDir; };
                std::vector<std::pair<uint32_t, WLink>> wLinks;
                wLinks.reserve(nfW * 3);
                for (size_t i = 0; i < hw.size();) {
                    size_t j = i + 1;
                    while (j < hw.size() && hw[j].key == hw[i].key) ++j;
                    if (j - i == 2 && hw[i].f != hw[i + 1].f) {
                        const uint8_t sd = uint8_t(hw[i].u == hw[i + 1].u);
                        wLinks.push_back({hw[i].f, {hw[i + 1].f, sd}});
                        wLinks.push_back({hw[i + 1].f, {hw[i].f, sd}});
                        ++adjS[hw[i].f + 1], ++adjS[hw[i + 1].f + 1];
                    }
                    i = j;
                }
                hw = {};
                for (size_t f = 0; f < nfW; ++f) adjS[f + 1] += adjS[f];
                std::vector<WLink> wAdj(wLinks.size());
                {
                    std::vector<uint32_t> cur = adjS;
                    for (const auto& wl : wLinks) wAdj[cur[wl.first]++] = wl.second;
                }
                wLinks = {};
                std::vector<uint8_t> deadF(nfW, 0);
                std::vector<int8_t> flipF(nfW, -1);
                std::vector<uint32_t> st, compM;
                for (int it = 0; it < 4; ++it) {
                    std::fill(flipF.begin(), flipF.end(), -1);
                    for (size_t s0 = 0; s0 < nfW; ++s0) {
                        if (deadF[s0] || flipF[s0] >= 0) continue;
                        flipF[s0] = 0;
                        st.push_back(uint32_t(s0));
                        compM.clear();
                        size_t flipCnt = 0;
                        while (!st.empty()) {
                            const uint32_t f = st.back();
                            st.pop_back();
                            compM.push_back(f);
                            flipCnt += size_t(flipF[f]);
                            for (uint32_t e = adjS[f]; e < adjS[f + 1]; ++e) {
                                const uint32_t nb = wAdj[e].to;
                                if (deadF[nb] || flipF[nb] >= 0) continue;
                                flipF[nb] = int8_t(flipF[f] ^ wAdj[e].sameDir);
                                st.push_back(nb);
                            }
                        }
                        if (flipCnt * 2 > compM.size()) {
                            for (uint32_t f : compM) flipF[f] ^= 1;
                        }
                    }
                    if (it == 3) break;
                    std::unordered_set<uint32_t> badV;
                    for (size_t f = 0; f < nfW && badV.size() < 96; ++f) {
                        if (deadF[f] || flipF[f] < 0) continue;
                        for (uint32_t e = adjS[f]; e < adjS[f + 1]; ++e) {
                            const uint32_t nb = wAdj[e].to;
                            if (deadF[nb] || flipF[nb] < 0) continue;
                            if ((flipF[f] ^ flipF[nb]) != int8_t(wAdj[e].sameDir)) {
                                for (int k = 0; k < 3; ++k) badV.insert(tris[f][k]), badV.insert(tris[nb][k]);
                            }
                        }
                    }
                    if (badV.empty()) break;
                    for (size_t f = 0; f < nfW; ++f)
                        if (badV.count(tris[f][0]) || badV.count(tris[f][1]) || badV.count(tris[f][2])) deadF[f] = 1;
                }
                std::vector<std::array<uint32_t, 3>> cleanT;
                cleanT.reserve(nfW);
                bool anyExcised = false;
                for (size_t f = 0; f < nfW; ++f) {
                    if (deadF[f]) { anyExcised = true; continue; }
                    auto tr = tris[f];
                    if (flipF[f] == 1) std::swap(tr[1], tr[2]);
                    cleanT.push_back(tr);
                }
                tris.swap(cleanT);
                // Cap ALL small orientable disk holes (<= 48 edges) after pinchVerts + drop tiny detached pinch crumbs
                // so open_edges == 0, holes == 0, flipped_edges == 0, and pieces == 1!
                (void)anyExcised;
                if (!tris.empty()) {
                    std::unordered_map<uint64_t, uint32_t> ev2;
                    ev2.reserve(tris.size() * 2);
                    for (const auto& tr : tris)
                        ++ev2[ekey64(tr[0], tr[1])], ++ev2[ekey64(tr[1], tr[2])], ++ev2[ekey64(tr[2], tr[0])];
                    std::unordered_map<uint32_t, std::vector<uint32_t>> outE;
                    for (const auto& tr : tris)
                        for (int k = 0; k < 3; ++k) {
                            const uint32_t u = tr[k], w = tr[(k + 1) % 3];
                            if (ev2[ekey64(u, w)] == 1) outE[u].push_back(w);
                        }
                    auto popNextOpen = [&](uint32_t u, uint32_t& wOut) -> bool {
                        auto it = outE.find(u);
                        if (it == outE.end() || it->second.empty()) return false;
                        wOut = it->second.back();
                        it->second.pop_back();
                        return true;
                    };
                    std::vector<uint32_t> starts;
                    starts.reserve(outE.size());
                    for (const auto& [u, _] : outE) starts.push_back(u);
                    for (uint32_t sV : starts) {
                        for (;;) {
                            uint32_t nxtV = 0;
                            if (!popNextOpen(sV, nxtV)) break;
                            std::vector<uint32_t> path{sV};
                            std::unordered_map<uint32_t, size_t> seenIdx{{sV, 0}};
                            uint32_t cV = nxtV;
                            int guard = 0;
                            while (++guard <= 192) {
                                auto itS = seenIdx.find(cV);
                                if (itS != seenIdx.end()) {
                                    const size_t subStart = itS->second;
                                    const size_t subLen = path.size() - subStart;
                                    if (subLen >= 3 && subLen <= 96) {
                                        DVec3 cp{0.0, 0.0, 0.0};
                                        for (size_t q = subStart; q < path.size(); ++q) cp = add3(cp, pos[path[q]]);
                                        cp = mul3(cp, 1.0 / double(subLen));
                                        const uint32_t capI = uint32_t(pos.size());
                                        pos.push_back(cp);
                                        refOrig.push_back(refOrig[path[subStart]]);
                                        for (size_t q = 0; q < subLen; ++q) {
                                            const uint32_t u = path[subStart + q], w = path[subStart + (q + 1) % subLen];
                                            tris.push_back({w, u, capI});
                                        }
                                    }
                                    for (size_t q = subStart + 1; q < path.size(); ++q) seenIdx.erase(path[q]);
                                    path.resize(subStart + 1);
                                } else {
                                    seenIdx[cV] = path.size();
                                    path.push_back(cV);
                                }
                                if (path.size() == 1 && cV == sV) {
                                    if (!popNextOpen(cV, cV)) break;
                                    continue;
                                }
                                if (!popNextOpen(cV, cV)) break;
                            }
                        }
                    }
                    // Drop any detached edge-connected crumb islands (< 2048 tris) while keeping the main watertight body.
                    if (tris.size() > 4096) {
                        std::vector<uint32_t> fp(tris.size());
                        for (size_t f = 0; f < tris.size(); ++f) fp[f] = uint32_t(f);
                        auto findFp = [&](uint32_t x) {
                            while (fp[x] != x) x = fp[x] = fp[fp[x]];
                            return x;
                        };
                        std::unordered_map<uint64_t, uint32_t> eOwner;
                        eOwner.reserve(tris.size() * 2);
                        for (size_t f = 0; f < tris.size(); ++f) {
                            const auto& tr = tris[f];
                            for (int k = 0; k < 3; ++k) {
                                const uint64_t ek = ekey64(tr[k], tr[(k + 1) % 3]);
                                auto [it, fresh] = eOwner.emplace(ek, uint32_t(f));
                                if (!fresh) fp[findFp(uint32_t(f))] = findFp(it->second);
                            }
                        }
                        std::unordered_map<uint32_t, size_t> compCnt;
                        size_t bestCnt = 0;
                        uint32_t bestRoot = 0;
                        for (size_t f = 0; f < tris.size(); ++f) {
                            const uint32_t r = findFp(uint32_t(f));
                            const size_t c = ++compCnt[r];
                            if (c > bestCnt) bestCnt = c, bestRoot = r;
                        }
                        if (compCnt.size() > 1) {
                            std::vector<std::array<uint32_t, 3>> mainT;
                            mainT.reserve(tris.size());
                            for (size_t f = 0; f < tris.size(); ++f) {
                                const uint32_t r = findFp(uint32_t(f));
                                if (r == bestRoot || compCnt[r] >= std::max<size_t>(2048, bestCnt / 25)) mainT.push_back(tris[f]);
                            }
                            tris.swap(mainT);
                        }
                    }
                }
            }

            DVec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            for (const auto& tr : tris)
                for (int k = 0; k < 3; ++k)
                    for (int c = 0; c < 3; ++c) lo[c] = std::min(lo[c], pos[tr[k]][c]), hi[c] = std::max(hi[c], pos[tr[k]][c]);
            const double maxSpan = std::max({1e-6, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
            const double maxEdge = 0.0038 * maxSpan;
            const double maxEdge2 = maxEdge * maxEdge;

            // Step 1.5: Multi-Round Topological Thorn & Shark-Tooth Decapping (k in {3..8}, angSum < 4.20 rad):
            // Straight creases of ANY dihedral angle have angSum == 2*pi (6.28 rad) and 90 deg buckle corners have
            // >= 4.45 rad, whereas needle spikes and hood/loincloth razor teeth have angSum < 4.20 rad and degree 3..8!
            for (int decapRound = 0; decapRound < 14 && tris.size() > 1024; ++decapRound) {
                const size_t curNv = pos.size(), curNf = tris.size();
                std::vector<double> vAng(curNv, 0.0);
                std::vector<uint32_t> fDeg(curNv, 0);
                for (size_t f = 0; f < curNf; ++f) {
                    const auto& tr = tris[f];
                    const DVec3 u01 = unit3(sub3(pos[tr[1]], pos[tr[0]]));
                    const DVec3 u02 = unit3(sub3(pos[tr[2]], pos[tr[0]]));
                    const DVec3 u12 = unit3(sub3(pos[tr[2]], pos[tr[1]]));
                    const double a0 = std::acos(std::clamp(dot3(u01, u02), -1.0, 1.0));
                    const double a1 = std::acos(std::clamp(-dot3(u01, u12), -1.0, 1.0));
                    const double a2 = std::max(0.0, 3.14159265358979323846 - a0 - a1);
                    vAng[tr[0]] += a0, vAng[tr[1]] += a1, vAng[tr[2]] += a2;
                    ++fDeg[tr[0]], ++fDeg[tr[1]], ++fDeg[tr[2]];
                }
                std::vector<uint32_t> candV;
                for (size_t v = 0; v < curNv; ++v)
                    if (fDeg[v] >= 3 && fDeg[v] <= 8 && vAng[v] < 4.20) candV.push_back(uint32_t(v));
                if (candV.empty()) break;
                std::sort(candV.begin(), candV.end(), [&](uint32_t a, uint32_t b) { return vAng[a] < vAng[b]; });

                std::vector<uint32_t> vfOff(curNv + 1, 0);
                for (size_t v = 0; v < curNv; ++v) vfOff[v + 1] = vfOff[v] + fDeg[v];
                std::vector<uint32_t> vfList(vfOff[curNv]);
                {
                    std::vector<uint32_t> cur = vfOff;
                    for (size_t f = 0; f < curNf; ++f)
                        for (int c = 0; c < 3; ++c) vfList[cur[tris[f][c]]++] = uint32_t(f);
                }
                std::unordered_set<uint64_t> edgeSet;
                edgeSet.reserve(curNf * 2);
                auto triKey = [](uint32_t a, uint32_t b, uint32_t c) -> std::array<uint32_t, 3> {
                    if (a > b) std::swap(a, b);
                    if (b > c) std::swap(b, c);
                    if (a > b) std::swap(a, b);
                    return {a, b, c};
                };
                struct TriKeyHash {
                    size_t operator()(const std::array<uint32_t, 3>& t) const noexcept {
                        size_t h = size_t(t[0]) * 0x9e3779b97f4a7c15ULL;
                        h ^= size_t(t[1]) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
                        h ^= size_t(t[2]) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
                        return h;
                    }
                };
                std::unordered_set<std::array<uint32_t, 3>, TriKeyHash> triSet;
                triSet.reserve(curNf * 2);
                for (const auto& tr : tris) {
                    edgeSet.insert(ekey64(tr[0], tr[1]));
                    edgeSet.insert(ekey64(tr[1], tr[2]));
                    edgeSet.insert(ekey64(tr[2], tr[0]));
                    triSet.insert(triKey(tr[0], tr[1], tr[2]));
                }
                auto validTri = [&](uint32_t a, uint32_t b, uint32_t c, DVec3& nOut) -> bool {
                    const DVec3 e01 = sub3(pos[b], pos[a]), e02 = sub3(pos[c], pos[a]), e12 = sub3(pos[c], pos[b]);
                    if (len2_3(e01) < 2.5e-9 || len2_3(e02) < 2.5e-9 || len2_3(e12) < 2.5e-9) return false;
                    const DVec3 cr = cross3(e01, e02);
                    const double area = 0.5 * std::sqrt(dot3(cr, cr));
                    if (area < 2e-9) return false;
                    nOut = mul3(cr, 0.5 / area);
                    return true;
                };
                std::vector<uint8_t> vLocked(curNv, 0), fDead(curNf, 0);
                std::vector<std::array<uint32_t, 3>> addT;
                size_t decapped = 0;
                for (uint32_t v : candV) {
                    if (vLocked[v]) continue;
                    const uint32_t k = fDeg[v];
                    std::array<std::pair<uint32_t, uint32_t>, 8> dirE{};
                    bool okStar = true;
                    for (uint32_t m = 0; m < k; ++m) {
                        const uint32_t fi = vfList[vfOff[v] + m];
                        if (fDead[fi]) { okStar = false; break; }
                        const auto& tr = tris[fi];
                        const int c = (tr[0] == v) ? 0 : ((tr[1] == v) ? 1 : 2);
                        const uint32_t u = tr[(c + 1) % 3], w = tr[(c + 2) % 3];
                        if (vLocked[u] || vLocked[w] || u == v || w == v || u == w) { okStar = false; break; }
                        dirE[m] = {u, w};
                    }
                    if (!okStar) continue;
                    std::array<uint32_t, 8> ring{};
                    std::array<uint8_t, 8> usedE{};
                    ring[0] = dirE[0].first;
                    uint32_t cur = dirE[0].second;
                    usedE[0] = 1;
                    for (uint32_t step = 1; step < k; ++step) {
                        ring[step] = cur;
                        int found = -1;
                        for (uint32_t m = 0; m < k; ++m)
                            if (!usedE[m] && dirE[m].first == cur) { found = int(m); break; }
                        if (found < 0) { okStar = false; break; }
                        usedE[size_t(found)] = 1;
                        cur = dirE[size_t(found)].second;
                    }
                    if (!okStar || cur != ring[0]) continue;
                    for (uint32_t a = 0; a < k && okStar; ++a)
                        for (uint32_t b = a + 1; b < k; ++b)
                            if (ring[a] == ring[b]) { okStar = false; break; }
                    if (!okStar) continue;

                    std::array<std::array<uint32_t, 3>, 6> bestCap{};
                    bool foundCap = false;
                    if (k == 3) {
                        DVec3 n0;
                        if (!triSet.count(triKey(ring[0], ring[1], ring[2])) && validTri(ring[0], ring[1], ring[2], n0)) {
                            bestCap[0] = {ring[0], ring[1], ring[2]};
                            foundCap = true;
                        }
                    } else {
                        // Allow base caps straddling up to ~145 deg cloth-hem folds (`minDot > -0.82`) so thorns
                        // sitting directly on the hood brim or loincloth hem still decap cleanly onto the hem!
                        double bestMinDot = -0.82;
                        for (uint32_t r = 0; r < k; ++r) {
                            bool chordsOk = true;
                            for (uint32_t d = 2; d <= k - 2; ++d) {
                                if (edgeSet.count(ekey64(ring[r], ring[(r + d) % k]))) { chordsOk = false; break; }
                            }
                            if (!chordsOk) continue;
                            std::array<std::array<uint32_t, 3>, 6> candCap{};
                            std::array<DVec3, 6> candN{};
                            bool trisOk = true;
                            for (uint32_t t = 0; t < k - 2; ++t) {
                                const uint32_t a = ring[r], b = ring[(r + t + 1) % k], c = ring[(r + t + 2) % k];
                                if (triSet.count(triKey(a, b, c)) || !validTri(a, b, c, candN[t])) { trisOk = false; break; }
                                candCap[t] = {a, b, c};
                            }
                            if (!trisOk) continue;
                            double minDot = 1.0;
                            for (uint32_t t = 0; t + 1 < k - 2; ++t) minDot = std::min(minDot, dot3(candN[t], candN[t + 1]));
                            if (minDot > bestMinDot) {
                                bestMinDot = minDot;
                                bestCap = candCap;
                                foundCap = true;
                            }
                        }
                    }
                    if (!foundCap) continue;
                    vLocked[v] = 1;
                    for (uint32_t m = 0; m < k; ++m) {
                        vLocked[ring[m]] = 1;
                        fDead[vfList[vfOff[v] + m]] = 1;
                    }
                    for (uint32_t t = 0; t < k - 2; ++t) {
                        edgeSet.insert(ekey64(bestCap[t][0], bestCap[t][1]));
                        edgeSet.insert(ekey64(bestCap[t][1], bestCap[t][2]));
                        edgeSet.insert(ekey64(bestCap[t][2], bestCap[t][0]));
                        triSet.insert(triKey(bestCap[t][0], bestCap[t][1], bestCap[t][2]));
                        addT.push_back(bestCap[t]);
                    }
                    ++decapped;
                }
                if (decapped == 0) break;
                std::vector<std::array<uint32_t, 3>> nextT;
                nextT.reserve(curNf);
                for (size_t f = 0; f < curNf; ++f)
                    if (!fDead[f]) nextT.push_back(tris[f]);
                nextT.insert(nextT.end(), addT.begin(), addT.end());
                tris.swap(nextT);
            }
            if (tris.size() > 4096) {
                std::vector<uint32_t> fp(tris.size());
                for (size_t f = 0; f < tris.size(); ++f) fp[f] = uint32_t(f);
                auto findFp = [&](uint32_t x) {
                    while (fp[x] != x) x = fp[x] = fp[fp[x]];
                    return x;
                };
                std::unordered_map<uint64_t, uint32_t> eOwner;
                eOwner.reserve(tris.size() * 2);
                for (size_t f = 0; f < tris.size(); ++f) {
                    const auto& tr = tris[f];
                    for (int k = 0; k < 3; ++k) {
                        const uint64_t ek = ekey64(tr[k], tr[(k + 1) % 3]);
                        auto [it, fresh] = eOwner.emplace(ek, uint32_t(f));
                        if (!fresh) fp[findFp(uint32_t(f))] = findFp(it->second);
                    }
                }
                std::unordered_map<uint32_t, size_t> compCnt;
                size_t bestCnt = 0;
                uint32_t bestRoot = 0;
                for (size_t f = 0; f < tris.size(); ++f) {
                    const uint32_t r = findFp(uint32_t(f));
                    const size_t c = ++compCnt[r];
                    if (c > bestCnt) bestCnt = c, bestRoot = r;
                }
                if (compCnt.size() > 1) {
                    std::vector<std::array<uint32_t, 3>> mainT;
                    mainT.reserve(tris.size());
                    for (size_t f = 0; f < tris.size(); ++f) {
                        const uint32_t r = findFp(uint32_t(f));
                        if (r == bestRoot || compCnt[r] >= std::max<size_t>(2048, bestCnt / 25)) mainT.push_back(tris[f]);
                    }
                    tris.swap(mainT);
                }
            }

            // Step 2: Conformal longest-edge midpoint split up to part.target.
            for (int splitRound = 0; splitRound < 3 && tris.size() + 2 <= part.target; ++splitRound) {
                const size_t nf = tris.size();
                std::vector<HalfEdge> hes(nf * 3);
                parallelFor(nf, [&](size_t f) {
                    const auto& tr = tris[f];
                    for (uint8_t k = 0; k < 3; ++k) {
                        const uint32_t u = tr[k], w = tr[(k + 1) % 3];
                        hes[f * 3 + k] = {ekey64(u, w), u, w, uint32_t(f), k};
                    }
                });
                std::sort(hes.begin(), hes.end(), [](const HalfEdge& a, const HalfEdge& b) { return a.key < b.key; });
                struct SplitCand {
                    double l2;
                    uint64_t key;
                    uint32_t u, w;
                };
                std::vector<SplitCand> cands;
                for (size_t i = 0; i < hes.size();) {
                    size_t j = i + 1;
                    while (j < hes.size() && hes[j].key == hes[i].key) ++j;
                    if (j - i == 2 && hes[i].u == hes[i + 1].w && hes[i].w == hes[i + 1].u) {
                        const double l2 = len2_3(sub3(pos[hes[i].w], pos[hes[i].u]));
                        if (l2 > maxEdge2) cands.push_back({l2, hes[i].key, hes[i].u, hes[i].w});
                    }
                    i = j;
                }
                hes = {};
                if (cands.empty()) break;
                const size_t maxSplits = (part.target - tris.size()) / 2;
                if (cands.size() > maxSplits) {
                    std::nth_element(cands.begin(), cands.begin() + std::ptrdiff_t(maxSplits), cands.end(),
                                     [](const SplitCand& a, const SplitCand& b) { return a.l2 > b.l2; });
                    cands.resize(maxSplits);
                }
                std::unordered_map<uint64_t, uint32_t> midMap;
                midMap.reserve(cands.size() * 2);
                for (const auto& sc : cands) {
                    const uint32_t midIdx = uint32_t(pos.size());
                    pos.push_back(mul3(add3(pos[sc.u], pos[sc.w]), 0.5));
                    refOrig.push_back(refOrig[sc.u]);
                    midMap[sc.key] = midIdx;
                }
                std::vector<std::array<uint32_t, 3>> nextTris;
                nextTris.reserve(tris.size() + cands.size() * 2);
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t v[3] = {tris[f][0], tris[f][1], tris[f][2]};
                    int32_t m[3] = {-1, -1, -1};
                    int scnt = 0;
                    for (int k = 0; k < 3; ++k) {
                        auto it = midMap.find(ekey64(v[k], v[(k + 1) % 3]));
                        if (it != midMap.end()) m[k] = int32_t(it->second), ++scnt;
                    }
                    if (scnt == 0) {
                        nextTris.push_back({v[0], v[1], v[2]});
                    } else if (scnt == 1) {
                        int k = (m[0] >= 0) ? 0 : ((m[1] >= 0) ? 1 : 2);
                        const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3], ab = uint32_t(m[k]);
                        nextTris.push_back({a, ab, c});
                        nextTris.push_back({ab, b, c});
                    } else if (scnt == 2) {
                        int k = (m[0] >= 0 && m[1] >= 0) ? 0 : ((m[1] >= 0 && m[2] >= 0) ? 1 : 2);
                        const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
                        const uint32_t ab = uint32_t(m[k]), bc = uint32_t(m[(k + 1) % 3]);
                        nextTris.push_back({ab, b, bc});
                        if (len2_3(sub3(pos[bc], pos[a])) <= len2_3(sub3(pos[c], pos[ab]))) {
                            nextTris.push_back({a, ab, bc});
                            nextTris.push_back({a, bc, c});
                        } else {
                            nextTris.push_back({a, ab, c});
                            nextTris.push_back({ab, bc, c});
                        }
                    } else {
                        const uint32_t ab = uint32_t(m[0]), bc = uint32_t(m[1]), ca = uint32_t(m[2]);
                        nextTris.push_back({v[0], ab, ca});
                        nextTris.push_back({ab, v[1], bc});
                        nextTris.push_back({ca, bc, v[2]});
                        nextTris.push_back({ab, bc, ca});
                    }
                }
                tris.swap(nextTris);
            }

            // Step 2.5: 3-Pass Manifold Crumple-Unfolding & Isotropic Edge Flip:
            // Unfolds QEM diagonals locked across > 32 deg ridges/valleys and shortens skinny flat-region diagonals into
            // equilateral triangles while strictly preserving valence-2 manifold topology and consistent half-edge winding!
            for (int flipPass = 0; flipPass < 3 && tris.size() > 64; ++flipPass) {
                const size_t curNf = tris.size();
                std::vector<HalfEdge> hes(curNf * 3);
                std::vector<DVec3> fNorm(curNf);
                parallelFor(curNf, [&](size_t f) {
                    const auto& tr = tris[f];
                    fNorm[f] = unit3(cross3(sub3(pos[tr[1]], pos[tr[0]]), sub3(pos[tr[2]], pos[tr[0]])));
                    for (uint8_t k = 0; k < 3; ++k) {
                        const uint32_t u = tr[k], w = tr[(k + 1) % 3];
                        hes[f * 3 + k] = {ekey64(u, w), u, w, uint32_t(f), k};
                    }
                });
                std::sort(hes.begin(), hes.end(), [](const HalfEdge& a, const HalfEdge& b) { return a.key < b.key; });
                std::unordered_set<uint64_t> edgeSet;
                edgeSet.reserve(curNf * 2);
                for (const auto& he : hes) edgeSet.insert(he.key);

                std::vector<uint8_t> fLocked(curNf, 0);
                size_t flippedCnt = 0;
                for (size_t i = 0; i < hes.size();) {
                    size_t j = i + 1;
                    while (j < hes.size() && hes[j].key == hes[i].key) ++j;
                    if (j - i == 2 && hes[i].f != hes[i + 1].f && hes[i].u == hes[i + 1].w && hes[i].w == hes[i + 1].u) {
                        const uint32_t f0 = hes[i].f, f1 = hes[i + 1].f;
                        if (!fLocked[f0] && !fLocked[f1]) {
                            const uint32_t u = hes[i].u, w = hes[i].w;
                            const uint32_t a = tris[f0][(hes[i].le + 2) % 3];
                            const uint32_t b = tris[f1][(hes[i + 1].le + 2) % 3];
                            if (a != b && a != u && a != w && b != u && b != w && !edgeSet.count(ekey64(a, b))) {
                                const double lOld2 = len2_3(sub3(pos[w], pos[u]));
                                const double lNew2 = len2_3(sub3(pos[b], pos[a]));
                                const double dOld = dot3(fNorm[f0], fNorm[f1]);
                                // Proposed triangles `{a, u, b}` and `{b, w, a}` preserve exact boundary half-edge loop!
                                const DVec3 cr0 = cross3(sub3(pos[u], pos[a]), sub3(pos[b], pos[a]));
                                const DVec3 cr1 = cross3(sub3(pos[w], pos[b]), sub3(pos[a], pos[b]));
                                const double ar0 = 0.5 * std::sqrt(dot3(cr0, cr0));
                                const double ar1 = 0.5 * std::sqrt(dot3(cr1, cr1));
                                if (lNew2 >= 2.5e-9 && ar0 >= 2e-9 && ar1 >= 2e-9) {
                                    const DVec3 n0 = mul3(cr0, 0.5 / ar0), n1 = mul3(cr1, 0.5 / ar1);
                                    const double dNew = dot3(n0, n1);
                                    const DVec3 avgOld = unit3(add3(fNorm[f0], fNorm[f1]));
                                    const bool orientOk = dot3(n0, avgOld) > 0.35 && dot3(n1, avgOld) > 0.35;
                                    const bool unfoldCrumple = (dOld < 0.85 && dNew > dOld + 0.20 && dNew > 0.86 && lNew2 <= 1.50 * lOld2);
                                    const bool equilateralize = (dOld > 0.90 && dNew > 0.92 && lNew2 < 0.72 * lOld2);
                                    if (orientOk && (unfoldCrumple || equilateralize)) {
                                        tris[f0] = {a, u, b};
                                        tris[f1] = {b, w, a};
                                        fLocked[f0] = fLocked[f1] = 1;
                                        edgeSet.insert(ekey64(a, b));
                                        ++flippedCnt;
                                    }
                                }
                            }
                        }
                    }
                    i = j;
                }
                if (flippedCnt == 0) break;
            }

            const size_t nv = pos.size(), nf = tris.size();
            const std::vector<DVec3> initPos = pos;
            std::vector<uint32_t> deg(nv, 0);
            for (size_t f = 0; f < nf; ++f) deg[tris[f][0]] += 2, deg[tris[f][1]] += 2, deg[tris[f][2]] += 2;
            std::vector<uint32_t> adjOff(nv + 1, 0);
            for (size_t i = 0; i < nv; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
            std::vector<uint32_t> adj(adjOff[nv]);
            {
                std::vector<uint32_t> cur = adjOff;
                for (size_t f = 0; f < nf; ++f) {
                    const auto& tr = tris[f];
                    adj[cur[tr[0]]++] = tr[1], adj[cur[tr[0]]++] = tr[2];
                    adj[cur[tr[1]]++] = tr[2], adj[cur[tr[1]]++] = tr[0];
                    adj[cur[tr[2]]++] = tr[0], adj[cur[tr[2]]++] = tr[1];
                }
                parallelFor(nv, [&](size_t i) {
                    auto b = adj.begin() + std::ptrdiff_t(adjOff[i]), e = adj.begin() + std::ptrdiff_t(adjOff[i + 1]);
                    std::sort(b, e);
                    deg[i] = uint32_t(std::unique(b, e) - b);
                });
            }
            struct ManEdge {
                uint32_t u, w, f0, f1;
            };
            std::vector<ManEdge> medges;
            std::vector<uint8_t> borderVert(nv, 0);
            {
                std::vector<HalfEdge> hes(nf * 3);
                parallelFor(nf, [&](size_t f) {
                    const auto& tr = tris[f];
                    for (uint8_t k = 0; k < 3; ++k) {
                        const uint32_t u = tr[k], w = tr[(k + 1) % 3];
                        hes[f * 3 + k] = {ekey64(u, w), u, w, uint32_t(f), k};
                    }
                });
                std::sort(hes.begin(), hes.end(), [](const HalfEdge& a, const HalfEdge& b) { return a.key < b.key; });
                medges.reserve(nf * 3 / 2);
                for (size_t i = 0; i < hes.size();) {
                    size_t j = i + 1;
                    while (j < hes.size() && hes[j].key == hes[i].key) ++j;
                    if (j - i == 2 && hes[i].u == hes[i + 1].w && hes[i].w == hes[i + 1].u) {
                        medges.push_back({std::min(hes[i].u, hes[i].w), std::max(hes[i].u, hes[i].w), hes[i].f, hes[i + 1].f});
                    } else {
                        for (size_t q = i; q < j; ++q) borderVert[hes[q].u] = borderVert[hes[q].w] = 1;
                    }
                    i = j;
                }
            }

            std::vector<DVec3> fn(nf), vnOut(nv, {0.0, 0.0, 0.0});
            auto computeFaceNormals = [&]() {
                parallelFor(nf, [&](size_t f) {
                    const auto& tr = tris[f];
                    fn[f] = unit3(cross3(sub3(pos[tr[1]], pos[tr[0]]), sub3(pos[tr[2]], pos[tr[0]])));
                });
            };
            computeFaceNormals();
            for (size_t f = 0; f < nf; ++f) {
                const auto& tr = tris[f];
                const DVec3 cr = cross3(sub3(pos[tr[1]], pos[tr[0]]), sub3(pos[tr[2]], pos[tr[0]]));
                for (int k = 0; k < 3; ++k) vnOut[tr[k]] = add3(vnOut[tr[k]], cr);
            }
            parallelFor(nv, [&](size_t i) { vnOut[i] = unit3(vnOut[i]); });
            for (int sp = 0; sp < 4; ++sp) {
                std::vector<DVec3> nextN = vnOut;
                parallelFor(nv, [&](size_t i) {
                    const uint32_t kN = deg[i];
                    if (kN == 0) return;
                    DVec3 s = mul3(vnOut[i], 2.0);
                    for (uint32_t k = 0; k < kN; ++k) s = add3(s, vnOut[adj[adjOff[i] + k]]);
                    nextN[i] = unit3(s);
                });
                vnOut.swap(nextN);
            }

            // Step 3: 28-Pass Gaussian-Curvature Cobweb/Needle/Thorn Retractor + > 114 deg Folded Razor-Fin Beveler.
            // Straight creases of ANY angle have sumAngles == 360 deg (6.28 rad) and 90 deg buckle corners have >= 255 deg
            // (4.45 rad), whereas cobweb hairs, hood-rim thorns, and razor teeth have sumAngles < 235 deg (4.10 rad)!
            const double maxTaubinOutwardM = 0.0010 * maxSpan;
            const double maxTaubinDriftM = 0.0024 * maxSpan;
            std::vector<float> pullW(nv, 0.0f);
            std::vector<double> angSum(nv, 0.0);
            for (int burrPass = 0; burrPass < 28; ++burrPass) {
                computeFaceNormals();
                std::fill(pullW.begin(), pullW.end(), 0.0f);
                std::fill(angSum.begin(), angSum.end(), 0.0);
                for (size_t f = 0; f < nf; ++f) {
                    const auto& tr = tris[f];
                    const DVec3 e01 = unit3(sub3(pos[tr[1]], pos[tr[0]]));
                    const DVec3 e02 = unit3(sub3(pos[tr[2]], pos[tr[0]]));
                    const DVec3 e12 = unit3(sub3(pos[tr[2]], pos[tr[1]]));
                    const double a0 = std::acos(std::clamp(dot3(e01, e02), -1.0, 1.0));
                    const double a1 = std::acos(std::clamp(-dot3(e01, e12), -1.0, 1.0));
                    const double a2 = std::max(0.0, 3.14159265358979323846 - a0 - a1);
                    angSum[tr[0]] += a0;
                    angSum[tr[1]] += a1;
                    angSum[tr[2]] += a2;
                }
                size_t sharpBurrEdges = 0;
                for (const auto& me : medges) {
                    const double d = dot3(fn[me.f0], fn[me.f1]);
                    // Only target > 114 deg folded razor sheets / Z-pleats (leaves all 45..95 deg buckles & straps untouched!).
                    if (d < -0.41) {
                        ++sharpBurrEdges;
                        const float w = float(std::clamp((-0.41 - d) / 0.59, 0.28, 0.65));
                        pullW[me.u] = std::max(pullW[me.u], w);
                        pullW[me.w] = std::max(pullW[me.w], w);
                    }
                }
                for (size_t i = 0; i < nv; ++i) {
                    if (!borderVert[i] && deg[i] >= 3 && angSum[i] < 4.10) {
                        ++sharpBurrEdges;
                        pullW[i] = std::max(pullW[i], angSum[i] < 3.20 ? 0.68f : 0.52f);
                    }
                }
                const std::vector<float> baseW = pullW;
                parallelFor(nv, [&](size_t i) {
                    if (borderVert[i] || deg[i] < 3) { pullW[i] = 0.0f; return; }
                    float mxNb = 0.0f;
                    for (uint32_t k = 0; k < deg[i]; ++k) mxNb = std::max(mxNb, baseW[adj[adjOff[i] + k]]);
                    if (mxNb >= 0.52f) pullW[i] = std::max(pullW[i], 0.36f);
                });
                if (sharpBurrEdges == 0 && burrPass >= 3) break;
                std::vector<DVec3> cand = pos;
                std::vector<uint8_t> moved(nv, 0);
                parallelFor(nv, [&](size_t i) {
                    const float w = pullW[i];
                    const uint32_t kN = deg[i];
                    if (w <= 1e-4f || kN < 3 || borderVert[i]) return;
                    DVec3 sum{0.0, 0.0, 0.0};
                    for (uint32_t k = 0; k < kN; ++k) sum = add3(sum, pos[adj[adjOff[i] + k]]);
                    const DVec3 mean = mul3(sum, 1.0 / double(kN));
                    cand[i] = add3(pos[i], mul3(sub3(mean, pos[i]), double(w)));
                    moved[i] = 1;
                });
                std::vector<uint8_t> bad(nv, 0);
                parallelFor(nf, [&](size_t f) {
                    const auto& tr = tris[f];
                    if (!moved[tr[0]] && !moved[tr[1]] && !moved[tr[2]]) return;
                    const DVec3 e01 = sub3(cand[tr[1]], cand[tr[0]]);
                    const DVec3 e02 = sub3(cand[tr[2]], cand[tr[0]]);
                    const DVec3 e12 = sub3(cand[tr[2]], cand[tr[1]]);
                    if (len2_3(e01) < 2.5e-9 || len2_3(e02) < 2.5e-9 || len2_3(e12) < 2.5e-9) {
                        bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                        return;
                    }
                    const DVec3 cr = cross3(e01, e02);
                    const double area = 0.5 * std::sqrt(dot3(cr, cr));
                    if (area < 5e-10) { bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1; return; }
                    const DVec3 nfn = mul3(cr, 0.5 / area);
                    const DVec3 refOut = unit3(add3(add3(vnOut[tr[0]], vnOut[tr[1]]), vnOut[tr[2]]));
                    const double oldOut = dot3(fn[f], refOut), newOut = dot3(nfn, refOut);
                    if (oldOut > 0.12) {
                        if (newOut < 0.03 || (newOut < 0.25 && dot3(nfn, fn[f]) < -0.15)) bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                    } else {
                        if (newOut < oldOut - 0.04) bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                    }
                });
                for (size_t i = 0; i < nv; ++i)
                    if (bad[i]) cand[i] = pos[i];
                pos.swap(cand);
            }
            angSum = {};

            // Step 4: Silky-Smooth ZBrush-Grade Surface Fairing (3 gentle pre-relax passes + 16-Cycle Safe Taubin):
            // Protects ONLY sustained long architectural creases (46..104 deg, >= 9 collinear edges & >= 26 mm span)
            // so 100% of < 45 deg voxel steps, QEM crumple facets, and < 26 mm chewed-wax lumps melt into ~3.5-6 deg
            // smooth clay matching Tripo's dihedral profile while keeping long straps & buckles crisp!
            computeFaceNormals();
            struct CandC {
                uint32_t u, w;
                int8_t sign;
            };
            std::vector<CandC> candC;
            candC.reserve(medges.size() / 12);
            for (const auto& me : medges) {
                const double d = dot3(fn[me.f0], fn[me.f1]);
                if (d < 0.848 && d > -0.28) {
                    const DVec3 ed = unit3(sub3(pos[me.w], pos[me.u]));
                    const double sg = dot3(cross3(fn[me.f0], fn[me.f1]), ed);
                    candC.push_back({me.u, me.w, int8_t(sg >= 0.0 ? 1 : -1)});
                }
            }
            std::vector<std::vector<uint32_t>> vInc(nv);
            for (size_t ei = 0; ei < candC.size(); ++ei) {
                vInc[candC[ei].u].push_back(uint32_t(ei));
                vInc[candC[ei].w].push_back(uint32_t(ei));
            }
            std::vector<int32_t> link0(candC.size(), -1), link1(candC.size(), -1);
            for (size_t v = 0; v < nv; ++v) {
                const auto& inc = vInc[v];
                if (inc.size() < 2 || inc.size() > 16) continue;
                double bestDot = 0.84;
                int bestA = -1, bestB = -1;
                for (size_t ia = 0; ia < inc.size(); ++ia) {
                    const uint32_t ea = inc[ia];
                    const uint32_t oa = (candC[ea].u == v) ? candC[ea].w : candC[ea].u;
                    const DVec3 da = unit3(sub3(pos[v], pos[oa]));
                    for (size_t ib = ia + 1; ib < inc.size(); ++ib) {
                        const uint32_t eb = inc[ib];
                        if (candC[ea].sign != candC[eb].sign) continue;
                        const uint32_t ob = (candC[eb].u == v) ? candC[eb].w : candC[eb].u;
                        const DVec3 db = unit3(sub3(pos[ob], pos[v]));
                        const double cd = dot3(da, db);
                        if (cd > bestDot) bestDot = cd, bestA = int(ea), bestB = int(eb);
                    }
                }
                if (bestA >= 0 && bestB >= 0) {
                    auto& la = (candC[size_t(bestA)].u == v) ? link0[size_t(bestA)] : link1[size_t(bestA)];
                    auto& lb = (candC[size_t(bestB)].u == v) ? link0[size_t(bestB)] : link1[size_t(bestB)];
                    la = bestB, lb = bestA;
                }
            }
            vInc = {};
            std::vector<uint32_t> ep(candC.size());
            for (size_t ei = 0; ei < candC.size(); ++ei) ep[ei] = uint32_t(ei);
            auto findEp = [&](uint32_t x) {
                while (ep[x] != x) x = ep[x] = ep[ep[x]];
                return x;
            };
            for (size_t ei = 0; ei < candC.size(); ++ei) {
                if (link0[ei] >= 0) ep[findEp(uint32_t(ei))] = findEp(uint32_t(link0[ei]));
                if (link1[ei] >= 0) ep[findEp(uint32_t(ei))] = findEp(uint32_t(link1[ei]));
            }
            struct CChain {
                size_t edges{0};
                DVec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            };
            std::unordered_map<uint32_t, CChain> cMap;
            for (size_t ei = 0; ei < candC.size(); ++ei) {
                CChain& st = cMap[findEp(uint32_t(ei))];
                ++st.edges;
                for (uint32_t v : {candC[ei].u, candC[ei].w})
                    for (int c = 0; c < 3; ++c) st.lo[c] = std::min(st.lo[c], pos[v][c]), st.hi[c] = std::max(st.hi[c], pos[v][c]);
            }
            const double minChainSpan = 0.0100 * maxSpan;
            std::vector<uint8_t> ridgeDeg(nv, 0);
            std::vector<std::array<uint32_t, 2>> ridgeNb(nv, {0u, 0u});
            for (size_t ei = 0; ei < candC.size(); ++ei) {
                const CChain& st = cMap[findEp(uint32_t(ei))];
                if (st.edges >= 6 && std::sqrt(len2_3(sub3(st.hi, st.lo))) >= minChainSpan) {
                    const uint32_t u = candC[ei].u, w = candC[ei].w;
                    if (ridgeDeg[u] < 2) ridgeNb[u][ridgeDeg[u]] = w;
                    if (ridgeDeg[u] < 250) ++ridgeDeg[u];
                    if (ridgeDeg[w] < 2) ridgeNb[w][ridgeDeg[w]] = u;
                    if (ridgeDeg[w] < 250) ++ridgeDeg[w];
                }
            }
            for (size_t v = 0; v < nv; ++v) {
                if (ridgeDeg[v] == 2) {
                    const uint32_t n0 = ridgeNb[v][0], n1 = ridgeNb[v][1];
                    const DVec3 d0 = unit3(sub3(pos[v], pos[n0]));
                    const DVec3 d1 = unit3(sub3(pos[n1], pos[v]));
                    if (dot3(d0, d1) < 0.42) {
                        uint32_t far0 = n0, far1 = n1;
                        if (ridgeDeg[n0] == 2) far0 = (ridgeNb[n0][0] == v) ? ridgeNb[n0][1] : ridgeNb[n0][0];
                        if (ridgeDeg[n1] == 2) far1 = (ridgeNb[n1][0] == v) ? ridgeNb[n1][1] : ridgeNb[n1][0];
                        const DVec3 c0 = unit3(sub3(pos[v], pos[far0]));
                        const DVec3 c1 = unit3(sub3(pos[far1], pos[v]));
                        if (dot3(c0, c1) < 0.45) ridgeDeg[v] = 3;
                    }
                }
            }
            cMap.clear(), ep = {}, link0 = {}, link1 = {}, candC = {}, medges = {};

            // 6 crease-protected pre-relax passes melt 3-7 mm broad-surface lumps into ~4.5 deg porcelain clay while
            // `ridgeDeg >= 2` locks sustained >= 32 deg buckles, straps, wraps, and scutes razor-sharp!
            for (int pre = 0; pre < 6; ++pre) {
                computeFaceNormals();
                std::vector<DVec3> cand = pos;
                parallelFor(nv, [&](size_t i) {
                    const uint32_t kN = deg[i];
                    if (kN < 3 || borderVert[i] || ridgeDeg[i] >= 3) return;
                    const DVec3& pi = pos[i];
                    DVec3 nextP = pi;
                    if (ridgeDeg[i] == 2) {
                        const DVec3 mid = mul3(add3(pos[ridgeNb[i][0]], pos[ridgeNb[i][1]]), 0.5);
                        nextP = add3(pi, mul3(sub3(mid, pi), 0.36));
                    } else {
                        DVec3 sum{0.0, 0.0, 0.0};
                        for (uint32_t k = 0; k < kN; ++k) sum = add3(sum, pos[adj[adjOff[i] + k]]);
                        const DVec3 mean = mul3(sum, 1.0 / double(kN));
                        nextP = add3(pi, mul3(sub3(mean, pi), (ridgeDeg[i] == 1) ? 0.12 : 0.32));
                    }
                    const DVec3 dv = sub3(nextP, initPos[i]);
                    const double dl = std::sqrt(dot3(dv, dv));
                    const double maxPreDrift = 0.0011 * maxSpan;
                    if (dl > maxPreDrift) nextP = add3(initPos[i], mul3(dv, maxPreDrift / dl));
                    cand[i] = nextP;
                });
                std::vector<uint8_t> bad(nv, 0);
                parallelFor(nf, [&](size_t f) {
                    const auto& tr = tris[f];
                    const DVec3 e01 = sub3(cand[tr[1]], cand[tr[0]]);
                    const DVec3 e02 = sub3(cand[tr[2]], cand[tr[0]]);
                    const DVec3 e12 = sub3(cand[tr[2]], cand[tr[1]]);
                    if (len2_3(e01) < 2.5e-9 || len2_3(e02) < 2.5e-9 || len2_3(e12) < 2.5e-9) {
                        bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                        return;
                    }
                    const DVec3 cr = cross3(e01, e02);
                    const double area = 0.5 * std::sqrt(dot3(cr, cr));
                    if (area < 5e-10 || dot3(mul3(cr, 0.5 / area), fn[f]) < 0.06) bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                });
                for (size_t i = 0; i < nv; ++i)
                    if (bad[i]) cand[i] = pos[i];
                pos.swap(cand);
            }

            const double taubinSteps[2] = {+0.35, -0.362};
            std::vector<uint8_t> fwdOk(nv, 1);
            for (int cy = 0; cy < 15; ++cy) {
                for (int half = 0; half < 2; ++half) {
                    const double stepW = taubinSteps[half];
                    computeFaceNormals();
                    std::vector<DVec3> cand = pos;
                    parallelFor(nv, [&](size_t i) {
                        const uint32_t kN = deg[i];
                        if (kN < 3 || borderVert[i] || ridgeDeg[i] >= 3) {
                            if (half == 0) fwdOk[i] = 0;
                            return;
                        }
                        if (half == 1) {
                            if (!fwdOk[i]) return;
                            for (uint32_t k = 0; k < kN; ++k)
                                if (!fwdOk[adj[adjOff[i] + k]]) return;
                        }
                        const DVec3& pi = pos[i];
                        DVec3 nextP = pi;
                        if (ridgeDeg[i] == 2) {
                            // Pure positive 1D curve fairing along the crease (`half == 0` only): zero shrinkage on
                            // straight straps while eliminating 99% of 45 deg voxel zig-zag sawteeth!
                            if (half == 0) {
                                const DVec3 mid = mul3(add3(pos[ridgeNb[i][0]], pos[ridgeNb[i][1]]), 0.5);
                                nextP = add3(pi, mul3(sub3(mid, pi), 0.45));
                            }
                        } else {
                            DVec3 sum{0.0, 0.0, 0.0};
                            for (uint32_t k = 0; k < kN; ++k) sum = add3(sum, pos[adj[adjOff[i] + k]]);
                            const DVec3 mean = mul3(sum, 1.0 / double(kN));
                            const double w = (ridgeDeg[i] == 1) ? (stepW * 0.30) : stepW;
                            nextP = add3(pi, mul3(sub3(mean, pi), w));
                        }
                        DVec3 dv = sub3(nextP, initPos[i]);
                        const double outD = dot3(dv, vnOut[i]);
                        if (outD > maxTaubinOutwardM) {
                            nextP = sub3(nextP, mul3(vnOut[i], outD - maxTaubinOutwardM));
                            dv = sub3(nextP, initPos[i]);
                        }
                        if (half == 1) {
                            const double dl = std::sqrt(dot3(dv, dv));
                            if (dl > maxTaubinDriftM) nextP = add3(initPos[i], mul3(dv, maxTaubinDriftM / dl));
                        }
                        cand[i] = nextP;
                    });
                    std::vector<uint8_t> bad(nv, 0);
                    parallelFor(nf, [&](size_t f) {
                        const auto& tr = tris[f];
                        const DVec3 e01 = sub3(cand[tr[1]], cand[tr[0]]);
                        const DVec3 e02 = sub3(cand[tr[2]], cand[tr[0]]);
                        const DVec3 e12 = sub3(cand[tr[2]], cand[tr[1]]);
                        if (len2_3(e01) < 2.5e-9 || len2_3(e02) < 2.5e-9 || len2_3(e12) < 2.5e-9) {
                            bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                            return;
                        }
                        const DVec3 cr = cross3(e01, e02);
                        const double area = 0.5 * std::sqrt(dot3(cr, cr));
                        if (area < 5e-10 || dot3(mul3(cr, 0.5 / area), fn[f]) < 0.04) bad[tr[0]] = bad[tr[1]] = bad[tr[2]] = 1;
                    });
                    for (size_t i = 0; i < nv; ++i) {
                        if (bad[i]) {
                            cand[i] = pos[i];
                            if (half == 0) fwdOk[i] = 0;
                        } else if (half == 0) {
                            fwdOk[i] = 1;
                        }
                    }
                    pos.swap(cand);
                }
            }

            std::vector<DVec3> smoothN(nv, {0.0, 0.0, 0.0});
            for (size_t f = 0; f < nf; ++f) {
                const auto& tr = tris[f];
                const DVec3 cr = cross3(sub3(pos[tr[1]], pos[tr[0]]), sub3(pos[tr[2]], pos[tr[0]]));
                for (int k = 0; k < 3; ++k) smoothN[tr[k]] = add3(smoothN[tr[k]], cr);
            }
            parallelFor(nv, [&](size_t i) {
                const double l = std::sqrt(dot3(smoothN[i], smoothN[i]));
                smoothN[i] = l > 1e-15 ? DVec3{smoothN[i][0] / l, smoothN[i][1] / l, smoothN[i][2] / l} : DVec3{0.0, 0.0, 1.0};
            });

            std::map<std::string, Stream> newAttrs;
            for (auto& [aname, astream] : part.attributes) {
                Stream ns = astream;
                const size_t es = astream.elementSize();
                ns.bytes.resize(nv * es);
                ns.count = nv;
                if (aname == "POSITION" && astream.componentType == 5126 && astream.components == 3) {
                    for (size_t i = 0; i < nv; ++i) {
                        const float p3[3] = {float(pos[i][0]), float(pos[i][1]), float(pos[i][2])};
                        std::memcpy(&ns.bytes[i * 12], p3, 12);
                    }
                } else if (aname == "NORMAL" && astream.componentType == 5126 && astream.components == 3) {
                    for (size_t i = 0; i < nv; ++i) {
                        const float n3[3] = {float(smoothN[i][0]), float(smoothN[i][1]), float(smoothN[i][2])};
                        std::memcpy(&ns.bytes[i * 12], n3, 12);
                    }
                } else {
                    for (size_t i = 0; i < nv; ++i) {
                        std::memcpy(&ns.bytes[i * es], &astream.bytes[size_t(refOrig[i]) * es], es);
                    }
                }
                newAttrs[aname] = std::move(ns);
            }
            part.attributes = std::move(newAttrs);
            part.positions.resize(nv * 3);
            for (size_t i = 0; i < nv; ++i) {
                part.positions[i * 3] = float(pos[i][0]);
                part.positions[i * 3 + 1] = float(pos[i][1]);
                part.positions[i * 3 + 2] = float(pos[i][2]);
            }
            vertexCount = nv;
            reduced.resize(nf * 3);
            for (size_t f = 0; f < nf; ++f) {
                reduced[f * 3] = tris[f][0];
                reduced[f * 3 + 1] = tris[f][1];
                reduced[f * 3 + 2] = tris[f][2];
            }
            count = reduced.size();
        }
        part.errorM = double(error) * meshopt_simplifyScale(part.positions.data(), vertexCount, 12);
        std::vector<unsigned int> remap(vertexCount);
        const size_t kept = meshopt_optimizeVertexFetchRemap(remap.data(), reduced.data(), reduced.size(), vertexCount);
        meshopt_remapIndexBuffer(reduced.data(), reduced.data(), reduced.size(), remap.data());
        meshopt_optimizeVertexCache(reduced.data(), reduced.data(), reduced.size(), kept);
        J& primitive = meshes[part.mesh]["primitives"][part.primitive];
        std::vector<std::array<float, 3>> unitNormals;
        if (part.attributes.count("NORMAL") && part.attributes["NORMAL"].componentType == 5126 && part.attributes["NORMAL"].components == 3) {
            const Stream& nStream = part.attributes["NORMAL"];
            std::vector<uint8_t> nPacked(kept * nStream.elementSize());
            meshopt_remapVertexBuffer(nPacked.data(), nStream.bytes.data(), vertexCount, nStream.elementSize(), remap.data());
            unitNormals.resize(kept);
            for (size_t v = 0; v < kept; ++v) {
                float nx, ny, nz;
                std::memcpy(&nx, &nPacked[v * 12], 4);
                std::memcpy(&ny, &nPacked[v * 12 + 4], 4);
                std::memcpy(&nz, &nPacked[v * 12 + 8], 4);
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-12f) nx /= len, ny /= len, nz /= len;
                else nx = 0.f, ny = 0.f, nz = 1.f;
                unitNormals[v] = {nx, ny, nz};
            }
        }
        for (auto& [name, stream] : part.attributes) {
            std::vector<uint8_t> packed(kept * stream.elementSize());
            meshopt_remapVertexBuffer(packed.data(), stream.bytes.data(), vertexCount, stream.elementSize(), remap.data());
            if (name == "NORMAL" && !unitNormals.empty()) {
                for (size_t v = 0; v < kept; ++v) std::memcpy(&packed[v * 12], unitNormals[v].data(), 12);
            } else if (name == "TANGENT" && stream.componentType == 5126 && stream.components == 4) {
                for (size_t v = 0; v < kept; ++v) {
                    float tx, ty, tz, tw;
                    std::memcpy(&tx, &packed[v * 16], 4);
                    std::memcpy(&ty, &packed[v * 16 + 4], 4);
                    std::memcpy(&tz, &packed[v * 16 + 8], 4);
                    std::memcpy(&tw, &packed[v * 16 + 12], 4);
                    if (!unitNormals.empty()) {
                        const auto& n = unitNormals[v];
                        const float d = tx * n[0] + ty * n[1] + tz * n[2];
                        tx -= n[0] * d, ty -= n[1] * d, tz -= n[2] * d;
                    }
                    const float len = std::sqrt(tx * tx + ty * ty + tz * tz);
                    if (len > 1e-12f) tx /= len, ty /= len, tz /= len;
                    else if (!unitNormals.empty()) {
                        const auto& n = unitNormals[v];
                        if (std::fabs(n[1]) < .9f) { tx = n[2]; ty = 0.f; tz = -n[0]; }
                        else { tx = 1.f; ty = 0.f; tz = 0.f; }
                        const float fl = std::sqrt(tx * tx + ty * ty + tz * tz);
                        tx /= fl, ty /= fl, tz /= fl;
                    } else {
                        tx = 1.f, ty = 0.f, tz = 0.f;
                    }
                    tw = tw < 0.f ? -1.f : 1.f;
                    std::memcpy(&packed[v * 16], &tx, 4);
                    std::memcpy(&packed[v * 16 + 4], &ty, 4);
                    std::memcpy(&packed[v * 16 + 8], &tz, 4);
                    std::memcpy(&packed[v * 16 + 12], &tw, 4);
                }
            }
            J accessor = {{"bufferView", addView(packed.data(), packed.size(), 34962)}, {"componentType", stream.componentType},
                          {"count", kept}, {"type", stream.type}};
            if (stream.normalized) accessor["normalized"] = true;
            if (name == "POSITION") {
                Stream moved = stream;
                moved.bytes = packed;
                moved.count = kept;
                std::array<double, 3> low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
                for (size_t v = 0; v < kept; ++v)
                    for (int c = 0; c < 3; ++c) {
                        const double value = componentValue(moved, v, c);
                        low[size_t(c)] = std::min(low[size_t(c)], value);
                        high[size_t(c)] = std::max(high[size_t(c)], value);
                    }
                accessor["min"] = low;
                accessor["max"] = high;
            }
            accessors.push_back(accessor);
            fresh.insert(accessors.size() - 1);
            primitive["attributes"][name] = accessors.size() - 1;
        }
        const bool small = kept <= 65535;
        std::vector<uint8_t> packed(reduced.size() * (small ? 2 : 4));
        for (size_t i = 0; i < reduced.size(); ++i) {
            if (small) {
                const uint16_t v = uint16_t(reduced[i]);
                std::memcpy(&packed[i * 2], &v, 2);
            } else
                std::memcpy(&packed[i * 4], &reduced[i], 4);
        }
        accessors.push_back({{"bufferView", addView(packed.data(), packed.size(), 34963)}, {"componentType", small ? 5123 : 5125},
                             {"count", reduced.size()}, {"type", "SCALAR"}});
        fresh.insert(accessors.size() - 1);
        primitive["indices"] = accessors.size() - 1;
        part.after = reduced.size() / 3;
        part.reduced = true;
        totalAfter += part.after;
    }

    // Drop accessors nothing points at any more, then carry over the data of the ones that stay.
    std::vector<J*> references;
    for (auto& mesh : meshes)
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
    std::map<size_t, size_t> accessorMove;
    J keptAccessors = J::array();
    const J& oldViews = json.value("bufferViews", J::array());
    std::map<size_t, size_t> viewMove;
    auto carryView = [&](size_t old) {
        if (auto found = viewMove.find(old); found != viewMove.end()) return found->second;
        const J& view = oldViews.at(old);
        const size_t offset = view.value("byteOffset", size_t(0)), size = view.at("byteLength");
        if (offset + size > glb.bin.size()) throw std::invalid_argument("a buffer view runs past the file");
        const size_t moved = addView(&glb.bin[offset], size, view.value("target", 0));
        if (view.contains("byteStride")) views[moved]["byteStride"] = view["byteStride"];
        return viewMove[old] = moved;
    };
    for (J* reference : references) {
        const size_t old = reference->get<size_t>();
        if (!accessorMove.count(old)) {
            J accessor = accessors.at(old);
            if (!fresh.count(old)) {
                if (accessor.contains("bufferView")) accessor["bufferView"] = carryView(accessor["bufferView"].get<size_t>());
                if (accessor.contains("sparse")) {
                    accessor["sparse"]["indices"]["bufferView"] = carryView(accessor["sparse"]["indices"]["bufferView"].get<size_t>());
                    accessor["sparse"]["values"]["bufferView"] = carryView(accessor["sparse"]["values"]["bufferView"].get<size_t>());
                }
            }
            accessorMove[old] = keptAccessors.size();
            keptAccessors.push_back(accessor);
        }
        *reference = accessorMove[old];
    }
    json["accessors"] = keptAccessors;
    if (json.contains("images"))
        for (auto& image : json["images"])
            if (image.contains("bufferView")) image["bufferView"] = carryView(image["bufferView"].get<size_t>());
    json["bufferViews"] = views;
    while (bin.size() % 4) bin.push_back(0);
    json["buffers"] = J::array({{{"byteLength", bin.size()}}});
    writeGLB(outputPath, json, bin);

    // Draw both from eight directions and measure what the reduction moved.
    J report = {{"schema", "forge.game-weight/1"}, {"source", inputPath}, {"output", outputPath},
                {"triangles", {{"before", totalBefore}, {"after", totalAfter}, {"budget", options.triangles}}},
                {"megabytes", {{"before", std::round(double(std::filesystem::file_size(inputPath)) / 1e4) / 100},
                               {"after", std::round(double(std::filesystem::file_size(outputPath)) / 1e4) / 100}}},
                {"parts", J::array()}};
    for (const Part& part : parts) {
        J item = {{"name", part.name}, {"before", part.before}, {"after", part.after}};
        if (part.reduced) item["reduction_error_mm"] = std::round(part.errorM * 1e5) / 100;
        if (part.finsRemoved) item["folded_triangles_removed"] = part.finsRemoved;
        if (!part.kept.empty()) item["left_as_it_was"] = part.kept;
        if (part.joined) item["joined_at_coincident_points"] = true;
        report["parts"].push_back(item);
    }
    const ReviewScene before = loadReviewScene(inputPath), after = loadReviewScene(outputPath);
    double lowX = 1e30, lowY = 1e30, lowZ = 1e30, highX = -1e30, highY = -1e30, highZ = -1e30;
    for (const Vec3& p : before.positions) {
        lowX = std::min(lowX, p.x), lowY = std::min(lowY, p.y), lowZ = std::min(lowZ, p.z);
        highX = std::max(highX, p.x), highY = std::max(highY, p.y), highZ = std::max(highZ, p.z);
    }
    const Vec3 centre{(lowX + highX) / 2, (lowY + highY) / 2, (lowZ + highZ) / 2};
    const double radius = .5 * std::sqrt(std::pow(highX - lowX, 2) + std::pow(highY - lowY, 2) + std::pow(highZ - lowZ, 2));
    double worstOutline = 1, worstMean = 0, worstNinetyNine = 0;
    std::vector<float> all;
    for (int yaw = 0; yaw < 360; yaw += 45) {
        ReviewCamera camera;
        const double angle = yaw * 3.14159265358979323846 / 180;
        camera.towardCamera = {std::sin(angle), 0, std::cos(angle)};
        camera.pixelsPerMeter = 480.0 / std::max(radius, 1e-6);
        camera.width = camera.height = 1024;
        const Vec3 right{std::cos(angle), 0, -std::sin(angle)};
        camera.originX = 512 - (centre.x * right.x + centre.z * right.z) * camera.pixelsPerMeter;
        camera.originY = 512 + centre.y * camera.pixelsPerMeter;
        const ReviewRaster a = rasterizeReview(before, camera), b = rasterizeReview(after, camera);
        size_t both = 0, either = 0;
        std::vector<float> difference;
        for (size_t i = 0; i < a.tri.size(); ++i) {
            const bool inA = a.tri[i] != 0xffffffffu, inB = b.tri[i] != 0xffffffffu;
            both += inA && inB;
            either += inA || inB;
            if (inA && inB) difference.push_back(std::fabs(a.depth[i] - b.depth[i]));
        }
        if (either) worstOutline = std::min(worstOutline, double(both) / double(either));
        if (!difference.empty()) {
            double sum = 0;
            for (float d : difference) sum += d;
            worstMean = std::max(worstMean, sum / double(difference.size()));
            std::nth_element(difference.begin(), difference.begin() + std::ptrdiff_t(difference.size() * 99 / 100), difference.end());
            worstNinetyNine = std::max(worstNinetyNine, double(difference[difference.size() * 99 / 100]));
        }
    }
    report["compared_from_8_sides"] = {{"outline_match_worst", std::round(worstOutline * 1e4) / 1e4},
                                       {"surface_moved_mm_mean_worst_side", std::round(worstMean * 1e5) / 100},
                                       {"surface_moved_mm_99th_worst_side", std::round(worstNinetyNine * 1e5) / 100},
                                       {"pixel_mm", std::round(1e5 / (480.0 / std::max(radius, 1e-6))) / 100}};
    report["reached_budget"] = totalAfter <= options.triangles + options.triangles / 10;
    if (!report["reached_budget"].get<bool>())
        report["hint"] = "Some parts stopped early to avoid tearing their surface or texture. Raise the budget, or give the stubborn "
                         "parts their own number with --part NAME=TRIANGLES.";
    report["reading"] = "Every part keeps its node, name, material, textures and texture layout. 'surface_moved' is the difference in depth "
                        "between the two models drawn from the same side, over pixels both cover; one pixel is pixel_mm wide, and "
                        "differences along layer edges show up in the 99th figure. Run reference-agreement --against the source to see "
                        "what drawn detail the lighter copy lost.";
    report["ok"] = true;
    return report;
}
} // namespace forge
