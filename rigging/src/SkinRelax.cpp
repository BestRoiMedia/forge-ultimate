#include "forge/SkinRelax.hpp"
#include "GLBContainer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
struct Blob {
    J json;
    std::vector<uint8_t> bin;
};
Blob readGLB(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::invalid_argument("cannot open '" + path + "'");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
    auto u32 = [&](size_t at) {
        uint32_t v;
        if (at + 4 > bytes.size())
            throw std::invalid_argument("'" + path + "' is not a complete GLB");
        std::memcpy(&v, &bytes[at], 4);
        return v;
    };
    if (bytes.size() < 20 || u32(0) != 0x46546C67 || u32(4) != 2 || u32(16) != 0x4E4F534A)
        throw std::invalid_argument("'" + path + "' is not a binary glTF 2.0 file");
    const size_t jsonBytes = u32(12);
    if (20 + jsonBytes > bytes.size())
        throw std::invalid_argument("'" + path + "' has a truncated JSON chunk");
    Blob blob;
    try {
        blob.json = J::parse(bytes.begin() + 20, bytes.begin() + 20 + long(jsonBytes));
    } catch (const std::exception&) {
        throw std::invalid_argument("'" + path + "' has damaged JSON");
    }
    const size_t binAt = 20 + jsonBytes;
    if (binAt + 8 > bytes.size() || u32(binAt + 4) != 0x004E4942)
        throw std::invalid_argument("skin-relax needs a GLB with its data embedded");
    const size_t binBytes = u32(binAt);
    if (binAt + 8 + binBytes > bytes.size())
        throw std::invalid_argument("'" + path + "' has a truncated data chunk");
    blob.bin.assign(bytes.begin() + long(binAt) + 8, bytes.begin() + long(binAt + 8 + binBytes));
    return blob;
}
struct Accessor {
    size_t offset{}, stride{}, count{}, components{};
    int type{};
    bool normalized{};
};
size_t componentBytes(int type) {
    switch (type) {
    case 5120: case 5121: return 1;
    case 5122: case 5123: return 2;
    case 5125: case 5126: return 4;
    }
    throw std::invalid_argument("unsupported accessor component type");
}
Accessor accessor(const Blob& blob, size_t index) {
    const auto& a = blob.json.at("accessors").at(index);
    if (!a.contains("bufferView") || a.contains("sparse"))
        throw std::invalid_argument("skin-relax does not support sparse or empty accessors");
    const auto& view = blob.json.at("bufferViews").at(a.at("bufferView").get<size_t>());
    if (view.value("buffer", 0) != 0)
        throw std::invalid_argument("skin-relax needs a GLB with its data embedded");
    Accessor out;
    const std::string kind = a.at("type");
    out.components = kind == "SCALAR" ? 1 : kind == "VEC2" ? 2 : kind == "VEC3" ? 3 : kind == "VEC4" ? 4 : kind == "MAT4" ? 16 : 0;
    if (!out.components)
        throw std::invalid_argument("unsupported accessor type " + kind);
    out.type = a.at("componentType");
    out.count = a.at("count");
    out.normalized = a.value("normalized", false);
    out.offset = view.value("byteOffset", size_t(0)) + a.value("byteOffset", size_t(0));
    out.stride = view.value("byteStride", size_t(0));
    if (!out.stride)
        out.stride = componentBytes(out.type) * out.components;
    if (out.count && out.offset + (out.count - 1) * out.stride + componentBytes(out.type) * out.components > blob.bin.size())
        throw std::invalid_argument("accessor reaches past the end of the data");
    return out;
}
double readComponent(const Blob& blob, const Accessor& a, size_t element, size_t component) {
    const uint8_t* p = &blob.bin[a.offset + element * a.stride + component * componentBytes(a.type)];
    switch (a.type) {
    case 5121: return a.normalized ? *p / 255.0 : double(*p);
    case 5123: { uint16_t v; std::memcpy(&v, p, 2); return a.normalized ? v / 65535.0 : double(v); }
    case 5125: { uint32_t v; std::memcpy(&v, p, 4); return double(v); }
    case 5126: { float v; std::memcpy(&v, p, 4); return double(v); }
    }
    throw std::invalid_argument("unsupported skin attribute type");
}
void writeComponent(Blob& blob, const Accessor& a, size_t element, size_t component, double value) {
    uint8_t* p = &blob.bin[a.offset + element * a.stride + component * componentBytes(a.type)];
    switch (a.type) {
    case 5121: { *p = uint8_t(std::lround(a.normalized ? std::clamp(value, 0.0, 1.0) * 255.0 : value)); return; }
    case 5123: { uint16_t v = uint16_t(std::lround(a.normalized ? std::clamp(value, 0.0, 1.0) * 65535.0 : value)); std::memcpy(p, &v, 2); return; }
    case 5125: { uint32_t v = uint32_t(std::llround(value)); std::memcpy(p, &v, 4); return; }
    case 5126: { float v = float(value); std::memcpy(p, &v, 4); return; }
    }
    throw std::invalid_argument("unsupported skin attribute type");
}
using Weights = std::map<uint32_t, double>; // joint -> weight
double difference(const Weights& a, const Weights& b) {
    double sum = 0;
    for (const auto& [joint, w] : a) {
        auto other = b.find(joint);
        sum += std::abs(w - (other == b.end() ? 0.0 : other->second));
    }
    for (const auto& [joint, w] : b)
        if (!a.contains(joint))
            sum += w;
    return sum;
}
} // namespace

J relaxSkinWeightsGLB(const std::string& inputGLB, const std::string& outputGLB,
                      const SkinRelaxOptions& options) {
    if (!(options.cliff > 0 && options.cliff <= 2) || options.rings < 0 || options.rings > 16 ||
        options.iterations < 1 || options.iterations > 200 || options.rounds < 1 || options.rounds > 12 ||
        !(options.fineBoneFraction >= 0 && options.fineBoneFraction < 1))
        throw std::invalid_argument("skin-relax options are out of range");
    Blob blob = readGLB(inputGLB);
    if (!blob.json.contains("skins") || blob.json["skins"].empty())
        throw std::invalid_argument("skin-relax requires a skinned model");

    J skins = J::array();
    size_t totalChanged = 0;
    for (size_t s = 0; s < blob.json["skins"].size(); ++s) {
        const auto& skin = blob.json["skins"][s];
        const std::vector<size_t> joints = skin.at("joints").get<std::vector<size_t>>();
        // Primitives of every mesh a node uses with this skin.
        std::set<size_t> meshes;
        for (const auto& node : blob.json.at("nodes"))
            if (node.contains("mesh") && node.value("skin", size_t(-1)) == s)
                meshes.insert(node.at("mesh").get<size_t>());
        struct Part {
            Accessor position, jointIds, weights;
            size_t base;
        };
        std::vector<Part> parts;
        std::vector<std::array<double, 3>> points;
        std::vector<Weights> weight;
        std::vector<std::array<uint32_t, 3>> triangles;
        for (size_t m : meshes)
            for (const auto& primitive : blob.json.at("meshes").at(m).at("primitives")) {
                const auto& attributes = primitive.at("attributes");
                if (!attributes.contains("JOINTS_0") || !attributes.contains("WEIGHTS_0") ||
                    primitive.value("mode", 4) != 4)
                    continue;
                if (attributes.contains("JOINTS_1"))
                    throw std::invalid_argument("skin-relax supports four influences per vertex");
                Part part{accessor(blob, attributes.at("POSITION")), accessor(blob, attributes.at("JOINTS_0")),
                          accessor(blob, attributes.at("WEIGHTS_0")), points.size()};
                if (part.position.type != 5126 || part.jointIds.count != part.position.count ||
                    part.weights.count != part.position.count)
                    throw std::invalid_argument("skin attributes do not match the vertex count");
                for (size_t v = 0; v < part.position.count; ++v) {
                    points.push_back({readComponent(blob, part.position, v, 0), readComponent(blob, part.position, v, 1),
                                      readComponent(blob, part.position, v, 2)});
                    Weights w;
                    double sum = 0;
                    for (size_t k = 0; k < 4; ++k) {
                        const double value = readComponent(blob, part.weights, v, k);
                        const auto joint = uint32_t(readComponent(blob, part.jointIds, v, k));
                        if (value > 0 && joint < joints.size()) {
                            w[joint] += value;
                            sum += value;
                        }
                    }
                    if (sum > 0)
                        for (auto& [joint, value] : w)
                            value /= sum;
                    weight.push_back(std::move(w));
                }
                if (primitive.contains("indices")) {
                    const Accessor index = accessor(blob, primitive.at("indices"));
                    for (size_t t = 0; t + 2 < index.count; t += 3)
                        triangles.push_back({uint32_t(part.base + readComponent(blob, index, t, 0)),
                                             uint32_t(part.base + readComponent(blob, index, t + 1, 0)),
                                             uint32_t(part.base + readComponent(blob, index, t + 2, 0))});
                } else {
                    for (size_t t = 0; t + 2 < part.position.count; t += 3)
                        triangles.push_back({uint32_t(part.base + t), uint32_t(part.base + t + 1), uint32_t(part.base + t + 2)});
                }
                parts.push_back(part);
            }
        if (points.empty())
            continue;

        // Rest position of each joint from its inverse bind matrix; bone length to its parent joint.
        double low = points[0][1], high = low, lo[3] = {points[0][0], points[0][1], points[0][2]}, hi[3] = {lo[0], lo[1], lo[2]};
        for (const auto& p : points)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], p[size_t(k)]);
                hi[k] = std::max(hi[k], p[size_t(k)]);
            }
        low = lo[1];
        high = hi[1];
        const double extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-9});
        std::vector<std::array<double, 3>> origin(joints.size(), {0, 0, 0});
        std::vector<uint8_t> fine(joints.size(), 0);
        if (skin.contains("inverseBindMatrices")) {
            const Accessor ibm = accessor(blob, skin.at("inverseBindMatrices"));
            for (size_t j = 0; j < joints.size() && j < ibm.count; ++j) {
                double m[16];
                for (size_t k = 0; k < 16; ++k)
                    m[k] = readComponent(blob, ibm, j, k);
                // The bind origin solves R * o + t = 0 for column-major m.
                const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
                const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
                if (std::abs(det) < 1e-12)
                    continue;
                const double tx = -m[12], ty = -m[13], tz = -m[14];
                origin[j] = {(tx * (e * i - f * h) - b * (ty * i - f * tz) + c * (ty * h - e * tz)) / det,
                             (a * (ty * i - f * tz) - tx * (d * i - f * g) + c * (d * tz - ty * g)) / det,
                             (a * (e * tz - ty * h) - b * (d * tz - ty * g) + tx * (d * h - e * g)) / det};
            }
            std::map<size_t, size_t> jointOfNode, parentNode;
            for (size_t j = 0; j < joints.size(); ++j)
                jointOfNode[joints[j]] = j;
            const auto& nodes = blob.json.at("nodes");
            for (size_t n = 0; n < nodes.size(); ++n)
                if (nodes[n].contains("children"))
                    for (const auto& child : nodes[n]["children"])
                        parentNode[child.get<size_t>()] = n;
            for (size_t j = 0; j < joints.size(); ++j) {
                auto parent = parentNode.find(joints[j]);
                if (parent == parentNode.end() || !jointOfNode.contains(parent->second))
                    continue;
                const auto& p = origin[jointOfNode[parent->second]];
                const double length = std::sqrt(std::pow(origin[j][0] - p[0], 2) + std::pow(origin[j][1] - p[1], 2) +
                                                std::pow(origin[j][2] - p[2], 2));
                fine[j] = length < options.fineBoneFraction * (high - low);
            }
        }

        // Weld vertices that share a position so seams do not hide neighbours.
        std::map<std::array<long long, 3>, uint32_t> welded;
        std::vector<uint32_t> group(points.size());
        const double grid = extent * 1e-5;
        for (size_t v = 0; v < points.size(); ++v) {
            std::array<long long, 3> key{std::llround(points[v][0] / grid), std::llround(points[v][1] / grid),
                                         std::llround(points[v][2] / grid)};
            group[v] = welded.emplace(key, uint32_t(welded.size())).first->second;
        }
        const size_t groups = welded.size();
        std::vector<Weights> field(groups);
        std::vector<double> members(groups, 0);
        for (size_t v = 0; v < points.size(); ++v) {
            for (const auto& [joint, w] : weight[v])
                field[group[v]][joint] += w;
            members[group[v]] += 1;
        }
        for (size_t g = 0; g < groups; ++g)
            for (auto& [joint, w] : field[g])
                w /= members[g];
        std::vector<std::set<uint32_t>> neighbours(groups);
        for (const auto& t : triangles)
            for (int k = 0; k < 3; ++k) {
                uint32_t a = group[t[size_t(k)]], b = group[t[size_t((k + 1) % 3)]];
                if (a != b) {
                    neighbours[a].insert(b);
                    neighbours[b].insert(a);
                }
            }
        auto fineShare = [&](const Weights& w) {
            double sum = 0;
            for (const auto& [joint, value] : w)
                if (fine[joint])
                    sum += value;
            return sum;
        };
        auto measure = [&](size_t& cliffs, double& worst) {
            cliffs = 0;
            worst = 0;
            for (uint32_t a = 0; a < groups; ++a)
                for (uint32_t b : neighbours[a])
                    if (a < b && fineShare(field[a]) < 0.2 && fineShare(field[b]) < 0.2) {
                        const double d = difference(field[a], field[b]);
                        cliffs += d > options.cliff;
                        worst = std::max(worst, d);
                    }
        };
        size_t cliffsBefore = 0, cliffsAfter = 0;
        double worstBefore = 0, worstAfter = 0;
        measure(cliffsBefore, worstBefore);

        const std::vector<Weights> original = field;
        std::set<uint32_t> touched;
        double worstDropped = 0;
        for (int round = 0; round < options.rounds; ++round) {
            std::set<uint32_t> region;
            for (uint32_t a = 0; a < groups; ++a)
                for (uint32_t b : neighbours[a])
                    if (a < b && fineShare(field[a]) < 0.2 && fineShare(field[b]) < 0.2 &&
                        difference(field[a], field[b]) > options.cliff) {
                        region.insert(a);
                        region.insert(b);
                    }
            for (int ring = 0; ring < options.rings; ++ring) {
                std::set<uint32_t> grown = region;
                for (uint32_t v : region)
                    grown.insert(neighbours[v].begin(), neighbours[v].end());
                region = std::move(grown);
            }
            for (auto it = region.begin(); it != region.end();)
                it = fineShare(field[*it]) >= 0.2 ? region.erase(it) : std::next(it);
            if (region.empty())
                break;
            touched.insert(region.begin(), region.end());
            for (int pass = 0; pass < options.iterations; ++pass) {
                std::vector<std::pair<uint32_t, Weights>> next;
                for (uint32_t v : region) {
                    if (neighbours[v].empty())
                        continue;
                    Weights mixed;
                    for (uint32_t n : neighbours[v])
                        for (const auto& [joint, w] : field[n])
                            mixed[joint] += 0.5 * w / double(neighbours[v].size());
                    for (const auto& [joint, w] : field[v])
                        mixed[joint] += 0.5 * w;
                    next.push_back({v, std::move(mixed)});
                }
                for (auto& [v, w] : next)
                    field[v] = std::move(w);
            }
            // Keep the four strongest influences.
            for (uint32_t v : region) {
                std::vector<std::pair<double, uint32_t>> ranked;
                for (const auto& [joint, w] : field[v])
                    ranked.push_back({w, joint});
                std::sort(ranked.rbegin(), ranked.rend());
                double kept = 0, all = 0;
                for (size_t k = 0; k < ranked.size(); ++k) {
                    all += ranked[k].first;
                    if (k < 4)
                        kept += ranked[k].first;
                }
                worstDropped = std::max(worstDropped, all > 0 ? 1.0 - kept / all : 0.0);
                Weights top;
                for (size_t k = 0; k < ranked.size() && k < 4; ++k)
                    if (ranked[k].first > 1e-4)
                        top[ranked[k].second] = ranked[k].first / kept;
                field[v] = std::move(top);
            }
        }
        const std::set<uint32_t>& region = touched;
        measure(cliffsAfter, worstAfter);

        size_t changed = 0;
        for (const auto& part : parts)
            for (size_t v = 0; v < part.position.count; ++v) {
                const uint32_t g = group[part.base + v];
                if (!region.contains(g) || difference(field[g], original[g]) < 1e-6)
                    continue;
                ++changed;
                std::vector<std::pair<double, uint32_t>> ranked;
                for (const auto& [joint, w] : field[g])
                    ranked.push_back({w, joint});
                std::sort(ranked.rbegin(), ranked.rend());
                for (size_t k = 0; k < 4; ++k) {
                    writeComponent(blob, part.jointIds, v, k, k < ranked.size() ? ranked[k].second : 0);
                    writeComponent(blob, part.weights, v, k, k < ranked.size() ? ranked[k].first : 0.0);
                }
            }
        totalChanged += changed;
        skins.push_back({{"skin", s},
                         {"vertices", points.size()},
                         {"surface_points", groups},
                         {"cliff_edges_before", cliffsBefore},
                         {"cliff_edges", cliffsAfter},
                         {"worst_edge_difference_before", worstBefore},
                         {"worst_edge_difference", worstAfter},
                         {"smoothed_surface_points", region.size()},
                         {"vertices_changed", changed},
                         {"max_weight_dropped_by_four_influence_limit", worstDropped}});
    }
    detail::writeEmbeddedGLB(blob.json, blob.bin, outputGLB);
    return {{"schema", "forge.skin_relax/1"},
            {"input", fs::absolute(inputGLB).string()},
            {"output", fs::absolute(outputGLB).string()},
            {"cliff", options.cliff},
            {"rings", options.rings},
            {"iterations", options.iterations},
            {"rounds", options.rounds},
            {"vertices_changed", totalChanged},
            {"skins", skins},
            {"hint", totalChanged ? "Weights were smoothed across the cliffs. Run motion-check or retarget on the "
                                    "output with the clips that tore to confirm."
                                  : "No weight cliffs above the threshold were found; the file is an unchanged copy."}};
}
} // namespace forge
