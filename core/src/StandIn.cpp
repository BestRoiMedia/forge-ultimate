#include "forge/StandIn.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <meshoptimizer.h>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Matrix;
using glbedit::Stream;

struct P3 {
    double x{}, y{}, z{};
};
P3 operator-(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

// One piece of one material: everything a single joint carries.
struct Piece {
    int joint{};
    int material{-1};
    std::vector<P3> points;
    std::vector<std::array<float, 2>> uv;
    std::vector<std::array<float, 4>> colour;
    std::vector<uint32_t> triangles;
    size_t trianglesAtFirst{}, capTriangles{};
};
} // namespace

nlohmann::json makeStandIn(const std::string& inputPath, const std::string& outputPath, const StandInOptions& options) {
    Editor editor(inputPath);
    J& json = editor.json;
    if (!json.contains("skins") || json["skins"].empty()) throw std::invalid_argument("stand-in needs a rigged model; " + inputPath + " has no skeleton. Run layer-rig first.");
    const J skin = json["skins"][0];
    const J& jointNodes = skin.at("joints");
    const size_t jointCount = jointNodes.size();
    const auto world = editor.worldMatrices();
    J& nodes = json["nodes"];
    std::vector<int> parentNode(nodes.size(), -1);
    for (size_t n = 0; n < nodes.size(); ++n)
        for (const auto& child : nodes[n].value("children", J::array())) parentNode[child.get<size_t>()] = int(n);
    std::map<size_t, int> jointOfNode;
    for (size_t j = 0; j < jointCount; ++j) jointOfNode[jointNodes[j].get<size_t>()] = int(j);
    std::vector<int> parent(jointCount, -1);
    std::vector<std::string> name(jointCount);
    for (size_t j = 0; j < jointCount; ++j) {
        const size_t n = jointNodes[j].get<size_t>();
        name[j] = nodes[n].value("name", "joint " + std::to_string(j));
        for (int at = parentNode[n]; at >= 0; at = parentNode[size_t(at)])
            if (jointOfNode.count(size_t(at))) {
                parent[j] = jointOfNode[size_t(at)];
                break;
            }
    }
    // Which joint's piece a joint's surface goes into. Helper bones carry no piece of their own.
    std::vector<int> owner(jointCount);
    for (size_t j = 0; j < jointCount; ++j) owner[j] = int(j);
    if (skin.contains("extras"))
        for (const auto& helper : skin["extras"].value("forge_helper_bones", J::array())) {
            const auto found = std::find(name.begin(), name.end(), helper.value("name", std::string()));
            if (found != name.end() && parent[size_t(found - name.begin())] >= 0) owner[size_t(found - name.begin())] = parent[size_t(found - name.begin())];
        }
    auto ownerOf = [&](int j) {
        while (owner[size_t(j)] != j) j = owner[size_t(j)];
        return j;
    };

    // Gather every skinned triangle with the joint that holds most of it.
    struct Source {
        std::vector<P3> points;
        std::vector<std::array<float, 2>> uv;
        std::vector<std::array<float, 4>> colour;
        std::vector<std::array<uint16_t, 4>> joints;
        std::vector<std::array<float, 4>> weights;
        std::vector<uint32_t> triangles;
        int material{-1};
    };
    std::vector<Source> sources;
    P3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
    size_t trianglesBefore = 0;
    for (size_t m = 0; m < json.at("meshes").size(); ++m) {
        const auto& mesh = json["meshes"][m];
        const int meshNode = glbedit::nodeOfMesh(json, m);
        const bool isSkinnedNode = meshNode >= 0 && nodes[size_t(meshNode)].contains("skin");
        const Matrix toWorld = (!isSkinnedNode && meshNode >= 0) ? world[size_t(meshNode)] : glbedit::identity();
        for (const auto& primitive : mesh["primitives"]) {
            const J& attributes = primitive["attributes"];
            if (primitive.value("mode", 4) != 4 || !primitive.contains("indices") || !attributes.contains("JOINTS_0") || !attributes.contains("WEIGHTS_0")) continue;
            Source source;
            source.material = primitive.value("material", -1);
            const Stream position = editor.read(attributes["POSITION"].get<size_t>()), joints = editor.read(attributes["JOINTS_0"].get<size_t>()),
                         weights = editor.read(attributes["WEIGHTS_0"].get<size_t>()), index = editor.read(primitive["indices"].get<size_t>());
            for (size_t v = 0; v < position.count; ++v) {
                const double px = position.at(v, 0), py = position.at(v, 1), pz = position.at(v, 2);
                const P3 wp{toWorld[0] * px + toWorld[4] * py + toWorld[8] * pz + toWorld[12],
                            toWorld[1] * px + toWorld[5] * py + toWorld[9] * pz + toWorld[13],
                            toWorld[2] * px + toWorld[6] * py + toWorld[10] * pz + toWorld[14]};
                source.points.push_back(wp);
                source.joints.push_back({uint16_t(joints.at(v, 0)), uint16_t(joints.at(v, 1)), uint16_t(joints.at(v, 2)), uint16_t(joints.at(v, 3))});
                source.weights.push_back({float(weights.at(v, 0)), float(weights.at(v, 1)), float(weights.at(v, 2)), float(weights.at(v, 3))});
                const P3& p = source.points.back();
                low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)}, high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            }
            if (attributes.contains("TEXCOORD_0")) {
                const Stream uv = editor.read(attributes["TEXCOORD_0"].get<size_t>());
                for (size_t v = 0; v < uv.count; ++v) source.uv.push_back({float(uv.at(v, 0)), float(uv.at(v, 1))});
            }
            if (attributes.contains("COLOR_0")) {
                const Stream colour = editor.read(attributes["COLOR_0"].get<size_t>());
                for (size_t v = 0; v < colour.count; ++v)
                    source.colour.push_back({float(colour.at(v, 0)), float(colour.at(v, 1)), float(colour.at(v, 2)), colour.components > 3 ? float(colour.at(v, 3)) : 1.f});
            }
            for (size_t i = 0; i < index.count; ++i) source.triangles.push_back(uint32_t(index.values[i]));
            trianglesBefore += source.triangles.size() / 3;
            sources.push_back(std::move(source));
        }
    }
    if (sources.empty()) throw std::invalid_argument("stand-in found no skinned part in " + inputPath);
    // A stand-in carries no pictures: each point takes the colour the full model shows there,
    // sampled bilinearly directly from its glTF material (even when materials have no name).
    {
        auto linear = [](double c) { return c <= .04045 ? c / 12.92 : std::pow((c + .055) / 1.055, 2.4); };
        const J materials = json.value("materials", J::array());
        const J textures = json.value("textures", J::array());
        std::map<size_t, ReviewImage> decodedImages;
        auto getTextureImage = [&](int matIdx) -> const ReviewImage* {
            if (matIdx < 0 || size_t(matIdx) >= materials.size()) return nullptr;
            const J& pbr = materials[size_t(matIdx)].value("pbrMetallicRoughness", J::object());
            if (!pbr.contains("baseColorTexture")) return nullptr;
            const J& bct = pbr["baseColorTexture"];
            if (bct.value("texCoord", 0) != 0 || !bct.contains("index")) return nullptr;
            const size_t texIdx = bct["index"].get<size_t>();
            if (texIdx >= textures.size() || !textures[texIdx].contains("source")) return nullptr;
            const size_t imgIdx = textures[texIdx]["source"].get<size_t>();
            if (auto it = decodedImages.find(imgIdx); it != decodedImages.end()) return it->second.width > 0 ? &it->second : nullptr;
            ReviewImage img;
            try {
                const std::vector<uint8_t> bytes = editor.imageBytes(imgIdx);
                decodeReviewImage(bytes.data(), bytes.size(), img);
            } catch (const std::exception&) {
                img = {};
            }
            auto [ins, _] = decodedImages.emplace(imgIdx, std::move(img));
            return ins->second.width > 0 ? &ins->second : nullptr;
        };
        for (Source& source : sources) {
            std::array<float, 4> factor{1, 1, 1, 1};
            if (source.material >= 0 && size_t(source.material) < materials.size()) {
                const J& pbr = materials[size_t(source.material)].value("pbrMetallicRoughness", J::object());
                if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].size() >= 3)
                    for (int k = 0; k < 3; ++k) factor[size_t(k)] = pbr["baseColorFactor"][size_t(k)].get<float>();
            }
            const ReviewImage* texture = !source.uv.empty() ? getTextureImage(source.material) : nullptr;
            std::vector<std::array<float, 4>> colour(source.points.size());
            for (size_t v = 0; v < source.points.size(); ++v) {
                std::array<float, 4> c = source.colour.empty() ? std::array<float, 4>{1, 1, 1, 1} : source.colour[v];
                for (int k = 0; k < 3; ++k) c[size_t(k)] *= factor[size_t(k)];
                if (texture && texture->width > 0 && texture->height > 0) {
                    const double u = source.uv[v][0] - std::floor(source.uv[v][0]), w = source.uv[v][1] - std::floor(source.uv[v][1]);
                    const double fx = std::clamp(u * texture->width - .5, 0.0, double(texture->width - 1));
                    const double fy = std::clamp(w * texture->height - .5, 0.0, double(texture->height - 1));
                    const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                    const int x1 = std::min(texture->width - 1, x0 + 1), y1 = std::min(texture->height - 1, y0 + 1);
                    const double tx = fx - x0, ty = fy - y0;
                    const uint8_t* p00 = &texture->rgba[(size_t(y0) * size_t(texture->width) + size_t(x0)) * 4];
                    const uint8_t* p10 = &texture->rgba[(size_t(y0) * size_t(texture->width) + size_t(x1)) * 4];
                    const uint8_t* p01 = &texture->rgba[(size_t(y1) * size_t(texture->width) + size_t(x0)) * 4];
                    const uint8_t* p11 = &texture->rgba[(size_t(y1) * size_t(texture->width) + size_t(x1)) * 4];
                    for (int k = 0; k < 3; ++k) {
                        const double srgb = (1 - tx) * (1 - ty) * p00[k] + tx * (1 - ty) * p10[k] + (1 - tx) * ty * p01[k] + tx * ty * p11[k];
                        c[size_t(k)] *= float(linear(srgb / 255.0));
                    }
                }
                c[3] = 1;
                colour[v] = c;
            }
            source.colour = std::move(colour);
            source.uv.clear();
        }
    }
    const double height = high.y - low.y;

    auto holderOf = [&](const Source& source, size_t t) {
        std::map<int, float> votes;
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = source.triangles[t * 3 + size_t(k)];
            for (int i = 0; i < 4; ++i)
                if (source.weights[v][size_t(i)] > 0 && source.joints[v][size_t(i)] < jointCount) votes[ownerOf(int(source.joints[v][size_t(i)]))] += source.weights[v][size_t(i)];
        }
        int best = 0;
        float most = -1;
        for (const auto& [joint, vote] : votes)
            if (vote > most) most = vote, best = joint;
        return best;
    };
    // A piece too small to be worth moving on its own joins the piece it hangs from.
    {
        std::vector<P3> pieceLow(jointCount, P3{1e30, 1e30, 1e30}), pieceHigh(jointCount, P3{-1e30, -1e30, -1e30});
        std::vector<size_t> held(jointCount, 0);
        for (const Source& source : sources)
            for (size_t t = 0; t < source.triangles.size() / 3; ++t) {
                const int joint = holderOf(source, t);
                ++held[size_t(joint)];
                for (int k = 0; k < 3; ++k) {
                    const P3& p = source.points[source.triangles[t * 3 + size_t(k)]];
                    P3 &a = pieceLow[size_t(joint)], &b = pieceHigh[size_t(joint)];
                    a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z)}, b = {std::max(b.x, p.x), std::max(b.y, p.y), std::max(b.z, p.z)};
                }
            }
        for (size_t j = jointCount; j-- > 1;) { // children before parents
            if (!held[j] || parent[j] < 0) continue;
            const P3 size = pieceHigh[j] - pieceLow[j];
            if (std::sqrt(size.x * size.x + size.y * size.y + size.z * size.z) >= options.smallestPiece * height) continue;
            const int into = ownerOf(parent[j]);
            owner[j] = into;
            held[size_t(into)] += held[j];
            P3 &a = pieceLow[size_t(into)], &b = pieceHigh[size_t(into)];
            a = {std::min(a.x, pieceLow[j].x), std::min(a.y, pieceLow[j].y), std::min(a.z, pieceLow[j].z)};
            b = {std::max(b.x, pieceHigh[j].x), std::max(b.y, pieceHigh[j].y), std::max(b.z, pieceHigh[j].z)};
            held[j] = 0;
        }
    }

    // Cut each part into its pieces and close every cut end with a flat cap.
    std::vector<Piece> pieces;
    for (const Source& source : sources) {
        const size_t triangleCount = source.triangles.size() / 3;
        std::vector<int> holder(triangleCount);
        for (size_t t = 0; t < triangleCount; ++t) holder[t] = holderOf(source, t);
        // Points that share a place are one point when looking for where pieces meet.
        std::map<std::array<int64_t, 3>, uint32_t> place;
        std::vector<uint32_t> placeOf(source.points.size());
        for (size_t v = 0; v < source.points.size(); ++v)
            placeOf[v] = place.try_emplace({std::llround(source.points[v].x * 2e5), std::llround(source.points[v].y * 2e5), std::llround(source.points[v].z * 2e5)}, uint32_t(place.size())).first->second;
        std::map<std::pair<uint32_t, uint32_t>, std::vector<int>> holdersOfEdge;
        for (size_t t = 0; t < triangleCount; ++t)
            for (int k = 0; k < 3; ++k) holdersOfEdge[std::minmax(placeOf[source.triangles[t * 3 + size_t(k)]], placeOf[source.triangles[t * 3 + size_t((k + 1) % 3)]])].push_back(holder[t]);
        std::map<int, Piece> made;
        std::map<int, std::map<uint32_t, uint32_t>> moved; // piece -> source vertex -> its vertex
        auto vertexIn = [&](int joint, uint32_t v) {
            Piece& piece = made[joint];
            const auto [found, fresh] = moved[joint].try_emplace(v, uint32_t(piece.points.size()));
            if (fresh) {
                piece.points.push_back(source.points[v]);
                if (!source.uv.empty()) piece.uv.push_back(source.uv[v]);
                if (!source.colour.empty()) piece.colour.push_back(source.colour[v]);
            }
            return found->second;
        };
        // Cut edges, grouped into rims by the points they share.
        struct CutEdge {
            uint32_t a, b; // source vertices, in the order the piece's triangle runs
        };
        std::map<int, std::vector<CutEdge>> cuts;
        for (size_t t = 0; t < triangleCount; ++t) {
            Piece& piece = made[holder[t]];
            piece.joint = holder[t], piece.material = source.material;
            for (int k = 0; k < 3; ++k) piece.triangles.push_back(vertexIn(holder[t], source.triangles[t * 3 + size_t(k)]));
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = source.triangles[t * 3 + size_t(k)], b = source.triangles[t * 3 + size_t((k + 1) % 3)];
                const auto& holders = holdersOfEdge[std::minmax(placeOf[a], placeOf[b])];
                if (std::any_of(holders.begin(), holders.end(), [&](int other) { return other != holder[t]; })) cuts[holder[t]].push_back({a, b});
            }
        }
        for (auto& [joint, edges] : cuts) {
            Piece& piece = made[joint];
            // Build directed boundary adjacency in welded place space (edge.b -> edge.a closes the cut
            // with outward winding) and triangulate each closed loop via shortest-3D-chord ear clipping
            // so concave/C-shaped shoulder or skirt cross-sections never fold outside the rim.
            std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> outAdj; // place(b) -> (place(a), srcVertex(b))
            std::map<uint32_t, uint32_t> repSrc;
            for (const CutEdge& edge : edges) {
                const uint32_t pa = placeOf[edge.a], pb = placeOf[edge.b];
                repSrc.try_emplace(pa, edge.a);
                repSrc.try_emplace(pb, edge.b);
                if (pa != pb) outAdj[pb].push_back({pa, edge.b});
            }
            auto dist3 = [](P3 u, P3 w) {
                const P3 d = u - w;
                return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            };
            while (!outAdj.empty()) {
                auto startIt = outAdj.begin();
                while (startIt != outAdj.end() && startIt->second.empty()) startIt = outAdj.erase(startIt);
                if (startIt == outAdj.end()) break;
                std::vector<uint32_t> stack = {startIt->first}, loopP;
                while (!stack.empty()) {
                    const uint32_t cur = stack.back();
                    auto it = outAdj.find(cur);
                    if (it != outAdj.end() && !it->second.empty()) {
                        const uint32_t nxt = it->second.back().first;
                        it->second.pop_back();
                        stack.push_back(nxt);
                    } else {
                        loopP.push_back(cur);
                        stack.pop_back();
                    }
                }
                if (loopP.size() < 4) continue;
                loopP.pop_back();
                std::reverse(loopP.begin(), loopP.end());
                std::vector<uint32_t> polyP, polyV;
                for (uint32_t pKey : loopP) {
                    if (!polyP.empty() && polyP.back() == pKey) continue;
                    polyP.push_back(pKey);
                    polyV.push_back(vertexIn(joint, repSrc.at(pKey)));
                }
                if (polyP.size() >= 2 && polyP.front() == polyP.back()) polyP.pop_back(), polyV.pop_back();
                while (polyP.size() >= 3) {
                    if (polyP.size() == 3) {
                        if (polyP[0] != polyP[1] && polyP[1] != polyP[2] && polyP[0] != polyP[2]) {
                            piece.triangles.insert(piece.triangles.end(), {polyV[0], polyV[1], polyV[2]});
                            ++piece.capTriangles;
                        }
                        break;
                    }
                    const size_t m = polyP.size();
                    size_t best = m;
                    double bestLen = 1e30;
                    for (size_t i = 0; i < m; ++i) {
                        const size_t prv = (i + m - 1) % m, nxt = (i + 1) % m;
                        if (polyP[prv] == polyP[nxt]) continue;
                        const double d = dist3(piece.points[polyV[prv]], piece.points[polyV[nxt]]);
                        if (d < bestLen) bestLen = d, best = i;
                    }
                    if (best == m) break;
                    const size_t prv = (best + m - 1) % m, nxt = (best + 1) % m;
                    piece.triangles.insert(piece.triangles.end(), {polyV[prv], polyV[best], polyV[nxt]});
                    ++piece.capTriangles;
                    polyP.erase(polyP.begin() + std::ptrdiff_t(best));
                    polyV.erase(polyV.begin() + std::ptrdiff_t(best));
                }
            }
        }
        for (auto& [joint, piece] : made) {
            piece.trianglesAtFirst = piece.triangles.size() / 3;
            pieces.push_back(std::move(piece));
        }
    }

    // Everything one joint carries becomes one piece; points that share a place become one point
    // with averaged vertex colour so texture seams merge cleanly without bias.
    {
        std::map<int, Piece> byJoint;
        std::map<int, std::map<std::array<int64_t, 3>, uint32_t>> placeIn;
        std::map<int, std::vector<uint32_t>> colourSamples;
        for (const Piece& piece : pieces) {
            Piece& whole = byJoint[piece.joint];
            whole.joint = piece.joint;
            auto& place = placeIn[piece.joint];
            auto& counts = colourSamples[piece.joint];
            for (size_t t = 0; t + 2 < piece.triangles.size(); t += 3) {
                uint32_t corner[3];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t v = piece.triangles[t + size_t(k)];
                    const P3& q = piece.points[v];
                    const auto [found, fresh] = place.try_emplace({std::llround(q.x * 2e5), std::llround(q.y * 2e5), std::llround(q.z * 2e5)}, uint32_t(whole.points.size()));
                    if (fresh) {
                        whole.points.push_back(q);
                        whole.colour.push_back(piece.colour[v]);
                        counts.push_back(1);
                    } else {
                        const uint32_t idx = found->second;
                        const float n = float(++counts[idx]);
                        for (int c = 0; c < 3; ++c) whole.colour[idx][size_t(c)] += (piece.colour[v][size_t(c)] - whole.colour[idx][size_t(c)]) / n;
                    }
                    corner[k] = found->second;
                }
                if (corner[0] != corner[1] && corner[1] != corner[2] && corner[0] != corner[2]) whole.triangles.insert(whole.triangles.end(), corner, corner + 3);
            }
            whole.capTriangles += piece.capTriangles;
        }
        pieces.clear();
        for (auto& [joint, piece] : byJoint) pieces.push_back(std::move(piece));
    }

    // Reduce each piece to its share of the budget while preserving colour landmarks (straps, shell, face).
    size_t all = 0;
    for (const Piece& piece : pieces) all += piece.triangles.size() / 3;
    size_t trianglesAfter = 0;
    for (Piece& piece : pieces) {
        const size_t have = piece.triangles.size() / 3;
        const size_t target = std::min(have, std::max<size_t>(24, size_t(double(options.triangles) * double(have) / double(std::max<size_t>(all, 1)))));
        if (target < have) {
            std::vector<float> flat(piece.points.size() * 3);
            for (size_t v = 0; v < piece.points.size(); ++v) flat[v * 3] = float(piece.points[v].x), flat[v * 3 + 1] = float(piece.points[v].y), flat[v * 3 + 2] = float(piece.points[v].z);
            std::vector<uint32_t> reduced(piece.triangles.size());
            size_t count = 0;
            if (piece.colour.size() == piece.points.size()) {
                std::vector<float> rgb(piece.points.size() * 3);
                for (size_t v = 0; v < piece.points.size(); ++v) rgb[v * 3] = piece.colour[v][0], rgb[v * 3 + 1] = piece.colour[v][1], rgb[v * 3 + 2] = piece.colour[v][2];
                const float weights[3] = {.6f, .6f, .6f};
                count = meshopt_simplifyWithAttributes(reduced.data(), piece.triangles.data(), piece.triangles.size(), flat.data(), piece.points.size(), 12,
                                                       rgb.data(), 12, weights, 3, nullptr, target * 3, .08f, 0, nullptr);
            } else {
                count = meshopt_simplify(reduced.data(), piece.triangles.data(), piece.triangles.size(), flat.data(), piece.points.size(), 12, target * 3, .08f, 0, nullptr);
            }
            if (count > target * 3 * 3) // many loose scraps hold a careful reduction back: a stand-in may merge them
                count = meshopt_simplifySloppy(reduced.data(), piece.triangles.data(), piece.triangles.size(), flat.data(), piece.points.size(), 12, target * 3, .2f, nullptr);
            if (count >= 12) {
                reduced.resize(count);
                piece.triangles = std::move(reduced);
            }
        }
        // Drop the points nothing uses any more.
        std::vector<uint32_t> moved(piece.points.size(), 0xffffffffu);
        Piece kept;
        for (uint32_t& v : piece.triangles) {
            if (moved[v] == 0xffffffffu) {
                moved[v] = uint32_t(kept.points.size());
                kept.points.push_back(piece.points[v]);
                if (!piece.uv.empty()) kept.uv.push_back(piece.uv[v]);
                if (!piece.colour.empty()) kept.colour.push_back(piece.colour[v]);
            }
            v = moved[v];
        }
        piece.points = std::move(kept.points), piece.uv = std::move(kept.uv), piece.colour = std::move(kept.colour);
        trianglesAfter += piece.triangles.size() / 3;
    }

    // Write: no skin, each piece a plain part hung on its joint; prune emptied old mesh leaf nodes from scenes.
    std::set<size_t> wasMeshOnlyLeaf;
    for (size_t n = 0; n < nodes.size(); ++n) {
        if (nodes[n].contains("mesh") && !jointOfNode.count(n) && (!nodes[n].contains("children") || nodes[n]["children"].empty())) wasMeshOnlyLeaf.insert(n);
        nodes[n].erase("mesh"), nodes[n].erase("skin");
    }
    if (json.contains("scenes"))
        for (auto& sc : json["scenes"])
            if (sc.contains("nodes")) {
                J keptNodes = J::array();
                for (const auto& nr : sc["nodes"])
                    if (!wasMeshOnlyLeaf.count(nr.get<size_t>())) keptNodes.push_back(nr);
                sc["nodes"] = std::move(keptNodes);
            }
    json.erase("skins");
    json["meshes"] = J::array();
    json.erase("textures"), json.erase("images"), json.erase("samplers");
    json["materials"] = J::array({{{"name", "stand_in"}, {"pbrMetallicRoughness", {{"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}}}});
    J report = {{"schema", "forge.stand-in/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"pieces", J::array()}};
    std::map<int, size_t> pieceTriangles;
    for (const Piece& piece : pieces) {
        if (piece.triangles.empty()) continue;
        const size_t jointNode = jointNodes[size_t(piece.joint)].get<size_t>();
        const Matrix& m = world[jointNode];
        const double sx2 = std::max(1e-18, m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
        const double sy2 = std::max(1e-18, m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
        const double sz2 = std::max(1e-18, m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
        std::vector<float> positions, normals(piece.points.size() * 3, 0);
        std::vector<P3> local(piece.points.size());
        for (size_t v = 0; v < piece.points.size(); ++v) {
            // The joint's own placement (and any uniform/axis scale) is taken out, so the piece sits where it was when the joint is at rest.
            const P3 d{piece.points[v].x - m[12], piece.points[v].y - m[13], piece.points[v].z - m[14]};
            local[v] = {(d.x * m[0] + d.y * m[1] + d.z * m[2]) / sx2, (d.x * m[4] + d.y * m[5] + d.z * m[6]) / sy2, (d.x * m[8] + d.y * m[9] + d.z * m[10]) / sz2};
            positions.insert(positions.end(), {float(local[v].x), float(local[v].y), float(local[v].z)});
        }
        for (size_t t = 0; t + 2 < piece.triangles.size(); t += 3) {
            const P3 a = local[piece.triangles[t]], ab = local[piece.triangles[t + 1]] - a, ac = local[piece.triangles[t + 2]] - a;
            const P3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
            for (int k = 0; k < 3; ++k) {
                const size_t v = piece.triangles[t + size_t(k)];
                normals[v * 3] += float(n.x), normals[v * 3 + 1] += float(n.y), normals[v * 3 + 2] += float(n.z);
            }
        }
        for (size_t v = 0; v < piece.points.size(); ++v) {
            const double size = std::sqrt(double(normals[v * 3]) * normals[v * 3] + double(normals[v * 3 + 1]) * normals[v * 3 + 1] + double(normals[v * 3 + 2]) * normals[v * 3 + 2]);
            if (size > 1e-20) normals[v * 3] = float(normals[v * 3] / size), normals[v * 3 + 1] = float(normals[v * 3 + 1] / size), normals[v * 3 + 2] = float(normals[v * 3 + 2] / size);
            else normals[v * 3 + 1] = 1;
        }
        J primitive = {{"attributes", {{"POSITION", editor.addFloats(positions, "VEC3", 34962, true)}, {"NORMAL", editor.addFloats(normals, "VEC3", 34962)}}},
                       {"indices", editor.addIndices(piece.triangles, piece.points.size())}};
        if (!piece.uv.empty()) {
            std::vector<float> flat;
            for (const auto& uv : piece.uv) flat.insert(flat.end(), {uv[0], uv[1]});
            primitive["attributes"]["TEXCOORD_0"] = editor.addFloats(flat, "VEC2", 34962);
        }
        if (!piece.colour.empty()) {
            std::vector<float> flat;
            for (const auto& c : piece.colour) flat.insert(flat.end(), {c[0], c[1], c[2], c[3]});
            primitive["attributes"]["COLOR_0"] = editor.addFloats(flat, "VEC4", 34962);
        }
        primitive["material"] = 0;
        const std::string pieceName = "standin_" + name[size_t(piece.joint)] + (pieceTriangles.count(piece.joint) ? "_" + std::to_string(json["meshes"].size()) : "");
        json["meshes"].push_back({{"name", pieceName}, {"primitives", J::array({primitive})}});
        nodes.push_back({{"name", pieceName}, {"mesh", json["meshes"].size() - 1}});
        nodes[jointNode]["children"].push_back(nodes.size() - 1);
        pieceTriangles[piece.joint] += piece.triangles.size() / 3;
    }
    for (const auto& [joint, count] : pieceTriangles) report["pieces"].push_back({{"moves_with", name[size_t(joint)]}, {"triangles", count}});
    if (!json.contains("extras") || !json["extras"].is_object()) json["extras"] = J::object();
    json["extras"]["forge_stand_in_of"] = std::filesystem::path(inputPath).filename().string();
    editor.write(outputPath);

    report["triangles"] = {{"full_model", trianglesBefore}, {"stand_in", trianglesAfter}, {"asked_for", options.triangles}};
    report["piece_count"] = pieceTriangles.size();
    report["motions_carried_across"] = json.value("animations", J::array()).size();
    // Read back the way a viewer would (including when the source rigged file had --no-trial-motions).
    const bool hasAnimations = json.contains("animations") && !json["animations"].empty();
    const ReviewPoses poses = loadReviewPoses(outputPath, hasAnimations ? 0 : -1, hasAnimations ? std::vector<double>{0.0} : std::vector<double>{});
    double readLow = 1e30, readHigh = -1e30;
    for (const Vec3& p : poses.scene.positions) readLow = std::min(readLow, double(p.y)), readHigh = std::max(readHigh, double(p.y));
    report["read_back"] = {{"height_m", std::round((readHigh - readLow) * 1000) / 1000}, {"full_model_height_m", std::round(height * 1000) / 1000}, {"motions", poses.animations}};
    report["hint"] = "Rigid pieces only: at a bend the pieces overlap or part a little, which is what a stand-in is for. Block the motion on it, then "
                     "play the same motion on the full model; the skeleton and joint names are the same.";
    return report;
}
} // namespace forge
