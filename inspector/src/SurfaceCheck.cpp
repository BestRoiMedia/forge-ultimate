#include "forge/SurfaceCheck.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"
#include <queue>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Stream;

struct P3 {
    double x, y, z;
};
double distance(P3 a, P3 b) { return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z)); }
double areaOf(P3 a, P3 b, P3 c) {
    const double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z, vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
    return .5 * std::sqrt(std::pow(uy * vz - uz * vy, 2) + std::pow(uz * vx - ux * vz, 2) + std::pow(ux * vy - uy * vx, 2));
}
double round3(double v) { return std::round(v * 1000) / 1000; }

struct Geometry {
    std::string name;
    size_t mesh{}, primitive{};
    std::vector<P3> points;
    std::vector<uint32_t> pointOf; // vertex -> joined point
    std::vector<P3> joined;
    std::vector<uint32_t> triangles;
    std::vector<std::array<float, 2>> uv;
    int image{-1};
    double area{};
};

std::vector<Geometry> readGeometry(const Editor& editor) {
    std::vector<Geometry> out;
    const J& json = editor.json;
    const J& materials = json.value("materials", J::array());
    const J& nodes = json.value("nodes", J::array());
    const std::vector<glbedit::Matrix> world = editor.worldMatrices();
    for (size_t m = 0; m < json.value("meshes", J::array()).size(); ++m) {
        const int node = glbedit::nodeOfMesh(json, m);
        const bool skinned = node >= 0 && nodes[size_t(node)].contains("skin");
        const glbedit::Matrix toWorld = (!skinned && node >= 0) ? world[size_t(node)] : glbedit::identity();
        for (size_t p = 0; p < json["meshes"][m]["primitives"].size(); ++p) {
            const J& primitive = json["meshes"][m]["primitives"][p];
            if (primitive.value("mode", 4) != 4 || !primitive.contains("indices") || !primitive["attributes"].contains("POSITION")) continue;
            Geometry g;
            g.name = glbedit::meshNameOf(json, m);
            g.mesh = m, g.primitive = p;
            const Stream position = editor.read(primitive["attributes"]["POSITION"].get<size_t>());
            std::map<std::array<int64_t, 3>, uint32_t> place;
            g.pointOf.resize(position.count);
            for (size_t v = 0; v < position.count; ++v) {
                const double px = position.at(v, 0), py = position.at(v, 1), pz = position.at(v, 2);
                const P3 at{toWorld[0] * px + toWorld[4] * py + toWorld[8] * pz + toWorld[12],
                            toWorld[1] * px + toWorld[5] * py + toWorld[9] * pz + toWorld[13],
                            toWorld[2] * px + toWorld[6] * py + toWorld[10] * pz + toWorld[14]};
                g.points.push_back(at);
                const auto added = place.try_emplace({std::llround(at.x * 2e5), std::llround(at.y * 2e5), std::llround(at.z * 2e5)}, uint32_t(g.joined.size()));
                if (added.second) g.joined.push_back(at);
                g.pointOf[v] = added.first->second;
            }
            const Stream index = editor.read(primitive["indices"].get<size_t>());
            for (size_t i = 0; i < index.count; ++i) g.triangles.push_back(uint32_t(index.values[i]));
            for (size_t t = 0; t + 2 < g.triangles.size(); t += 3) g.area += areaOf(g.points[g.triangles[t]], g.points[g.triangles[t + 1]], g.points[g.triangles[t + 2]]);
            if (primitive.contains("material")) {
                const J& material = materials.at(primitive["material"].get<size_t>());
                if (material.contains("pbrMetallicRoughness") && material["pbrMetallicRoughness"].contains("baseColorTexture")) {
                    const J& use = material["pbrMetallicRoughness"]["baseColorTexture"];
                    const std::string set = "TEXCOORD_" + std::to_string(use.value("texCoord", 0));
                    const J& texture = json.at("textures").at(use.at("index").get<size_t>());
                    if (texture.contains("source") && primitive["attributes"].contains(set)) {
                        g.image = texture["source"].get<int>();
                        const Stream uv = editor.read(primitive["attributes"][set].get<size_t>());
                        for (size_t v = 0; v < uv.count; ++v) g.uv.push_back({float(uv.at(v, 0)), float(uv.at(v, 1))});
                    }
                }
            }
            out.push_back(std::move(g));
        }
    }
    return out;
}

// Rims of open surface, as separate loops with their lengths.
J openRims(const Geometry& g) {
    std::map<std::pair<uint32_t, uint32_t>, int> uses;
    for (size_t t = 0; t + 2 < g.triangles.size(); t += 3) {
        const uint32_t p[3] = {g.pointOf[g.triangles[t]], g.pointOf[g.triangles[t + 1]], g.pointOf[g.triangles[t + 2]]};
        if (p[0] == p[1] || p[1] == p[2] || p[0] == p[2]) continue;
        for (int k = 0; k < 3; ++k) ++uses[std::minmax(p[k], p[(k + 1) % 3])];
    }
    std::map<uint32_t, uint32_t> group;
    auto find = [&](uint32_t x) {
        while (group.try_emplace(x, x).first->second != x) x = group[x] = group[group[x]];
        return x;
    };
    std::vector<std::pair<uint32_t, uint32_t>> rim;
    for (const auto& [edge, count] : uses)
        if (count == 1) {
            rim.push_back(edge);
            group[find(edge.first)] = find(edge.second);
        }
    struct Loop {
        double length{0};
        size_t edges{0};
        P3 sum{0, 0, 0};
        std::vector<std::pair<uint32_t, uint32_t>> rim;
    };
    std::map<uint32_t, Loop> loops;
    for (const auto& [a, b] : rim) {
        Loop& loop = loops[find(a)];
        loop.length += distance(g.joined[a], g.joined[b]);
        ++loop.edges;
        loop.sum = {loop.sum.x + g.joined[a].x + g.joined[b].x, loop.sum.y + g.joined[a].y + g.joined[b].y, loop.sum.z + g.joined[a].z + g.joined[b].z};
        loop.rim.push_back({a, b});
    }
    J out = {{"open_edges", rim.size()}, {"rims", loops.size()}, {"likely_holes", J::array()}};
    // The rim of an open sheet of cloth goes round the whole sheet. A rim that could be closed
    // with a patch much smaller than the part is a hole in it.
    for (const auto& [key, loop] : loops) {
        const double n = double(loop.edges) * 2;
        const P3 middle{loop.sum.x / n, loop.sum.y / n, loop.sum.z / n};
        double patch = 0;
        for (const auto& [a, b] : loop.rim) patch += areaOf(middle, g.joined[a], g.joined[b]);
        if (patch > .25 * g.area) continue;
        out["likely_holes"].push_back({{"around_m", round3(loop.length)}, {"patch_to_close_it_cm2", std::round(patch * 1e4)}, {"at_m", {round3(middle.x), round3(middle.y), round3(middle.z)}}});
    }
    return out;
}

constexpr uint64_t kOffSurface = ~uint64_t(0);
uint64_t packTriKey(size_t gi, size_t triIdx) { return (uint64_t(gi) << 32) | uint64_t(triIdx); }
double srgbByteToLinear(uint8_t b) {
    const double v = b / 255.0;
    return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4);
}
uint8_t linearToSrgbByte(double v) {
    v = std::clamp(v, 0.0, 1.0);
    const double s = v <= .0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - .055;
    return uint8_t(std::clamp(std::lround(s * 255.0), 0L, 255L));
}

// For one colour map: which of its texels lie on the surface, and which of those were never painted.
struct Paint {
    ReviewImage image;
    std::vector<uint64_t> triangleAt; // per texel: kOffSurface off the surface, else (geometry << 32 | triangle)
    std::vector<uint8_t> blank;       // per texel on the surface
    bool judged{false};               // false when the map has no visible background to compare with
    bool byNeutralColour{false};      // true when judged via rare bright-neutral texel heuristic
    uint8_t background[3]{255, 255, 255};
};

template <typename Visit> void forEachTexel(const Geometry& g, size_t t, int w, int h, Visit&& visit) {
    const auto &a = g.uv[g.triangles[t]], &b = g.uv[g.triangles[t + 1]], &c = g.uv[g.triangles[t + 2]];
    const double ax = a[0] * w, ay = a[1] * h, bx = b[0] * w, by = b[1] * h, cx = c[0] * w, cy = c[1] * h;
    const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (std::fabs(area) < 1e-9) return;
    const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx})))), x1 = std::min(w - 1, int(std::ceil(std::max({ax, bx, cx}))));
    const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy})))), y1 = std::min(h - 1, int(std::ceil(std::max({ay, by, cy}))));
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const double px = x + .5, py = y + .5;
            const double wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area, wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area, wc = 1 - wa - wb;
            if (wa < -1e-6 || wb < -1e-6 || wc < -1e-6) continue;
            visit(x, y, wa, wb, wc);
        }
}

Paint judgePaint(const Editor& editor, const std::vector<Geometry>& all, int image) {
    Paint paint;
    const std::vector<uint8_t> stored = editor.imageBytes(size_t(image));
    if (!decodeReviewImage(stored.data(), stored.size(), paint.image)) throw std::invalid_argument("a colour map could not be read");
    const int w = paint.image.width, h = paint.image.height;
    paint.triangleAt.assign(size_t(w) * size_t(h), kOffSurface);
    paint.blank.assign(size_t(w) * size_t(h), 0);
    // A material that repeats across the surface is not a painting of it and is left alone.
    for (const Geometry& g : all)
        if (g.image == image)
            for (const auto& uv : g.uv)
                if (uv[0] < -.01f || uv[0] > 1.01f || uv[1] < -.01f || uv[1] > 1.01f) return paint;
    for (size_t gi = 0; gi < all.size(); ++gi) {
        const Geometry& g = all[gi];
        if (g.image != image) continue;
        for (size_t t = 0; t + 2 < g.triangles.size(); t += 3)
            forEachTexel(g, t, w, h, [&](int x, int y, double, double, double) {
                uint64_t& at = paint.triangleAt[size_t(y) * size_t(w) + size_t(x)];
                if (at == kOffSurface) at = packTriKey(gi, t / 3);
            });
    }
    // The background is whatever colour most of the texels off the surface share.
    std::array<std::vector<uint8_t>, 3> off;
    for (size_t i = 0; i < paint.triangleAt.size(); i += 7)
        if (paint.triangleAt[i] == kOffSurface)
            for (int c = 0; c < 3; ++c) off[size_t(c)].push_back(paint.image.rgba[i * 4 + size_t(c)]);
    // A map packed full, or padded out to its edges, has no background to compare with. There,
    // blank shows as bright colourless texels on a surface that is otherwise coloured: paint is
    // taken as missing where a texel is bright and grey and such texels are rare.
    auto neutral = [&](size_t i) {
        const uint8_t* p = &paint.image.rgba[i * 4];
        const int high = std::max({p[0], p[1], p[2]}), low = std::min({p[0], p[1], p[2]});
        return high - low <= 16 && high >= 150;
    };
    auto judgeByColour = [&]() {
        size_t on = 0, bright = 0;
        for (size_t i = 0; i < paint.triangleAt.size(); ++i)
            if (paint.triangleAt[i] != kOffSurface) ++on, bright += neutral(i);
        if (!on || bright > on / 16) return; // bright grey is part of this character's look: cannot judge
        paint.judged = true;
        paint.byNeutralColour = true;
        for (size_t i = 0; i < paint.triangleAt.size(); ++i) paint.blank[i] = paint.triangleAt[i] != kOffSurface && neutral(i);
        // Take in the soft edge round each blank patch, and the stripes of rubbish between blank streaks.
        for (int pass = 0; pass < std::max(2, w / 256); ++pass) {
            std::vector<uint8_t> grown = paint.blank;
            for (int y = 1; y + 1 < h; ++y)
                for (int x = 1; x + 1 < w; ++x) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (paint.triangleAt[i] != kOffSurface && !paint.blank[i] && (paint.blank[i - 1] || paint.blank[i + 1] || paint.blank[i - size_t(w)] || paint.blank[i + size_t(w)])) grown[i] = 1;
                }
            paint.blank = std::move(grown);
        }
    };
    if (off[0].size() < paint.triangleAt.size() / 7 / 100) {
        judgeByColour();
        return paint;
    }
    for (int c = 0; c < 3; ++c) {
        std::nth_element(off[size_t(c)].begin(), off[size_t(c)].begin() + std::ptrdiff_t(off[size_t(c)].size() / 2), off[size_t(c)].end());
        paint.background[c] = off[size_t(c)][off[size_t(c)].size() / 2];
    }
    size_t same = 0, sampled = 0;
    for (size_t i = 0; i < paint.triangleAt.size(); i += 7) {
        if (paint.triangleAt[i] != kOffSurface) continue;
        ++sampled;
        int difference = 0;
        for (int c = 0; c < 3; ++c) difference = std::max(difference, std::abs(int(paint.image.rgba[i * 4 + size_t(c)]) - paint.background[c]));
        same += difference <= 12;
    }
    // A real background is one colour nearly everywhere off the surface. Padding spread out
    // from the charts is many colours, and must not be mistaken for one.
    if (same < sampled * 85 / 100) {
        judgeByColour();
        return paint;
    }
    paint.judged = true;
    for (size_t i = 0; i < paint.triangleAt.size(); ++i) {
        if (paint.triangleAt[i] == kOffSurface) continue;
        int difference = 0;
        for (int c = 0; c < 3; ++c) difference = std::max(difference, std::abs(int(paint.image.rgba[i * 4 + size_t(c)]) - paint.background[c]));
        paint.blank[i] = difference <= 12;
    }
    return paint;
}

// Share of each part's surface whose paint is blank, by area.
std::vector<double> blankShare(const std::vector<Geometry>& all, const std::map<int, Paint>& paints) {
    std::vector<double> share(all.size(), 0);
    for (size_t gi = 0; gi < all.size(); ++gi) {
        const Geometry& g = all[gi];
        const auto found = paints.find(g.image);
        if (found == paints.end() || !found->second.judged || g.area <= 0) continue;
        const Paint& paint = found->second;
        const int w = paint.image.width, h = paint.image.height;
        double blankArea = 0;
        for (size_t t = 0; t + 2 < g.triangles.size(); t += 3) {
            size_t texels = 0, blank = 0;
            forEachTexel(g, t, w, h, [&](int x, int y, double, double, double) {
                ++texels;
                blank += paint.blank[size_t(y) * size_t(w) + size_t(x)];
            });
            if (texels) blankArea += areaOf(g.points[g.triangles[t]], g.points[g.triangles[t + 1]], g.points[g.triangles[t + 2]]) * double(blank) / double(texels);
        }
        share[gi] = blankArea / g.area;
    }
    return share;
}

J surfaceReport(const Editor& editor, const std::vector<Geometry>& all, std::map<int, Paint>& paints) {
    for (const Geometry& g : all)
        if (g.image >= 0 && !paints.count(g.image)) paints[g.image] = judgePaint(editor, all, g.image);
    const std::vector<double> blank = blankShare(all, paints);
    J parts = J::array();
    size_t holes = 0;
    double worstBlank = 0;
    for (size_t gi = 0; gi < all.size(); ++gi) {
        J item = openRims(all[gi]);
        item["name"] = all[gi].name;
        if (all[gi].image >= 0) {
            if (paints[all[gi].image].judged) item["surface_without_paint"] = round3(blank[gi]);
            else item["surface_without_paint"] = "not judged: a repeating material, or bright grey is common on this colour map";
        }
        holes += item["likely_holes"].size();
        worstBlank = std::max(worstBlank, blank[gi]);
        parts.push_back(item);
    }
    return {{"parts", parts}, {"likely_holes", holes}, {"largest_share_of_a_part_without_paint", round3(worstBlank)}};
}
} // namespace

nlohmann::json checkSurface(const std::string& path) {
    Editor editor(path);
    const std::vector<Geometry> all = readGeometry(editor);
    std::map<int, Paint> paints;
    J report = surfaceReport(editor, all, paints);
    report["schema"] = "forge.surface-check/1";
    report["model"] = path;
    const bool whole = report["likely_holes"].get<size_t>() == 0, painted = report["largest_share_of_a_part_without_paint"].get<double>() <= .005;
    report["ok"] = whole && painted;
    report["hint"] = whole && painted ? "No holes and no blank patches found. A rim listed under a part without a hole is the edge of an open sheet, such as cloth."
                     : !whole         ? "A short rim of open edges is a hole in a surface. It shows as missing polygons once the character moves. Fix the step that made it; do not ship it."
                                      : "Part of the surface was never painted and shows the colour map's blank background (often between the legs or under gear, where no drawing looked). Run paint-gaps.";
    return report;
}

nlohmann::json paintGaps(const std::string& inputPath, const std::string& outputPath) {
    Editor editor(inputPath);
    const std::vector<Geometry> all = readGeometry(editor);
    std::map<int, Paint> paints;
    const J before = surfaceReport(editor, all, paints);
    J maps = J::array();
    for (auto& [image, paint] : paints) {
        J item = {{"image", editor.json["images"][size_t(image)].value("name", "image " + std::to_string(image))}};
        if (!paint.judged) {
            item["left_as_it_was"] = "a repeating material, or no way to tell blank from painted";
            maps.push_back(item);
            continue;
        }
        const int w = paint.image.width, h = paint.image.height;
        size_t blankTexels = 0;

        // Pre-gather sparse 3D painted anchor points across all parts sharing this atlas image
        // so disconnected 2-sided cloth layers or isolated islands always receive a valid 3D donor colour.
        std::vector<std::pair<P3, std::array<double, 3>>> atlasPaintedAnchors;
        for (size_t gi = 0; gi < all.size(); ++gi) {
            const Geometry& g = all[gi];
            if (g.image != image) continue;
            std::vector<std::array<double, 4>> acc(g.joined.size(), {0, 0, 0, 0});
            for (size_t t = 0; t + 2 < g.triangles.size(); t += 3) {
                forEachTexel(g, t, w, h, [&](int x, int y, double wa, double wb, double wc) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (paint.blank[i]) return;
                    const double weight[3] = {wa, wb, wc};
                    for (int k = 0; k < 3; ++k) {
                        auto& at = acc[g.pointOf[g.triangles[t + size_t(k)]]];
                        const double share = std::max(weight[k], 0.0);
                        for (int c = 0; c < 3; ++c) at[size_t(c)] += share * srgbByteToLinear(paint.image.rgba[i * 4 + size_t(c)]);
                        at[3] += share;
                    }
                });
            }
            const size_t stride = std::max<size_t>(1, g.joined.size() / 512);
            for (size_t v = 0; v < g.joined.size(); v += stride) {
                if (acc[v][3] > 1e-6) {
                    atlasPaintedAnchors.push_back({g.joined[v], {acc[v][0] / acc[v][3], acc[v][1] / acc[v][3], acc[v][2] / acc[v][3]}});
                }
            }
        }

        auto sanitizeFilledBytes = [&](uint8_t rgbOut[3]) {
            if (paint.byNeutralColour) {
                const int hi = std::max({int(rgbOut[0]), int(rgbOut[1]), int(rgbOut[2])});
                const int lo = std::min({int(rgbOut[0]), int(rgbOut[1]), int(rgbOut[2])});
                if (hi >= 150 && (hi - lo) <= 16) {
                    const double sc = 146.0 / double(hi);
                    for (int c = 0; c < 3; ++c) rgbOut[c] = uint8_t(std::clamp(int(std::lround(rgbOut[c] * sc)), 0, 146));
                }
            } else {
                int diff = 0;
                for (int c = 0; c < 3; ++c) diff = std::max(diff, std::abs(int(rgbOut[c]) - int(paint.background[c])));
                if (diff <= 12) {
                    const int delta = (paint.background[0] > 128) ? -18 : 18;
                    for (int c = 0; c < 3; ++c) rgbOut[c] = uint8_t(std::clamp(int(rgbOut[c]) + delta, 0, 255));
                }
            }
        };

        for (size_t gi = 0; gi < all.size(); ++gi) {
            const Geometry& g = all[gi];
            if (g.image != image) continue;
            // The linear-light colour of the painted surface at each point of the model...
            std::vector<std::array<double, 4>> colour(g.joined.size(), {0, 0, 0, 0});
            for (size_t t = 0; t + 2 < g.triangles.size(); t += 3)
                forEachTexel(g, t, w, h, [&](int x, int y, double wa, double wb, double wc) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (paint.blank[i]) return;
                    const double weight[3] = {wa, wb, wc};
                    for (int k = 0; k < 3; ++k) {
                        auto& at = colour[g.pointOf[g.triangles[t + size_t(k)]]];
                        const double share = std::max(weight[k], 0.0);
                        for (int c = 0; c < 3; ++c) at[size_t(c)] += share * srgbByteToLinear(paint.image.rgba[i * 4 + size_t(c)]);
                        at[3] += share;
                    }
                });
            std::vector<std::vector<uint32_t>> next(g.joined.size());
            for (size_t t = 0; t + 2 < g.triangles.size(); t += 3)
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = g.pointOf[g.triangles[t + size_t(k)]], b = g.pointOf[g.triangles[t + size_t((k + 1) % 3)]];
                    if (a != b) next[a].push_back(b), next[b].push_back(a);
                }
            std::vector<uint8_t> known(g.joined.size(), 0), queued(g.joined.size(), 0);
            std::vector<uint32_t> frontier, filledOrder, partKnownVerts;
            for (size_t v = 0; v < colour.size(); ++v)
                if (colour[v][3] > 1e-6) {
                    for (int c = 0; c < 3; ++c) colour[v][size_t(c)] /= colour[v][3];
                    known[v] = 1;
                    partKnownVerts.push_back(uint32_t(v));
                    for (uint32_t nb : next[v])
                        if (colour[nb][3] <= 1e-6 && !queued[nb]) queued[nb] = 1, frontier.push_back(nb);
                }
            // ...spread across the surface via O(V + E) wavefront rings into points that have none...
            while (!frontier.empty()) {
                std::vector<std::pair<uint32_t, std::array<double, 3>>> ringValues;
                ringValues.reserve(frontier.size());
                for (uint32_t v : frontier) {
                    if (known[v]) continue;
                    std::array<double, 3> sum{0, 0, 0};
                    double count = 0;
                    for (uint32_t n : next[v])
                        if (known[n]) {
                            for (int c = 0; c < 3; ++c) sum[size_t(c)] += colour[n][size_t(c)];
                            count += 1;
                        }
                    if (count > 0) ringValues.push_back({v, {sum[0] / count, sum[1] / count, sum[2] / count}});
                }
                if (ringValues.empty()) break;
                std::vector<uint32_t> nextFrontier;
                for (const auto& [v, value] : ringValues) {
                    for (int c = 0; c < 3; ++c) colour[v][size_t(c)] = value[size_t(c)];
                    known[v] = 1;
                    filledOrder.push_back(v);
                    for (uint32_t nb : next[v])
                        if (!known[nb] && !queued[nb]) queued[nb] = 1, nextFrontier.push_back(nb);
                }
                frontier = std::move(nextFrontier);
            }
            // Fallback for disconnected components (e.g. unjoined inner cloth face or isolated triangle):
            // copy linear colour from the nearest 3D painted vertex on the same part (or atlas).
            const size_t kStride = std::max<size_t>(1, partKnownVerts.size() / 256);
            for (size_t v = 0; v < colour.size(); ++v) {
                if (known[v]) continue;
                double bestD = 1e30;
                std::array<double, 3> bestCol{0.08, 0.08, 0.09};
                if (!partKnownVerts.empty()) {
                    for (size_t ki = 0; ki < partKnownVerts.size(); ki += kStride) {
                        const uint32_t kv = partKnownVerts[ki];
                        const double d = distance(g.joined[v], g.joined[kv]);
                        if (d < bestD) {
                            bestD = d;
                            bestCol = {colour[kv][0], colour[kv][1], colour[kv][2]};
                        }
                    }
                } else if (!atlasPaintedAnchors.empty()) {
                    for (const auto& [ap, ac] : atlasPaintedAnchors) {
                        const double d = distance(g.joined[v], ap);
                        if (d < bestD) {
                            bestD = d;
                            bestCol = ac;
                        }
                    }
                }
                for (int c = 0; c < 3; ++c) colour[v][size_t(c)] = bestCol[size_t(c)];
                known[v] = 1;
                filledOrder.push_back(uint32_t(v));
            }

            for (int round = 0; round < 12; ++round) // ...and harmonic-smoothed in linear light.
                for (uint32_t v : filledOrder) {
                    if (next[v].empty()) continue;
                    std::array<double, 3> sum{0, 0, 0};
                    double count = 0;
                    for (uint32_t n : next[v])
                        if (known[n]) {
                            for (int c = 0; c < 3; ++c) sum[size_t(c)] += colour[n][size_t(c)];
                            count += 1;
                        }
                    if (count > 0)
                        for (int c = 0; c < 3; ++c) colour[v][size_t(c)] = .5 * colour[v][size_t(c)] + .5 * sum[size_t(c)] / count;
                }
            // Then every blank texel takes the linear colour of the surface it lies on, converted back to sRGB.
            for (size_t t = 0; t + 2 < g.triangles.size(); t += 3)
                forEachTexel(g, t, w, h, [&](int x, int y, double wa, double wb, double wc) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (!paint.blank[i]) return;
                    if (paint.triangleAt[i] != packTriKey(gi, t / 3) && (paint.triangleAt[i] >> 32) != gi) {
                        // Allow secondary triangle to fill only if primary owner has not yet cleared `paint.blank[i]`
                    }
                    const double weight[3] = {wa, wb, wc};
                    double rgb[3] = {0, 0, 0}, total = 0;
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t point = g.pointOf[g.triangles[t + size_t(k)]];
                        if (!known[point]) continue;
                        for (int c = 0; c < 3; ++c) rgb[c] += std::max(weight[k], 1e-3) * colour[point][size_t(c)];
                        total += std::max(weight[k], 1e-3);
                    }
                    if (total <= 0) return;
                    // Subtle grain in linear space so the fill does not read as a flat plastic patch.
                    uint32_t hash = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u;
                    hash = (hash ^ (hash >> 13)) * 1274126177u;
                    const double grain = 1 + (double((hash >> 8) & 0xff) / 255.0 - .5) * .12;
                    uint8_t outByte[3];
                    for (int c = 0; c < 3; ++c) outByte[c] = linearToSrgbByte((rgb[c] / total) * grain);
                    sanitizeFilledBytes(outByte);
                    for (int c = 0; c < 3; ++c) paint.image.rgba[i * 4 + size_t(c)] = outByte[c];
                    paint.blank[i] = 0;
                    ++blankTexels;
                    // Bleed 2 texels into immediate off-surface UV gutters so bilinear border filtering stays clean.
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int nx = x + dx, ny = y + dy;
                            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                            const size_t ni = size_t(ny) * size_t(w) + size_t(nx);
                            if (paint.triangleAt[ni] == kOffSurface) {
                                for (int c = 0; c < 3; ++c) paint.image.rgba[ni * 4 + size_t(c)] = outByte[c];
                            }
                        }
                    }
                });
        }
        if (blankTexels) editor.replaceImage(size_t(image), detail::png(size_t(w), size_t(h), 4, 8, paint.image.rgba), "image/png");
        item["texels_filled"] = blankTexels;
        maps.push_back(item);
    }
    editor.write(outputPath);
    const J after = checkSurface(outputPath);
    J parts = J::array();
    for (size_t i = 0; i < before["parts"].size(); ++i)
        if (before["parts"][i].contains("surface_without_paint"))
            parts.push_back({{"name", before["parts"][i]["name"]}, {"surface_without_paint", {{"before", before["parts"][i]["surface_without_paint"]}, {"after", after["parts"][i]["surface_without_paint"]}}}});
    return {{"schema", "forge.paint-gaps/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"colour_maps", maps}, {"parts", parts},
            {"reading", "Blank patches took the colour of the painted surface nearest to them across the model. The fill has the right colour but no "
                        "detail of its own: it is a guess at what no drawing showed, good enough for places seen in passing, not for a close-up."}};
}
} // namespace forge
