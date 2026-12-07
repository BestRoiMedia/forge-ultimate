#include "forge/ReferenceEmboss.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <unordered_map>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Matrix;
using glbedit::Stream;

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalized(Vec3 a) {
    const double n = std::sqrt(dot(a, a));
    return n > 1e-20 ? a * (1.0 / n) : Vec3{0, 0, 1};
}

std::vector<float> blurred(const std::vector<float>& in, int w, int h, double sigma) {
    const int radius = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> kernel(size_t(radius * 2 + 1));
    float sum = 0;
    for (int i = -radius; i <= radius; ++i) sum += kernel[size_t(i + radius)] = float(std::exp(-.5 * i * i / (sigma * sigma)));
    for (float& k : kernel) k /= sum;
    std::vector<float> mid(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * in[size_t(y) * size_t(w) + size_t(std::clamp(x + i, 0, w - 1))];
            mid[size_t(y) * size_t(w) + size_t(x)] = v;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * mid[size_t(std::clamp(y + i, 0, h - 1)) * size_t(w) + size_t(x)];
            out[size_t(y) * size_t(w) + size_t(x)] = v;
        }
    return out;
}

// How far each pixel of a drawing wants the surface pushed: -1 (in) to 1 (out).
// Brightness is compared with its own surroundings, inside the figure only, so the page behind
// the figure and broad lighting across it do not count.
std::vector<float> heightOfDrawing(const std::vector<uint8_t>& rgba, int w, int h, const EmbossOptions& options) {
    const size_t pixels = size_t(w) * size_t(h);
    const std::vector<uint8_t> figure = reviewDrawnFigure(rgba, w, h);
    std::vector<float> light(pixels), mask(pixels);
    for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = &rgba[i * 4];
        mask[i] = figure[i] ? 1.f : 0.f;
        light[i] = figure[i] ? float(std::log((.2126 * p[0] + .7152 * p[1] + .0722 * p[2]) / 255.0 + .08)) : 0.f;
    }
    const auto fineLight = blurred(light, w, h, options.fineSigmaPx), fineMask = blurred(mask, w, h, options.fineSigmaPx);
    const auto midLight = blurred(light, w, h, options.fineSigmaPx * 3), midMask = blurred(mask, w, h, options.fineSigmaPx * 3);
    const auto coarseLight = blurred(light, w, h, options.coarseSigmaPx), coarseMask = blurred(mask, w, h, options.coarseSigmaPx);
    const auto edgeFade = blurred(mask, w, h, 3.0);
    std::vector<float> height(pixels, 0);
    // Faint mottling (weave, dirt) stays paint; only clear lines and bands move the surface.
    auto clear = [&](double change, double full) { return std::tanh(std::max(0.0, std::fabs(change) / full - options.ignoreBelow)); };
    for (size_t i = 0; i < pixels; ++i) {
        if (!figure[i] || fineMask[i] < .05f || midMask[i] < .05f || coarseMask[i] < .05f) continue;
        const double fine = fineLight[i] / fineMask[i];
        // A band lighter than its surroundings stands proud; broad dark regions are attenuated so
        // cast shadows or dark cloth colours do not carve deep craters into the form.
        const double band = fine - coarseLight[i] / coarseMask[i];
        const double bandWeight = band >= 0.0 ? .58 : .22;
        // Thin dark lines (seams, gaps between wraps or plates) cut in cleanly as grooves.
        const double line = std::min(0.0, fine - midLight[i] / midMask[i]);
        const double fade = std::clamp((double(edgeFade[i]) - .5) * 2.5, 0.0, 1.0);
        height[i] = float(std::clamp(bandWeight * std::copysign(clear(band, options.contrast), band) - .82 * clear(line, options.contrast * .5), -1.0, 1.0) * fade);
    }
    return height;
}

struct PreparedView {
    ReviewCamera camera;
    Vec3 right, up, toward;
    ReviewRaster raster;
    std::vector<float> nearby;
    std::vector<float> height;
    int cropX{}, cropY{};
};

struct Rect {
    int view; // -1: every view
    double x0, y0, x1, y1;
};

uint64_t pairKey(uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); }

Vec3 apply(const Matrix& m, Vec3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13], m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}
// Inverse of the upper-left 3x3, column-major, as nine numbers (column-major).
std::array<double, 9> inverse3(const Matrix& m) {
    const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (std::fabs(det) < 1e-18) throw std::invalid_argument("a part is squashed flat by its node and cannot be embossed");
    const double s = 1.0 / det;
    return {(e * i - f * h) * s, (f * g - d * i) * s, (d * h - e * g) * s, (c * h - b * i) * s, (a * i - c * g) * s,
            (b * g - a * h) * s, (b * f - c * e) * s, (c * d - a * f) * s, (a * e - b * d) * s};
}
Vec3 apply3(const std::array<double, 9>& m, Vec3 v) {
    return {m[0] * v.x + m[3] * v.y + m[6] * v.z, m[1] * v.x + m[4] * v.y + m[7] * v.z, m[2] * v.x + m[5] * v.y + m[8] * v.z};
}
} // namespace

nlohmann::json embossFromReference(const std::string& inputPath, const nlohmann::json& document, const std::string& base,
                                   const std::string& outputPath, const EmbossOptions& options) {
    if (options.depthMm <= 0 || options.detailMm <= 0) throw std::invalid_argument("reference-emboss needs a positive depth and detail size");
    Editor editor(inputPath);
    const ReviewScene scene = loadReviewScene(inputPath);

    std::vector<PreparedView> views;
    for (auto& loaded : loadReviewViews(document, base, true)) {
        PreparedView view;
        view.camera = loaded.camera;
        view.toward = normalized(loaded.camera.towardCamera);
        view.right = normalized(cross(loaded.camera.up, view.toward));
        view.up = cross(view.toward, view.right);
        view.raster = rasterizeReview(scene, view.camera);
        view.height = heightOfDrawing(loaded.rgba, view.camera.width, view.camera.height, options);
        view.cropX = loaded.cropX, view.cropY = loaded.cropY;
        views.push_back(std::move(view));
    }

    std::vector<std::string> ownerNames;
    int16_t currentPart = -1;
    std::vector<std::vector<int16_t>> owners;
    {
        std::vector<ReviewView> plain;
        for (const auto& loaded : loadReviewViews(document, base, true)) plain.push_back(loaded);
        owners = reviewPropOwners(document, plain, &scene, ownerNames);
        for (size_t i = 0; i < views.size(); ++i) views[i].nearby = reviewNearestNearby(views[i].raster, views[i].camera.width, views[i].camera.height, 7, &owners[i]);
    }
    std::vector<Rect> rects;
    for (const std::string& wanted : options.regions) {
        bool found = false;
        for (const auto& region : document.is_object() ? document.value("regions", J::array()) : J::array()) {
            if (region.value("name", std::string()) != wanted) continue;
            int index = -1;
            if (region.contains("view")) {
                for (size_t v = 0; v < views.size(); ++v)
                    if (views[v].camera.name == region["view"].get<std::string>()) index = int(v);
                if (index < 0) throw std::invalid_argument("Region " + wanted + " names a view that is not in the views file");
            }
            const auto& r = region.at("rect_px");
            rects.push_back({index, r.at(0), r.at(1), r.at(2), r.at(3)});
            found = true;
        }
        if (!found) throw std::invalid_argument("The views file has no region named " + wanted);
    }
    auto project = [](const PreparedView& view, Vec3 p, double& x, double& y) {
        x = view.camera.originX + dot(p, view.right) * view.camera.pixelsPerMeter;
        y = view.camera.originY - dot(p, view.up) * view.camera.pixelsPerMeter;
    };
    auto inRegion = [&](Vec3 p) {
        if (options.choose) return options.choose(p);
        if (rects.empty()) return true;
        for (const Rect& rect : rects)
            for (size_t v = 0; v < views.size(); ++v) {
                if (rect.view >= 0 && size_t(rect.view) != v) continue;
                double x, y;
                project(views[v], p, x, y);
                x += views[v].cropX, y += views[v].cropY;
                if (x >= rect.x0 && x < rect.x1 && y >= rect.y0 && y < rect.y1) return true;
            }
        return false;
    };
    // What the drawings say about one point of the surface. Returns the weight of the evidence.
    auto evidence = [&](Vec3 p, Vec3 n, double depthSlack, double& sum) {
        double weight = 0;
        sum = 0;
        for (const PreparedView& view : views) {
            const double facing = dot(n, view.toward);
            if (facing < .25) continue;
            double x, y;
            project(view, p, x, y);
            const int px = int(std::floor(x)), py = int(std::floor(y));
            if (px < 1 || py < 1 || px >= view.camera.width - 1 || py >= view.camera.height - 1) continue;
            const size_t at = size_t(py) * size_t(view.camera.width) + size_t(px);
            if (view.raster.tri[at] == 0xffffffffu || dot(p, view.toward) < double(view.raster.depth[at]) - depthSlack) continue;
            if (dot(p, view.toward) < double(view.nearby[at]) - .05) continue; // beside the edge of something in front
            if (owners[size_t(&view - views.data())][at] >= 0 && owners[size_t(&view - views.data())][at] != currentPart) continue; // a prop's pixels are about the prop
            // Bilinear sample; pixel centres sit at +0.5.
            const double fx = x - .5, fy = y - .5;
            const int x0 = std::clamp(int(std::floor(fx)), 0, view.camera.width - 2), y0 = std::clamp(int(std::floor(fy)), 0, view.camera.height - 2);
            const double tx = std::clamp(fx - x0, 0.0, 1.0), ty = std::clamp(fy - y0, 0.0, 1.0);
            const float* row0 = &view.height[size_t(y0) * size_t(view.camera.width) + size_t(x0)];
            const float* row1 = row0 + view.camera.width;
            const double value = (row0[0] * (1 - tx) + row0[1] * tx) * (1 - ty) + (row1[0] * (1 - tx) + row1[1] * tx) * ty;
            const double w = std::pow((facing - .25) / .75, 2);
            weight += w;
            sum += w * value;
        }
        return weight;
    };

    const auto world = editor.worldMatrices();
    J parts = J::array();
    size_t totalBefore = 0, totalAfter = 0, movedPoints = 0, mirroredPoints = 0, facedPoints = 0;
    double squares = 0, furthest = 0;
    bool any = false;
    J& meshes = editor.json.at("meshes");
    for (size_t m = 0; m < meshes.size(); ++m) {
        const std::string name = glbedit::meshNameOf(editor.json, m);
        {
            const auto found = std::find(ownerNames.begin(), ownerNames.end(), name);
            currentPart = found == ownerNames.end() ? int16_t(-1) : int16_t(found - ownerNames.begin());
        }
        if (!options.meshes.empty() && std::find(options.meshes.begin(), options.meshes.end(), name) == options.meshes.end()) continue;
        const int node = glbedit::nodeOfMesh(editor.json, m);
        const Matrix toWorld = node >= 0 ? world[size_t(node)] : glbedit::identity();
        const auto toLocal3 = inverse3(toWorld);
        // Normals go to world space by the inverse transpose, and back by the transpose.
        const std::array<double, 9> normalToWorld = {toLocal3[0], toLocal3[3], toLocal3[6], toLocal3[1], toLocal3[4], toLocal3[7], toLocal3[2], toLocal3[5], toLocal3[8]};
        const std::array<double, 9> normalToLocal = {toWorld[0], toWorld[4], toWorld[8], toWorld[1], toWorld[5], toWorld[9], toWorld[2], toWorld[6], toWorld[10]};
        for (size_t p = 0; p < meshes[m]["primitives"].size(); ++p) {
            J& primitive = meshes[m]["primitives"][p];
            J item = {{"name", name}};
            std::string skipped;
            if (primitive.value("mode", 4) != 4) skipped = "not a triangle list";
            else if (primitive.contains("targets")) skipped = "has blend shapes";
            else if (!primitive.contains("indices")) skipped = "has no index list";
            else if (primitive["attributes"].contains("JOINTS_0")) skipped = "already has a skeleton; emboss before rigging";
            if (!skipped.empty()) {
                item["left_as_it_was"] = skipped;
                parts.push_back(item);
                continue;
            }
            std::map<std::string, Stream> attributes;
            for (auto it = primitive["attributes"].begin(); it != primitive["attributes"].end(); ++it) attributes[it.key()] = editor.read(it.value().get<size_t>());
            const Stream indexStream = editor.read(primitive["indices"].get<size_t>());
            std::vector<uint32_t> triangles(indexStream.count);
            for (size_t i = 0; i < indexStream.count; ++i) triangles[i] = uint32_t(indexStream.values[i]);
            Stream& position = attributes.at("POSITION");
            const size_t trianglesBefore = triangles.size() / 3;
            totalBefore += trianglesBefore;

            std::vector<Vec3> points(position.count);
            for (size_t v = 0; v < position.count; ++v) points[v] = apply(toWorld, {position.at(v, 0), position.at(v, 1), position.at(v, 2)});
            // Vertices split along texture seams share one point, so both sides move together.
            std::vector<uint32_t> pointOf(points.size());
            uint32_t pointCount = 0;
            {
                struct Key {
                    int64_t x, y, z;
                    bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
                };
                struct Hash {
                    size_t operator()(const Key& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
                };
                std::unordered_map<Key, uint32_t, Hash> seen;
                seen.reserve(points.size());
                for (size_t v = 0; v < points.size(); ++v) {
                    const Key key{std::llround(points[v].x * 2e5), std::llround(points[v].y * 2e5), std::llround(points[v].z * 2e5)};
                    auto [found, added] = seen.try_emplace(key, pointCount);
                    if (added) ++pointCount;
                    pointOf[v] = found->second;
                }
            }
            std::vector<uint8_t> selected(trianglesBefore);
            size_t selectedCount = 0;
            for (size_t t = 0; t < trianglesBefore; ++t) {
                // A large triangle that only reaches into the region is refined too; what is
                // finally moved is decided again once the triangles are small.
                const Vec3 a = points[triangles[t * 3]], b = points[triangles[t * 3 + 1]], c = points[triangles[t * 3 + 2]];
                bool reaches = inRegion((a + b + c) * (1.0 / 3)) || inRegion(a) || inRegion(b) || inRegion(c);
                // A triangle much larger than the region can hold it without a corner or its middle falling inside.
                for (int i = 1; i < 8 && !reaches; ++i)
                    for (int j = 1; i + j < 8 && !reaches; ++j) reaches = inRegion(a * (i / 8.0) + b * (j / 8.0) + c * ((8 - i - j) / 8.0));
                selectedCount += selected[t] = reaches;
            }
            if (!selectedCount) {
                item["left_as_it_was"] = "outside the chosen regions";
                parts.push_back(item);
                totalAfter += trianglesBefore;
                continue;
            }

            // Refine: split every edge of the chosen triangles that is longer than the detail size,
            // and split neighbours along the same edges so no gaps open.
            const double longest = options.detailMm / 1000.0;
            std::unordered_map<uint64_t, uint32_t> midPoint; // by point pair
            for (int pass = 0; pass < 10; ++pass) {
                std::unordered_map<uint64_t, uint8_t> marked;
                for (size_t t = 0; t < triangles.size() / 3; ++t) {
                    if (!selected[t]) continue;
                    for (int e = 0; e < 3; ++e) {
                        const uint32_t a = triangles[t * 3 + size_t(e)], b = triangles[t * 3 + size_t((e + 1) % 3)];
                        const Vec3 d = points[a] - points[b];
                        if (dot(d, d) > longest * longest) marked[pairKey(pointOf[a], pointOf[b])] = 1;
                    }
                }
                if (marked.empty()) break;
                // the cap stops runaway refinement; a part that arrives already fine (subdivision levels) may still
                // grow by a quarter
                if (triangles.size() / 3 + marked.size() > std::max(options.maxTriangles, trianglesBefore + trianglesBefore / 4))
                    throw std::invalid_argument("reference-emboss would grow part " + name + " past " + std::to_string(options.maxTriangles) +
                                                " triangles; choose a smaller region or a larger --detail-mm");
                std::unordered_map<uint64_t, uint32_t> midVertex; // by vertex pair
                auto middle = [&](uint32_t a, uint32_t b) {
                    const uint64_t key = pairKey(a, b);
                    if (auto found = midVertex.find(key); found != midVertex.end()) return found->second;
                    const uint32_t fresh = uint32_t(points.size());
                    points.push_back((points[a] + points[b]) * .5);
                    for (auto& [attribute, stream] : attributes) {
                        for (int c = 0; c < stream.components; ++c) stream.values.push_back((stream.at(a, c) + stream.at(b, c)) * .5);
                        ++stream.count;
                    }
                    const uint64_t pointKey = pairKey(pointOf[a], pointOf[b]);
                    auto [found, added] = midPoint.try_emplace(pointKey, pointCount);
                    if (added) ++pointCount;
                    pointOf.push_back(found->second);
                    midVertex[key] = fresh;
                    return fresh;
                };
                std::vector<uint32_t> next;
                std::vector<uint8_t> nextSelected;
                next.reserve(triangles.size() * 2);
                auto emit = [&](uint32_t a, uint32_t b, uint32_t c, uint8_t chosen) {
                    next.insert(next.end(), {a, b, c});
                    nextSelected.push_back(chosen);
                };
                for (size_t t = 0; t < triangles.size() / 3; ++t) {
                    uint32_t v[3] = {triangles[t * 3], triangles[t * 3 + 1], triangles[t * 3 + 2]};
                    bool split[3];
                    int count = 0;
                    for (int e = 0; e < 3; ++e) count += split[e] = marked.count(pairKey(pointOf[v[e]], pointOf[v[(e + 1) % 3]])) > 0;
                    const uint8_t chosen = selected[t];
                    if (count == 0) {
                        emit(v[0], v[1], v[2], chosen);
                    } else if (count == 3) {
                        const uint32_t ab = middle(v[0], v[1]), bc = middle(v[1], v[2]), ca = middle(v[2], v[0]);
                        emit(v[0], ab, ca, chosen), emit(ab, v[1], bc, chosen), emit(ca, bc, v[2], chosen), emit(ab, bc, ca, chosen);
                    } else if (count == 1) {
                        const int e = split[0] ? 0 : split[1] ? 1 : 2;
                        const uint32_t a = v[e], b = v[(e + 1) % 3], c = v[(e + 2) % 3], mid = middle(a, b);
                        emit(a, mid, c, chosen), emit(mid, b, c, chosen);
                    } else {
                        const int e = !split[0] ? 0 : !split[1] ? 1 : 2; // the edge left whole
                        const uint32_t a = v[e], b = v[(e + 1) % 3], c = v[(e + 2) % 3];
                        const uint32_t bc = middle(b, c), ca = middle(c, a);
                        emit(a, b, bc, chosen), emit(a, bc, ca, chosen), emit(ca, bc, c, chosen);
                    }
                }
                triangles = std::move(next);
                selected = std::move(nextSelected);
            }

            if (!rects.empty() || options.choose)
                for (size_t t = 0; t < triangles.size() / 3; ++t)
                    if (selected[t]) selected[t] = inRegion((points[triangles[t * 3]] + points[triangles[t * 3 + 1]] + points[triangles[t * 3 + 2]]) * (1.0 / 3));
            // One smooth direction per point, and which points may move: those every triangle
            // around them was chosen, so the border of the region stays where it was.
            auto pointNormals = [&]() {
                std::vector<Vec3> normals(pointCount, Vec3{0, 0, 0});
                for (size_t t = 0; t < triangles.size() / 3; ++t) {
                    const uint32_t a = triangles[t * 3], b = triangles[t * 3 + 1], c = triangles[t * 3 + 2];
                    const Vec3 face = cross(points[b] - points[a], points[c] - points[a]);
                    for (uint32_t v : {a, b, c}) normals[pointOf[v]] = normals[pointOf[v]] + face;
                }
                for (Vec3& n : normals) n = normalized(n);
                return normals;
            };
            const std::vector<Vec3> shapeBefore = pointNormals();
            // Push along the model's own smooth shading direction where it has one, so the flat
            // facets of a coarse part do not show through.
            std::vector<Vec3> normals = shapeBefore;
            if (attributes.count("NORMAL")) {
                const Stream& authored = attributes["NORMAL"];
                std::vector<Vec3> sum(pointCount, Vec3{0, 0, 0});
                for (size_t v = 0; v < points.size(); ++v)
                    sum[pointOf[v]] = sum[pointOf[v]] + normalized(apply3(normalToWorld, {authored.at(v, 0), authored.at(v, 1), authored.at(v, 2)}));
                for (uint32_t i = 0; i < pointCount; ++i)
                    if (dot(sum[i], sum[i]) > 1e-12 && dot(sum[i], shapeBefore[i]) > 0) normals[i] = normalized(sum[i]);
            }
            std::vector<uint8_t> free(pointCount, 0), fixed(pointCount, 0);
            for (size_t t = 0; t < triangles.size() / 3; ++t)
                for (int k = 0; k < 3; ++k) (selected[t] ? free : fixed)[pointOf[triangles[t * 3 + size_t(k)]]] = 1;
            std::vector<Vec3> pointPosition(pointCount);
            for (size_t v = 0; v < points.size(); ++v) pointPosition[pointOf[v]] = points[v];
            // Build vertex adjacency on welded points so push directions and raised bevels do not
            // magnify underlying voxel staircase ripples into jagged cliffs.
            std::vector<std::vector<uint32_t>> ring(pointCount);
            for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
                const uint32_t a = pointOf[triangles[t]], b = pointOf[triangles[t + 1]], c = pointOf[triangles[t + 2]];
                auto link = [&](uint32_t u, uint32_t v) {
                    if (u != v && std::find(ring[u].begin(), ring[u].end(), v) == ring[u].end()) ring[u].push_back(v);
                };
                link(a, b), link(b, a), link(b, c), link(c, b), link(c, a), link(a, c);
            }
            if (options.moveBy) {
                // Smooth push directions across 3 rings for solid raised forms (pouches, belts, straps).
                for (int pass = 0; pass < 3; ++pass) {
                    std::vector<Vec3> next = normals;
                    for (uint32_t i = 0; i < pointCount; ++i) {
                        if (!free[i] || ring[i].empty()) continue;
                        Vec3 sum = normals[i] * 2.0;
                        for (uint32_t nb : ring[i]) sum = sum + normals[nb];
                        if (dot(sum, sum) > 1e-12) next[i] = normalized(sum);
                    }
                    normals = std::move(next);
                }
            }
            std::vector<float> move(pointCount, 0);
            const double depth = options.depthMm / 1000.0;
            size_t partMoved = 0, partMirrored = 0, partFaced = 0;
            for (uint32_t i = 0; i < pointCount; ++i) {
                if (!free[i] || fixed[i]) continue;
                if (options.moveBy) {
                    const double value = options.moveBy(pointPosition[i], normals[i]);
                    if (value == 0) continue;
                    ++partFaced;
                    move[i] = float(value);
                    ++partMoved;
                    continue;
                }
                double sum = 0;
                double weight = evidence(pointPosition[i], normals[i], .006, sum);
                bool mirrored = false;
                if (weight < .05 && options.mirrorUnseen) {
                    const Vec3 mp{-pointPosition[i].x, pointPosition[i].y, pointPosition[i].z}, mn{-normals[i].x, normals[i].y, normals[i].z};
                    weight = evidence(mp, mn, .02, sum);
                    mirrored = weight >= .05;
                }
                if (weight < .05) continue;
                ++partFaced;
                const double value = depth * sum / weight * std::min(1.0, weight / .15);
                move[i] = float(value);
                if (std::fabs(value) > depth * .1) {
                    ++partMoved;
                    partMirrored += mirrored;
                }
            }
            // Lightly fair displacement along mesh edges (strictly preserving fixed[i] == 0 outside regions)
            // so oblique outlines never leave sawtooth triangle steps.
            {
                const int smoothPasses = options.moveBy ? 2 : 1;
                const float centerWeight = options.moveBy ? 2.5f : 4.0f;
                for (int pass = 0; pass < smoothPasses; ++pass) {
                    std::vector<float> next = move;
                    for (uint32_t i = 0; i < pointCount; ++i) {
                        if (!free[i] || fixed[i] || ring[i].empty()) continue;
                        float sum = move[i] * centerWeight, wSum = centerWeight;
                        for (uint32_t nb : ring[i]) sum += move[nb], wSum += 1.f;
                        next[i] = std::clamp(sum / wSum, float(-depth), float(depth));
                    }
                    move = std::move(next);
                }
            }
            for (uint32_t i = 0; i < pointCount; ++i) {
                if (!free[i] || fixed[i] || move[i] == 0.f) continue;
                const double v = move[i];
                squares += v * v;
                furthest = std::max(furthest, std::fabs(v));
            }
            movedPoints += partMoved, mirroredPoints += partMirrored, facedPoints += partFaced;
            for (size_t v = 0; v < points.size(); ++v) {
                const uint32_t i = pointOf[v];
                if (move[i] == 0) continue;
                const Vec3 shift = normals[i] * double(move[i]);
                points[v] = points[v] + shift;
                const Vec3 local = apply3(toLocal3, shift);
                position.at(v, 0) += local.x, position.at(v, 1) += local.y, position.at(v, 2) += local.z;
            }
            // New shading directions for the points that were refined or moved.
            if (attributes.count("NORMAL")) {
                Stream& normal = attributes["NORMAL"];
                const std::vector<Vec3> after = pointNormals();
                for (size_t v = 0; v < points.size(); ++v) {
                    const uint32_t i = pointOf[v];
                    Vec3 n;
                    if (free[i] && !fixed[i]) n = normalized(apply3(normalToLocal, normals[i] + (after[i] - shapeBefore[i])));
                    else n = normalized({normal.at(v, 0), normal.at(v, 1), normal.at(v, 2)});
                    normal.at(v, 0) = n.x, normal.at(v, 1) = n.y, normal.at(v, 2) = n.z;
                }
            }
            if (attributes.count("TANGENT")) {
                Stream& tangent = attributes["TANGENT"];
                const Stream* normal = attributes.count("NORMAL") ? &attributes["NORMAL"] : nullptr;
                for (size_t v = 0; v < tangent.count; ++v) {
                    Vec3 t{tangent.at(v, 0), tangent.at(v, 1), tangent.at(v, 2)};
                    if (normal && v < normal->count) {
                        const Vec3 n = normalized({normal->at(v, 0), normal->at(v, 1), normal->at(v, 2)});
                        t = t - n * dot(t, n);
                        if (dot(t, t) < 1e-12) t = std::fabs(n.y) < .9 ? cross({0, 1, 0}, n) : cross({1, 0, 0}, n);
                    }
                    t = normalized(t);
                    tangent.at(v, 0) = t.x, tangent.at(v, 1) = t.y, tangent.at(v, 2) = t.z;
                    tangent.at(v, 3) = tangent.at(v, 3) < 0 ? -1 : 1;
                }
            }
            for (auto& [attribute, stream] : attributes) primitive["attributes"][attribute] = editor.add(stream, 34962, attribute == "POSITION");
            primitive["indices"] = editor.addIndices(triangles, points.size());
            totalAfter += triangles.size() / 3;
            any = true;
            item["triangles"] = {{"before", trianglesBefore}, {"after", triangles.size() / 3}};
            item["points_moved"] = partMoved;
            item["points_moved_from_mirror_image"] = partMirrored;
            item["points_no_drawing_faces"] = size_t(std::count(free.begin(), free.end(), 1)) - partFaced;
            parts.push_back(item);
        }
    }
    if (!any) throw std::invalid_argument("reference-emboss found nothing to work on: check --mesh and --region names");
    editor.write(outputPath);
    J report = {{"schema", "forge.reference-emboss/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath},
                {"depth_mm", options.depthMm}, {"detail_mm", options.detailMm},
                {"triangles", {{"before", totalBefore}, {"after", totalAfter}}},
                {"points_moved", movedPoints}, {"points_moved_from_mirror_image", mirroredPoints},
                {"typical_movement_mm", facedPoints ? std::round(std::sqrt(squares / double(facedPoints)) * 1e5) / 100 : 0.0},
                {"largest_movement_mm", std::round(furthest * 1e5) / 100},
                {"megabytes", {{"before", std::round(double(std::filesystem::file_size(inputPath)) / 1e4) / 100},
                               {"after", std::round(double(std::filesystem::file_size(outputPath)) / 1e4) / 100}}},
                {"parts", parts}};
    report["reading"] = "The surface was refined and pushed in and out where the drawings are darker or lighter than their surroundings. "
                        "Depth is inferred from light and dark, not measured: dark lines become grooves and pale bands stand proud, "
                        "so a printed pattern or stain is embossed too. Run reference-agreement --against the source to see how much "
                        "drawn detail became real shape, and game-weight afterwards for a lighter copy.";
    return report;
}

nlohmann::json raiseFromReference(const std::string& inputPath, const nlohmann::json& document, const std::string& base, const std::string& outputPath,
                                  const RaiseOptions& options) {
    if (options.outline.size() < 3) throw std::invalid_argument("reference-raise needs an --outline of at least three points");
    const std::vector<ReviewView> views = loadReviewViews(document, base, true);
    const auto chosen = std::find_if(views.begin(), views.end(), [&](const ReviewView& v) { return v.camera.name == options.view; });
    if (chosen == views.end()) throw std::invalid_argument("reference-raise: the views file has no view named " + options.view);
    const ReviewCamera& camera = chosen->camera;
    const int w = camera.width, h = camera.height;
    // Exact continuous signed distance to the polygon outline in view pixels (sub-pixel smooth,
    // eliminating the 1-pixel stair-stepped sawtooth cliffs on pouches, belts, and straps).
    std::vector<std::array<double, 2>> poly(options.outline.size());
    double polyMinX = 1e30, polyMinY = 1e30, polyMaxX = -1e30, polyMaxY = -1e30;
    for (size_t i = 0; i < options.outline.size(); ++i) {
        poly[i] = {options.outline[i][0] - chosen->cropX, options.outline[i][1] - chosen->cropY};
        polyMinX = std::min(polyMinX, poly[i][0]), polyMaxX = std::max(polyMaxX, poly[i][0]);
        polyMinY = std::min(polyMinY, poly[i][1]), polyMaxY = std::max(polyMaxY, poly[i][1]);
    }
    const ReviewScene scene = loadReviewScene(inputPath);
    const ReviewRaster raster = rasterizeReview(scene, camera);
    const Vec3 toward = normalized(camera.towardCamera), right = normalized(cross(camera.up, toward));
    auto depthInRegion = [&](Vec3 p, double slack) -> double {
        const double sx = camera.originX + dot(p, right) * camera.pixelsPerMeter;
        const double sy = camera.originY - p.y * camera.pixelsPerMeter;
        if (sx < polyMinX - 2.0 || sx > polyMaxX + 2.0 || sy < polyMinY - 2.0 || sy > polyMaxY + 2.0) return 0.0;
        const int x = int(std::floor(sx)), y = int(std::floor(sy));
        if (x < 0 || y < 0 || x >= w || y >= h) return 0.0;
        // Allow 1-pixel visibility neighbourhood check so grazing silhouette rims don't drop out abruptly.
        bool visible = false;
        for (int dy = -1; dy <= 1 && !visible; ++dy)
            for (int dx = -1; dx <= 1 && !visible; ++dx) {
                const int nx = std::clamp(x + dx, 0, w - 1), ny = std::clamp(y + dy, 0, h - 1);
                const size_t idx = size_t(ny) * size_t(w) + size_t(nx);
                if (raster.tri[idx] != 0xffffffffu && dot(p, toward) >= double(raster.depth[idx]) - slack) visible = true;
            }
        if (!visible) return 0.0;
        bool inPoly = false;
        double minDist2 = 1e30;
        for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
            const auto &a = poly[j], &b = poly[i];
            if ((a[1] > sy) != (b[1] > sy) && sx < (b[0] - a[0]) * (sy - a[1]) / (b[1] - a[1]) + a[0]) inPoly = !inPoly;
            const double ex = b[0] - a[0], ey = b[1] - a[1];
            const double len2 = ex * ex + ey * ey;
            const double t = len2 > 1e-12 ? std::clamp(((sx - a[0]) * ex + (sy - a[1]) * ey) / len2, 0.0, 1.0) : 0.0;
            const double dx = sx - (a[0] + t * ex), dy = sy - (a[1] + t * ey);
            minDist2 = std::min(minDist2, dx * dx + dy * dy);
        }
        return inPoly ? std::sqrt(minDist2) : 0.0;
    };
    EmbossOptions emboss;
    emboss.meshes = options.meshes;
    emboss.detailMm = options.detailMm;
    emboss.depthMm = std::fabs(options.heightMm);
    emboss.choose = [&](Vec3 p) { return depthInRegion(p, .025) > 0; };
    const double shoulderM = std::max(options.shoulderMm / 1000.0, options.detailMm * 1.4 / 1000.0);
    const double shoulder = std::max(1.5, shoulderM * camera.pixelsPerMeter);
    emboss.moveBy = [&](Vec3 p, Vec3 normal) {
        if (dot(normal, toward) < .05) return 0.0;
        const double d = depthInRegion(p, .025);
        if (d <= 0) return 0.0;
        const double t = std::clamp(d / shoulder, 0.0, 1.0);
        // C2 quintic smootherstep bevel so raised pouches, straps, and plates have crisp rounded walls.
        const double profile = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        return options.heightMm / 1000.0 * profile;
    };
    J report = embossFromReference(inputPath, document, base, outputPath, emboss);
    report["schema"] = "forge.reference-raise/1";
    report["height_mm"] = options.heightMm;
    report.erase("depth_mm");
    report.erase("points_moved_from_mirror_image");
    report["reading"] = "The surface that the " + options.view + " drawing sees inside the traced outline was pushed out along its own direction by the "
                        "stated height, rounded at the edge. The height is the agent's judgement of how far the thing stands out; no drawing measures it. "
                        "Look at it from the side.";
    return report;
}
} // namespace forge
