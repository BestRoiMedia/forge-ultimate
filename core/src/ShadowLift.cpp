#include "forge/ShadowLift.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"

namespace forge {
namespace {
using J = nlohmann::json;

double srgbToLinear(double v) { return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4); }
double linearToSrgb(double v) {
    v = std::clamp(v, 0.0, 1.0);
    return v <= .0031308 ? v * 12.92 : 1.055 * std::pow(v, 1 / 2.4) - .055;
}

void blur(std::vector<float>& image, int w, int h, double sigma) {
    const int radius = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> kernel(size_t(radius * 2 + 1));
    float sum = 0;
    for (int i = -radius; i <= radius; ++i) sum += kernel[size_t(i + radius)] = float(std::exp(-.5 * i * i / (sigma * sigma)));
    for (float& k : kernel) k /= sum;
    std::vector<float> mid(image.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * image[size_t(y) * size_t(w) + size_t(std::clamp(x + i, 0, w - 1))];
            mid[size_t(y) * size_t(w) + size_t(x)] = v;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * mid[size_t(std::clamp(y + i, 0, h - 1)) * size_t(w) + size_t(x)];
            image[size_t(y) * size_t(w) + size_t(x)] = v;
        }
}

// Share of what four level views show of a model that is darker than real materials get.
double darkShare(const std::string& path) {
    const ReviewScene scene = loadReviewScene(path);
    size_t dark = 0, covered = 0;
    for (double yaw : {0.0, 90.0, 180.0, 270.0}) {
        ReviewPictureOptions picture;
        picture.yawDeg = yaw;
        picture.width = 500, picture.height = 700;
        const ReviewCamera camera = reviewPictureCamera(scene, picture);
        const ReviewRaster raster = rasterizeReview(scene, camera);
        const auto colour = shadeReviewColor(scene, raster);
        for (size_t i = 0; i < raster.tri.size(); ++i) {
            if (raster.tri[i] == 0xffffffffu) continue;
            ++covered;
            const uint8_t* p = &colour[i * 3];
            dark += (.2126 * p[0] + .7152 * p[1] + .0722 * p[2]) < 30.0;
        }
    }
    return covered ? double(dark) / double(covered) : 0.0;
}
} // namespace

nlohmann::json liftPaintedShadow(const std::string& inputPath, const std::string& outputPath, const ShadowLiftOptions& options) {
    if (options.strength < 0 || options.maxGain < 1) throw std::invalid_argument("shadow-lift needs a strength of 0 or more and a largest gain of 1 or more");
    glbedit::Editor editor(inputPath);
    J& json = editor.json;
    // The base-colour images of the chosen parts.
    std::map<size_t, std::vector<std::string>> imageUsers;
    const J& materials = json.value("materials", J::array());
    for (size_t m = 0; m < json.value("meshes", J::array()).size(); ++m) {
        const std::string name = glbedit::meshNameOf(json, m);
        if (!options.meshes.empty() && std::find(options.meshes.begin(), options.meshes.end(), name) == options.meshes.end()) continue;
        for (const auto& primitive : json["meshes"][m]["primitives"]) {
            if (!primitive.contains("material")) continue;
            const J& material = materials.at(primitive["material"].get<size_t>());
            if (!material.contains("pbrMetallicRoughness") || !material["pbrMetallicRoughness"].contains("baseColorTexture")) continue;
            const J& texture = json.at("textures").at(material["pbrMetallicRoughness"]["baseColorTexture"].at("index").get<size_t>());
            if (!texture.contains("source")) continue;
            auto& users = imageUsers[texture["source"].get<size_t>()];
            if (std::find(users.begin(), users.end(), name) == users.end()) users.push_back(name);
        }
    }
    if (imageUsers.empty()) throw std::invalid_argument("shadow-lift found no colour maps to treat: check --mesh names");

    J images = J::array();
    for (const auto& [index, users] : imageUsers) {
        J item = {{"image", json["images"][index].value("name", "image " + std::to_string(index))}, {"used_by", users}};
        const std::vector<uint8_t> stored = editor.imageBytes(index);
        ReviewImage image;
        if (!decodeReviewImage(stored.data(), stored.size(), image) || image.width < 8 || image.height < 8) {
            item["left_as_it_was"] = "could not be read";
            images.push_back(item);
            continue;
        }
        // Rasterise UV charts when standard [0,1] texture layouts exist so empty atlas space and
        // neighbouring islands (for example pale wraps beside dark cloth) never bleed across seams.
        const int w = std::min(image.width, 384), h = std::max(8, int(std::lround(double(image.height) * w / image.width)));
        const size_t small = size_t(w) * size_t(h);
        std::vector<int32_t> chartAt(small, -1);
        bool hasCharts = false;
        {
            int32_t nextChart = 0;
            for (size_t m = 0; m < json.value("meshes", J::array()).size(); ++m) {
                const std::string meshName = glbedit::meshNameOf(json, m);
                if (!options.meshes.empty() && std::find(options.meshes.begin(), options.meshes.end(), meshName) == options.meshes.end()) continue;
                for (const auto& primitive : json["meshes"][m]["primitives"]) {
                    if (primitive.value("mode", 4) != 4 || !primitive.contains("material") || !primitive.contains("indices")) continue;
                    const J& material = materials.at(primitive["material"].get<size_t>());
                    if (!material.contains("pbrMetallicRoughness") || !material["pbrMetallicRoughness"].contains("baseColorTexture")) continue;
                    const J& texInfo = material["pbrMetallicRoughness"]["baseColorTexture"];
                    const J& texture = json.at("textures").at(texInfo.at("index").get<size_t>());
                    if (!texture.contains("source") || texture["source"].get<size_t>() != index) continue;
                    const std::string uvAttr = "TEXCOORD_" + std::to_string(texInfo.value("texCoord", 0));
                    if (!primitive["attributes"].contains(uvAttr)) continue;
                    const glbedit::Stream uv = editor.read(primitive["attributes"][uvAttr].get<size_t>());
                    bool tiled = false;
                    for (size_t v = 0; v < uv.count && !tiled; ++v)
                        if (uv.at(v, 0) < -.02 || uv.at(v, 0) > 1.02 || uv.at(v, 1) < -.02 || uv.at(v, 1) > 1.02) tiled = true;
                    if (tiled) continue;
                    const glbedit::Stream tri = editor.read(primitive["indices"].get<size_t>());
                    // Group UV-connected triangles into separate charts.
                    std::vector<int32_t> parent(uv.count);
                    for (size_t v = 0; v < uv.count; ++v) parent[v] = int32_t(v);
                    auto findRoot = [&](int32_t x) {
                        while (parent[size_t(x)] != x) x = parent[size_t(x)] = parent[size_t(parent[size_t(x)])];
                        return x;
                    };
                    std::map<std::pair<int64_t, int64_t>, int32_t> uvWeld;
                    for (size_t v = 0; v < uv.count; ++v) {
                        const auto key = std::make_pair(std::llround(uv.at(v, 0) * 1e5), std::llround(uv.at(v, 1) * 1e5));
                        auto [it, inserted] = uvWeld.emplace(key, int32_t(v));
                        if (!inserted) parent[size_t(findRoot(int32_t(v)))] = findRoot(it->second);
                    }
                    for (size_t t = 0; t + 2 < tri.count; t += 3) {
                        const int32_t a = findRoot(int32_t(tri.values[t])), b = findRoot(int32_t(tri.values[t + 1])), c = findRoot(int32_t(tri.values[t + 2]));
                        parent[size_t(b)] = a;
                        parent[size_t(c)] = a;
                    }
                    std::map<int32_t, int32_t> chartIdOf;
                    for (size_t t = 0; t + 2 < tri.count; t += 3) {
                        const size_t ia = size_t(tri.values[t]), ib = size_t(tri.values[t + 1]), ic = size_t(tri.values[t + 2]);
                        const int32_t root = findRoot(int32_t(ia));
                        auto [cit, added] = chartIdOf.emplace(root, nextChart);
                        if (added) ++nextChart;
                        const int32_t cid = cit->second;
                        const double ax = uv.at(ia, 0) * w, ay = uv.at(ia, 1) * h;
                        const double bx = uv.at(ib, 0) * w, by = uv.at(ib, 1) * h;
                        const double cx = uv.at(ic, 0) * w, cy = uv.at(ic, 1) * h;
                        const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                        const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx})))), x1 = std::min(w - 1, int(std::ceil(std::max({ax, bx, cx}))));
                        const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy})))), y1 = std::min(h - 1, int(std::ceil(std::max({ay, by, cy}))));
                        for (int py = y0; py <= y1; ++py)
                            for (int px = x0; px <= x1; ++px) {
                                const double sx = px + .5, sy = py + .5;
                                if (std::fabs(area) > 1e-8) {
                                    const double wa = ((bx - sx) * (cy - sy) - (by - sy) * (cx - sx)) / area;
                                    const double wb = ((cx - sx) * (ay - sy) - (cy - sy) * (ax - sx)) / area;
                                    const double wc = 1.0 - wa - wb;
                                    if (wa < -.15 || wb < -.15 || wc < -.15) continue;
                                }
                                chartAt[size_t(py) * size_t(w) + size_t(px)] = cid;
                                hasCharts = true;
                            }
                    }
                }
            }
        }

        // Downsample into linear RGB, log-luminance, and continuous chromaticity (no hard hue buckets).
        std::vector<float> light(small, 0), used(small, 0), chromaR(small, .333f), chromaG(small, .333f), sat(small, 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (hasCharts && chartAt[i] < 0) continue;
                const int x0 = x * image.width / w, x1 = std::max(x0 + 1, (x + 1) * image.width / w);
                const int y0 = y * image.height / h, y1 = std::max(y0 + 1, (y + 1) * image.height / h);
                double rgb[3] = {0, 0, 0}, count = 0;
                for (int sy = y0; sy < y1; ++sy)
                    for (int sx = x0; sx < x1; ++sx) {
                        const uint8_t* p = &image.rgba[(size_t(sy) * size_t(image.width) + size_t(sx)) * 4];
                        if (p[3] < 128) continue;
                        for (int c = 0; c < 3; ++c) rgb[c] += srgbToLinear(p[c] / 255.0);
                        ++count;
                    }
                if (count == 0) continue;
                const double r = rgb[0] / count, g = rgb[1] / count, b = rgb[2] / count;
                const double luminance = .2126 * r + .7152 * g + .0722 * b;
                if (luminance < .0012) continue; // unused black texels
                light[i] = float(std::log(luminance));
                used[i] = 1;
                const double sum = r + g + b + 1e-6;
                chromaR[i] = float(r / sum);
                chromaG[i] = float(g / sum);
                const double high = std::max({r, g, b}), low = std::min({r, g, b});
                sat[i] = float((high - low) / (high + 1e-6));
            }

        // Continuous chromaticity-bilateral Retinex: compare each texel's local brightness against
        // wider surroundings of matching chromaticity within the same UV chart, while refusing to
        // bridge extreme albedo steps (such as cream bandages next to dark charcoal cloth).
        std::vector<float> nearLight(small, 0), wideLight(small, 0);
        const double localSigma = std::max(1.2, options.localShare * w);
        const double wideSigma = std::max(localSigma * 2.5, options.wideShare * w);
        const int localRad = std::clamp(int(std::ceil(localSigma * 2.0)), 2, 16);
        const int wideRad = std::clamp(int(std::ceil(wideSigma * 2.0)), 6, 96);
        const int wideStep = std::max(1, wideRad / 14);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (used[i] <= 0) continue;
                double nSum = 0, nW = 0;
                for (int dy = -localRad; dy <= localRad; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h) continue;
                    for (int dx = -localRad; dx <= localRad; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= w) continue;
                        const size_t j = size_t(ny) * size_t(w) + size_t(nx);
                        if (used[j] <= 0 || (hasCharts && chartAt[j] != chartAt[i])) continue;
                        const double dcr = chromaR[j] - chromaR[i], dcg = chromaG[j] - chromaG[i], ds = sat[j] - sat[i];
                        const double wc = std::exp(-(dcr * dcr + dcg * dcg) / (2 * .038 * .038) - (ds * ds) / (2 * .10 * .10));
                        if (wc < .04) continue;
                        const double ws = std::exp(-.5 * (dx * dx + dy * dy) / (localSigma * localSigma));
                        nSum += ws * wc * light[j];
                        nW += ws * wc;
                    }
                }
                nearLight[i] = nW > 1e-6 ? float(nSum / nW) : light[i];
            }

        std::vector<float> gain(small, 1.f);
        double gainSum = 0;
        size_t usedCount = 0, lifted = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (used[i] <= 0) continue;
                double wSum = 0, wTotal = 0, upperSum = 0, upperW = 0;
                for (int dy = -wideRad; dy <= wideRad; dy += wideStep) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h) continue;
                    for (int dx = -wideRad; dx <= wideRad; dx += wideStep) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= w) continue;
                        const size_t j = size_t(ny) * size_t(w) + size_t(nx);
                        if (used[j] <= 0 || (hasCharts && chartAt[j] != chartAt[i])) continue;
                        const double dcr = chromaR[j] - chromaR[i], dcg = chromaG[j] - chromaG[i], ds = sat[j] - sat[i];
                        const double wc = std::exp(-(dcr * dcr + dcg * dcg) / (2 * .035 * .035) - (ds * ds) / (2 * .09 * .09));
                        if (wc < .05) continue;
                        const double dLog = nearLight[j] - nearLight[i];
                        // Only guard against extreme neutral white-vs-black jumps on the same chart;
                        // chromatic surfaces are already separated by continuous (chromaR, chromaG).
                        const bool bothNeutral = sat[i] < .14f && sat[j] < .14f;
                        if (bothNeutral && dLog > 2.75) continue;
                        const double albedoGuard = (bothNeutral && dLog > 2.15) ? std::exp(-std::pow((dLog - 2.15) / .45, 2)) : 1.0;
                        const double ws = std::exp(-.5 * (dx * dx + dy * dy) / (wideSigma * wideSigma)) * wc * albedoGuard;
                        wSum += ws * nearLight[j];
                        wTotal += ws;
                        if (nearLight[j] >= nearLight[i]) {
                            // Bias gently toward unshadowed peers of the same material so broad shadows lift cleanly.
                            const double litWeight = ws * (1.0 + 1.25 * std::min(2.0, std::max(0.0, dLog)));
                            upperSum += litWeight * nearLight[j];
                            upperW += litWeight;
                        }
                    }
                }
                const double meanRef = wTotal > 1e-6 ? wSum / wTotal : double(nearLight[i]);
                const double litRef = upperW > 1e-6 ? .72 * (upperSum / upperW) + .28 * meanRef : meanRef;
                wideLight[i] = float(litRef);
                double darker = std::max(0.0, litRef - double(nearLight[i]));
                // Preserve natural midtone richness: deep shadow pockets (< ~0.06 linear) get full lift,
                // while already well-lit midtones (> ~0.12 linear) taper off smoothly so cloth never washes out.
                const double localLin = std::exp(double(nearLight[i]));
                const double shadowNeed = 1.0 - .45 * std::clamp((localLin - .065) / .10, 0.0, 1.0);
                darker *= shadowNeed;
                gain[i] = float(std::exp(std::clamp(darker * options.strength, 0.0, std::log(options.maxGain))));
            }
        // Smooth gain only within valid chart texels so background padding never dilutes island borders.
        {
            std::vector<float> num(small, 0), den(small, 0);
            for (size_t i = 0; i < small; ++i)
                if (used[i] > 0) num[i] = gain[i], den[i] = 1.f;
            blur(num, w, h, 1.35);
            blur(den, w, h, 1.35);
            for (size_t i = 0; i < small; ++i) gain[i] = den[i] > 1e-4f ? num[i] / den[i] : 1.f;
        }
        for (size_t i = 0; i < small; ++i)
            if (used[i] > 0) {
                ++usedCount;
                gainSum += gain[i];
                lifted += gain[i] > 1.1f;
            }
        // Apply at full size while keeping micro-contrast (fine seams, pores, cloth weave) crisp.
        std::vector<uint8_t> out = image.rgba;
        for (int y = 0; y < image.height; ++y)
            for (int x = 0; x < image.width; ++x) {
                const double fx = std::clamp((x + .5) * w / image.width - .5, 0.0, double(w - 1)), fy = std::clamp((y + .5) * h / image.height - .5, 0.0, double(h - 1));
                const int x0 = std::min(int(fx), w - 2 < 0 ? 0 : w - 2), y0 = std::min(int(fy), h - 2 < 0 ? 0 : h - 2);
                const double tx = fx - x0, ty = fy - y0;
                const float* row0 = &gain[size_t(y0) * size_t(w) + size_t(x0)];
                const float* row1 = row0 + w;
                const double g = (row0[0] * (1 - tx) + row0[1] * tx) * (1 - ty) + (row1[0] * (1 - tx) + row1[1] * tx) * ty;
                if (std::fabs(g - 1.0) < 1e-4) continue;
                uint8_t* p = &out[(size_t(y) * size_t(image.width) + size_t(x)) * 4];
                // Fine dark seam/crease protection: if a single pixel is a crisp dark ink crease relative to its
                // local block average, lift it slightly less so engraved/painted seams stay sharp.
                const double linR = srgbToLinear(p[0] / 255.0), linG = srgbToLinear(p[1] / 255.0), linB = srgbToLinear(p[2] / 255.0);
                const double pixLum = .2126 * linR + .7152 * linG + .0722 * linB;
                const float* nRow0 = &nearLight[size_t(y0) * size_t(w) + size_t(x0)];
                const float* nRow1 = nRow0 + w;
                const double blockLog = (nRow0[0] * (1 - tx) + nRow0[1] * tx) * (1 - ty) + (nRow1[0] * (1 - tx) + nRow1[1] * tx) * ty;
                const double creaseDip = pixLum > 1e-5 ? std::max(0.0, blockLog - std::log(pixLum)) : 0.0;
                const double creaseKeep = creaseDip > .35 ? std::exp(-.35 * (creaseDip - .35)) : 1.0;
                const double effectiveGain = 1.0 + (g - 1.0) * creaseKeep;
                for (int c = 0; c < 3; ++c) p[c] = uint8_t(std::lround(255.0 * linearToSrgb(srgbToLinear(p[c] / 255.0) * effectiveGain)));
            }
        editor.replaceImage(index, detail::png(size_t(image.width), size_t(image.height), 4, 8, out), "image/png");
        item["size_px"] = {image.width, image.height};
        item["average_brightening"] = usedCount ? std::round(gainSum / double(usedCount) * 1000) / 1000 : 1.0;
        item["share_brightened_over_10_percent"] = usedCount ? std::round(double(lifted) / double(usedCount) * 1000) / 1000 : 0.0;
        images.push_back(item);
    }
    editor.write(outputPath);
    J report = {{"schema", "forge.shadow-lift/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"strength", options.strength},
                {"colour_maps", images},
                {"colour_darker_than_real_materials", {{"before", std::round(darkShare(inputPath) * 1000) / 1000}, {"after", std::round(darkShare(outputPath) * 1000) / 1000}}}};
    report["reading"] = "Areas darker than the same material around them were brightened towards it; nothing was darkened. The split between "
                        "shadow and material is a judgement from hue: a truly darker patch of the same hue (a stain, a darker cloth of the same "
                        "colour) is lifted too. Compare pictures before trusting it, and lower --strength if materials start to look flat.";
    return report;
}
} // namespace forge
