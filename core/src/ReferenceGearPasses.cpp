#include "forge/ReferenceFinish.hpp"
#include "AttachmentBands.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Stream;

constexpr double kPi = 3.14159265358979323846;

double smooth01(double f) {
    f = std::clamp(f, 0.0, 1.0);
    return f * f * (3.0 - 2.0 * f);
}

std::string resolveSheetPath(const J& views, const std::string& baseDir, const J& spec) {
    namespace fs = std::filesystem;
    if (spec.is_object() && spec.contains("image")) {
        const fs::path p = spec.at("image").get<std::string>();
        if (p.is_absolute() && fs::exists(p)) return p.string();
        if (fs::exists(fs::path(baseDir) / p)) return (fs::path(baseDir) / p).string();
    }
    if (views.is_object() && views.contains("image")) {
        const fs::path p = views.at("image").get<std::string>();
        if (p.is_absolute() && fs::exists(p)) return p.string();
        if (fs::exists(fs::path(baseDir) / p)) return (fs::path(baseDir) / p).string();
    }
    if (fs::exists(fs::path(baseDir) / "reference.png")) return (fs::path(baseDir) / "reference.png").string();
    throw std::invalid_argument("Cannot locate reference sheet image in " + baseDir);
}

struct OrthoSheetView {
    double ox{250.0}, oy{865.0}, ppm{471.91}, sign{1.0};
    Vec3 point(double sx, double sy, double depth) const {
        return {sign * (sx - ox) / ppm, (oy - sy) / ppm, sign * depth};
    }
};

OrthoSheetView lookupOrthoView(const J& views, const std::string& baseDir, const std::string& viewName, const J& overrideSpec = J::object()) {
    OrthoSheetView v;
    v.sign = (viewName == "rear") ? -1.0 : 1.0;
    if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        for (const auto& rv : loaded) {
            if (rv.camera.name == viewName) {
                v.ox = rv.camera.originX + rv.cropX;
                v.oy = rv.camera.originY + rv.cropY;
                v.ppm = rv.camera.pixelsPerMeter;
                v.sign = rv.camera.towardCamera.z < 0 ? -1.0 : 1.0;
                break;
            }
        }
    }
    if (overrideSpec.is_object()) {
        if (overrideSpec.contains("origin_px") && overrideSpec.at("origin_px").size() == 2) {
            v.ox = overrideSpec.at("origin_px")[0].get<double>();
            v.oy = overrideSpec.at("origin_px")[1].get<double>();
        }
        if (overrideSpec.contains("pixels_per_m")) v.ppm = overrideSpec.at("pixels_per_m").get<double>();
    }
    return v;
}

std::array<double, 3> sampleBilinearRGB(const ReviewImage& img, double sx, double sy) {
    sx = std::clamp(sx, 0.0, double(img.width - 1));
    sy = std::clamp(sy, 0.0, double(img.height - 1));
    const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
    const int x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
    const double tx = sx - x0, ty = sy - y0;
    std::array<double, 3> out{0, 0, 0};
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const int x = dx ? x1 : x0, y = dy ? y1 : y0;
            const double w = (dx ? tx : 1.0 - tx) * (dy ? ty : 1.0 - ty);
            const uint8_t* p = &img.rgba[(size_t(y) * size_t(img.width) + size_t(x)) * 4];
            for (size_t c = 0; c < 3; ++c) out[c] += w * double(p[c]);
        }
    return out;
}

std::vector<float> blurFloatGrid(const std::vector<float>& src, int w, int h, double sigma) {
    if (sigma <= 1e-4) return src;
    const int rad = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> k(size_t(2 * rad + 1));
    float sum = 0.f;
    for (int i = -rad; i <= rad; ++i) {
        k[size_t(i + rad)] = float(std::exp(-0.5 * double(i * i) / (sigma * sigma)));
        sum += k[size_t(i + rad)];
    }
    for (float& v : k) v /= sum;
    std::vector<float> tmp(src.size(), 0.f), out(src.size(), 0.f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int i = -rad; i <= rad; ++i)
                acc += k[size_t(i + rad)] * src[size_t(y) * size_t(w) + size_t(std::clamp(x + i, 0, w - 1))];
            tmp[size_t(y) * size_t(w) + size_t(x)] = acc;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float acc = 0.f;
            for (int i = -rad; i <= rad; ++i)
                acc += k[size_t(i + rad)] * tmp[size_t(std::clamp(y + i, 0, h - 1)) * size_t(w) + size_t(x)];
            out[size_t(y) * size_t(w) + size_t(x)] = acc;
        }
    return out;
}

int addPngTexture(Editor& ed, const std::string& name, int w, int h, int channels, const std::vector<uint8_t>& pixels) {
    auto bytes = detail::png(size_t(w), size_t(h), channels, 8, pixels);
    auto& g = ed.json;
    if (!g.contains("images")) g["images"] = J::array();
    if (!g.contains("textures")) g["textures"] = J::array();
    const int imgId = int(g["images"].size());
    const int texId = int(g["textures"].size());
    g["images"].push_back({{"name", name}});
    ed.replaceImage(size_t(imgId), std::move(bytes), "image/png");
    g["textures"].push_back({{"source", imgId}});
    return texId;
}

void ensureSpecularExtension(J& root) {
    auto& used = root["extensionsUsed"];
    if (!used.is_array()) used = J::array();
    if (std::find(used.begin(), used.end(), "KHR_materials_specular") == used.end())
        used.push_back("KHR_materials_specular");
}

int findSkinJointIndex(const J& g, int skinIdx, const std::string& boneName) {
    if (skinIdx < 0 || !g.contains("skins") || size_t(skinIdx) >= g["skins"].size()) return -1;
    const auto& joints = g["skins"][size_t(skinIdx)].at("joints");
    for (size_t i = 0; i < joints.size(); ++i) {
        const int nodeIdx = joints[i].get<int>();
        if (g.at("nodes").at(size_t(nodeIdx)).value("name", std::string()) == boneName) return int(i);
    }
    return -1;
}

class SupportRayField {
    struct Face {
        Vec3 a, b, c;
        double xmin, xmax, ymin, ymax;
    };
    std::vector<Face> tris;

  public:
    SupportRayField(const Editor& e, const std::vector<std::string>& names) {
        for (const std::string& name : names) {
            const auto& ms = e.json.at("meshes");
            auto found = std::find_if(ms.begin(), ms.end(), [&](const J& m) { return m.value("name", std::string()) == name; });
            if (found == ms.end()) throw std::invalid_argument("Missing support mesh: " + name);
            for (const auto& prim : found->at("primitives")) {
                const auto xyz = e.read(prim.at("attributes").at("POSITION"));
                const auto ind = e.read(prim.at("indices"));
                for (size_t k = 0; k + 2 < ind.count; k += 3) {
                    auto pt = [&](size_t j) {
                        const size_t v = size_t(ind.at(k + j, 0));
                        return Vec3{xyz.at(v, 0), xyz.at(v, 1), xyz.at(v, 2)};
                    };
                    const Vec3 a = pt(0), b = pt(1), c = pt(2);
                    tris.push_back({a, b, c, std::min({a.x, b.x, c.x}), std::max({a.x, b.x, c.x}),
                                    std::min({a.y, b.y, c.y}), std::max({a.y, b.y, c.y})});
                }
            }
        }
    }

    void addTriangles(const std::vector<Vec3>& pts, const std::vector<uint32_t>& idx) {
        for (size_t k = 0; k + 2 < idx.size(); k += 3) {
            const Vec3 a = pts[idx[k]], b = pts[idx[k + 1]], c = pts[idx[k + 2]];
            tris.push_back({a, b, c, std::min({a.x, b.x, c.x}), std::max({a.x, b.x, c.x}),
                            std::min({a.y, b.y, c.y}), std::max({a.y, b.y, c.y})});
        }
    }

    std::optional<double> maybeDepth(const OrthoSheetView& view, double sx, double sy) const {
        const Vec3 p = view.point(sx, sy, 0.0);
        double closest = -std::numeric_limits<double>::infinity();
        for (const auto& f : tris) {
            if (p.x < f.xmin || p.x > f.xmax || p.y < f.ymin || p.y > f.ymax) continue;
            const double ex = f.b.x - f.a.x, ey = f.b.y - f.a.y, ez = f.b.z - f.a.z;
            const double gx = f.c.x - f.a.x, gy = f.c.y - f.a.y, gz = f.c.z - f.a.z;
            const double dx = p.x - f.a.x, dy = p.y - f.a.y;
            const double det = ex * gy - ey * gx;
            if (std::abs(det) < 1e-12) continue;
            const double u = (dx * gy - dy * gx) / det, v = (ex * dy - ey * dx) / det;
            if (u < -1e-7 || v < -1e-7 || u + v > 1.0000001) continue;
            closest = std::max(closest, (f.a.z + u * ez + v * gz) * view.sign);
        }
        if (!std::isfinite(closest)) return std::nullopt;
        return closest;
    }

    double depth(const OrthoSheetView& view, double sx, double sy) const {
        if (const auto d = maybeDepth(view, sx, sy); d && *d >= -0.85) return *d;
        // Concentric nearest-surface fallback across rounded pouch corners and narrow limb-parting channels.
        for (double rad : {1.5, 3.0, 5.5, 9.0, 14.0, 21.0, 30.0}) {
            double best = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < 16; ++k) {
                const double a = (2.0 * kPi * k) / 16.0;
                if (const auto d = maybeDepth(view, sx + rad * std::cos(a), sy + rad * std::sin(a)); d && *d >= -0.85)
                    best = std::max(best, *d);
            }
            if (std::isfinite(best)) return best;
        }
        if (!tris.empty()) {
            const Vec3 q = view.point(sx, sy, 0.0);
            double minD2 = 1e30, bestZ = 0.0;
            for (const auto& f : tris) {
                const Vec3 c{(f.a.x + f.b.x + f.c.x) / 3.0, (f.a.y + f.b.y + f.c.y) / 3.0, (f.a.z + f.b.z + f.c.z) / 3.0};
                const double d2 = (q.x - c.x) * (q.x - c.x) + (q.y - c.y) * (q.y - c.y);
                if (d2 < minD2) {
                    minD2 = d2;
                    bestZ = c.z * view.sign;
                }
            }
            if (minD2 < 0.04) return bestZ; // within 20 cm fallback
        }
        throw std::runtime_error("Unsupported source point on support surface at (" + std::to_string(sx) + "," + std::to_string(sy) + ")");
    }

    std::optional<double> maybeWorldXY(double wx, double wy) const {
        double closest = -std::numeric_limits<double>::infinity();
        for (const auto& f : tris) {
            if (wx < f.xmin || wx > f.xmax || wy < f.ymin || wy > f.ymax) continue;
            const double ex = f.b.x - f.a.x, ey = f.b.y - f.a.y, ez = f.b.z - f.a.z;
            const double gx = f.c.x - f.a.x, gy = f.c.y - f.a.y, gz = f.c.z - f.a.z;
            const double dx = wx - f.a.x, dy = wy - f.a.y;
            const double det = ex * gy - ey * gx;
            if (std::abs(det) < 1e-12) continue;
            const double u = (dx * gy - dy * gx) / det, v = (ex * dy - ey * dx) / det;
            if (u < -1e-7 || v < -1e-7 || u + v > 1.0000001) continue;
            closest = std::max(closest, f.a.z + u * ez + v * gz);
        }
        if (!std::isfinite(closest)) return std::nullopt;
        return closest;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// 1. Layered Straps & Open-Centered Hardware Buckles
// ---------------------------------------------------------------------------
nlohmann::json applyLayeredStraps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyLayeredStraps requires a non-empty spec");
    Editor ed(inputGlb);
    auto& g = ed.json;
    const ReviewImage sheet = loadReviewImage(resolveSheetPath(views, baseDir, spec));

    const J strapsJson = spec.value("straps", J::array());
    const J bucklesJson = spec.value("buckles", J::array());
    if (strapsJson.empty() && bucklesJson.empty())
        throw std::invalid_argument("layered_straps needs at least one strap or buckle");

    // 1a. Determine leather donor crop box (explicit or auto-bounded from straps) and inpaint any hardware rings over it.
    std::array<int, 4> cropBox = {0, 0, sheet.width, sheet.height};
    if (spec.contains("leather_crop_px") && spec.at("leather_crop_px").size() == 4) {
        for (size_t k = 0; k < 4; ++k) cropBox[k] = spec.at("leather_crop_px")[k].get<int>();
    } else if (!strapsJson.empty()) {
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
        for (const auto& st : strapsJson) {
            for (const auto& rail : st.at("rails")) {
                for (size_t side = 0; side < 2; ++side) {
                    const double rx = rail[side][0].get<double>(), ry = rail[side][1].get<double>();
                    x0 = std::min(x0, rx);
                    x1 = std::max(x1, rx);
                    y0 = std::min(y0, ry);
                    y1 = std::max(y1, ry);
                }
            }
        }
        cropBox = {std::max(0, int(std::floor(x0)) - 24), std::max(0, int(std::floor(y0)) - 20),
                   std::min(sheet.width, int(std::ceil(x1)) + 24), std::min(sheet.height, int(std::ceil(y1)) + 20)};
    }
    const int cw = std::max(4, cropBox[2] - cropBox[0]);
    const int ch = std::max(4, cropBox[3] - cropBox[1]);
    std::vector<uint8_t> leatherRgb(size_t(cw) * size_t(ch) * 3);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint8_t* src = &sheet.rgba[(size_t(cropBox[1] + y) * size_t(sheet.width) + size_t(cropBox[0] + x)) * 4];
            uint8_t* dst = &leatherRgb[(size_t(y) * size_t(cw) + size_t(x)) * 3];
            dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
        }

    // Inpaint hardware rings overlapping the leather donor crop so straps carry continuous hide underneath buckles.
    for (const auto& bk : bucklesJson) {
        const double cx = bk.at("center_px")[0].get<double>(), cy = bk.at("center_px")[1].get<double>();
        if (cx < cropBox[0] - 32 || cx > cropBox[2] + 32 || cy < cropBox[1] - 32 || cy > cropBox[3] + 32) continue;
        const double ax = bk.at("axis")[0].get<double>(), ay = bk.at("axis")[1].get<double>();
        const double hu = bk.at("half_u_px").get<double>(), hv = bk.at("half_v_px").get<double>();
        const double margin = bk.value("inpaint_margin_px", std::abs(ay) > 0.1 ? 2.65 : 4.0);
        const bool angled = std::abs(ay) > 0.1;
        double donorOffset = bk.value("inpaint_donor_offset_px", 68.0);
        if (!bk.contains("inpaint_donor_offset_px") && angled) {
            auto inAnyStrap = [&](double px, double py) {
                for (const auto& st : strapsJson) {
                    const auto& rails = st.at("rails");
                    for (size_t ri = 0; ri + 1 < rails.size(); ++ri) {
                        const double mx = 0.25 * (rails[ri][0][0].get<double>() + rails[ri][1][0].get<double>() +
                                                  rails[ri + 1][0][0].get<double>() + rails[ri + 1][1][0].get<double>());
                        const double my = 0.25 * (rails[ri][0][1].get<double>() + rails[ri][1][1].get<double>() +
                                                  rails[ri + 1][0][1].get<double>() + rails[ri + 1][1][1].get<double>());
                        const double hw = 0.5 * std::hypot(rails[ri][1][0].get<double>() - rails[ri][0][0].get<double>(),
                                                           rails[ri][1][1].get<double>() - rails[ri][0][1].get<double>());
                        const double segLen = std::hypot(rails[ri + 1][0][0].get<double>() - rails[ri][0][0].get<double>(),
                                                         rails[ri + 1][0][1].get<double>() - rails[ri][0][1].get<double>());
                        if (std::hypot(px - mx, py - my) <= std::max(hw * 0.85, 0.55 * segLen)) return true;
                    }
                }
                return false;
            };
            double bestScore = -1e9;
            for (double mag : {2.0 * hu + 18.0, 2.0 * hu + 34.0, 2.0 * hu + 52.0, 68.0}) {
                for (double sgn : {1.0, -1.0}) {
                    const double cand = sgn * mag;
                    const double tx = cx + ax * cand, ty = cy + ay * cand;
                    if (tx < cropBox[0] + 6 || tx >= cropBox[2] - 6 || ty < cropBox[1] + 6 || ty >= cropBox[3] - 6) continue;
                    double minBuckleDist = 1e9;
                    for (const auto& ob : bucklesJson) {
                        const double oxb = ob.at("center_px")[0].get<double>(), oyb = ob.at("center_px")[1].get<double>();
                        const double ohu = ob.at("half_u_px").get<double>() + 6.0;
                        minBuckleDist = std::min(minBuckleDist, std::hypot(tx - oxb, ty - oyb) - ohu);
                    }
                    if (minBuckleDist < 6.0) continue;
                    const double score = (inAnyStrap(tx, ty) ? 100.0 : 0.0) + std::min(minBuckleDist, 40.0) - 0.15 * mag;
                    if (score > bestScore) {
                        bestScore = score;
                        donorOffset = cand;
                    }
                }
            }
        }

        std::vector<uint8_t> mask(size_t(cw) * size_t(ch), 0);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                const double sx = cropBox[0] + x, sy = cropBox[1] + y;
                const double du = (sx - cx) * ax + (sy - cy) * ay;
                const double dv = (sx - cx) * (-ay) + (sy - cy) * ax;
                bool isRing = (std::abs(du) < hu + margin) && (std::abs(dv) < hv + margin) &&
                              ((std::abs(du) > hu - margin) || (std::abs(dv) > hv - margin));
                bool isPin = angled ? ((std::abs(dv) < 2.5) && (std::abs(du) > hu - 5.5) && (std::abs(du) < hu + 4.0))
                                    : ((std::abs(dv) < 2.6) && (std::abs(du) > hu - 8.0) && (std::abs(du) < hu + 3.0));
                if (angled) {
                    const uint8_t* p = &leatherRgb[(size_t(y) * size_t(cw) + size_t(x)) * 3];
                    const bool gold = (int(p[0]) - int(p[2]) > 28) && (int(p[1]) - int(p[2]) > 13) &&
                                      (std::abs(du) < hu + 3.5) && (std::abs(dv) < hv + 3.0) &&
                                      ((std::abs(du) > hu - 5.0) || (std::abs(dv) > hv - 3.0));
                    if (gold) isRing = true;
                    isRing = isRing && ((std::abs(du) > hu - 2.5) || (std::abs(dv) > hv - 2.2));
                }
                if (isRing || isPin) mask[size_t(y) * size_t(cw) + size_t(x)] = 1;
            }
        // 1-pixel binary dilation on angled gold perimeter + soft feather
        std::vector<float> maskF(mask.size(), 0.f);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                uint8_t on = mask[size_t(y) * size_t(cw) + size_t(x)];
                if (!on && angled) {
                    for (int dy = -1; dy <= 1 && !on; ++dy)
                        for (int dx = -1; dx <= 1 && !on; ++dx)
                            if (x + dx >= 0 && x + dx < cw && y + dy >= 0 && y + dy < ch)
                                on = mask[size_t(y + dy) * size_t(cw) + size_t(x + dx)];
                }
                maskF[size_t(y) * size_t(cw) + size_t(x)] = float(on);
            }
        const auto weight = blurFloatGrid(maskF, cw, ch, 0.5);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                const float w = weight[size_t(y) * size_t(cw) + size_t(x)];
                if (w <= 1e-3f) continue;
                const double sx = cropBox[0] + x, sy = cropBox[1] + y;
                const double du = (sx - cx) * ax + (sy - cy) * ay;
                const double dv = (sx - cx) * (-ay) + (sy - cy) * ax;
                double donorX = sx, donorY = sy;
                if (angled) {
                    donorX = sx + ax * donorOffset;
                    donorY = sy + ay * donorOffset;
                } else {
                    const double m = std::fmod(du + 4.0, 12.0);
                    donorX = cx + (m < 0 ? m + 12.0 : m) - 6.0;
                    donorY = cy + std::clamp(dv, -11.5, 11.5);
                }
                const auto rgb = sampleBilinearRGB(sheet, donorX, donorY);
                uint8_t* dst = &leatherRgb[(size_t(y) * size_t(cw) + size_t(x)) * 3];
                for (size_t c = 0; c < 3; ++c)
                    dst[c] = uint8_t(std::clamp(std::lround(w * rgb[c] + (1.f - w) * double(dst[c])), 0L, 255L));
            }
    }

    int leatherMat = -1;
    if (!strapsJson.empty()) {
        const int leatherTex = addPngTexture(ed, "Sheet strap leather", cw, ch, 3, leatherRgb);
        leatherMat = int(g["materials"].size());
        g["materials"].push_back(
            {{"name", "Reference strap leather"},
             {"pbrMetallicRoughness",
              {{"baseColorTexture", {{"index", leatherTex}}},
               {"metallicFactor", 0.0},
               {"roughnessFactor", spec.value("leather_roughness", 0.66)}}}});
    }

    // 1b. Synthesize hardware patina atlas from the observed buckle rings in the sheet.
    int hardwareMat = -1;
    const int numBuckles = int(bucklesJson.size());
    const int atlasCols = std::max(1, int(std::ceil(std::sqrt(double(std::max(1, numBuckles))))));
    const int atlasRows = std::max(1, (numBuckles + atlasCols - 1) / atlasCols);
    const int atlasW = atlasCols * 64, atlasH = atlasRows * 64;
    if (!bucklesJson.empty()) {
        std::vector<uint8_t> atlasRgb(size_t(atlasW) * size_t(atlasH) * 3, 128);
        for (int bIdx = 0; bIdx < numBuckles; ++bIdx) {
            const auto& bk = bucklesJson[size_t(bIdx)];
            const int cx = int(std::lround(bk.at("center_px")[0].get<double>()));
            const int cy = int(std::lround(bk.at("center_px")[1].get<double>()));
            const double ax = bk.at("axis")[0].get<double>(), ay = bk.at("axis")[1].get<double>();
            const double hu = bk.at("half_u_px").get<double>(), hv = bk.at("half_v_px").get<double>();

            std::vector<std::array<double, 3>> tile(64 * 64);
            std::vector<std::pair<int, int>> metalCoords;
            for (int ty = 0; ty < 64; ++ty)
                for (int tx = 0; tx < 64; ++tx) {
                    const int sx = std::clamp(cx - 32 + tx, 0, sheet.width - 1);
                    const int sy = std::clamp(cy - 32 + ty, 0, sheet.height - 1);
                    const uint8_t* p = &sheet.rgba[(size_t(sy) * size_t(sheet.width) + size_t(sx)) * 4];
                    tile[size_t(ty * 64 + tx)] = {double(p[0]), double(p[1]), double(p[2])};
                    const double dx = tx - 32.0, dy = ty - 32.0;
                    const double u = dx * ax + dy * ay, v = -dx * ay + dy * ax;
                    const bool within = (std::abs(u) < hu + 3.3) && (std::abs(v) < hv + 3.3) &&
                                        ((std::abs(u) > hu - 5.5) || (std::abs(v) > hv - 4.5));
                    const bool warmMetal = (int(p[0]) - int(p[2]) > 29) && (int(p[1]) - int(p[2]) > 17) && (p[0] > 61);
                    if (within && warmMetal) metalCoords.emplace_back(tx, ty);
                }
            if (metalCoords.empty()) {
                for (int ty = 0; ty < 64; ++ty)
                    for (int tx = 0; tx < 64; ++tx) {
                        const double dx = tx - 32.0, dy = ty - 32.0;
                        const double u = dx * ax + dy * ay, v = -dx * ay + dy * ax;
                        if ((std::abs(u) < hu + 1.5) && (std::abs(v) < hv + 1.5) &&
                            ((std::abs(u) > hu - 2.5) || (std::abs(v) > hv - 2.5)))
                            metalCoords.emplace_back(tx, ty);
                    }
            }
            if (metalCoords.empty()) metalCoords.emplace_back(32, 32);

            std::vector<std::array<double, 3>> recovered(64 * 64);
            std::vector<float> luma(64 * 64);
            for (int ty = 0; ty < 64; ++ty)
                for (int tx = 0; tx < 64; ++tx) {
                    int bestD2 = 1000000;
                    std::pair<int, int> best = metalCoords.front();
                    for (const auto& mc : metalCoords) {
                        const int d2 = (tx - mc.first) * (tx - mc.first) + (ty - mc.second) * (ty - mc.second);
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            best = mc;
                            if (d2 == 0) break;
                        }
                    }
                    const auto c = tile[size_t(best.second * 64 + best.first)];
                    recovered[size_t(ty * 64 + tx)] = c;
                    luma[size_t(ty * 64 + tx)] = float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
                }
            const auto broad = blurFloatGrid(luma, 64, 64, 5.0);
            const int xoff = (bIdx % atlasCols) * 64, yoff = (bIdx / atlasCols) * 64;
            for (int ty = 0; ty < 64; ++ty)
                for (int tx = 0; tx < 64; ++tx) {
                    const size_t k = size_t(ty * 64 + tx);
                    const double yv = luma[k], bv = std::max(1.0, double(broad[k]));
                    const double local = yv / bv;
                    const double target = std::clamp(125.0 + 0.62 * (bv - 125.0) + 61.0 * (local - 1.0), 66.0, 194.0);
                    const double scale = target / std::max(1.0, yv);
                    uint8_t* dst = &atlasRgb[(size_t(yoff + ty) * size_t(atlasW) + size_t(xoff + tx)) * 3];
                    for (size_t c = 0; c < 3; ++c)
                        dst[c] = uint8_t(std::clamp(std::lround(recovered[k][c] * scale), 0L, 255L));
                }
        }
        const int brassTex = addPngTexture(ed, "Sheet hardware patina", atlasW, atlasH, 3, atlasRgb);
        hardwareMat = int(g["materials"].size());
        g["materials"].push_back(
            {{"name", "Reference hardware alloy"},
             {"pbrMetallicRoughness",
              {{"baseColorTexture", {{"index", brassTex}}},
               {"roughnessFactor", spec.value("hardware_roughness", 0.43)},
               {"metallicFactor", spec.value("hardware_metallic", 0.70)}}}});
    }

    auto cross3 = [](Vec3 a, Vec3 b) -> Vec3 {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };

    struct BuiltMesh {
        std::vector<Vec3> points;
        std::vector<float> uv, color;
        std::vector<uint32_t> index;

        void quad(int a, int b, int c, int d) {
            index.insert(index.end(), {uint32_t(a), uint32_t(b), uint32_t(c), uint32_t(a), uint32_t(c), uint32_t(d)});
        }
        int addLeatherVertex(Vec3 p, double sx, double sy, const std::array<int, 4>& box, int w, int h) {
            const int id = int(points.size());
            points.push_back(p);
            uv.push_back(float((sx - box[0]) / double(w)));
            uv.push_back(float((sy - box[1]) / double(h)));
            return id;
        }
        int addHardwareVertex(Vec3 p, double sx, double sy, double cx, double cy, int tileIdx, int cols, int aw, int ah) {
            const int id = int(points.size());
            points.push_back(p);
            const double u = (sx - cx + 32.0 + 64.0 * (tileIdx % cols)) / double(aw);
            const double v = (sy - cy + 32.0 + 64.0 * (tileIdx / cols)) / double(ah);
            uv.push_back(float(u));
            uv.push_back(float(v));
            const double k = 0.90 + 0.08 * std::sin(sx * 0.71 + sy * 0.33) * std::cos(sy * 0.59) +
                             0.035 * std::sin(sx * 2.32 + sy * 1.17);
            color.insert(color.end(), {float(k), float(k), float(k)});
            return id;
        }
        void commit(Editor& editor, const std::string& name, int matId, const J& extras, const std::string& rigidJoint) {
            double vol = 0.0;
            for (size_t k = 0; k + 2 < index.size(); k += 3) {
                const Vec3 a = points[index[k]], b = points[index[k + 1]], c = points[index[k + 2]];
                const Vec3 h = {b.y * c.z - b.z * c.y, b.z * c.x - b.x * c.z, b.x * c.y - b.y * c.x};
                vol += a.x * h.x + a.y * h.y + a.z * h.z;
            }
            if (vol < 0.0)
                for (size_t k = 0; k + 2 < index.size(); k += 3) std::swap(index[k + 1], index[k + 2]);
            std::vector<Vec3> normals(points.size(), {0, 0, 0});
            for (size_t k = 0; k + 2 < index.size(); k += 3) {
                const Vec3 a = points[index[k]], b = points[index[k + 1]], c = points[index[k + 2]];
                const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
                const Vec3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
                for (size_t j = 0; j < 3; ++j) {
                    Vec3& vn = normals[index[k + j]];
                    vn.x += n.x, vn.y += n.y, vn.z += n.z;
                }
            }
            std::vector<float> pos, norm;
            pos.reserve(points.size() * 3);
            norm.reserve(points.size() * 3);
            for (size_t i = 0; i < points.size(); ++i) {
                const Vec3 p = points[i], n = normals[i];
                const double m = std::max(1e-12, std::hypot(n.x, std::hypot(n.y, n.z)));
                pos.insert(pos.end(), {float(p.x), float(p.y), float(p.z)});
                norm.insert(norm.end(), {float(n.x / m), float(n.y / m), float(n.z / m)});
            }
            auto& root = editor.json;
            J attr = {{"POSITION", editor.addFloats(pos, "VEC3", 34962, true)},
                      {"NORMAL", editor.addFloats(norm, "VEC3", 34962)},
                      {"TEXCOORD_0", editor.addFloats(uv, "VEC2", 34962)}};
            if (!color.empty()) attr["COLOR_0"] = editor.addFloats(color, "VEC3", 34962);

            int skinIdx = -1;
            if (root.contains("skins") && !root["skins"].empty() && !rigidJoint.empty()) {
                skinIdx = 0;
                const int jointIdx = findSkinJointIndex(root, 0, rigidJoint);
                if (jointIdx >= 0) {
                    Stream js;
                    js.type = "VEC4";
                    js.components = 4;
                    js.componentType = 5121;
                    js.count = points.size();
                    js.values.assign(points.size() * 4, 0.0);
                    std::vector<float> ws(points.size() * 4, 0.f);
                    for (size_t i = 0; i < points.size(); ++i) {
                        js.values[i * 4] = double(jointIdx);
                        ws[i * 4] = 1.f;
                    }
                    attr["JOINTS_0"] = editor.add(js, 34962);
                    attr["WEIGHTS_0"] = editor.addFloats(ws, "VEC4", 34962);
                }
            }
            J prim = {{"attributes", attr}, {"indices", editor.addIndices(index, points.size())}, {"material", matId}};
            const int mId = int(root["meshes"].size()), nId = int(root["nodes"].size());
            root["meshes"].push_back({{"name", name}, {"primitives", J::array({prim})}});
            J node = {{"name", name}, {"mesh", mId}, {"extras", extras}};
            if (skinIdx >= 0) node["skin"] = skinIdx;
            root["nodes"].push_back(std::move(node));
            root["scenes"][root.value("scene", 0)]["nodes"].push_back(nId);
        }
    };
    (void)cross3;

    J createdStraps = J::array(), createdBuckles = J::array();

    // 1c. Build each closed leather strap.
    const std::vector<std::array<double, 2>> strapSection = {
        {0, .04}, {.016, .70}, {.044, .93}, {.12, .98}, {.35, 1.}, {.62, 1.}, {.88, .99},
        {.956, .93}, {.984, .72}, {1., .09}, {.98, -.28}, {.5, -.32}, {.02, -.28}};

    std::map<std::string, std::pair<std::vector<Vec3>, std::vector<uint32_t>>> inMemoryStraps;
    for (const auto& st : strapsJson) {
        const std::string name = st.at("name").get<std::string>();
        const std::string viewName = st.value("view", std::string("front"));
        const OrthoSheetView view = lookupOrthoView(views, baseDir, viewName, st);
        const std::vector<std::string> stSupports = st.contains("supports")
                                                        ? st.at("supports").get<std::vector<std::string>>()
                                                        : std::vector<std::string>{st.value("support", std::string("body"))};
        const SupportRayField support(ed, stSupports);
        const double thickM = st.value("thickness_mm", 4.5) * 0.001;
        const bool torsoStrap = st.value("torso_strap", false);
        const std::string rigidJoint = st.value("rigid_joint", std::string());

        bool hasRoll = st.contains("tongue_roll") && st.at("tongue_roll").is_object();
        double rollCx = 0, rollCy = 0, rollAx = -0.594, rollAy = 0.8045, rollHu = 11.3, rollHv = 14.3, rollRiseM = 0.0033;
        if (hasRoll) {
            const auto& tr = st.at("tongue_roll");
            rollCx = tr.at("center_px")[0].get<double>();
            rollCy = tr.at("center_px")[1].get<double>();
            rollAx = tr.at("axis")[0].get<double>();
            rollAy = tr.at("axis")[1].get<double>();
            rollHu = tr.value("half_u_px", 11.3);
            rollHv = tr.value("half_v_px", 14.3);
            rollRiseM = tr.value("rise_mm", 3.3) * 0.001;
        }

        struct RailPair {
            double lx, ly, rx, ry;
        };
        std::vector<RailPair> trace;
        for (const auto& r : st.at("rails")) {
            trace.push_back({r[0][0].get<double>(), r[0][1].get<double>(), r[1][0].get<double>(), r[1][1].get<double>()});
        }
        if (trace.size() < 2) throw std::invalid_argument("Strap " + name + " needs >= 2 rail stations");

        BuiltMesh m;
        const int N = int(strapSection.size());
        int rows = 0;
        for (size_t pair = 1; pair < trace.size(); ++pair) {
            const auto a = trace[pair - 1], b = trace[pair];
            const int steps = std::max(1, int(std::ceil(std::hypot(b.lx - a.lx, b.ly - a.ly) / 3.0)));
            for (int j = (pair == 1 ? 0 : 1); j <= steps; ++j) {
                const double f = double(j) / steps;
                const double t = (double(pair - 1) + f) / double(trace.size() - 1);
                const double lift = smooth01(t / 0.08) * smooth01((1.0 - t) / 0.08);
                const double lx = std::lerp(a.lx, b.lx, f), ly = std::lerp(a.ly, b.ly, f);
                const double rx = std::lerp(a.rx, b.rx, f), ry = std::lerp(a.ry, b.ry, f);
                for (const auto& [sv, sh] : strapSection) {
                    const double px = std::lerp(lx, rx, sv), py = std::lerp(ly, ry, sv);
                    const double baseline = support.depth(view, px, py);
                    double rise = (sh * thickM + 0.0005) * lift - 0.001 * (1.0 - lift);
                    if (hasRoll && sh > 0.0) {
                        const double u = rollAx * (px - rollCx) + rollAy * (py - rollCy);
                        const double v = -rollAy * (px - rollCx) + rollAx * (py - rollCy);
                        const double roll = std::max(0.0, 1.0 - (u * u) / (rollHu * rollHu));
                        rise += rollRiseM * roll * roll * smooth01((rollHv - std::abs(v)) / 3.0) * sh;
                    }
                    m.addLeatherVertex(view.point(px, py, baseline + rise), px, py, cropBox, cw, ch);
                }
                if (rows > 0)
                    for (int k = 0; k < N; ++k) {
                        const int hi = rows * N, lo = hi - N, l = (k + 1) % N;
                        m.quad(lo + k, hi + k, hi + l, lo + l);
                    }
                ++rows;
            }
        }
        for (int k = 1; k + 1 < N; ++k) {
            m.index.insert(m.index.end(), {0u, uint32_t(k), uint32_t(k + 1), uint32_t((rows - 1) * N),
                                           uint32_t((rows - 1) * N + k + 1), uint32_t((rows - 1) * N + k)});
        }
        J extras = {{"authored_from", "layered_straps"}};
        if (torsoStrap) {
            extras["forge_torso_strap"] = true;
            extras["forge_support_follow"] = 1.0;
        } else {
            extras["forge_kind"] = "prop";
        }
        inMemoryStraps[name] = {m.points, m.index};
        m.commit(ed, name, leatherMat, extras, rigidJoint);
        createdStraps.push_back({{"name", name}, {"triangles", m.index.size() / 3}, {"torso_strap", torsoStrap}});
    }

    // 1d. Build each open-centered rounded-rectangle buckle frame + prongs.
    for (int bIdx = 0; bIdx < numBuckles; ++bIdx) {
        const auto& bk = bucklesJson[size_t(bIdx)];
        const std::string name = bk.at("name").get<std::string>();
        const std::string viewName = bk.value("view", std::string("front"));
        const OrthoSheetView view = lookupOrthoView(views, baseDir, viewName, bk);
        const std::vector<std::string> bkSupports = bk.contains("supports")
                                                        ? bk.at("supports").get<std::vector<std::string>>()
                                                        : std::vector<std::string>{bk.value("support", std::string("body"))};
        std::vector<std::string> existingSupports;
        for (const std::string& sn : bkSupports) {
            if (!inMemoryStraps.count(sn)) existingSupports.push_back(sn);
        }
        SupportRayField support(ed, existingSupports);
        for (const std::string& sn : bkSupports) {
            auto itMem = inMemoryStraps.find(sn);
            if (itMem != inMemoryStraps.end()) support.addTriangles(itMem->second.first, itMem->second.second);
        }
        const double cx = bk.at("center_px")[0].get<double>(), cy = bk.at("center_px")[1].get<double>();
        const double ax = bk.at("axis")[0].get<double>(), ay = bk.at("axis")[1].get<double>();
        const double hu = bk.at("half_u_px").get<double>(), hv = bk.at("half_v_px").get<double>();
        const double corner = bk.value("corner_px", 2.0);
        const double halfwidth = bk.value("bar_half_px", 1.5);
        const double halfdepth = bk.contains("half_depth_m") ? bk.at("half_depth_m").get<double>() : bk.value("half_depth_mm", 2.5) * 0.001;
        const double seat = bk.contains("seat_m") ? bk.at("seat_m").get<double>() : bk.value("seat_mm", 5.0) * 0.001;
        const int visibility = bk.value("visibility", 0);
        const int prongs = bk.value("prongs", 0);
        const std::string rigidJoint = bk.value("rigid_joint", std::string());

        auto atUV = [&](double u, double v) -> std::array<double, 2> {
            return {cx + u * ax - v * ay, cy + u * ay + v * ax};
        };
        auto railHeight = [&](double u, double v) -> double {
            if (visibility == 1) {
                const double reveal = smooth01((std::abs(v) - hv * 0.63) / (hv * 0.29));
                return std::lerp(-0.0055, seat, reveal);
            }
            if (visibility == 2) {
                const double shown = smooth01((u + hu * 0.55) / (hu * 0.65));
                return std::lerp(-0.004, seat, std::max(shown, smooth01((std::abs(v) - hv * 0.75) / (hv * 0.2))));
            }
            return seat;
        };

        struct Sample {
            double px, py, ox, oy;
        };
        std::vector<Sample> path;
        for (int c = 0; c < 4; ++c) {
            const double theta0 = c * std::numbers::pi / 2.0;
            const double cu = (c == 0 || c == 3 ? 1.0 : -1.0) * (hu - corner);
            const double cv = (c < 2 ? 1.0 : -1.0) * (hv - corner);
            for (int j = 0; j <= 5; ++j) {
                const double theta = theta0 + j * std::numbers::pi / 10.0;
                const double nx = std::cos(theta), ny = std::sin(theta);
                path.push_back({cu + corner * nx, cv + corner * ny, nx, ny});
            }
            const auto tail = path.back();
            const int nxt = (c + 1) % 4;
            const double nx = (nxt == 0 || nxt == 3 ? 1.0 : -1.0) * (hu - corner) + tail.ox * corner;
            const double ny = (nxt < 2 ? 1.0 : -1.0) * (hv - corner) + tail.oy * corner;
            const int steps = std::max(1, int(std::ceil(std::hypot(nx - tail.px, ny - tail.py) / 2.5)));
            for (int j = 1; j < steps; ++j) {
                const double q = double(j) / steps;
                path.push_back({std::lerp(tail.px, nx, q), std::lerp(tail.py, ny, q), tail.ox, tail.oy});
            }
        }
        auto smoothDepth = [&](double u, double v) {
            auto d = [&](double a, double b) {
                const auto pt = atUV(a, b);
                return support.depth(view, pt[0], pt[1]);
            };
            return (4.0 * d(u, v) + d(u - 2.0, v) + d(u + 2.0, v) + d(u, v - 2.0) + d(u, v + 2.0)) / 8.0;
        };

        BuiltMesh m;
        constexpr int around = 10;
        for (const auto& s : path) {
            double base = smoothDepth(s.px, s.py);
            if (visibility == 0) {
                for (double shift : {-0.94, 0.94}) {
                    const auto pt = atUV(s.px + shift * s.ox * halfwidth, s.py + shift * s.oy * halfwidth);
                    base = std::max(base, support.depth(view, pt[0], pt[1]) - 0.001);
                }
            }
            const double z = base + railHeight(s.px, s.py);
            for (int j = 0; j < around; ++j) {
                const double a = 2.0 * std::numbers::pi * j / around;
                const double co = std::cos(a), si = std::sin(a);
                const double cc = std::copysign(std::pow(std::abs(co), 0.68), co);
                const double hh = std::copysign(std::pow(std::abs(si), 0.70), si);
                const auto pt = atUV(s.px + s.ox * halfwidth * cc, s.py + s.oy * halfwidth * cc);
                m.addHardwareVertex(view.point(pt[0], pt[1], z + hh * halfdepth), pt[0], pt[1], cx, cy, bIdx, atlasCols, atlasW, atlasH);
            }
        }
        for (int i = 0; i < int(path.size()); ++i)
            for (int j = 0; j < around; ++j) {
                const int k = (i + 1) % int(path.size()), l = (j + 1) % around;
                m.quad(i * around + j, k * around + j, k * around + l, i * around + l);
            }
        for (int i = 0; i < prongs; ++i) {
            const size_t pinStart = m.index.size();
            const double side = (i == 0 ? 1.0 : -1.0);
            const double r = halfwidth * (visibility == 2 ? 1.28 : 0.76);
            const double u = side * hu;
            constexpr int bands = 9;
            const int first = int(m.points.size());
            auto addPinPt = [&](double a, double orient) {
                const double axis = (visibility == 2 ? 0.65 : 0.54) * r + (visibility == 2 ? 2.6 : 2.2) * r * std::cos(a);
                const double su = u - side * axis;
                const double tv = r * 0.74 * std::sin(a) * std::cos(orient);
                const auto pt = atUV(su, tv);
                const double z = smoothDepth(u, 0.0) + seat + 0.62 * halfdepth + 0.76 * halfdepth * std::sin(a) * std::sin(orient);
                m.addHardwareVertex(view.point(pt[0], pt[1], z), pt[0], pt[1], cx, cy, bIdx, atlasCols, atlasW, atlasH);
            };
            addPinPt(0.0, 0.0);
            for (int j = 1; j < bands; ++j)
                for (int k = 0; k < around; ++k) addPinPt(j * std::numbers::pi / bands, k * 2.0 * std::numbers::pi / around);
            addPinPt(std::numbers::pi, 0.0);
            for (int k = 0; k < around; ++k) {
                const int l = (k + 1) % around;
                m.index.insert(m.index.end(), {uint32_t(first), uint32_t(first + 1 + k), uint32_t(first + 1 + l)});
            }
            for (int j = 1; j < bands - 1; ++j)
                for (int k = 0; k < around; ++k) {
                    const int a = first + 1 + (j - 1) * around, l = (k + 1) % around;
                    m.quad(a + l, a + k, a + around + k, a + around + l);
                }
            const int last = int(m.points.size()) - 1;
            for (int k = 0; k < around; ++k) {
                const int l = (k + 1) % around;
                m.index.insert(m.index.end(), {uint32_t(last), uint32_t(last - around + l), uint32_t(last - around + k)});
            }
            if (side > 0.0)
                for (size_t k = pinStart; k + 2 < m.index.size(); k += 3) std::swap(m.index[k + 1], m.index[k + 2]);
        }
        m.commit(ed, name, hardwareMat, {{"forge_kind", "prop"}, {"authored_from", "buckles"}}, rigidJoint);
        createdBuckles.push_back({{"name", name}, {"triangles", m.index.size() / 3}, {"prongs", prongs}, {"visibility", visibility}});
    }

    ed.write(outputGlb);
    return {{"schema", "forge.layered-straps/1"}, {"ok", true}, {"straps", createdStraps}, {"buckles", createdBuckles}};
}

// ---------------------------------------------------------------------------
// 2. Pouch Flaps / Rolled Leather Closures
// ---------------------------------------------------------------------------
nlohmann::json applyPouchFlaps(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                               const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyPouchFlaps requires a non-empty spec");
    Editor ed(inputGlb);
    auto& g = ed.json;
    const std::string sheetPath = resolveSheetPath(views, baseDir, spec);
    const ReviewImage sheetImg = loadReviewImage(sheetPath);
    std::ifstream pngFile(sheetPath, std::ios::binary);
    std::vector<uint8_t> pngBytes((std::istreambuf_iterator<char>(pngFile)), std::istreambuf_iterator<char>());
    if (pngBytes.empty()) throw std::runtime_error("Cannot read sheet PNG for pouch_flaps");

    if (!g.contains("images")) g["images"] = J::array();
    if (!g.contains("textures")) g["textures"] = J::array();
    const int imageId = int(g["images"].size());
    const int textureId = int(g["textures"].size());
    const int matId = int(g["materials"].size());
    g["images"].push_back({{"name", "Closure reference"}});
    ed.replaceImage(size_t(imageId), std::move(pngBytes), "image/png");
    g["textures"].push_back({{"source", imageId}});
    g["materials"].push_back(
        {{"name", "Folded leather"},
         {"pbrMetallicRoughness",
          {{"baseColorTexture", {{"index", textureId}}},
           {"metallicFactor", 0.0},
           {"roughnessFactor", spec.value("roughness", 0.67)}}},
         {"extensions", {{"KHR_materials_specular", {{"specularFactor", spec.value("specular_weight", 0.57)}}}}}});
    ensureSpecularExtension(g);

    const std::array<int, 2> res = spec.value("resolution", std::array<int, 2>{28, 18});
    const int nx = res[0], ny = res[1];
    if (nx < 2 || ny < 2 || nx > 128 || ny > 128) throw std::invalid_argument("Unsupported pouch_flaps resolution");
    const int stride = nx + 1, layer = stride * (ny + 1);
    const double freeLiftMm = spec.value("free_edge_lift_mm", 4.6);
    const double thickMm = spec.value("thickness_mm", 2.4);

    const J& partsList = spec.is_array() ? spec : spec.at("parts");
    J created = J::array();
    for (const auto& part : partsList) {
        const std::string name = part.at("name").get<std::string>();
        const std::string viewName = part.value("view", std::string("front"));
        const OrthoSheetView view = lookupOrthoView(views, baseDir, viewName, spec.contains("front_camera") ? spec.at("front_camera") : part);
        std::vector<std::string> supports = {part.at("owner").get<std::string>()};
        if (part.contains("co_support")) supports.push_back(part.at("co_support").get<std::string>());
        const SupportRayField support(ed, supports);

        const auto top = part.at("top").get<std::array<std::array<double, 2>, 2>>();
        const auto bottom = part.at("bottom").get<std::array<std::array<double, 2>, 2>>();
        const double roundPx = part.value("rounding_px", 0.0);
        const double partLiftMm = part.value("free_edge_lift_mm", freeLiftMm);
        const double partThickMm = part.value("thickness_mm", thickMm);
        const std::string jointName = part.value("joint", std::string());

        auto mix2 = [](std::array<double, 2> a, std::array<double, 2> b, double t) -> std::array<double, 2> {
            return {a[0] * (1.0 - t) + b[0] * t, a[1] * (1.0 - t) + b[1] * t};
        };

        std::vector<Vec3> pts;
        std::vector<float> uv;
        std::vector<uint32_t> tris;
        for (int face = 0; face < 2; ++face)
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    const double u = double(i) / nx, v = double(j) / ny;
                    auto end = mix2(bottom[0], bottom[1], u);
                    end[1] += roundPx * std::sqrt(std::max(0.0, 1.0 - std::pow(2.0 * u - 1.0, 2.0)));
                    const auto p = mix2(mix2(top[0], top[1], u), end, v);
                    const double zBase = support.depth(view, p[0], p[1]);
                    const double rise = v * v * (3.0 - 2.0 * v);
                    const double zOff = (-0.65 + rise * (partLiftMm + 0.65) - 0.8 * std::pow(2.0 * u - 1.0, 4.0) * v -
                                         face * partThickMm) *
                                        0.001;
                    pts.push_back(view.point(p[0], p[1], zBase + zOff));
                    uv.insert(uv.end(), {float((p[0] + 0.5) / sheetImg.width), float((p[1] + 0.5) / sheetImg.height)});
                }
        auto quad = [&](unsigned a, unsigned b, unsigned c, unsigned d) { tris.insert(tris.end(), {a, b, c, a, c, d}); };
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const unsigned k = unsigned(j * stride + i);
                quad(k, k + unsigned(stride), k + unsigned(stride) + 1, k + 1);
                quad(k + unsigned(layer), k + 1 + unsigned(layer), k + unsigned(stride) + 1 + unsigned(layer), k + unsigned(stride) + unsigned(layer));
            }
        for (int i = 0; i < nx; ++i) {
            const unsigned k = unsigned(ny * stride + i), ii = unsigned(i);
            quad(ii, ii + 1, ii + 1 + unsigned(layer), ii + unsigned(layer));
            quad(k, k + unsigned(layer), k + 1 + unsigned(layer), k + 1);
        }
        for (int j = 0; j < ny; ++j) {
            unsigned k = unsigned(j * stride);
            quad(k, k + unsigned(layer), k + unsigned(stride) + unsigned(layer), k + unsigned(stride));
            k += unsigned(nx);
            quad(k, k + unsigned(stride), k + unsigned(stride) + unsigned(layer), k + unsigned(layer));
        }

        // Ensure outward orientation when built in rear view (`sign < 0`)
        double vol = 0.0;
        for (size_t i = 0; i + 2 < tris.size(); i += 3) {
            const Vec3 a = pts[tris[i]], b = pts[tris[i + 1]], c = pts[tris[i + 2]];
            vol += a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x);
        }
        if (vol < 0.0)
            for (size_t i = 0; i + 2 < tris.size(); i += 3) std::swap(tris[i + 1], tris[i + 2]);

        std::vector<Vec3> normals(pts.size(), {0, 0, 0});
        for (size_t i = 0; i + 2 < tris.size(); i += 3) {
            const Vec3 a = pts[tris[i]], b = pts[tris[i + 1]], c = pts[tris[i + 2]];
            const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
            const Vec3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
            for (size_t cIdx = 0; cIdx < 3; ++cIdx) {
                auto& vn = normals[tris[i + cIdx]];
                vn.x += n.x, vn.y += n.y, vn.z += n.z;
            }
        }
        std::vector<float> pos, nor;
        for (size_t i = 0; i < pts.size(); ++i) {
            const double l = std::max(1e-12, std::hypot(normals[i].x, std::hypot(normals[i].y, normals[i].z)));
            pos.insert(pos.end(), {float(pts[i].x), float(pts[i].y), float(pts[i].z)});
            nor.insert(nor.end(), {float(normals[i].x / l), float(normals[i].y / l), float(normals[i].z / l)});
        }

        J attrs = {{"POSITION", ed.addFloats(pos, "VEC3", 34962, true)},
                   {"NORMAL", ed.addFloats(nor, "VEC3", 34962)},
                   {"TEXCOORD_0", ed.addFloats(uv, "VEC2", 34962)}};
        int skinIdx = -1;
        if (g.contains("skins") && !g["skins"].empty() && !jointName.empty()) {
            skinIdx = 0;
            const int jId = findSkinJointIndex(g, 0, jointName);
            if (jId >= 0) {
                Stream js;
                js.type = "VEC4";
                js.components = 4;
                js.componentType = 5121;
                js.count = pts.size();
                js.values.assign(pts.size() * 4, 0.0);
                std::vector<float> ws(pts.size() * 4, 0.f);
                for (size_t i = 0; i < pts.size(); ++i) {
                    js.values[i * 4] = double(jId);
                    ws[i * 4] = 1.f;
                }
                attrs["JOINTS_0"] = ed.add(js, 34962);
                attrs["WEIGHTS_0"] = ed.addFloats(ws, "VEC4", 34962);
            }
        }
        J prim = {{"material", matId}, {"indices", ed.addIndices(tris, pts.size())}, {"attributes", attrs}};
        const int meshId = int(g["meshes"].size()), nodeId = int(g["nodes"].size());
        g["meshes"].push_back({{"name", name}, {"primitives", J::array({prim})}});
        J node = {{"name", name}, {"mesh", meshId}, {"extras", {{"forge_kind", "prop"}, {"fold_support", part.at("owner")}}}};
        if (skinIdx >= 0) node["skin"] = skinIdx;
        g["nodes"].push_back(std::move(node));
        g["scenes"][g.value("scene", 0)]["nodes"].push_back(nodeId);
        created.push_back({{"name", name}, {"triangles", tris.size() / 3}, {"joint", jointName}});
    }

    ed.write(outputGlb);
    return {{"schema", "forge.pouch-flaps/1"}, {"ok", true}, {"flaps", created}};
}

// ---------------------------------------------------------------------------
// 3. Inclined Multi-View Carried Equipment & Retainer Loops
// ---------------------------------------------------------------------------
nlohmann::json applyCarriedAssemblies(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyCarriedAssemblies requires a non-empty spec");
    Editor ed(inputGlb);
    auto& g = ed.json;
    const ReviewImage sheet = loadReviewImage(resolveSheetPath(views, baseDir, spec));

    auto meshIdOf = [&](const std::string& name) -> int {
        for (size_t i = 0; i < g.at("meshes").size(); ++i)
            if (g["meshes"][i].value("name", std::string()) == name) return int(i);
        return -1;
    };

    const std::string bodyName = spec.value("body", std::string("body"));
    const int bodyMeshIdx = meshIdOf(bodyName);
    if (bodyMeshIdx < 0) throw std::invalid_argument("carried_assemblies: missing support mesh " + bodyName);

    std::array<double, 3> rearCam = {1074.32, 864.0, 471.348};
    if (spec.contains("rear_camera") && spec.at("rear_camera").size() == 3) {
        rearCam = spec.at("rear_camera").get<std::array<double, 3>>();
    } else {
        const OrthoSheetView rv = lookupOrthoView(views, baseDir, spec.value("view", std::string("rear")));
        rearCam = {rv.ox, rv.oy, rv.ppm};
    }

    struct AttachPart {
        std::string name;
        std::vector<Vec3> points;
        std::vector<uint32_t> faces;
        bool rigid{true};
    };
    struct ArtMesh {
        AttachPart part;
        std::vector<float> uv;
        std::vector<Vec3> normal;
    };

    auto loadAttachPart = [&](int mIdx) {
        AttachPart p{g.at("meshes").at(size_t(mIdx)).value("name", std::string()), {}, {}, true};
        for (const auto& prim : g["meshes"][size_t(mIdx)]["primitives"]) {
            const auto pos = ed.read(prim.at("attributes").at("POSITION"));
            const auto idx = ed.read(prim.at("indices"));
            const uint32_t base = uint32_t(p.points.size());
            for (size_t i = 0; i < pos.count; ++i) p.points.push_back({pos.at(i, 0), pos.at(i, 1), pos.at(i, 2)});
            for (double v : idx.values) p.faces.push_back(base + uint32_t(v));
        }
        return p;
    };

    auto orientAndNormals = [](ArtMesh& a) {
        auto& p = a.part;
        double volume = 0.0;
        for (size_t i = 0; i + 2 < p.faces.size(); i += 3) {
            const Vec3 u = p.points[p.faces[i]], v = p.points[p.faces[i + 1]], w = p.points[p.faces[i + 2]];
            volume += u.x * (v.y * w.z - v.z * w.y) + u.y * (v.z * w.x - v.x * w.z) + u.z * (v.x * w.y - v.y * w.x);
        }
        if (volume < 0.0)
            for (size_t i = 0; i + 2 < p.faces.size(); i += 3) std::swap(p.faces[i + 1], p.faces[i + 2]);
        a.normal.assign(p.points.size(), {0, 0, 0});
        for (size_t i = 0; i + 2 < p.faces.size(); i += 3) {
            const uint32_t j = p.faces[i], k = p.faces[i + 1], l = p.faces[i + 2];
            const Vec3 ab{p.points[k].x - p.points[j].x, p.points[k].y - p.points[j].y, p.points[k].z - p.points[j].z};
            const Vec3 ac{p.points[l].x - p.points[j].x, p.points[l].y - p.points[j].y, p.points[l].z - p.points[j].z};
            const Vec3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
            for (uint32_t vi : {j, k, l}) {
                a.normal[vi].x += n.x, a.normal[vi].y += n.y, a.normal[vi].z += n.z;
            }
        }
        for (auto& n : a.normal) {
            const double len = std::hypot(n.x, std::hypot(n.y, n.z));
            n = len > 1e-12 ? Vec3{n.x / len, n.y / len, n.z / len} : Vec3{0, 1, 0};
        }
    };

    auto interp1D = [](double x, const std::vector<double>& xs, const std::vector<double>& ys) -> double {
        if (xs.empty()) return 0.0;
        if (x <= xs.front()) return ys.front();
        if (x >= xs.back()) return ys.back();
        auto it = std::upper_bound(xs.begin(), xs.end(), x);
        const size_t hi = std::clamp<size_t>(size_t(it - xs.begin()), 1, xs.size() - 1);
        const double t = (x - xs[hi - 1]) / std::max(1e-9, xs[hi] - xs[hi - 1]);
        return ys[hi - 1] + t * (ys[hi] - ys[hi - 1]);
    };

    // Build unified item list (supports both generic `items` array AND legacy `scabbard`/`staff` keys).
    J itemsJson = J::array();
    if (spec.contains("items")) {
        itemsJson = spec.at("items");
    } else {
        if (spec.contains("scabbard") && spec.contains("case_rings")) {
            itemsJson.push_back(
                {{"name", spec.at("scabbard")},
                 {"rings", spec.at("case_rings")},
                 {"axis_rear_z_m", spec.at("axis_rear_z_m")},
                 {"kind", "bladed_sheath"},
                 {"fine_top_row_px", spec.value("fine_top_row_px", 220.0)},
                 {"grip_wrap", spec.value("grip_wrap", J({{"row_span_px", {156.0, 219.0}}, {"amp_mm", 1.1}, {"freq", 1.03}}))},
                 {"inpaint_spans_px", spec.value("case_inpaint_spans_px", J::array())},
                 {"metal_spans_px", spec.value("case_metal_spans_px", J::array())},
                 {"profile_blend", spec.value("case_profile_blend", J::object())}});
        }
        if (spec.contains("staff") && spec.contains("staff_rings")) {
            itemsJson.push_back(
                {{"name", spec.at("staff")},
                 {"rings", spec.at("staff_rings")},
                 {"axis_rear_z_m", spec.at("staff_axis_rear_z_m")},
                 {"kind", "cylindrical_wood"},
                 {"inpaint_spans_px", spec.value("staff_inpaint_spans_px", J::array())},
                 {"profile_blend", spec.value("staff_profile_blend", J::object())}});
        }
    }

    auto replaceOrAppend = [&](int targetMesh, int donorSourceMesh, const std::string& explicitJoint, const ArtMesh& art, int matId) {
        int bone = -1;
        Stream jTemplate;
        jTemplate.type = "VEC4";
        jTemplate.components = 4;
        jTemplate.componentType = 5121;
        bool hasSkin = g.contains("skins") && !g["skins"].empty();
        if (hasSkin) {
            if (!explicitJoint.empty()) bone = findSkinJointIndex(g, 0, explicitJoint);
            if (bone < 0 && donorSourceMesh >= 0) {
                const auto& src = g["meshes"][size_t(donorSourceMesh)]["primitives"][0];
                if (src["attributes"].contains("JOINTS_0") && src["attributes"].contains("WEIGHTS_0")) {
                    jTemplate = ed.read(src["attributes"]["JOINTS_0"]);
                    const auto w = ed.read(src["attributes"]["WEIGHTS_0"]);
                    for (size_t i = 0; i < w.count; ++i)
                        for (int k = 0; k < 4; ++k)
                            if (w.at(i, k) > 1e-6) bone = int(jTemplate.at(i, k));
                }
            }
            if (bone < 0) bone = findSkinJointIndex(g, 0, "Spine1");
        }
        std::vector<float> v, n, weights;
        for (size_t i = 0; i < art.part.points.size(); ++i) {
            const auto& q = art.part.points[i];
            const auto& nn = art.normal[i];
            v.insert(v.end(), {float(q.x), float(q.y), float(q.z)});
            n.insert(n.end(), {float(nn.x), float(nn.y), float(nn.z)});
            weights.insert(weights.end(), {1.f, 0.f, 0.f, 0.f});
        }
        J attrs = {{"POSITION", ed.addFloats(v, "VEC3", 34962, true)},
                   {"NORMAL", ed.addFloats(n, "VEC3", 34962)},
                   {"TEXCOORD_0", ed.addFloats(art.uv, "VEC2", 34962)}};
        if (hasSkin && bone >= 0) {
            jTemplate.count = art.part.points.size();
            jTemplate.values.assign(jTemplate.count * 4, 0.0);
            for (size_t i = 0; i < jTemplate.count; ++i) jTemplate.values[i * 4] = double(bone);
            attrs["JOINTS_0"] = ed.add(jTemplate, 34962);
            attrs["WEIGHTS_0"] = ed.addFloats(weights, "VEC4", 34962);
        }
        J prim = {{"attributes", attrs}, {"indices", ed.addIndices(art.part.faces, art.part.points.size())}, {"material", matId}};
        if (targetMesh >= 0) {
            g["meshes"][size_t(targetMesh)]["primitives"] = J::array({prim});
            return;
        }
        const int mId = int(g["meshes"].size()), nodeID = int(g["nodes"].size());
        J node = {{"name", art.part.name}, {"mesh", mId}, {"extras", {{"forge_kind", "prop"}}}};
        int originalNode = -1;
        if (donorSourceMesh >= 0) {
            for (size_t k = 0; k < g["nodes"].size(); ++k)
                if (g["nodes"][k].value("mesh", -1) == donorSourceMesh) {
                    node = g["nodes"][k];
                    node["name"] = art.part.name;
                    node["mesh"] = mId;
                    originalNode = int(k);
                    break;
                }
        } else if (hasSkin) {
            node["skin"] = 0;
        }
        g["meshes"].push_back({{"name", art.part.name}, {"primitives", J::array({prim})}});
        g["nodes"].push_back(node);
        bool linked = false;
        if (originalNode >= 0) {
            for (auto& p : g["nodes"])
                if (p.contains("children") && std::find(p["children"].begin(), p["children"].end(), originalNode) != p["children"].end()) {
                    p["children"].push_back(nodeID);
                    linked = true;
                    break;
                }
        }
        if (!linked) g["scenes"][g.value("scene", 0)]["nodes"].push_back(nodeID);
    };

    std::vector<AttachPart> assemblyParts = {loadAttachPart(bodyMeshIdx)};
    std::vector<std::string> carriedNames;
    J builtItems = J::array();
    int fallbackDonorMesh = -1;

    for (const auto& item : itemsJson) {
        const std::string name = item.at("name").get<std::string>();
        carriedNames.push_back(name);
        const int existingMesh = meshIdOf(name);
        if (existingMesh >= 0 && fallbackDonorMesh < 0) fallbackDonorMesh = existingMesh;
        const auto rows = item.at("rings").get<std::vector<std::array<double, 4>>>();
        const auto axis = item.at("axis_rear_z_m").get<std::array<double, 2>>();
        const std::string kind = item.value("kind", std::string("bladed_sheath"));
        const bool wooden = (kind == "cylindrical_wood" || kind == "cylinder");
        const double fineTopRow = item.value("fine_top_row_px", rows.front()[0] + 0.24 * (rows.back()[0] - rows.front()[0]));

        constexpr int sides = 48;
        std::vector<std::array<double, 4>> stations;
        for (size_t i = 0; i + 1 < rows.size(); ++i) {
            const auto a = rows[i], b = rows[i + 1];
            const int n = std::max(1, int(std::ceil((b[0] - a[0]) / (a[0] < fineTopRow ? 1.3 : 7.0))));
            for (int k = 0; k < n; ++k) {
                auto s = a;
                for (size_t j = 0; j < 4; ++j) s[j] += (b[j] - a[j]) * double(k) / n;
                stations.push_back(s);
            }
        }
        stations.push_back(rows.back());

        ArtMesh art{{name, {}, {}, true}, {}, {}};
        auto& p = art.part;
        const bool hasWrap = !wooden && item.contains("grip_wrap") && item.at("grip_wrap").is_object();
        double wrapY0 = 0, wrapY1 = 0, wrapAmpM = 0.0011, wrapFreq = 1.03;
        if (hasWrap) {
            const auto& gw = item.at("grip_wrap");
            wrapY0 = gw.at("row_span_px")[0].get<double>();
            wrapY1 = gw.at("row_span_px")[1].get<double>();
            wrapAmpM = gw.value("amp_mm", 1.1) * 0.001;
            wrapFreq = gw.value("freq", 1.03);
        }
        const double guardEndRow = item.value("guard_end_row_px", wrapY1 + 11.0);

        for (const auto& s : stations) {
            const double t = (s[0] - rows.front()[0]) / std::max(1e-9, rows.back()[0] - rows.front()[0]);
            const double cz = axis[0] + (axis[1] - axis[0]) * t;
            const double power = wooden ? 1.0 : (s[0] < wrapY1 + 3.0 ? 0.87 : (s[0] < guardEndRow ? 0.94 : 0.64));
            for (int j = 0; j <= sides; ++j) {
                const double phi = 2.0 * kPi * j / sides, c = std::cos(phi), sn = std::sin(phi);
                double raise = 0.0;
                if (hasWrap && s[0] > wrapY0 && s[0] < wrapY1) {
                    const double env = std::min({1.0, (s[0] - wrapY0) * 0.35, (wrapY1 - s[0]) * 0.35});
                    raise = wrapAmpM * env * std::cos((s[0] - (wrapY0 - 1.0)) * wrapFreq + 2.0 * phi);
                }
                const double hx = s[2] / rearCam[2] + raise, hz = s[3] * 0.001 + raise;
                p.points.push_back({(rearCam[0] - s[1]) / rearCam[2] - hx * std::copysign(std::pow(std::abs(c), power), c),
                                    (rearCam[1] - s[0]) / rearCam[2],
                                    cz - hz * std::copysign(std::pow(std::abs(sn), power), sn)});
                art.uv.insert(art.uv.end(), {float(j) / sides, float(std::clamp(t, 0.0006, 0.9994))});
            }
        }
        for (int i = 0; i + 1 < int(stations.size()); ++i)
            for (int j = 0; j < sides; ++j) {
                const uint32_t a = uint32_t(i * (sides + 1) + j), b = a + 1, c = b + sides + 1, d = a + sides + 1;
                p.faces.insert(p.faces.end(), {a, b, c, a, c, d});
            }
        for (int side : {0, 1}) {
            const auto s = stations[side ? stations.size() - 1 : 0];
            const uint32_t base = side ? uint32_t((stations.size() - 1) * (sides + 1)) : 0u;
            const uint32_t cap = uint32_t(p.points.size());
            p.points.push_back({(rearCam[0] - s[1]) / rearCam[2], (rearCam[1] - s[0]) / rearCam[2], axis[size_t(side)]});
            art.uv.insert(art.uv.end(), {0.25f, side ? 0.999f : 0.001f});
            // A cap runs each rim edge opposite to the tube wall beside it (wall faces use j -> j+1 on the first
            // ring and j+1 -> j on the last), so the closed tube has one consistent winding.
            for (int j = 0; j < sides; ++j) {
                if (side) p.faces.insert(p.faces.end(), {cap, base + uint32_t(j), base + uint32_t(j + 1)});
                else p.faces.insert(p.faces.end(), {cap, base + uint32_t(j + 1), base + uint32_t(j)});
            }
        }
        orientAndNormals(art);
        for (size_t i = 0; i < stations.size(); ++i) {
            const size_t start = i * (sides + 1), end = start + sides;
            const Vec3 na = art.normal[start], nb = art.normal[end];
            const double len = std::max(1e-12, std::hypot(na.x + nb.x, std::hypot(na.y + nb.y, na.z + nb.z)));
            art.normal[start] = art.normal[end] = {(na.x + nb.x) / len, (na.y + nb.y) / len, (na.z + nb.z) / len};
        }

        // Synthesize 384x768 unwrapped baseColor (+ ORM for bladed sheath) directly from the reference sheet!
        constexpr int texW = 384, texH = 768;
        std::vector<double> ringY, ringCx, ringHw;
        for (const auto& r : rows) {
            ringY.push_back(r[0]);
            ringCx.push_back(r[1]);
            ringHw.push_back(r[2]);
        }
        std::vector<std::array<double, 3>> inpaintSpans;
        if (item.contains("inpaint_spans_px"))
            for (const auto& sp : item.at("inpaint_spans_px"))
                inpaintSpans.push_back({sp[0].get<double>(), sp[1].get<double>(), sp[2].get<double>()});

        std::vector<std::array<double, 2>> metalSpans;
        if (item.contains("metal_spans_px"))
            for (const auto& ms : item.at("metal_spans_px"))
                metalSpans.push_back({ms[0].get<double>(), ms[1].get<double>()});

        double period = wooden ? 33.0 : 32.0;
        if (inpaintSpans.empty() && spec.contains("bands") && spec.at("bands").is_array() && !spec.at("bands").empty()) {
            const double mainLo = wooden ? (rows.front()[0] + 16.0) : std::max(rows.front()[0] + 16.0, guardEndRow + 10.0);
            const double mainHi = rows.back()[0] - 14.0;
            std::vector<std::array<double, 2>> blocked;
            for (const auto& bd : spec.at("bands")) {
                double b0 = 1e9, b1 = -1e9;
                if (bd.contains("source_rows") && bd.at("source_rows").is_array() && !bd.at("source_rows").empty()) {
                    for (const auto& rv : bd.at("source_rows")) {
                        b0 = std::min(b0, rv.get<double>());
                        b1 = std::max(b1, rv.get<double>());
                    }
                } else if (bd.contains("height_m")) {
                    const double cyPx = rearCam[1] - bd.at("height_m").get<double>() * rearCam[2];
                    const double hwPx = 0.5 * bd.value("width_mm", 40.0) * 0.001 * rearCam[2];
                    b0 = cyPx - hwPx;
                    b1 = cyPx + hwPx;
                }
                if (b0 <= b1) blocked.push_back({b0 - 3.5, b1 + 3.5});
            }
            for (const auto& ms : metalSpans) blocked.push_back({ms[0] - 2.0, ms[1] + 2.0});
            std::sort(blocked.begin(), blocked.end());
            std::vector<std::array<double, 2>> merged;
            for (const auto& iv : blocked) {
                if (merged.empty() || iv[0] > merged.back()[1]) merged.push_back(iv);
                else merged.back()[1] = std::max(merged.back()[1], iv[1]);
            }
            double bestCleanLo = mainLo, bestCleanLen = 0.0;
            double cursor = mainLo;
            for (const auto& iv : merged) {
                if (iv[1] <= mainLo || iv[0] >= mainHi) continue;
                const double gapEnd = std::min(mainHi, iv[0]);
                if (gapEnd - cursor > bestCleanLen) {
                    bestCleanLen = gapEnd - cursor;
                    bestCleanLo = cursor;
                }
                cursor = std::max(cursor, iv[1]);
            }
            if (mainHi - cursor > bestCleanLen) {
                bestCleanLen = mainHi - cursor;
                bestCleanLo = cursor;
            }
            if (bestCleanLen >= 14.0) {
                period = std::min(period, std::max(10.0, bestCleanLen - 5.0));
                const double donorStart = bestCleanLo + 2.5;
                for (const auto& iv : merged) {
                    if (iv[1] <= rows.front()[0] || iv[0] >= rows.back()[0]) continue;
                    bool isMetalSpan = false;
                    for (const auto& ms : metalSpans)
                        if (std::max(iv[0], ms[0]) <= std::min(iv[1], ms[1])) isMetalSpan = true;
                    if (!isMetalSpan) inpaintSpans.push_back({iv[0], iv[1], donorStart});
                }
            }
        }

        const J prof = item.value("profile_blend", J::object());
        const bool hasProf = prof.is_object() && prof.contains("rear_rows") && prof.contains("side_rows");
        std::vector<double> prRear, prSide, prCxRows, prCxVals, prHwRows, prHwVals;
        double profMaxBlend = 0.72, profVisTopEnd = 1e9, profVisBotStart = -1e9;
        if (hasProf) {
            prRear = prof.at("rear_rows").get<std::vector<double>>();
            prSide = prof.at("side_rows").get<std::vector<double>>();
            prCxRows = prof.at("cx_rows").get<std::vector<double>>();
            prCxVals = prof.at("cx_values").get<std::vector<double>>();
            if (prof.contains("hw_rows")) {
                prHwRows = prof.at("hw_rows").get<std::vector<double>>();
                prHwVals = prof.at("hw_values").get<std::vector<double>>();
            }
            profMaxBlend = prof.value("blend_weight", wooden ? 0.72 : 0.91);
            profVisTopEnd = prof.value("visible_top_below_row_px", 1e9);
            profVisBotStart = prof.value("visible_bottom_above_row_px", -1e9);
        }

        std::vector<uint8_t> artRgb(texW * texH * 3), ormRgb(texW * texH * 3);
        for (int py = 0; py < texH; ++py) {
            const double t = (py + 0.5) / texH;
            const double y = rows.front()[0] + t * (rows.back()[0] - rows.front()[0]);
            double sampleY = y;
            for (const auto& sp : inpaintSpans) {
                if (y >= sp[0] && y <= sp[1]) {
                    sampleY = sp[2] + std::fmod(y - sp[0], period);
                }
            }
            const double cx = interp1D(sampleY, ringY, ringCx);
            const double hw = interp1D(sampleY, ringY, ringHw);
            const double expo = (!wooden && y > guardEndRow + 12.0 && y < rows.back()[0] - 20.0) ? 0.64 : (wooden ? 1.0 : 0.85);

            bool isMetal = false;
            for (const auto& ms : metalSpans)
                if (y >= ms[0] && y <= ms[1]) isMetal = true;
            const bool isGuard = !wooden && (y >= wrapY1 + 3.0 && y <= guardEndRow);
            const uint8_t roughByte = isMetal ? 138 : (!wooden && y < wrapY1 + 3.0 ? 181 : 168);
            const uint8_t metalByte = isMetal ? 145 : (isGuard ? 110 : 0);

            const auto itemBgCol = sampleBilinearRGB(sheet, 4.0, 4.0);
            auto isBlankOrFringe = [&](const std::array<double, 3>& c) {
                const double distBg = std::hypot(c[0] - itemBgCol[0], std::hypot(c[1] - itemBgCol[1], c[2] - itemBgCol[2]));
                const double hi = std::max({c[0], c[1], c[2]}), lo = std::min({c[0], c[1], c[2]});
                return (distBg < 42.0) || (hi - lo <= 18.0 && hi >= 146.0);
            };
            const double midItemY = 0.5 * (rows.front()[0] + rows.back()[0]);
            const double midItemCx = interp1D(midItemY, ringY, ringCx);
            for (int px = 0; px < texW; ++px) {
                const double phi = (px + 0.5) / texW * 2.0 * kPi;
                const double ac = std::cos(phi);
                const double sx = wooden ? (cx + 0.86 * hw * ac)
                                         : (cx + 0.87 * hw * std::copysign(std::pow(std::abs(ac), expo), ac));
                auto col = sampleBilinearRGB(sheet, sx, sampleY);
                if (isBlankOrFringe(col)) {
                    for (int step = 1; step <= 8 && isBlankOrFringe(col); ++step) {
                        const double f = double(step) / 8.0;
                        col = sampleBilinearRGB(sheet, sx * (1.0 - f) + midItemCx * f, sampleY * (1.0 - f) + midItemY * f);
                    }
                    if (isBlankOrFringe(col)) col = wooden ? std::array<double, 3>{138.0, 88.0, 44.0} : std::array<double, 3>{78.0, 62.0, 48.0};
                }
                if (hasProf) {
                    const bool sideVis = wooden || (y < profVisTopEnd) || (y > profVisBotStart);
                    if (sideVis) {
                        const double sy = interp1D(sampleY, prRear, prSide);
                        const double scx = interp1D(sy, prCxRows, prCxVals);
                        const double shw = !prHwRows.empty() ? interp1D(sy, prHwRows, prHwVals) * 0.83 : prof.value("fixed_hw_px", 4.3);
                        const double spx = scx + shw * std::sin(phi);
                        const double w = ac * ac * profMaxBlend;
                        const auto scol = sampleBilinearRGB(sheet, spx, sy);
                        if (!isBlankOrFringe(scol)) {
                            std::array<double, 3> mixed = col;
                            for (size_t c = 0; c < 3; ++c) mixed[c] = col[c] * (1.0 - w) + scol[c] * w;
                            if (!isBlankOrFringe(mixed)) col = mixed;
                        }
                    }
                }
                const size_t idx = (size_t(py) * texW + size_t(px)) * 3;
                for (size_t c = 0; c < 3; ++c) artRgb[idx + c] = uint8_t(std::clamp(std::lround(col[c]), 0L, 255L));
                ormRgb[idx] = 255;
                ormRgb[idx + 1] = roughByte;
                ormRgb[idx + 2] = metalByte;
            }
        }

        const int baseTex = addPngTexture(ed, name + "_albedo", texW, texH, 3, artRgb);
        J pbr = {{"baseColorTexture", {{"index", baseTex}}},
                 {"roughnessFactor", !metalSpans.empty() ? 1.0 : item.value("roughness", 0.70)},
                 {"metallicFactor", !metalSpans.empty() ? 1.0 : 0.0}};
        if (!metalSpans.empty()) {
            const int ormTex = addPngTexture(ed, name + "_orm", texW, texH, 3, ormRgb);
            pbr["metallicRoughnessTexture"] = {{"index", ormTex}};
        }
        const int matId = int(g["materials"].size());
        g["materials"].push_back({{"name", name + "_mat"}, {"pbrMetallicRoughness", pbr}});

        replaceOrAppend(existingMesh, existingMesh >= 0 ? existingMesh : fallbackDonorMesh,
                        item.value("joint", std::string("Spine1")), art, matId);
        assemblyParts.push_back(art.part);
        builtItems.push_back({{"name", name}, {"triangles", art.part.faces.size() / 3}});
    }

    // Build / update all retainer bands wrapping the body + carried items.
    J builtBands = J::array();
    if (spec.contains("bands")) {
        int bandIdx = 0;
        int retainerDonor = -1;
        for (const auto& def : spec.at("bands")) {
            const int existing = meshIdOf(def.at("name").get<std::string>());
            if (existing >= 0) retainerDonor = existing;
        }
        if (retainerDonor < 0) retainerDonor = fallbackDonorMesh;

        for (auto def : spec.at("bands")) {
            def["kind"] = "retainer";
            def["support"] = bodyName;
            if (!def.contains("carries")) def["carries"] = carriedNames;
            // Ensure both `socket_x_m` anchors hit `body` (never an armpit gap or outside torso) on ALL band slices!
            if (def.contains("socket_x_m") && def.at("socket_x_m").size() == 2 && !assemblyParts.empty()) {
                auto socks = def.at("socket_x_m").get<std::array<double, 2>>();
                if (socks[0] > socks[1]) std::swap(socks[0], socks[1]);
                const double cyCheck = def.at("height_m").get<double>();
                const double wdCheck = def.at("width_mm").get<double>() * 0.001;
                std::vector<std::vector<attachments::Segment>> bandSlices;
                for (double frac : {-0.5, -0.46, -0.40, 0.0, 0.40, 0.46, 0.5}) {
                    bandSlices.push_back(attachments::slice(assemblyParts[0], cyCheck + frac * wdCheck));
                }
                auto hitsAllSlices = [&](double xTest) {
                    for (const auto& sl : bandSlices) {
                        if (sl.empty() || !std::isfinite(attachments::nearest(sl, {xTest, -2.0}, {0.0, 1.0}))) return false;
                    }
                    return true;
                };
                // Find the continuous central torso interval `[torsoLo, torsoHi]` around `x = 0` that hits all slices
                double torsoLo = 0.0, torsoHi = 0.0;
                if (hitsAllSlices(0.0)) {
                    for (double x = -0.005; x >= -0.36; x -= 0.005) {
                        if (hitsAllSlices(x)) torsoLo = x;
                        else break;
                    }
                    for (double x = 0.005; x <= 0.36; x += 0.005) {
                        if (hitsAllSlices(x)) torsoHi = x;
                        else break;
                    }
                    if (torsoLo + 0.035 < torsoHi) {
                        socks[0] = std::clamp(socks[0], torsoLo + 0.008, torsoHi - 0.032);
                        socks[1] = std::clamp(socks[1], socks[0] + 0.024, torsoHi - 0.008);
                    }
                }
                for (int si = 0; si < 2; ++si) {
                    if (!hitsAllSlices(socks[size_t(si)])) {
                        for (int step = 1; step <= 60; ++step) {
                            const double cand = socks[size_t(si)] * (1.0 - double(step) / 60.0);
                            if (hitsAllSlices(cand)) { socks[size_t(si)] = cand; break; }
                        }
                    }
                }
                if (std::abs(socks[1] - socks[0]) < 0.015) {
                    socks[0] = std::max(torsoLo + 0.005, socks[0] - 0.012);
                    socks[1] = std::min(torsoHi - 0.005, socks[0] + 0.020);
                }
                def["socket_x_m"] = {socks[0], socks[1]};
            }
            attachments::add(assemblyParts, def);

            ArtMesh band{assemblyParts.back(), {}, {}};
            constexpr int stride = 160, step = 2, count = stride / step;
            AttachPart coarse{band.part.name, {}, {}, true};
            const auto& pts = band.part.points;
            const size_t nr = pts.size() / stride;
            for (size_t r = 0; r < nr; ++r)
                for (int k = 0; k < stride; k += step) coarse.points.push_back(pts[r * stride + size_t(k)]);
            for (size_t r = 0; r < nr; ++r)
                for (int j = 0; j < count; ++j) {
                    const uint32_t a = uint32_t(r * count + size_t(j));
                    const uint32_t b = uint32_t(r * count + size_t((j + 1) % count));
                    const uint32_t c = uint32_t(((r + 1) % nr) * count + size_t((j + 1) % count));
                    const uint32_t d = uint32_t(((r + 1) % nr) * count + size_t(j));
                    coarse.faces.insert(coarse.faces.end(), {a, b, c, a, c, d});
                }
            band.part = std::move(coarse);

            const double cy = def.at("height_m").get<double>();
            const double wd = def.at("width_mm").get<double>() * 0.001;
            const auto socks = def.at("socket_x_m").get<std::array<double, 2>>();
            const double xMinU = std::min(socks[0], socks[1]) - 0.06;
            const double xSpanU = std::max(0.08, std::abs(socks[1] - socks[0]) + 0.06);
            for (const auto& q : band.part.points) {
                const double u = def.contains("uv_x_origin_m")
                                     ? std::clamp((-q.x - def.at("uv_x_origin_m").get<double>()) / def.value("uv_x_span_m", 0.12), 0.01, 0.99)
                                     : std::clamp((-q.x - (-xMinU - xSpanU)) / xSpanU, 0.01, 0.99);
                const double v = std::clamp(0.5 - (q.y - cy) / wd, 0.01, 0.99);
                band.uv.insert(band.uv.end(), {float(u), float(v)});
            }
            orientAndNormals(band);

            // Extract 256x128 band leather texture from the sheet's rear strap rows, guarding against blank sheet background.
            constexpr int bw = 256, bh = 128;
            std::vector<uint8_t> bandRgb(bw * bh * 3, 74);
            const auto bgCol = sampleBilinearRGB(sheet, 4.0, 4.0);
            if (def.contains("source_rows") && def.at("source_rows").size() == 4) {
                const auto sr = def.at("source_rows").get<std::array<double, 4>>();
                std::array<double, 2> xSpan = {rearCam[0] + 58.0, rearCam[0] + 105.0};
                if (def.contains("source_x_px") && def.at("source_x_px").size() == 2)
                    xSpan = def.at("source_x_px").get<std::array<double, 2>>();
                else if (bandIdx == 1)
                    xSpan = {rearCam[0] + 43.0, rearCam[0] + 114.0};
                const double midX = 0.5 * (xSpan[0] + xSpan[1]);
                for (int py = 0; py < bh; ++py) {
                    const double vv = (py + 0.5) / bh;
                    for (int px = 0; px < bw; ++px) {
                        const double uu = (px + 0.5) / bw;
                        double sx = xSpan[0] + uu * (xSpan[1] - xSpan[0]);
                        double sy = (sr[0] + (sr[1] - sr[0]) * uu) * (1.0 - vv) + (sr[2] + (sr[3] - sr[2]) * uu) * vv;
                        const double midY = 0.5 * (sr[0] + sr[2] + (sr[1] + sr[3] - sr[0] - sr[2]) * uu);
                        sy = sy * 0.91 + 0.09 * midY;
                        auto col = sampleBilinearRGB(sheet, sx, sy);
                        auto bgDist = [&](const std::array<double, 3>& c) {
                            return std::hypot(c[0] - bgCol[0], std::hypot(c[1] - bgCol[1], c[2] - bgCol[2]));
                        };
                        if (bgDist(col) < 22.0) {
                            for (int step = 1; step <= 8 && bgDist(col) < 22.0; ++step) {
                                const double f = double(step) / 8.0;
                                col = sampleBilinearRGB(sheet, sx * (1.0 - f) + midX * f, sy * (1.0 - f) + midY * f);
                            }
                            if (bgDist(col) < 22.0) col = {76.0, 62.0, 50.0};
                        }
                        const size_t idx = (size_t(py) * bw + size_t(px)) * 3;
                        for (size_t c = 0; c < 3; ++c) bandRgb[idx + c] = uint8_t(std::clamp(std::lround(col[c]), 0L, 255L));
                    }
                }
            }
            const int bandTex = addPngTexture(ed, band.part.name + "_tex", bw, bh, 3, bandRgb);
            const int bandMat = int(g["materials"].size());
            g["materials"].push_back(
                {{"name", band.part.name + "_mat"},
                 {"pbrMetallicRoughness",
                  {{"baseColorTexture", {{"index", bandTex}}}, {"roughnessFactor", 0.70}, {"metallicFactor", 0.0}}}});

            const int existingId = meshIdOf(band.part.name);
            replaceOrAppend(existingId, retainerDonor, def.value("joint", std::string("Spine1")), band, bandMat);
            builtBands.push_back({{"name", band.part.name}, {"triangles", band.part.faces.size() / 3}});
            ++bandIdx;
        }
    }

    ed.write(outputGlb);
    return {{"schema", "forge.carried-assemblies/1"}, {"ok", true}, {"items", builtItems}, {"retainers", builtBands}};
}

// ---------------------------------------------------------------------------
// 4. Overlapping Carrier Face & Strap Crossing
// ---------------------------------------------------------------------------
nlohmann::json applyCarrierFaces(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                 const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyCarrierFaces requires a non-empty spec");
    const J items = spec.is_array() ? spec : J::array({spec});
    Editor ed(inputGlb);
    auto& g = ed.json;
    const ReviewImage sheet = loadReviewImage(resolveSheetPath(views, baseDir, spec));
    J reports = J::array();

    auto meshIdOf = [&](const std::string& name) -> int {
        for (size_t i = 0; i < g.at("meshes").size(); ++i)
            if (g["meshes"][i].value("name", std::string()) == name) return int(i);
        return -1;
    };

    for (const auto& j : items) {
        const std::string viewName = j.value("view", std::string("front"));
        const OrthoSheetView view = lookupOrthoView(views, baseDir, viewName, j);
        const double ox = view.ox, oy = view.oy, ppm = view.ppm;
        const auto trace = j.at("trace").get<std::vector<std::array<double, 3>>>();
        if (trace.size() < 2) throw std::invalid_argument("carrier_faces trace needs >= 2 columns");
        const double thick = j.at("face_lift_mm").get<double>() * 0.001;
        const double gap = j.value("lower_lip_gap_mm", 0.9) * 0.001;
        if (thick <= gap || gap <= 0.0) throw std::invalid_argument("Invalid carrier_faces face_lift_mm / lower_lip_gap_mm");

        const std::string supportName = j.value("support", std::string("body"));
        const std::string ownerName = j.at("owner").get<std::string>();
        const std::string faceName = j.at("face").get<std::string>();
        const std::string diagName = j.value("diagonal", std::string());
        const int supportId = meshIdOf(supportName), beltId = meshIdOf(ownerName);
        if (supportId < 0 || beltId < 0) throw std::invalid_argument("carrier_faces: missing support or owner mesh");
        if (meshIdOf(faceName) >= 0) throw std::invalid_argument("carrier_faces: duplicate face mesh " + faceName);

        const SupportRayField body(ed, {supportName});
        std::vector<std::string> occluderPrefixes = {"Chest_pouch", "Flap_chest"};
        if (j.contains("foreground_prefixes") && j.at("foreground_prefixes").is_array())
            occluderPrefixes = j.at("foreground_prefixes").get<std::vector<std::string>>();
        std::vector<std::string> pouchMeshNames;
        for (const auto& m : g.at("meshes")) {
            const std::string mn = m.value("name", std::string());
            for (const auto& pref : occluderPrefixes)
                if (mn.rfind(pref, 0) == 0) {
                    pouchMeshNames.push_back(mn);
                    break;
                }
        }
        std::optional<SupportRayField> pouches;
        if (!pouchMeshNames.empty()) pouches.emplace(ed, pouchMeshNames);

        auto boundsAtX = [&](double x) -> std::array<double, 2> {
            auto u = std::upper_bound(trace.begin(), trace.end(), x,
                                      [](double v, const std::array<double, 3>& row) { return v < row[0]; });
            const size_t k = size_t(std::clamp<int>(int(u - trace.begin()) - 1, 0, int(trace.size()) - 2));
            const auto& a = trace[k];
            const auto& b = trace[k + 1];
            const double t = std::clamp((x - a[0]) / std::max(1e-9, b[0] - a[0]), 0.0, 1.0);
            return {a[1] * (1.0 - t) + b[1] * t, a[2] * (1.0 - t) + b[2] * t};
        };

        const double xStart = trace.front()[0], xEnd = trace.back()[0];
        const double xMid = 0.5 * (xStart + xEnd);

        // Automatically measure foreground pouch lateral bounds over the carrier belt band when omitted from spec.
        double autoLeftPouchMaxX = -1e9, autoRightPouchMinX = 1e9;
        for (const std::string& pmName : pouchMeshNames) {
            const int pmId = meshIdOf(pmName);
            if (pmId < 0) continue;
            for (const auto& pr : g["meshes"][size_t(pmId)]["primitives"]) {
                const auto pxyz = ed.read(pr.at("attributes").at("POSITION"));
                for (size_t vi = 0; vi < pxyz.count; ++vi) {
                    const double px = ox + view.sign * ppm * pxyz.at(vi, 0);
                    const double py = oy - ppm * pxyz.at(vi, 1);
                    if (px < xStart - 16.0 || px > xEnd + 16.0) continue;
                    const auto b = boundsAtX(std::clamp(px, xStart, xEnd));
                    if (py < b[0] - 6.0 || py > b[1] + 6.0) continue;
                    if (px <= xMid) autoLeftPouchMaxX = std::max(autoLeftPouchMaxX, px);
                    if (px >= xMid) autoRightPouchMinX = std::min(autoRightPouchMinX, px);
                }
            }
        }
        std::array<double, 2> defaultTaperInset = {6.0, 8.0};
        if (autoLeftPouchMaxX > -1e8) defaultTaperInset[0] = std::clamp(autoLeftPouchMaxX - xStart - 8.0, 2.0, 22.0);
        if (autoRightPouchMinX < 1e8) defaultTaperInset[1] = std::clamp(xEnd - autoRightPouchMinX - 8.0, 2.0, 22.0);
        const std::array<double, 2> taperInset = j.value("taper_inset_px", defaultTaperInset);
        const std::array<double, 2> taperWidth = j.value("taper_width_px", std::array<double, 2>{15.0, 21.0});
        std::optional<std::array<double, 2>> autoTuckSpan;
        if (j.contains("pouch_tuck_span_px") && j.at("pouch_tuck_span_px").size() == 2) {
            autoTuckSpan = j.at("pouch_tuck_span_px").get<std::array<double, 2>>();
        } else if (autoLeftPouchMaxX > -1e8 && autoRightPouchMinX < 1e8 && autoLeftPouchMaxX + 10.0 < autoRightPouchMinX) {
            autoTuckSpan = std::array<double, 2>{autoLeftPouchMaxX + 3.0, autoRightPouchMinX - 3.0};
        }
        auto taperAtX = [&](double x) {
            return smooth01((x - (xStart + taperInset[0])) / taperWidth[0]) *
                   smooth01(((xEnd - taperInset[1]) - x) / taperWidth[1]);
        };
        auto diagonalLift = [&](double x, double y) {
            const auto b = boundsAtX(x);
            const double fade = smooth01((y - (b[0] - 24.0)) / 22.0) * smooth01((b[1] + 24.0 - y) / 22.0);
            return smooth01((x - (xStart - 4.0)) / 18.0) * smooth01(((xEnd + 5.0) - x) / 18.0) * fade * (thick + 0.001);
        };

        const double defaultLeftLo = (autoLeftPouchMaxX > -1e8) ? std::clamp(autoLeftPouchMaxX + 4.0, xStart + 4.0, xMid - 8.0) : (xStart + 18.5);
        const double defaultRightHi = (autoRightPouchMinX < 1e8) ? std::clamp(autoRightPouchMinX - 4.0, xMid + 8.0, xEnd - 4.0) : (xEnd - 18.0);
        const double visibleLeftLo = j.value("donor_left_x_px", defaultLeftLo);
        const double visibleRightHi = j.value("donor_right_x_px", defaultRightHi);
        std::array<double, 4> defaultCrossing = {xEnd + 999.0, xEnd + 1001.0, 0.0, 0.5 * (trace.front()[1] + trace.front()[2])};
        if (!j.contains("crossing_occluder_line") && !diagName.empty()) {
            const int diagId = meshIdOf(diagName);
            if (diagId >= 0) {
                const auto bMid = boundsAtX(xMid);
                const double yRef = 0.5 * (bMid[0] + bMid[1]);
                std::vector<std::array<double, 2>> topPts, botPts;
                for (const auto& pr : g["meshes"][size_t(diagId)]["primitives"]) {
                    const auto dxyz = ed.read(pr.at("attributes").at("POSITION"));
                    const auto dind = ed.read(pr.at("indices"));
                    auto recordPt = [&](double px, double py) {
                        if (px < visibleLeftLo - 8.0 || px > visibleRightHi + 8.0) return;
                        const auto b = boundsAtX(std::clamp(px, xStart, xEnd));
                        if (py < b[0] - 8.0 || py > b[1] + 8.0) return;
                        if (py <= yRef) topPts.push_back({px, py});
                        else botPts.push_back({px, py});
                    };
                    for (size_t ti = 0; ti + 2 < dind.count; ti += 3) {
                        const size_t idx3[3] = {size_t(dind.at(ti, 0)), size_t(dind.at(ti + 1, 0)), size_t(dind.at(ti + 2, 0))};
                        for (int eIdx = 0; eIdx < 3; ++eIdx) {
                            const size_t va = idx3[eIdx], vb = idx3[(eIdx + 1) % 3];
                            for (int s = 0; s <= 8; ++s) {
                                const double f = double(s) / 8.0;
                                const double wx = dxyz.at(va, 0) + (dxyz.at(vb, 0) - dxyz.at(va, 0)) * f;
                                const double wy = dxyz.at(va, 1) + (dxyz.at(vb, 1) - dxyz.at(va, 1)) * f;
                                recordPt(ox + view.sign * ppm * wx, oy - ppm * wy);
                            }
                        }
                    }
                }
                if (!topPts.empty() && !botPts.empty()) {
                    double topX0 = 1e9, topX1 = -1e9, topY = 0.0;
                    for (const auto& q : topPts) {
                        topX0 = std::min(topX0, q[0]);
                        topX1 = std::max(topX1, q[0]);
                        topY += q[1];
                    }
                    topY /= double(topPts.size());
                    double botX0 = 1e9, botX1 = -1e9, botY = 0.0;
                    for (const auto& q : botPts) {
                        botX0 = std::min(botX0, q[0]);
                        botX1 = std::max(botX1, q[0]);
                        botY += q[1];
                    }
                    botY /= double(botPts.size());
                    const double dy = std::max(4.0, botY - topY);
                    const double slope = (0.5 * (botX0 + botX1) - 0.5 * (topX0 + topX1)) / dy;
                    const double midW = 0.5 * std::max(topX1 - topX0, botX1 - botX0);
                    const double xCenterRef = 0.5 * (topX0 + topX1) + slope * (yRef - topY);
                    defaultCrossing = {xCenterRef - midW - 1.0, xCenterRef + midW + 1.0, slope, yRef};
                }
            }
        }

        // Raise crossing diagonal strap locally over this horizontal carrier face so belt < diagonal < pouch holds.
        size_t movedDiag = 0;
        if (!diagName.empty()) {
            const int diagId = meshIdOf(diagName);
            if (diagId >= 0) {
                auto& attrs = g["meshes"][size_t(diagId)]["primitives"][0]["attributes"];
                auto pos = ed.read(attrs.at("POSITION"));
                auto normal = ed.read(attrs.at("NORMAL"));
                for (size_t i = 0; i < pos.count; ++i) {
                    const double x = ox + ppm * pos.at(i, 0), y = oy - ppm * pos.at(i, 1);
                    const double d = diagonalLift(x, y);
                    if (d < 1e-8) continue;
                    const double gx = (diagonalLift(x + 0.01, y) - diagonalLift(x - 0.01, y)) / 0.02 * ppm;
                    const double gy = -(diagonalLift(x, y + 0.01) - diagonalLift(x, y - 0.01)) / 0.02 * ppm;
                    const double nx = normal.at(i, 0) - gx * normal.at(i, 2);
                    const double ny = normal.at(i, 1) - gy * normal.at(i, 2);
                    const double nz = normal.at(i, 2);
                    const double nl = std::max(1e-12, std::hypot(nx, std::hypot(ny, nz)));
                    pos.values[3 * i + 2] += d * view.sign;
                    normal.values[3 * i] = nx / nl;
                    normal.values[3 * i + 1] = ny / nl;
                    normal.values[3 * i + 2] = nz / nl;
                    ++movedDiag;
                }
                attrs["POSITION"] = ed.add(pos, 34962, true);
                attrs["NORMAL"] = ed.add(normal, 34962);
            }
        }

        // Sweep crowned 12-point horizontal carrier face over `body`, tucking behind any foreground pouch/flap!
        const std::array<std::array<double, 2>, 12> section = {{{0, .22}, {.018, .73}, {.052, .93}, {.15, .99}, {.43, 1}, {.72, 1},
                                                                {.94, .95}, {.985, .78}, {1, .26}, {.98, -.04}, {.53, -.04}, {.03, -.04}}};
        const int cols = std::max(4, int(std::ceil((xEnd - xStart) / 1.25)));
        const int ns = int(section.size());
        std::vector<Vec3> vertices;
        std::vector<float> uv;
        std::vector<std::array<uint32_t, 3>> triangles;
        auto quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            triangles.push_back({a, b, c});
            triangles.push_back({a, c, d});
        };

        for (int i = 0; i <= cols; ++i) {
            const double u = double(i) / cols;
            const double x = xStart + u * (xEnd - xStart);
            const auto b = boundsAtX(x);
            for (const auto& s : section) {
                const double q = s[0];
                const double pxY = b[0] + q * (b[1] - b[0]);
                const double wx = view.sign * (x - ox) / ppm, wy = (oy - pxY) / ppm;
                const double taper = taperAtX(x);
                const double back = (-0.0015 + smooth01((q - 0.6) / 0.35) * (gap + 0.0015));
                const double sup = body.depth(view, x, pxY);
                double z = sup + (back + (thick - back) * s[1]) * taper + (-0.004 + 0.0008 * s[1]) * (1.0 - taper);
                if (pouches) {
                    bool inTuckZone = true;
                    if (autoTuckSpan) {
                        inTuckZone = (x < (*autoTuckSpan)[0] || x > (*autoTuckSpan)[1]);
                    }
                    if (inTuckZone) {
                        const auto pouchD = pouches->maybeDepth(view, x, pxY);
                        if (pouchD && *pouchD > sup - 0.005) {
                            const double crown = sup + thick * taper - 0.0032 * (1.0 - taper);
                            z -= std::max(0.0, crown - (*pouchD - 0.0017));
                        }
                    }
                }
                vertices.push_back({wx, wy, z * view.sign});
                uv.insert(uv.end(), {float(u), float(q)});
            }
            if (i > 0)
                for (int k = 0; k < ns; ++k) {
                    const int m = (k + 1) % ns;
                    quad(uint32_t((i - 1) * ns + k), uint32_t((i - 1) * ns + m), uint32_t(i * ns + m), uint32_t(i * ns + k));
                }
        }
        for (int end : {0, cols}) {
            const uint32_t start = uint32_t(end * ns);
            for (int k = 1; k < ns - 1; ++k) {
                if (!end) triangles.push_back({start, start + uint32_t(k + 1), start + uint32_t(k)});
                else triangles.push_back({start, start + uint32_t(k), start + uint32_t(k + 1)});
            }
        }
        double vol = 0.0;
        for (const auto& t : triangles) {
            const Vec3 a = vertices[t[0]], b = vertices[t[1]], c = vertices[t[2]];
            vol += a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x);
        }
        if (vol < 0.0)
            for (auto& t : triangles) std::swap(t[1], t[2]);

        std::vector<Vec3> normals(vertices.size(), {0, 0, 0});
        std::vector<uint32_t> idx;
        for (const auto& t : triangles) {
            const Vec3 a = vertices[t[0]], b = vertices[t[1]], c = vertices[t[2]];
            const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
            const Vec3 n{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
            for (uint32_t id : t) {
                idx.push_back(id);
                normals[id].x += n.x, normals[id].y += n.y, normals[id].z += n.z;
            }
        }
        std::vector<float> pos32, norm32;
        for (size_t i = 0; i < vertices.size(); ++i) {
            pos32.insert(pos32.end(), {float(vertices[i].x), float(vertices[i].y), float(vertices[i].z)});
            const double l = std::max(1e-12, std::hypot(normals[i].x, std::hypot(normals[i].y, normals[i].z)));
            norm32.insert(norm32.end(), {float(normals[i].x / l), float(normals[i].y / l), float(normals[i].z / l)});
        }

        // Synthesize 420x120 continuous grain strip texture directly from unobstructed horizontal belt pixels!
        constexpr int tw = 420, th = 120;
        std::vector<uint8_t> stripRgb(tw * th * 3, 70);
        auto reflectCoord = [](double v, double lo, double hi) {
            const double w = std::max(1.0, hi - lo);
            double m = std::fmod(v - lo, 2.0 * w);
            if (m < 0.0) m += 2.0 * w;
            return lo + w - std::abs(m - w);
        };
        const std::array<double, 4> crossingLine = j.value("crossing_occluder_line", defaultCrossing);
        for (int py = 0; py < th; ++py) {
            const double q = double(py) / (th - 1);
            for (int px = 0; px < tw; ++px) {
                const double xx = xStart + (xEnd - xStart) * double(px) / (tw - 1);
                const auto b = boundsAtX(xx);
                const double yy = b[0] + (b[1] - b[0]) * (0.055 + q * 0.885);
                const double ry = b[0] + std::clamp((yy - b[0]) / std::max(1e-6, b[1] - b[0]), 0.12, 0.85) * (b[1] - b[0]);
                const double occL = crossingLine[0] + crossingLine[2] * (yy - crossingLine[3]);
                const double occR = crossingLine[1] + crossingLine[2] * (yy - crossingLine[3]);
                const size_t outIdx = (size_t(py) * tw + size_t(px)) * 3;
                if (occL >= visibleRightHi - 2.0 || occR <= visibleLeftLo + 2.0) {
                    const auto cClean = sampleBilinearRGB(sheet, reflectCoord(xx, visibleLeftLo, visibleRightHi), ry);
                    for (size_t c = 0; c < 3; ++c) stripRgb[outIdx + c] = uint8_t(std::clamp(std::lround(cClean[c]), 0L, 255L));
                    continue;
                }
                const double lr = std::max(visibleLeftLo + 1.0, occL - 3.3);
                const double rl = std::min(visibleRightHi - 1.0, occR + 3.8);
                const double blend = smooth01((xx - lr) / std::max(1.0, rl - lr));
                const auto c0 = sampleBilinearRGB(sheet, reflectCoord(xx, visibleLeftLo, lr), ry);
                const auto c1 = sampleBilinearRGB(sheet, reflectCoord(xx, rl, visibleRightHi), ry);
                for (size_t c = 0; c < 3; ++c)
                    stripRgb[outIdx + c] = uint8_t(std::clamp(std::lround(c0[c] * (1.0 - blend) + c1[c] * blend), 0L, 255L));
            }
        }
        const int stripTex = addPngTexture(ed, faceName + "_leather", tw, th, 3, stripRgb);
        const int matId = int(g["materials"].size());
        g["materials"].push_back(
            {{"name", faceName + "_mat"},
             {"pbrMetallicRoughness",
              {{"baseColorTexture", {{"index", stripTex}}},
               {"baseColorFactor", j.value("linear_color_gain", std::array<double, 4>{0.68, 0.69, 0.71, 1.0})},
               {"metallicFactor", 0.0},
               {"roughnessFactor", j.value("roughness", 0.73)}}},
             {"extensions", {{"KHR_materials_specular", {{"specularFactor", j.value("specular_weight", 0.46)}}}}}});
        ensureSpecularExtension(g);

        J attr = {{"POSITION", ed.addFloats(pos32, "VEC3", 34962, true)},
                  {"NORMAL", ed.addFloats(norm32, "VEC3", 34962)},
                  {"TEXCOORD_0", ed.addFloats(uv, "VEC2", 34962)}};

        int skin = -1;
        for (const auto& n : g.at("nodes"))
            if (n.value("mesh", -1) == beltId) skin = n.value("skin", -1);
        const std::string bindName = j.value("binding", std::string("Spine"));
        if (skin >= 0) {
            const auto& beltPrim = g["meshes"][size_t(beltId)]["primitives"][0];
            Stream joints = ed.read(beltPrim["attributes"]["JOINTS_0"]);
            int jointIdx = findSkinJointIndex(g, skin, bindName);
            if (jointIdx < 0) jointIdx = int(joints.at(0, 0));
            joints.count = vertices.size();
            joints.values.assign(vertices.size() * 4, 0.0);
            std::vector<float> weights(vertices.size() * 4, 0.f);
            for (size_t i = 0; i < vertices.size(); ++i) {
                joints.values[i * 4] = double(jointIdx);
                weights[i * 4] = 1.f;
            }
            attr["JOINTS_0"] = ed.add(joints, 34962);
            attr["WEIGHTS_0"] = ed.addFloats(weights, "VEC4", 34962);
        }

        J prim = {{"material", matId}, {"indices", ed.addIndices(idx, vertices.size())}, {"attributes", attr}};
        const int meshIdx = int(g["meshes"].size()), nodeIdx = int(g["nodes"].size());
        g["meshes"].push_back({{"name", faceName}, {"primitives", J::array({prim})}});
        J node = {{"name", faceName}, {"mesh", meshIdx}, {"extras", {{"forge_kind", "prop"}, {"carrier", ownerName}}}};
        if (skin >= 0) node["skin"] = skin;
        g["nodes"].push_back(std::move(node));
        g["scenes"][g.value("scene", 0)]["nodes"].push_back(nodeIdx);
        reports.push_back({{"face", faceName}, {"triangles", triangles.size()}, {"diagonal_vertices_seated", movedDiag}, {"binding", bindName}});
    }

    ed.write(outputGlb);
    return {{"schema", "forge.carrier-faces/1"}, {"ok", true}, {"faces", reports}};
}

} // namespace forge
