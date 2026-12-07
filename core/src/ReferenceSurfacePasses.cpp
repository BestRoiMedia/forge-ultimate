#include "forge/ReferenceFinish.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;
using RGB = std::array<double, 3>;
using Point2 = std::array<double, 2>;

double sStep(double lo, double hi, double x) {
    if (std::abs(hi - lo) < 1e-12) return x >= hi ? 1.0 : 0.0;
    const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

double srgbDecode(double x) {
    x /= 255.0;
    return x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4);
}

uint8_t srgbEncode(double c) {
    c = std::max(0.0, c);
    const double y = c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
    return uint8_t(std::clamp(int(std::lround(255.0 * y)), 0, 255));
}

uint8_t clampByte(double x) { return uint8_t(std::lround(std::clamp(x, 0.0, 255.0))); }
double luma8(const uint8_t* c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; }
double lumaRGB(RGB a) { return 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]; }

// Prevent bright colored texels from being desaturated into SurfaceCheck's neutral unpainted gray seed
// (`max >= 150 && max - min <= 16`) when highlight or pigment gains are applied.
void preserveNonNeutralPaint(const std::array<uint8_t, 3>& before, uint8_t* after) {
    const auto [bMin, bMax] = std::minmax({before[0], before[1], before[2]});
    if (bMax >= 150 && (bMax - bMin) <= 16) return; // already neutral in input
    const auto [aMin, aMax] = std::minmax({after[0], after[1], after[2]});
    if (aMax < 150 || (aMax - aMin) > 16) return;
    // Restore original hue ordering with a minimum 17-code chroma spread.
    size_t hiIdx = 0, loIdx = 2;
    for (size_t k = 0; k < 3; ++k) {
        if (before[k] >= before[hiIdx]) hiIdx = k;
        if (before[k] <= before[loIdx]) loIdx = k;
    }
    if (hiIdx == loIdx) {
        hiIdx = 0;
        loIdx = 2;
    }
    const int needed = 17 - (int(after[hiIdx]) - int(after[loIdx]));
    if (needed > 0) {
        const int down = std::min(int(after[loIdx]), (needed + 1) / 2);
        after[loIdx] = uint8_t(int(after[loIdx]) - down);
        const int rem = 17 - (int(after[hiIdx]) - int(after[loIdx]));
        if (rem > 0) after[hiIdx] = uint8_t(std::min(255, int(after[hiIdx]) + rem));
    }
}

bool pointInPoly(const std::vector<Point2>& poly, double x, double y) {
    bool odd = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const auto& a = poly[i];
        const auto& b = poly[j];
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
    }
    return odd;
}

double featheredRegion(double x, double y, const std::vector<Point2>& pts, double feather) {
    double dist = 1e8;
    bool inside = false;
    for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
        const auto& a = pts[j];
        const auto& b = pts[i];
        const double dx = b[0] - a[0], dy = b[1] - a[1];
        const double u = std::clamp(((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy + 1e-12), 0.0, 1.0);
        dist = std::min(dist, std::hypot(x - a[0] - u * dx, y - a[1] - u * dy));
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
    }
    return sStep(-feather, feather, inside ? dist : -dist);
}

int imageSourceOf(const J& root, const J& binding) {
    if (binding.value("texCoord", 0) != 0 || binding.contains("extensions"))
        throw std::invalid_argument("Surface pass requires UV0 without texture transforms");
    return root.at("textures").at(binding.at("index").get<int>()).at("source").get<int>();
}

ReviewImage decodeImage(Editor& e, int imageIdx) {
    const auto raw = e.imageBytes(size_t(imageIdx));
    ReviewImage img;
    if (!decodeReviewImage(raw.data(), raw.size(), img))
        throw std::runtime_error("Cannot decode embedded PNG image " + std::to_string(imageIdx));
    return img;
}

std::map<int, std::set<int>> collectImageMaterialOwners(const J& root) {
    std::map<int, std::set<int>> owners;
    for (const auto& mesh : root.value("meshes", J::array())) {
        for (const auto& prim : mesh.value("primitives", J::array())) {
            if (!prim.contains("material")) continue;
            const int mu = prim.at("material").get<int>();
            const auto& mat = root.at("materials").at(size_t(mu));
            const auto& pbr = mat.value("pbrMetallicRoughness", J::object());
            auto rec = [&](const J& obj, const char* key) {
                if (obj.contains(key)) owners[imageSourceOf(root, obj.at(key))].insert(mu);
            };
            rec(pbr, "baseColorTexture");
            rec(pbr, "metallicRoughnessTexture");
            rec(mat, "normalTexture");
            rec(mat, "occlusionTexture");
            if (mat.contains("extensions") && mat["extensions"].contains("KHR_materials_specular"))
                rec(mat["extensions"]["KHR_materials_specular"], "specularTexture");
        }
    }
    return owners;
}

void storeOrCloneImage(Editor& e, J& ref, const ReviewImage& im, const std::string& label, const std::map<int, std::set<int>>& owners) {
    auto& root = e.json;
    if (ref.is_object() && ref.contains("index")) {
        const int original = imageSourceOf(root, ref);
        const auto active = owners.find(original);
        if (active != owners.end() && active->second.size() == 1) {
            e.replaceImage(size_t(original), detail::png(size_t(im.width), size_t(im.height), 4, 8, im.rgba), "image/png");
            return;
        }
    }
    const int newImage = int(root["images"].size());
    const int newTex = int(root["textures"].size());
    J texture = (ref.is_object() && ref.contains("index")) ? root["textures"][ref["index"].get<size_t>()] : J::object();
    root["images"].push_back({{"name", label}});
    e.replaceImage(size_t(newImage), detail::png(size_t(im.width), size_t(im.height), 4, 8, im.rgba), "image/png");
    texture["source"] = newImage;
    root["textures"].push_back(std::move(texture));
    ref["index"] = newTex;
}

void ensureSpecularExt(J& root) {
    auto& used = root["extensionsUsed"];
    if (!used.is_array()) used = J::array();
    if (std::find(used.begin(), used.end(), "KHR_materials_specular") == used.end())
        used.push_back("KHR_materials_specular");
}

J runSingleCalibrationPass(const std::string& currentGlb, const J& viewsDoc, const std::string& baseDir,
                           const J& cfg, const std::string& outputGlb) {
    Editor editor(currentGlb);
    const ReviewScene scene = loadReviewScene(currentGlb);
    const auto cameras = loadReviewViews(viewsDoc, baseDir, true);
    auto& j = editor.json;

    const std::string mode = cfg.value("mode", std::string());
    const bool refit = (mode == "combined_owner_refit");
    const bool pigment = (mode == "pigment_lighting_test" || refit);

    struct ViewCacheEntry {
        ReviewView source;
        ReviewRaster raster;
        std::vector<uint8_t> rendered;
    };
    struct CalibAtlas {
        int colourImage{-1}, ormImage{-1}, specularImage{-1};
        ReviewImage colour, orm;
        std::vector<uint8_t> touched, specular;
    };

    std::map<std::string, ViewCacheEntry> viewCache;
    std::map<int, CalibAtlas> atlases;

    // Ensure each targeted mesh has an independent material index if shared with other meshes.
    auto ensureDedicatedMaterial = [&](const std::string& targetMesh) -> int {
        int matIdx = -1;
        for (const auto& m : j.at("meshes")) {
            if (m.value("name", std::string()) == targetMesh && !m.at("primitives").empty())
                matIdx = m.at("primitives").at(0).value("material", -1);
        }
        if (matIdx < 0) throw std::invalid_argument("surface_calibration: unknown or untextured mesh " + targetMesh);
        bool sharedMat = false;
        for (const auto& m : j.at("meshes")) {
            if (m.value("name", std::string()) == targetMesh) continue;
            for (const auto& pr : m.at("primitives"))
                if (pr.value("material", -1) == matIdx) sharedMat = true;
        }
        if (sharedMat) {
            J clonedMat = j.at("materials").at(size_t(matIdx));
            auto cloneTexBinding = [&](J& parent, const char* key) {
                if (!parent.contains(key)) return;
                const int oldImg = imageSourceOf(j, parent.at(key));
                const ReviewImage decoded = decodeImage(editor, oldImg);
                const int newImg = int(j["images"].size()), newTex = int(j["textures"].size());
                j["images"].push_back(j["images"][size_t(oldImg)]);
                editor.replaceImage(size_t(newImg), detail::png(size_t(decoded.width), size_t(decoded.height), 4, 8, decoded.rgba), "image/png");
                J tex = j["textures"][parent[key]["index"].get<size_t>()];
                tex["source"] = newImg;
                j["textures"].push_back(std::move(tex));
                parent[key]["index"] = newTex;
            };
            cloneTexBinding(clonedMat["pbrMetallicRoughness"], "baseColorTexture");
            cloneTexBinding(clonedMat["pbrMetallicRoughness"], "metallicRoughnessTexture");
            if (clonedMat.contains("extensions") && clonedMat["extensions"].contains("KHR_materials_specular"))
                cloneTexBinding(clonedMat["extensions"]["KHR_materials_specular"], "specularTexture");
            const int newMat = int(j["materials"].size());
            j["materials"].push_back(std::move(clonedMat));
            for (auto& m : j["meshes"])
                if (m.value("name", std::string()) == targetMesh)
                    for (auto& pr : m["primitives"])
                        if (pr.value("material", -1) == matIdx) pr["material"] = newMat;
            matIdx = newMat;
        }
        return matIdx;
    };

    J regionReports = J::array();
    for (const auto& reg : cfg.value("regions", J::array())) {
        const std::string viewName = reg.at("view").get<std::string>();
        const std::string mesh = reg.at("mesh").get<std::string>();
        const int material = ensureDedicatedMaterial(mesh);
        if (!atlases.count(material)) {
            const auto& pbr = j.at("materials").at(size_t(material)).at("pbrMetallicRoughness");
            CalibAtlas a;
            a.colourImage = imageSourceOf(j, pbr.at("baseColorTexture"));
            a.ormImage = imageSourceOf(j, pbr.at("metallicRoughnessTexture"));
            a.colour = decodeImage(editor, a.colourImage);
            a.orm = decodeImage(editor, a.ormImage);
            a.touched.assign(size_t(a.colour.width) * size_t(a.colour.height), 0);
            if (pigment) {
                const auto ext = j.at("materials").at(size_t(material)).value("extensions", J::object());
                if (ext.contains("KHR_materials_specular") && ext["KHR_materials_specular"].contains("specularTexture")) {
                    a.specularImage = imageSourceOf(j, ext["KHR_materials_specular"].at("specularTexture"));
                    auto map = decodeImage(editor, a.specularImage);
                    a.specular = std::move(map.rgba);
                } else {
                    a.specular.assign(a.touched.size() * 4, 255);
                }
            }
            atlases.emplace(material, std::move(a));
        }
        if (!viewCache.count(viewName)) {
            const auto c = std::find_if(cameras.begin(), cameras.end(), [&](const ReviewView& v) { return v.camera.name == viewName; });
            if (c == cameras.end()) throw std::invalid_argument("surface_calibration: missing view " + viewName);
            ViewCacheEntry v;
            v.source = *c;
            v.raster = rasterizeReview(scene, c->camera);
            v.rendered = shadeReviewColor(scene, v.raster);
            viewCache.emplace(viewName, std::move(v));
        }

        const auto& view = viewCache.at(viewName);
        const auto& cam = view.source.camera;
        const auto& r = view.raster;
        auto polygons = reg.at("polygons").get<std::vector<std::vector<Point2>>>();
        for (auto& poly : polygons) {
            if (poly.size() < 3) throw std::invalid_argument("surface_calibration polygon needs >= 3 points");
            for (auto& p : poly) {
                p[0] -= view.source.cropX;
                p[1] -= view.source.cropY;
            }
        }

        std::set<uint32_t> visible;
        const int w = cam.width, h = cam.height;
        std::vector<uint8_t> mask(size_t(w) * size_t(h), 0);
        std::vector<RGB> delta(mask.size());
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t p = size_t(y) * size_t(w) + size_t(x);
                const uint32_t t = r.tri[p];
                if (t == UINT32_MAX || scene.meshNames[scene.triangleMesh[t]] != mesh) continue;
                if (!std::any_of(polygons.begin(), polygons.end(), [&](const auto& poly) { return pointInPoly(poly, x + 0.5, y + 0.5); }))
                    continue;
                mask[p] = 1;
                visible.insert(t);
                for (size_t ch = 0; ch < 3; ++ch) delta[p][ch] = double(view.source.rgba[4 * p + ch]) - view.rendered[3 * p + ch];
            }

        struct Correction {
            RGB value{};
            double weight{};
        };
        std::vector<Correction> corrections(mask.size());
        for (int y = 4; y < h - 4; ++y)
            for (int x = 4; x < w - 4; ++x) {
                const size_t p = size_t(y) * size_t(w) + size_t(x);
                if (!mask[p]) continue;
                double weightSum = 0.0, lo = 0.0, dist = 5.0;
                for (int yy = -4; yy <= 4; ++yy)
                    for (int xx = -4; xx <= 4; ++xx) {
                        const size_t other = size_t(y + yy) * size_t(w) + size_t(x + xx);
                        if (!mask[other] || std::abs(r.depth[p] - r.depth[other]) > 0.014) {
                            dist = std::min(dist, std::hypot(double(xx), double(yy)));
                            continue;
                        }
                        const double k = std::exp(-double(xx * xx + yy * yy) / 12.0);
                        lo += k * lumaRGB(delta[other]);
                        weightSum += k;
                    }
                if (weightSum == 0.0) continue;
                const double yDelta = lumaRGB(delta[p]);
                const double detail = std::clamp(yDelta - lo / weightSum, -9.0, 9.0) * 0.72;
                corrections[p].weight = std::clamp((dist - 0.8) / 3.0, 0.0, 1.0);
                for (size_t ch = 0; ch < 3; ++ch)
                    corrections[p].value[ch] = detail + 0.82 * std::clamp(delta[p][ch] - yDelta, -11.0, 11.0);
            }

        auto& a = atlases.at(material);
        const int aw = a.colour.width, ah = a.colour.height;
        auto unitVec = [](Vec3 v) {
            const double l = std::hypot(v.x, std::hypot(v.y, v.z));
            return l > 1e-15 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 0, 1};
        };
        auto crossVec = [](Vec3 u, Vec3 v) { return Vec3{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x}; };
        auto dotVec = [](Vec3 u, Vec3 v) { return u.x * v.x + u.y * v.y + u.z * v.z; };
        const Vec3 toward = unitVec(cam.towardCamera);
        const Vec3 right = unitVec(crossVec(cam.up, toward));
        const Vec3 up = unitVec(crossVec(toward, right));

        const double targetRough = reg.at("roughness").get<double>();
        const RGB gain = reg.value("linear_reflectance_gain", RGB{1.0, 1.0, 1.0});
        const double specular = reg.value("dielectric_specular_weight", 1.0);
        const double maxCode = reg.value("max_pigment_code", 6.0);

        size_t selected = 0, changed = 0;
        for (uint32_t t : visible) {
            const uint32_t* tri = &scene.triangles[size_t(t) * 3];
            double ax[3], ay[3], sx[3], sy[3], sz[3];
            for (int v = 0; v < 3; ++v) {
                const auto tex = scene.uv0.at(tri[v]);
                const auto pt = scene.positions.at(tri[v]);
                ax[v] = tex[0] * aw;
                ay[v] = tex[1] * ah;
                sx[v] = cam.originX + cam.pixelsPerMeter * dotVec(pt, right);
                sy[v] = cam.originY - cam.pixelsPerMeter * dotVec(pt, up);
                sz[v] = dotVec(pt, toward);
            }
            const double det = (ax[1] - ax[0]) * (ay[2] - ay[0]) - (ay[1] - ay[0]) * (ax[2] - ax[0]);
            if (std::abs(det) < 1e-10) continue;
            const int xmin = std::max(0, int(std::floor(*std::min_element(ax, ax + 3))));
            const int xmax = std::min(aw - 1, int(std::floor(*std::max_element(ax, ax + 3))));
            const int ymin = std::max(0, int(std::floor(*std::min_element(ay, ay + 3))));
            const int ymax = std::min(ah - 1, int(std::floor(*std::max_element(ay, ay + 3))));
            for (int y = ymin; y <= ymax; ++y)
                for (int x = xmin; x <= xmax; ++x) {
                    const double b = ((x + 0.5 - ax[0]) * (ay[2] - ay[0]) - (y + 0.5 - ay[0]) * (ax[2] - ax[0])) / det;
                    const double c = ((ax[1] - ax[0]) * (y + 0.5 - ay[0]) - (ay[1] - ay[0]) * (x + 0.5 - ax[0])) / det;
                    const double d = 1.0 - b - c;
                    if (b < 0.0 || c < 0.0 || d < 0.0) continue;
                    const size_t ai = size_t(y) * size_t(aw) + size_t(x);
                    if (a.touched[ai]) continue;
                    const double px = d * sx[0] + b * sx[1] + c * sx[2];
                    const double py = d * sy[0] + b * sy[1] + c * sy[2];
                    const double depth = d * sz[0] + b * sz[1] + c * sz[2];
                    if (px < 1.0 || py < 1.0 || px >= w - 1 || py >= h - 1) continue;
                    const size_t pi = size_t(std::floor(py)) * size_t(w) + size_t(std::floor(px));
                    if (!mask[pi] || (r.tri[pi] != t && std::abs(r.depth[pi] - depth) > 1.5 / cam.pixelsPerMeter)) continue;
                    const int lx = int(std::floor(px - 0.5)), ly = int(std::floor(py - 0.5));
                    const double fx = px - 0.5 - lx, fy = py - 0.5 - ly;
                    RGB offset{};
                    double strength = 0.0;
                    for (int jj = 0; jj < 2; ++jj)
                        for (int ii = 0; ii < 2; ++ii) {
                            const size_t cp = size_t(ly + jj) * size_t(w) + size_t(lx + ii);
                            const double k = (ii ? fx : 1.0 - fx) * (jj ? fy : 1.0 - fy) * corrections[cp].weight;
                            strength += k;
                            for (size_t ch = 0; ch < 3; ++ch) offset[ch] += k * corrections[cp].value[ch];
                        }
                    if (strength <= 0.0) continue;
                    uint8_t* colour = &a.colour.rgba[4 * ai];
                    uint8_t* orm = &a.orm.rgba[4 * ai];
                    const std::array<uint8_t, 3> beforeCol = {colour[0], colour[1], colour[2]};
                    const int orough = orm[1], ometal = orm[2];
                    bool altered = false;
                    for (size_t ch = 0; ch < 3; ++ch) {
                        const int prev = colour[ch];
                        if (pigment) {
                            const double lin = srgbDecode(prev) * gain[ch];
                            const double enc = double(srgbEncode(lin));
                            colour[ch] = clampByte(prev + strength * std::clamp(enc - prev, -maxCode, maxCode));
                        } else {
                            colour[ch] = clampByte(prev + offset[ch]);
                        }
                        altered |= (colour[ch] != prev);
                    }
                    preserveNonNeutralPaint(beforeCol, colour);
                    const double rough = targetRough + 0.22 * std::clamp(orough / 255.0 - targetRough, -0.23, 0.23);
                    if (pigment) {
                        const int oldSpec = a.specular[4 * ai + 3];
                        a.specular[4 * ai + 3] = clampByte(oldSpec * (1.0 - strength) + 255.0 * specular * strength);
                        if (refit && reg.contains("roughness"))
                            orm[1] = clampByte(orough * (1.0 - strength) + 255.0 * strength * rough);
                    } else {
                        orm[1] = clampByte(orough * (1.0 - strength) + 255.0 * strength * rough);
                        orm[2] = clampByte(ometal * (1.0 - strength));
                    }
                    ++selected;
                    if (altered) ++changed;
                    a.touched[ai] = 1;
                }
        }
        regionReports.push_back({{"id", reg.value("id", mesh)}, {"mesh", mesh}, {"visible_atlas_texels", selected}, {"colour_changed_texels", changed}});
    }

    const bool zeroUnclaimedMetal = cfg.value("zero_unclaimed_metal", false);
    for (auto& [id, a] : atlases) {
        if (zeroUnclaimedMetal) {
            for (size_t ai = 0; ai < a.touched.size(); ++ai) {
                a.orm.rgba[4 * ai + 2] = 0;
            }
        }
        editor.replaceImage(size_t(a.colourImage), detail::png(size_t(a.colour.width), size_t(a.colour.height), 4, 8, a.colour.rgba), "image/png");
        if (!pigment || refit) {
            editor.replaceImage(size_t(a.ormImage), detail::png(size_t(a.orm.width), size_t(a.orm.height), 4, 8, a.orm.rgba), "image/png");
        }
        if (pigment) {
            if (a.specularImage >= 0) {
                editor.replaceImage(size_t(a.specularImage), detail::png(size_t(a.colour.width), size_t(a.colour.height), 4, 8, a.specular), "image/png");
            } else {
                const int image = int(j["images"].size()), tex = int(j["textures"].size());
                J im = j.at("images").at(size_t(a.ormImage));
                im["name"] = "Calibrated dielectric specular " + std::to_string(id);
                j["images"].push_back(std::move(im));
                editor.replaceImage(size_t(image), detail::png(size_t(a.colour.width), size_t(a.colour.height), 4, 8, a.specular), "image/png");
                auto binding = j.at("materials").at(size_t(id)).at("pbrMetallicRoughness").at("baseColorTexture");
                auto texture = j.at("textures").at(binding.at("index").get<size_t>());
                texture["source"] = image;
                j["textures"].push_back(std::move(texture));
                binding["index"] = tex;
                j["materials"][size_t(id)]["extensions"]["KHR_materials_specular"] = {{"specularFactor", 1.0}, {"specularTexture", binding}};
            }
            ensureSpecularExt(j);
        }
    }

    if (cfg.contains("independent_materials")) {
        for (const auto& fit : cfg.at("independent_materials")) {
            const std::string name = fit.at("mesh").get<std::string>();
            int index = -1;
            for (const auto& m : j.at("meshes"))
                if (m.value("name", std::string()) == name && !m.at("primitives").empty())
                    index = m.at("primitives").at(0).value("material", -1);
            if (index < 0) continue;
            J m = j.at("materials").at(size_t(index));
            auto& pbr = m.at("pbrMetallicRoughness");
            const auto gain = fit.value("linear_reflectance_gain", RGB{1.0, 1.0, 1.0});
            auto rgb = pbr.value("baseColorFactor", std::array<double, 4>{1.0, 1.0, 1.0, 1.0});
            for (size_t c = 0; c < 3; ++c) rgb[c] *= gain[c];
            pbr["baseColorFactor"] = rgb;
            if (fit.contains("roughness")) pbr["roughnessFactor"] = fit.at("roughness");
            if (fit.contains("dielectric_specular_weight")) {
                m["extensions"]["KHR_materials_specular"] = {{"specularFactor", fit.at("dielectric_specular_weight")}};
                ensureSpecularExt(j);
            }
            m["name"] = name + " calibrated finish";
            const int replacement = int(j["materials"].size());
            j["materials"].push_back(std::move(m));
            for (auto& mesh : j["meshes"])
                if (mesh.value("name", std::string()) == name)
                    for (auto& prim : mesh["primitives"])
                        if (prim.value("material", -1) == index) prim["material"] = replacement;
        }
    }

    editor.write(outputGlb);
    return {{"mode", mode}, {"regions", regionReports}};
}

} // namespace

nlohmann::json applySurfaceCalibration(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                       const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applySurfaceCalibration requires a non-empty spec");
    const J passes = spec.is_array() ? spec : J::array({spec});
    J reports = J::array();
    std::string current = inputGlb;
    std::vector<std::string> temps;
    for (size_t i = 0; i < passes.size(); ++i) {
        const std::string next = (i + 1 == passes.size())
                                     ? outputGlb
                                     : (outputGlb + ".calib-step-" + std::to_string(i % 2) + ".glb");
        reports.push_back(runSingleCalibrationPass(current, views, baseDir, passes[i], next));
        if (i + 1 < passes.size()) temps.push_back(next);
        current = next;
    }
    for (const auto& t : temps) std::filesystem::remove(t);
    return {{"schema", "forge.surface-calibration/1"}, {"ok", true}, {"passes", reports}};
}

// ---------------------------------------------------------------------------
// Material Depth & Palette Separation (`applyMaterialDepth`)
// ---------------------------------------------------------------------------
nlohmann::json applyMaterialDepth(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& spec, const std::string& outputGlb) {
    if (spec.is_null() || spec.empty()) throw std::invalid_argument("applyMaterialDepth requires a non-empty spec");
    Editor e(inputGlb);
    auto& j = e.json;

    struct Profile {
        std::string name;
        double shadow{}, light{}, pivotLow{}, pivotHigh{}, spec{}, rough{}, metal{};
        RGB tint{1, 1, 1};
        bool darkMaskBrightLift{false};
    };
    std::map<std::string, int> ids;
    std::vector<Profile> palette;
    for (auto it = spec.at("material_profiles").begin(); it != spec.at("material_profiles").end(); ++it) {
        const auto& a = it.value();
        ids[it.key()] = int(palette.size());
        palette.push_back({it.key(),
                           a.at("shadow_gain").get<double>(),
                           a.at("highlight_gain").get<double>(),
                           a.at("swatch_lo").get<double>(),
                           a.at("swatch_hi").get<double>(),
                           a.at("specular_weight").get<double>(),
                           a.at("roughness").get<double>(),
                           a.at("metal_cap").get<double>(),
                           a.at("linear_tint").get<RGB>(),
                           a.value("bright_edge_preserve", it.key() == "eye_mask")});
    }

    // Resolve front view calibration for optional polygon-based body classification rules in JSON.
    double frontOx = 250.0, frontOy = 865.0, frontPpm = 471.91;
    if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        for (const auto& rv : loaded) {
            if (rv.camera.name == "front") {
                frontOx = rv.camera.originX + rv.cropX;
                frontOy = rv.camera.originY + rv.cropY;
                frontPpm = rv.camera.pixelsPerMeter;
                break;
            }
        }
    }
    if (spec.contains("front_origin_px") && spec.at("front_origin_px").size() == 2) {
        frontOx = spec.at("front_origin_px")[0].get<double>();
        frontOy = spec.at("front_origin_px")[1].get<double>();
    }
    if (spec.contains("pixels_per_m")) frontPpm = spec.at("pixels_per_m").get<double>();

    // Parse body classification rules from JSON (no subject-specific pixel polygons hardcoded in C++!).
    const std::string bodyMeshName = spec.value("body_mesh", std::string("body"));
    const J bodyCfg = spec.value("body_classification", J::object());
    const std::string defaultProfileName = bodyCfg.value("default_profile", ids.count("charcoal") ? std::string("charcoal") : palette.front().name);
    const std::string upperProfileName = bodyCfg.value("upper_profile", ids.count("hood") ? std::string("hood") : defaultProfileName);
    const double upperYThreshold = bodyCfg.value("upper_y_m", 1.36);

    struct PolyClassRule {
        int profileIdx{-1};
        std::vector<Point2> polygon;
        double featherPx{3.5};
        std::array<double, 2> zFadeM{-0.004, 0.057};
    };
    std::vector<PolyClassRule> polyRules;
    if (bodyCfg.contains("polygon_rules")) {
        for (const auto& pr : bodyCfg.at("polygon_rules")) {
            const std::string pname = pr.at("profile").get<std::string>();
            if (!ids.count(pname)) continue;
            polyRules.push_back({ids.at(pname),
                                 pr.at("polygon").get<std::vector<Point2>>(),
                                 pr.value("feather_px", 3.5),
                                 pr.value("z_fade_m", std::array<double, 2>{-0.004, 0.057})});
        }
    }

    struct SpatialBandRule {
        int profileIdx{-1};
        bool hasAbsX{}, hasYLo{}, hasYHi{}, hasZLo{}, hasNegZLo{}, hasLuma{}, hasWarmth{}, hasOlive{};
        std::array<double, 2> absX{}, yLo{}, yHi{}, zLo{}, negZLo{}, luma{}, warmth{};
        double minTrigger{0.005};
        double warmthBoost{0.0};
        bool oliveSkinBoost{false};
    };
    std::vector<SpatialBandRule> spatialRules;
    if (bodyCfg.contains("spatial_rules")) {
        for (const auto& sr : bodyCfg.at("spatial_rules")) {
            const std::string pname = sr.at("profile").get<std::string>();
            if (!ids.count(pname)) continue;
            SpatialBandRule rule;
            rule.profileIdx = ids.at(pname);
            if (sr.contains("abs_x_m")) { rule.hasAbsX = true; rule.absX = sr.at("abs_x_m").get<std::array<double, 2>>(); }
            if (sr.contains("y_min_m")) { rule.hasYLo = true; rule.yLo = sr.at("y_min_m").get<std::array<double, 2>>(); }
            if (sr.contains("y_max_m")) { rule.hasYHi = true; rule.yHi = sr.at("y_max_m").get<std::array<double, 2>>(); }
            if (sr.contains("z_min_m")) { rule.hasZLo = true; rule.zLo = sr.at("z_min_m").get<std::array<double, 2>>(); }
            if (sr.contains("neg_z_min_m")) { rule.hasNegZLo = true; rule.negZLo = sr.at("neg_z_min_m").get<std::array<double, 2>>(); }
            if (sr.contains("luma_srgb")) { rule.hasLuma = true; rule.luma = sr.at("luma_srgb").get<std::array<double, 2>>(); }
            if (sr.contains("warmth_rb")) { rule.hasWarmth = true; rule.warmth = sr.at("warmth_rb").get<std::array<double, 2>>(); }
            rule.warmthBoost = sr.value("warmth_mix", 0.0);
            rule.oliveSkinBoost = sr.value("olive_hue_gate", false);
            rule.minTrigger = sr.value("min_weight", 0.005);
            spatialRules.push_back(rule);
        }
    }

    struct Selection {
        uint8_t a{255}, b{255}, mix{0};
    };

    auto classifyBodyPoint = [&](RGB p, const uint8_t* c) -> Selection {
        const double ax = std::abs(p[0]), y = p[1], z = p[2], v = luma8(c);
        const double sx = frontOx + p[0] * frontPpm, sy = frontOy - y * frontPpm;
        const int fabricIdx = (y > upperYThreshold && ids.count(upperProfileName)) ? ids.at(upperProfileName) : ids.at(defaultProfileName);
        auto choose = [&](int profIdx, double mixVal) {
            return Selection{uint8_t(fabricIdx), uint8_t(profIdx), uint8_t(std::lround(255.0 * std::clamp(mixVal, 0.0, 1.0)))};
        };

        // Evaluate front-view polygon classifiers (supporting smooth mutual transition where two overlap).
        int bestPolyA = -1, bestPolyB = -1;
        double wPolyA = 0.0, wPolyB = 0.0;
        for (const auto& pr : polyRules) {
            const double w = featheredRegion(sx, sy, pr.polygon, pr.featherPx) * sStep(pr.zFadeM[0], pr.zFadeM[1], z);
            if (w > wPolyA) {
                wPolyB = wPolyA;
                bestPolyB = bestPolyA;
                wPolyA = w;
                bestPolyA = pr.profileIdx;
            } else if (w > wPolyB) {
                wPolyB = w;
                bestPolyB = pr.profileIdx;
            }
        }
        if (wPolyA > 0.008) {
            if (wPolyA > 0.09 && wPolyB > 0.09 && bestPolyB >= 0) {
                return Selection{uint8_t(bestPolyA), uint8_t(bestPolyB),
                                 uint8_t(std::lround(255.0 * wPolyB / (wPolyA + wPolyB)))};
            }
            return choose(bestPolyA, wPolyA);
        }

        // Evaluate ordered spatial/chromatic rules (merging rules targeting the same profile by max before checking trigger).
        for (size_t i = 0; i < spatialRules.size();) {
            const int prof = spatialRules[i].profileIdx;
            double combined = 0.0;
            double trigger = spatialRules[i].minTrigger;
            while (i < spatialRules.size() && spatialRules[i].profileIdx == prof) {
                const auto& r = spatialRules[i];
                double w = 1.0;
                if (r.hasAbsX) {
                    if (r.absX[0] < r.absX[1]) w *= sStep(r.absX[0], r.absX[1], ax);
                    else w *= (1.0 - sStep(r.absX[1], r.absX[0], ax));
                }
                if (r.hasYLo) w *= sStep(r.yLo[0], r.yLo[1], y);
                if (r.hasYHi) w *= (1.0 - sStep(r.yHi[0], r.yHi[1], y));
                if (r.hasZLo) w *= sStep(r.zLo[0], r.zLo[1], z);
                if (r.hasNegZLo) w *= sStep(r.negZLo[0], r.negZLo[1], -z);
                if (r.hasLuma) w *= sStep(r.luma[0], r.luma[1], v);
                if (r.hasWarmth) {
                    const double wm = sStep(r.warmth[0], r.warmth[1], double(c[0]) - double(c[2]));
                    w *= (r.warmthBoost > 0.0) ? ((1.0 - r.warmthBoost) + r.warmthBoost * wm) : wm;
                }
                if (r.oliveSkinBoost) {
                    const double olive = sStep(-1.0, 9.0, double(c[1]) - double(c[2])) *
                                         sStep(-7.0, 5.0, 0.27 * v - double(int(c[0]) - int(c[1])));
                    w *= (0.72 + 0.28 * olive);
                }
                combined = std::max(combined, w);
                ++i;
            }
            if (combined > trigger || i == spatialRules.size()) {
                return choose(prof, combined);
            }
        }
        return Selection{uint8_t(fabricIdx), uint8_t(fabricIdx), 0};
    };

    auto blankImage = [](int w, int h) {
        ReviewImage im;
        im.width = w;
        im.height = h;
        im.rgba.assign(size_t(w) * size_t(h) * 4, 255);
        return im;
    };

    const double amount = spec.value("strength", 1.0);
    const double pbrAmount = spec.value("pbr_strength", amount);
    const auto owners = collectImageMaterialOwners(j);
    std::set<int> doneMaterials;
    J report = J::array();

    const std::string preserveGuardMesh = spec.value("preserve_equipment_when_seen", std::string());
    const bool hasPreservedEquip = !preserveGuardMesh.empty() &&
                                   std::any_of(j.at("meshes").begin(), j.at("meshes").end(),
                                               [&](const J& m) { return m.value("name", std::string()) == preserveGuardMesh; });
    const J preservePrefixes = spec.value("preserve_equipment_prefixes", J::array());

    for (auto& mesh : j.at("meshes")) {
        const std::string name = mesh.value("name", std::string());
        const bool isBody = (name == bodyMeshName);
        if (hasPreservedEquip) {
            if (std::any_of(preservePrefixes.begin(), preservePrefixes.end(),
                            [&](const J& pref) { return name.rfind(pref.get<std::string>(), 0) == 0; }))
                continue;
        }
        std::string ownerProf;
        if (spec.contains("owner_rules")) {
            for (const auto& r : spec.at("owner_rules")) {
                if (name.rfind(r.at("prefix").get<std::string>(), 0) == 0) {
                    ownerProf = r.at("profile").get<std::string>();
                    break;
                }
            }
        }
        if (!isBody && ownerProf.empty()) continue;
        if (mesh.at("primitives").empty()) continue;
        auto& prim = mesh.at("primitives").at(0);
        if (!prim.contains("material")) continue;
        const int mIdx = prim.at("material").get<int>();
        if (!doneMaterials.insert(mIdx).second) continue;

        J mat = j["materials"][size_t(mIdx)];
        auto& pbr = mat["pbrMetallicRoughness"];
        if (!pbr.contains("baseColorTexture")) continue;
        ReviewImage color = decodeImage(e, imageSourceOf(j, pbr.at("baseColorTexture")));
        const int w = color.width, h = color.height;
        const bool hasOrm = pbr.contains("metallicRoughnessTexture");
        ReviewImage orm = hasOrm ? decodeImage(e, imageSourceOf(j, pbr.at("metallicRoughnessTexture"))) : blankImage(w, h);
        auto& extension = mat["extensions"]["KHR_materials_specular"];
        if (extension.is_null()) extension = J::object();
        const double sf = extension.value("specularFactor", 1.0);
        ReviewImage specMap = extension.contains("specularTexture")
                                  ? decodeImage(e, imageSourceOf(j, extension.at("specularTexture")))
                                  : blankImage(w, h);

        std::vector<Selection> tags(size_t(w) * size_t(h));
        if (isBody) {
            const auto uv = e.read(prim.at("attributes").at("TEXCOORD_0"));
            const auto pos = e.read(prim.at("attributes").at("POSITION"));
            const auto ix = e.read(prim.at("indices"));
            for (size_t k = 0; k + 2 < ix.count; k += 3) {
                const size_t ia = size_t(ix.at(k, 0)), ib = size_t(ix.at(k + 1, 0)), id = size_t(ix.at(k + 2, 0));
                const double ax = uv.at(ia, 0) * w, ay = uv.at(ia, 1) * h;
                const double bx = uv.at(ib, 0) * w, by = uv.at(ib, 1) * h;
                const double dx = uv.at(id, 0) * w, dy = uv.at(id, 1) * h;
                const double det = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
                if (std::abs(det) < 1e-10) continue;
                const int x0 = std::max(0, int(std::floor(std::min({ax, bx, dx}))));
                const int x1 = std::min(w - 1, int(std::ceil(std::max({ax, bx, dx}))));
                const int y0 = std::max(0, int(std::floor(std::min({ay, by, dy}))));
                const int y1 = std::min(h - 1, int(std::ceil(std::max({ay, by, dy}))));
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x) {
                        const double u = ((x + 0.5 - ax) * (dy - ay) - (y + 0.5 - ay) * (dx - ax)) / det;
                        const double v = ((bx - ax) * (y + 0.5 - ay) - (by - ay) * (x + 0.5 - ax)) / det;
                        if (u < -1e-6 || v < -1e-6 || u + v > 1.000001) continue;
                        RGB p{};
                        for (int c = 0; c < 3; ++c)
                            p[size_t(c)] = pos.at(ia, c) * (1.0 - u - v) + pos.at(ib, c) * u + pos.at(id, c) * v;
                        const size_t pix = size_t(y) * size_t(w) + size_t(x);
                        tags[pix] = classifyBodyPoint(p, &color.rgba[pix * 4]);
                    }
            }
            // Dilate classification 14 texels into UV island gutters for clean mipmapping.
            std::vector<int> pending;
            for (int y = 1; y < h - 1; ++y)
                for (int x = 1; x < w - 1; ++x) {
                    const int i = y * w + x;
                    if (tags[size_t(i)].a != 255 &&
                        (tags[size_t(i - 1)].a == 255 || tags[size_t(i + 1)].a == 255 ||
                         tags[size_t(i - w)].a == 255 || tags[size_t(i + w)].a == 255))
                        pending.push_back(i);
                }
            for (int r = 0; r < 14 && !pending.empty(); ++r) {
                std::vector<int> next;
                for (int i : pending)
                    for (int shift : {-1, 1, -w, w}) {
                        const int nb = i + shift;
                        if (nb < 0 || nb >= w * h || (std::abs(shift) == 1 && i / w != nb / w) || tags[size_t(nb)].a != 255)
                            continue;
                        tags[size_t(nb)] = tags[size_t(i)];
                        next.push_back(nb);
                    }
                pending.swap(next);
            }
        } else {
            const uint8_t pid = uint8_t(ids.at(ownerProf));
            std::fill(tags.begin(), tags.end(), Selection{pid, pid, 0});
        }

        std::vector<int> counts(palette.size(), 0);
        double sumOld = 0.0, sumNew = 0.0;
        int metalHits = 0;
        const double oldRough = pbr.value("roughnessFactor", 1.0);
        const double oldMetal = pbr.value("metallicFactor", 1.0);
        const bool darkHardware = hasOrm && (oldMetal > 0.5);

        for (size_t i = 0; i < tags.size(); ++i) {
            if (tags[i].a == 255) continue;
            uint8_t* c = &color.rgba[i * 4];
            if (c[0] > 240 && c[2] > 240 && c[1] < 18) continue;
            const std::array<uint8_t, 3> beforeCol = {c[0], c[1], c[2]};
            const auto s = tags[i];
            const auto& first = palette[s.a];
            const auto& second = palette[s.b];
            const double t = s.mix / 255.0;
            auto avg = [&](double a, double b) { return std::lerp(a, b, t); };
            const double y = luma8(c);
            sumOld += y;
            counts[t > 0.5 ? s.b : s.a]++;
            auto swatchGain = [&](const Profile& prof) {
                double gVal = std::lerp(prof.shadow, prof.light, sStep(prof.pivotLow, prof.pivotHigh, y));
                if (prof.darkMaskBrightLift && y > 118.0) gVal = std::lerp(gVal, 1.12, sStep(118.0, 176.0, y));
                if (darkHardware && int(c[0]) > int(c[2]) + 35 && y > 106.0) gVal = std::max(1.0, gVal);
                return gVal;
            };
            const double ga = swatchGain(first), gb = swatchGain(second);
            for (size_t k = 0; k < 3; ++k) {
                c[k] = srgbEncode(srgbDecode(c[k]) * std::lerp(1.0, avg(ga * first.tint[k], gb * second.tint[k]), amount));
            }
            preserveNonNeutralPaint(beforeCol, c);
            sumNew += luma8(c);

            if (isBody) {
                uint8_t* mr = &orm.rgba[i * 4];
                const double metal = oldMetal * mr[2] / 255.0;
                if (metal > 0.5) ++metalHits;
                auto mixByte = [&](double oldV, double targetV) {
                    return uint8_t(std::lround(std::clamp(std::lerp(oldV, targetV, pbrAmount), 0.0, 1.0) * 255.0));
                };
                mr[2] = mixByte(metal, std::min(metal, avg(first.metal, second.metal)));
                mr[1] = mixByte(oldRough * mr[1] / 255.0,
                                std::clamp(avg(first.rough, second.rough) + 0.12 * ((mr[1] / 255.0) - 0.72), 0.29, 0.92));
                specMap.rgba[i * 4 + 3] =
                    mixByte(sf * specMap.rgba[i * 4 + 3] / 255.0, std::min(sf * specMap.rgba[i * 4 + 3] / 255.0, avg(first.spec, second.spec)));
            }
        }

        storeOrCloneImage(e, pbr["baseColorTexture"], color, name + " reviewed reflectance", owners);
        if (isBody) {
            storeOrCloneImage(e, pbr["metallicRoughnessTexture"], orm, name + " material separation", owners);
            storeOrCloneImage(e, extension["specularTexture"], specMap, name + " dielectric lobe", owners);
            extension["specularFactor"] = 1.0;
            pbr["roughnessFactor"] = 1.0;
            pbr["metallicFactor"] = 1.0;
        } else {
            const auto& v = palette[size_t(ids.at(ownerProf))];
            extension["specularFactor"] = std::min(sf, v.spec);
            if (!hasOrm) {
                pbr["roughnessFactor"] = v.rough;
                pbr["metallicFactor"] = 0.0;
            }
        }
        j["materials"][size_t(mIdx)] = std::move(mat);
        const double total = std::max(1.0, double(std::accumulate(counts.begin(), counts.end(), 0)));
        J per = J::object();
        for (size_t k = 0; k < counts.size(); ++k)
            if (counts[k]) per[palette[k].name] = counts[k];
        report.push_back({{"owner", name},
                          {"material", mIdx},
                          {"selected_texels", per},
                          {"mean_input_luma_srgb", sumOld / total},
                          {"mean_output_luma_srgb", sumNew / total},
                          {"input_organic_metal_over_half", metalHits}});
    }

    ensureSpecularExt(j);
    j["asset"]["extras"]["forge_material_depth"] = spec.value("name", std::string("calibrated"));
    e.write(outputGlb);
    return {{"schema", "forge.material-depth/1"}, {"ok", true}, {"materials", report}};
}

// ---------------------------------------------------------------------------
// 3. Unseen-Side Skin Projection Seam Repair (`applyProjectionSeamRepair`)
// ---------------------------------------------------------------------------
nlohmann::json applyProjectionSeamRepair(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                         const nlohmann::json& rawSpec, const std::string& outputGlb) {
    const J& spec = (rawSpec.is_object() && rawSpec.contains("projection_seam_repairs")) ? rawSpec.at("projection_seam_repairs") : rawSpec;
    Editor e(inputGlb);
    auto& g = e.json;
    if (g.contains("asset") && g["asset"].contains("extras") && g["asset"]["extras"].is_object() &&
        g["asset"]["extras"].contains("reviewed_cheek_transfer")) {
        throw std::runtime_error("Cheek transfer already applied");
    }

    auto signedMargin = [](Point2 p, const std::vector<Point2>& poly) -> double {
        double d = 1e9;
        bool inside = false;
        for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
            const Point2 a = poly[j], b = poly[i];
            const double x = b[0] - a[0], y = b[1] - a[1];
            const double q = std::clamp(((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y + 1e-12), 0.0, 1.0);
            d = std::min(d, std::hypot(p[0] - a[0] - q * x, p[1] - a[1] - q * y));
            if ((a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
        }
        return inside ? d : -d;
    };

    auto rasterTri2D = [](const std::array<Point2, 3>& v, int w, int h, auto&& write) {
        const auto& a = v[0];
        const auto& b = v[1];
        const auto& c = v[2];
        const double ab = b[0] - a[0], ay = b[1] - a[1], ac = c[0] - a[0], cy = c[1] - a[1];
        const double den = ab * cy - ay * ac;
        if (std::abs(den) < 1e-9) return;
        const int xl = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}))));
        const int xh = std::min(w - 1, int(std::floor(std::max({a[0], b[0], c[0]}))));
        const int yl = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}))));
        const int yh = std::min(h - 1, int(std::floor(std::max({a[1], b[1], c[1]}))));
        for (int y = yl; y <= yh; ++y) {
            for (int x = xl; x <= xh; ++x) {
                const double s = ((x - a[0]) * cy - (y - a[1]) * ac) / den;
                const double t = (ab * (y - a[1]) - ay * (x - a[0])) / den;
                if (s >= -1e-8 && t >= -1e-8 && 1.0 - s - t >= -1e-8) {
                    write(x, y, RGB{1.0 - s - t, s, t});
                }
            }
        }
    };

    const bool explicitPoly = spec.is_object() && spec.contains("profile_polygon_px");
    const std::string owner = spec.is_object() ? spec.value("owner", std::string("body")) : std::string("body");
    const J* primPtr = nullptr;
    for (const auto& m : g.at("meshes"))
        if (m.value("name", std::string()) == owner) primPtr = &m.at("primitives").at(0);
    if (!primPtr) {
        if (!explicitPoly) {
            e.write(outputGlb);
            return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", "missing_owner_mesh"}};
        }
        throw std::runtime_error("projection-seam-repair: missing mesh " + owner);
    }

    const auto& at = primPtr->at("attributes");
    if (!at.contains("TEXCOORD_0") || !primPtr->contains("material")) {
        if (!explicitPoly) {
            e.write(outputGlb);
            return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", "untextured_owner"}};
        }
        throw std::runtime_error("projection-seam-repair: untextured mesh " + owner);
    }
    const int mi = primPtr->at("material").get<int>();
    const auto& ownerPbr = g["materials"][size_t(mi)]["pbrMetallicRoughness"];
    if (!ownerPbr.contains("baseColorTexture")) {
        if (!explicitPoly) {
            e.write(outputGlb);
            return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", "no_base_color_texture"}};
        }
        throw std::runtime_error("projection-seam-repair: missing baseColorTexture on " + owner);
    }
    const auto inds = e.read(primPtr->at("indices"));
    const auto pos = e.read(at.at("POSITION"));
    const auto uv = e.read(at.at("TEXCOORD_0"));
    const auto& binding = ownerPbr["baseColorTexture"];
    const int imageIndex = g.at("textures").at(binding.at("index").get<int>()).at("source").get<int>();
    for (const auto& other : g["meshes"]) {
        if (other.value("name", std::string()) == owner) continue;
        for (const auto& prim : other.at("primitives")) {
            if (!prim.contains("material")) continue;
            const auto& pbr = g["materials"].at(prim.at("material").get<int>()).at("pbrMetallicRoughness");
            if (pbr.contains("baseColorTexture") &&
                g["textures"][size_t(pbr["baseColorTexture"]["index"].get<int>())]["source"].get<int>() == imageIndex) {
                if (!explicitPoly) {
                    e.write(outputGlb);
                    return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", "shared_atlas"}};
                }
                throw std::runtime_error("Shared paint owner requires a separate material");
            }
        }
    }

    ReviewImage art = decodeImage(e, imageIndex);
    const auto original = art.rgba;
    const int w = art.width, h = art.height;

    auto sampleTexelRGB = [&](Point2 t) -> RGB {
        RGB col{};
        const double x = std::clamp(t[0] * w - 0.5, 0.0, double(w - 1));
        const double y = std::clamp(t[1] * h - 0.5, 0.0, double(h - 1));
        const int a = int(x), b = int(y);
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) {
                const double wt = (i ? x - a : 1.0 - x + a) * (j ? y - b : 1.0 - y + b);
                const auto* c = &original[size_t(4 * (std::min(h - 1, b + j) * w + std::min(w - 1, a + i)))];
                for (size_t n = 0; n < 3; ++n) col[n] += c[n] * wt;
            }
        return col;
    };

    // Determine observed vs unobserved profile side from spec or automatically from `views.json`!
    int donorSide = 1, targetSide = -1;
    bool hasOppositeProfile = false;
    if (spec.is_object() && spec.contains("source_side_x") && spec.contains("target_side_x")) {
        donorSide = spec.at("source_side_x").get<int>();
        targetSide = spec.at("target_side_x").get<int>();
    } else if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        bool sawPosSide = false, sawNegSide = false;
        for (const auto& rv : loaded) {
            double yd = std::atan2(rv.camera.towardCamera.x, rv.camera.towardCamera.z) * 180.0 / std::acos(-1.0);
            if (yd < 0.0) yd += 360.0;
            if (yd >= 65.0 && yd <= 115.0) sawPosSide = true;
            if (yd >= 245.0 && yd <= 295.0) sawNegSide = true;
        }
        if (sawPosSide && !sawNegSide) { donorSide = 1; targetSide = -1; }
        else if (sawNegSide && !sawPosSide) { donorSide = -1; targetSide = 1; }
        else { hasOppositeProfile = true; }
    }

    if (!explicitPoly && hasOppositeProfile) {
        e.write(outputGlb);
        return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", "both_profiles_observed"}};
    }

    // Resolve profile projection parameters (either explicit or auto-derived from the head / upper body bounds!)
    double yMaxMesh = -1e9, yMinMesh = 1e9;
    for (size_t vi = 0; vi < pos.count; ++vi) {
        yMinMesh = std::min(yMinMesh, pos.at(vi, 1));
        yMaxMesh = std::max(yMaxMesh, pos.at(vi, 1));
    }
    const double bodyH = std::max(0.5, yMaxMesh - yMinMesh);
    Point2 yr = spec.is_object() && spec.contains("head_y_m")
                    ? spec.at("head_y_m").get<Point2>()
                    : Point2{yMaxMesh - 0.18 * bodyH, yMaxMesh - 0.04 * bodyH};
    const double centerY = spec.is_object() ? spec.value("profile_origin_height_m", 0.5 * (yr[0] + yr[1])) : 0.5 * (yr[0] + yr[1]);
    const double scale = spec.is_object() ? spec.value("profile_pixels_per_m", 1250.0) : 1250.0;
    const Point2 org = spec.is_object() && spec.contains("profile_origin_px")
                           ? spec.at("profile_origin_px").get<Point2>()
                           : Point2{349.5, 157.0};
    const Point2 fade = spec.is_object() && spec.contains("front_fade_abs_x_m")
                            ? spec.at("front_fade_abs_x_m").get<Point2>()
                            : Point2{0.041, 0.077};
    const double feather = spec.is_object() ? spec.value("feather_px", 8.0) : 8.0;
    const double ppm = spec.is_object() ? spec.value("donor_pixels_per_m", 3500.0) : 3500.0;
    const double donorYawDeg = spec.is_object() ? spec.value("donor_yaw_deg", 90.0) : 90.0;
    const int pad = spec.is_object() ? spec.value("atlas_padding_px", 3) : 3;

    if (std::abs(donorYawDeg - 90.0) > 1e-8) throw std::runtime_error("Canonical donor requires a side projection");
    if (donorSide * targetSide != -1 || scale <= 0.0 || ppm <= 0.0 || feather <= 0.0) {
        throw std::runtime_error("Invalid projection-seam region configuration");
    }

    // If `profile_polygon_px` is not provided in `spec`, auto-detect the projection seam on `targetSide`
    // by comparing unlit base-color step gradients against continuous surface geometry!
    std::vector<Point2> poly;
    std::vector<Point2> scar;
    std::vector<std::vector<Point2>> donorMarks;
    if (explicitPoly) {
        poly = spec.at("profile_polygon_px").get<std::vector<Point2>>();
        if (spec.contains("observed_scar_profile_px")) scar = spec.at("observed_scar_profile_px").get<std::vector<Point2>>();
        if (spec.contains("donor_marks_profile_px")) donorMarks = spec.at("donor_marks_profile_px").get<std::vector<std::vector<Point2>>>();
    } else {
        // Project targetSide into the profile canvas (`320x300`) to detect baked unlit seam vs continuous normal!
        constexpr int aw = 320, ah = 300;
        std::vector<double> tDepth(aw * ah, -1e9), tLuma(aw * ah, -1.0);
        std::vector<RGB> tNorm(aw * ah, {0, 0, 0});
        const bool hasNorm = at.contains("NORMAL");
        glbedit::Stream normS;
        if (hasNorm) normS = e.read(at.at("NORMAL"));
        for (size_t f = 0; f + 2 < inds.count; f += 3) {
            std::array<RGB, 3> v{}, nrm{};
            std::array<Point2, 3> t{}, xy{};
            for (size_t k = 0; k < 3; ++k) {
                const size_t ix = size_t(inds.at(f + k, 0));
                v[k] = {pos.at(ix, 0), pos.at(ix, 1), pos.at(ix, 2)};
                if (hasNorm) nrm[k] = {normS.at(ix, 0), normS.at(ix, 1), normS.at(ix, 2)};
                t[k] = {uv.at(ix, 0), uv.at(ix, 1)};
                xy[k] = {org[0] - v[k][2] * scale, org[1] + (centerY - v[k][1]) * scale};
            }
            if (!hasNorm) {
                const RGB e1 = {v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]};
                const RGB e2 = {v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]};
                RGB fn = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                const double fl = std::max(1e-12, std::sqrt(fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2]));
                fn = {fn[0] / fl, fn[1] / fl, fn[2] / fl};
                nrm = {fn, fn, fn};
            }
            if (std::max({v[0][1], v[1][1], v[2][1]}) < yr[0] || std::min({v[0][1], v[1][1], v[2][1]}) > yr[1]) continue;
            if (v[0][0] * targetSide <= 0.02 && v[1][0] * targetSide <= 0.02 && v[2][0] * targetSide <= 0.02) continue;
            rasterTri2D(xy, aw, ah, [&](int x, int y, RGB b) {
                const double d = (b[0] * v[0][0] + b[1] * v[1][0] + b[2] * v[2][0]) * targetSide;
                const size_t idxPx = size_t(y) * aw + size_t(x);
                if (d > tDepth[idxPx]) {
                    tDepth[idxPx] = d;
                    const Point2 uvc = {b[0] * t[0][0] + b[1] * t[1][0] + b[2] * t[2][0],
                                        b[0] * t[0][1] + b[1] * t[1][1] + b[2] * t[2][1]};
                    tLuma[idxPx] = lumaRGB(sampleTexelRGB(uvc));
                    tNorm[idxPx] = {b[0] * nrm[0][0] + b[1] * nrm[1][0] + b[2] * nrm[2][0],
                                    b[0] * nrm[0][1] + b[1] * nrm[1][1] + b[2] * nrm[2][1],
                                    b[0] * nrm[0][2] + b[1] * nrm[1][2] + b[2] * nrm[2][2]};
                }
            });
        }
        int xMinS = aw, xMaxS = -1, yMinS = ah, yMaxS = -1, seamHits = 0;
        for (int y = 4; y < ah - 4; ++y) {
            for (int x = 4; x < aw - 4; ++x) {
                const size_t p0 = size_t(y) * aw + size_t(x - 2), p1 = size_t(y) * aw + size_t(x + 2);
                if (tLuma[p0] < 0.0 || tLuma[p1] < 0.0) continue;
                if (std::abs(tDepth[p0] - tDepth[p1]) > 0.012) continue; // genuine geometric silhouette step, not a baked seam!
                const double nDot = tNorm[p0][0] * tNorm[p1][0] + tNorm[p0][1] * tNorm[p1][1] + tNorm[p0][2] * tNorm[p1][2];
                if (nDot < 0.82) continue; // sharp crease, not smooth skin!
                if (std::abs(tLuma[p0] - tLuma[p1]) > 38.0 && std::min(tLuma[p0], tLuma[p1]) < 42.0 && std::max(tLuma[p0], tLuma[p1]) > 70.0) {
                    xMinS = std::min(xMinS, x);
                    xMaxS = std::max(xMaxS, x);
                    yMinS = std::min(yMinS, y);
                    yMaxS = std::max(yMaxS, y);
                    ++seamHits;
                }
            }
        }
        if (seamHits >= 12) {
            const double padX = 28.0, padY = 22.0;
            const double x0 = std::max(4.0, xMinS - padX), x1 = std::min(double(aw - 5), xMaxS + padX);
            const double y0 = std::max(4.0, yMinS - padY), y1 = std::min(double(ah - 5), yMaxS + padY);
            poly = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        }
    }
    if (explicitPoly && poly.size() < 3) throw std::runtime_error("Invalid projection-seam polygon");

    size_t changedSkin = 0;
    size_t padded = 0;
    if (poly.size() >= 3) {
    const double angle = donorYawDeg * std::acos(-1.0) / 180.0, cs = std::cos(angle), sn = std::sin(angle);
    const int rw = int(std::ceil(ppm * 0.56)), rh = int(std::ceil(ppm * (yr[1] - yr[0] + 0.08)));
    struct DonorSample {
        Point2 uv{};
        double depth{-1e8};
    };
    std::vector<DonorSample> donor(size_t(rw) * size_t(rh));
    auto project = [&](RGB v) -> Point2 {
        return {rw * 0.5 + (v[0] * donorSide * cs - v[2] * sn) * ppm, (yr[1] + 0.04 - v[1]) * ppm};
    };
    auto visitTris = [&](auto&& fn) {
        for (size_t f = 0; f + 2 < inds.count; f += 3) {
            std::array<RGB, 3> v{};
            std::array<Point2, 3> t{};
            for (size_t k = 0; k < 3; ++k) {
                const size_t ix = size_t(inds.at(f + k, 0));
                v[k] = {pos.at(ix, 0), pos.at(ix, 1), pos.at(ix, 2)};
                t[k] = {uv.at(ix, 0), uv.at(ix, 1)};
            }
            fn(v, t);
        }
    };

    visitTris([&](const auto& v, const auto& t) {
        if (std::max({v[0][1], v[1][1], v[2][1]}) < yr[0] - 0.04 || std::min({v[0][1], v[1][1], v[2][1]}) > yr[1] + 0.04) return;
        const std::array<Point2, 3> xy = {project(v[0]), project(v[1]), project(v[2])};
        rasterTri2D(xy, rw, rh, [&](int x, int y, RGB b) {
            double d = 0.0;
            Point2 u{};
            for (size_t k = 0; k < 3; ++k) {
                d += b[k] * (v[k][0] * donorSide * sn + v[k][2] * cs);
                for (size_t j = 0; j < 2; ++j) u[j] += b[k] * t[k][j];
            }
            auto& sample = donor[size_t(y) * size_t(rw) + size_t(x)];
            if (d > sample.depth) sample = {u, d};
        });
    });

    // Assemble the donor in canonical side projection and suppress side-specific donor marks via 2D harmonic relaxation!
    double polyMaxX = 250.0, polyMaxY = 275.0;
    for (const auto& pt : poly) {
        polyMaxX = std::max(polyMaxX, pt[0] + 16.0);
        polyMaxY = std::max(polyMaxY, pt[1] + 16.0);
    }
    int cw = std::max(260, int(std::ceil(polyMaxX)));
    int ch = std::max(285, int(std::ceil(polyMaxY)));
    if (spec.is_object() && spec.contains("canvas_size_px") && spec.at("canvas_size_px").size() == 2) {
        cw = spec.at("canvas_size_px")[0].get<int>();
        ch = spec.at("canvas_size_px")[1].get<int>();
    }

    std::vector<RGB> clean(size_t(cw) * size_t(ch), {0, 0, 0});
    std::vector<uint8_t> validDonor(size_t(cw) * size_t(ch), 0);
    std::vector<int> solve;
    auto marksMargin = [&](Point2 v) -> double {
        double d = -1e9;
        for (const auto& m : donorMarks) d = std::max(d, signedMargin(v, m));
        return d;
    };
    for (int y = 0; y < ch; ++y) {
        for (int x = 0; x < cw; ++x) {
            const RGB q{0.0, centerY - (y - org[1]) / scale, (org[0] - x) / scale};
            const Point2 screen = project(q);
            const int dx = std::clamp(int(std::lround(screen[0])), 0, rw - 1);
            const int dy = std::clamp(int(std::lround(screen[1])), 0, rh - 1);
            const auto& hit = donor[size_t(dy) * size_t(rw) + size_t(dx)];
            const int n = y * cw + x;
            if (hit.depth < -1.0) continue;
            validDonor[size_t(n)] = 1;
            clean[size_t(n)] = sampleTexelRGB(hit.uv);
            if (x > 0 && x + 1 < cw && y > 0 && y + 1 < ch && marksMargin(Point2{double(x), double(y)}) > -6.0) {
                solve.push_back(n);
            }
        }
    }

    const auto grain = clean;
    for (int sweep = 0; sweep < 620; ++sweep) {
        for (int idx : solve) {
            for (size_t c = 0; c < 3; ++c) {
                clean[size_t(idx)][c] = 0.25 * (clean[size_t(idx - 1)][c] + clean[size_t(idx + 1)][c] +
                                                clean[size_t(idx - cw)][c] + clean[size_t(idx + cw)][c]);
            }
        }
    }

    // Select a clean unmarked cheek skin patch inside `poly \ donorMarks` for high-frequency grain residual
    // (or use explicit `grain_patch_px: [x0, y0, halfW, halfH]` if provided).
    int gx0 = 0, gy0 = 0, gw = 19, gh = 28;
    if (spec.is_object() && spec.contains("grain_patch_px") && spec.at("grain_patch_px").size() == 4) {
        gx0 = spec.at("grain_patch_px")[0].get<int>();
        gy0 = spec.at("grain_patch_px")[1].get<int>();
        gw = std::max(4, spec.at("grain_patch_px")[2].get<int>());
        gh = std::max(4, spec.at("grain_patch_px")[3].get<int>());
    } else {
        double bestClear = -1e9;
        int bestCx = cw / 2, bestCy = ch / 2;
        for (int y = 20; y < ch - 20; ++y) {
            for (int x = 20; x < cw - 20; ++x) {
                if (!validDonor[size_t(y * cw + x)]) continue;
                const Point2 pt{double(x), double(y)};
                const double inPoly = signedMargin(pt, poly);
                const double outMarks = donorMarks.empty() ? 50.0 : -marksMargin(pt);
                const double score = std::min(inPoly, outMarks);
                if (score > bestClear) {
                    bestClear = score;
                    bestCx = x;
                    bestCy = y;
                }
            }
        }
        gw = std::clamp(int(std::floor(std::max(6.0, bestClear - 4.0))), 6, 19);
        gh = std::clamp(int(std::floor(std::max(6.0, bestClear - 4.0))), 6, 28);
        gx0 = std::clamp(bestCx - gw / 2, 4, std::max(4, cw - gw - 5));
        gy0 = std::clamp(bestCy - gh / 2, 4, std::max(4, ch - gh - 5));
    }

    auto reflectCoord = [](int x, int n) {
        x %= 2 * n;
        if (x < 0) x += 2 * n;
        return x <= n ? x : 2 * n - x;
    };
    for (int idx : solve) {
        const int x = idx % cw, y = idx / cw;
        const int sx = std::clamp(gx0 + reflectCoord(x, gw), 3, cw - 4);
        const int sy = std::clamp(gy0 + reflectCoord(y, gh), 3, ch - 4);
        const int src = sy * cw + sx;
        for (size_t c = 0; c < 3; ++c) {
            double low = 0.0;
            for (int j = -3; j <= 3; ++j)
                for (int i = -3; i <= 3; ++i) low += grain[size_t(src + j * cw + i)][c] / 49.0;
            clean[size_t(idx)][c] += 0.72 * (grain[size_t(src)][c] - low);
        }
    }

    struct SheetGuardPoly {
        Vec3 right{}, up{};
        double oxSheet{}, oySheet{}, ppm{};
        std::vector<Point2> poly;
    };
    std::vector<SheetGuardPoly> sheetGuards;
    if (spec.is_object() && spec.contains("protect_polygons") && spec.at("protect_polygons").is_array() &&
        views.is_object() && views.contains("views")) {
        const auto loadedViews = loadReviewViews(views, baseDir, false);
        auto unitV = [](Vec3 v) {
            const double l = std::hypot(v.x, std::hypot(v.y, v.z));
            return l > 1e-15 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 0, 1};
        };
        auto crossV = [](Vec3 u, Vec3 v) { return Vec3{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x}; };
        for (const auto& pp : spec.at("protect_polygons")) {
            const std::string vn = pp.value("view", std::string("front"));
            for (const auto& rv : loadedViews) {
                if (rv.camera.name != vn) continue;
                const Vec3 tw = unitV(rv.camera.towardCamera);
                const Vec3 rt = unitV(crossV(rv.camera.up, tw));
                const Vec3 upv = unitV(crossV(tw, rt));
                SheetGuardPoly sg{rt, upv, rv.cropX + rv.camera.originX, rv.cropY + rv.camera.originY,
                                  rv.camera.pixelsPerMeter, pp.at("polygon").get<std::vector<Point2>>()};
                if (sg.poly.size() >= 3) sheetGuards.push_back(std::move(sg));
                break;
            }
        }
    }

    std::vector<uint8_t> occupied(size_t(w) * size_t(h), 0), changed(size_t(w) * size_t(h), 0);
    std::vector<int> active;

    visitTris([&](const auto& v, const auto& t) {
        std::array<Point2, 3> xy{};
        for (size_t k = 0; k < 3; ++k) xy[k] = {t[k][0] * w - 0.5, t[k][1] * h - 0.5};
        const bool candidate = std::min({v[0][1], v[1][1], v[2][1]}) < yr[1] && std::max({v[0][1], v[1][1], v[2][1]}) > yr[0];
        rasterTri2D(xy, w, h, [&](int x, int y, RGB b) {
            const int ix = y * w + x;
            occupied[size_t(ix)] = 1;
            if (!candidate) return;
            RGB q{};
            for (size_t k = 0; k < 3; ++k)
                for (size_t j = 0; j < 3; ++j) q[j] += b[k] * v[k][j];
            double a = sStep(fade[0], fade[1], targetSide * q[0]);
            if (a <= 0.0 || q[1] < yr[0] || q[1] > yr[1]) return;
            const Point2 view = {org[0] - q[2] * scale, org[1] + (centerY - q[1]) * scale};
            a *= sStep(-feather, feather, signedMargin(view, poly));
            if (a <= 0.0) return;

            // Protect any deliberate front-observed scar or Set-of-Mark facial marking (`protect_polygons`)!
            if (scar.size() >= 2) {
                auto next = std::upper_bound(scar.begin(), scar.end(), view[1], [](double yv, const Point2& s) { return yv < s[0]; });
                if (next != scar.begin() && next != scar.end()) {
                    const auto& a0 = *(next - 1);
                    const auto& a1 = *next;
                    const double tt = (view[1] - a0[0]) / std::max(1e-9, a1[0] - a0[0]);
                    const double frontScarZ = (1.0 - tt) * a0[1] + tt * a1[1];
                    a *= sStep(frontScarZ + 6.0, frontScarZ + 19.0, view[0]);
                }
            }
            for (const auto& sg : sheetGuards) {
                const double sx = sg.oxSheet + sg.ppm * (q[0] * sg.right.x + q[1] * sg.right.y + q[2] * sg.right.z);
                const double sy = sg.oySheet - sg.ppm * (q[0] * sg.up.x + q[1] * sg.up.y + q[2] * sg.up.z);
                a *= (1.0 - featheredRegion(sx, sy, sg.poly, 3.5));
            }
            if (a <= 0.0) return;

            q[0] *= -1.0;
            auto donorColor = [&](RGB world, RGB& col) -> bool {
                const Point2 pxy = project(world);
                const int xx = int(std::floor(pxy[0])), yy = int(std::floor(pxy[1]));
                if (xx < 0 || yy < 0 || xx + 1 >= rw || yy + 1 >= rh) return false;
                double total = 0.0;
                for (int j = 0; j < 2; ++j)
                    for (int i = 0; i < 2; ++i) {
                        const auto& s = donor[size_t(yy + j) * size_t(rw) + size_t(xx + i)];
                        if (s.depth < -1.0) continue;
                        const double fx = pxy[0] - xx, fy = pxy[1] - yy;
                        const double weight = (i ? fx : 1.0 - fx) * (j ? fy : 1.0 - fy);
                        const RGB c = sampleTexelRGB(s.uv);
                        for (size_t n = 0; n < 3; ++n) col[n] += c[n] * weight;
                        total += weight;
                    }
                if (total < 0.98) return false;
                for (double& cv : col) cv /= total;
                return true;
            };

            RGB col{};
            if (!donorColor(q, col)) return;
            if (!donorMarks.empty()) {
                const double residualWeight = sStep(-6.0, -1.0, marksMargin(view));
                if (residualWeight > 0.0) {
                    const double gx = std::clamp(view[0], 0.0, double(cw - 1));
                    const double gy = std::clamp(view[1], 0.0, double(ch - 1));
                    const int ipx = int(gx), ipy = int(gy);
                    RGB patch{};
                    for (int j = 0; j < 2; ++j)
                        for (int i = 0; i < 2; ++i) {
                            const int cx = std::min(cw - 1, ipx + i), cy = std::min(ch - 1, ipy + j);
                            const double weight = (i ? gx - ipx : 1.0 + ipx - gx) * (j ? gy - ipy : 1.0 + ipy - gy);
                            for (size_t c = 0; c < 3; ++c) patch[c] += weight * clean[size_t(cy * cw + cx)][c];
                        }
                    for (size_t c = 0; c < 3; ++c) col[c] += residualWeight * (patch[c] - col[c]);
                }
            }

            bool differs = false;
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t base = original[size_t(4 * ix) + c];
                const uint8_t val = uint8_t(std::clamp(int(std::lround((1.0 - a) * base + a * col[c])), 0, 255));
                art.rgba[size_t(4 * ix) + c] = val;
                differs |= (val != base);
            }
            if (differs && !changed[size_t(ix)]) {
                active.push_back(ix);
                changed[size_t(ix)] = 1;
                ++changedSkin;
            }
        });
    });

    // Repeat finished border into unused atlas padding for clean bilinear filtering across UV seams!
    for (int ring = 0; ring < pad; ++ring) {
        std::vector<int> next;
        for (int ix : active) {
            const int x = ix % w, y = ix / w;
            for (const auto& d : std::array<std::array<int, 2>, 4>{{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}}) {
                const int nx = x + d[0], ny = y + d[1];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const int n = ny * w + nx;
                if (occupied[size_t(n)] || changed[size_t(n)]) continue;
                for (size_t c = 0; c < 3; ++c) art.rgba[size_t(n * 4) + c] = art.rgba[size_t(ix * 4) + c];
                changed[size_t(n)] = 1;
                next.push_back(n);
                ++padded;
            }
        }
        active.swap(next);
    }
    } // end if (poly.size() >= 3)

    // Sub-pass B: Same-limb front/rear circumferential sleeve/wrap course registration on the unseen profile side!
    // When only one profile side is drawn, `reference-paint` on the unseen forearm's lateral sector (`theta in [42, 138] deg`)
    // can inherit a wrap stripe from the opposite arm's profile height. Check front vs. rear course alignment on the
    // `targetSide` forearm alone (gated by skin ownership `weight > 0.45`) and monotonically bridge same-arm front & rear wedges!
    size_t changedSleeve = 0, paddedSleeve = 0;
    J sleeveReport = J::object();
    const bool allowSleeveReg = !explicitPoly && (!spec.is_object() || spec.value("register_sleeve_courses", true));
    if (allowSleeveReg && at.contains("JOINTS_0") && at.contains("WEIGHTS_0") &&
        g.contains("skins") && !g["skins"].empty() && views.is_object() && views.contains("views")) {
        const auto jStream = e.read(at.at("JOINTS_0"));
        const auto wStream = e.read(at.at("WEIGHTS_0"));
        const auto& skinJoints = g["skins"][0].at("joints");
        const std::string sidePrefix = (targetSide < 0) ? "Right" : "Left";
        std::set<int> armJointIds;
        for (size_t k = 0; k < skinJoints.size(); ++k) {
            const std::string jName = g.at("nodes").at(skinJoints[k].get<size_t>()).value("name", std::string());
            if (jName.rfind(sidePrefix, 0) == 0 &&
                (jName.find("ForeArm") != std::string::npos || jName.find("Hand") != std::string::npos ||
                 jName.find("Elbow") != std::string::npos)) {
                armJointIds.insert(int(k));
            }
        }
        double frontOy = 865.0, frontPpm = 471.91;
        for (const auto& rv : loadReviewViews(views, baseDir, false)) {
            if (rv.camera.name == "front") {
                frontOy = rv.cropY + rv.camera.originY;
                frontPpm = rv.camera.pixelsPerMeter;
                break;
            }
        }
        if (!armJointIds.empty() && frontPpm > 50.0) {
            std::vector<double> vWeight(pos.count, 0.0), vRow(pos.count, 0.0);
            double minArmRow = 1e9, maxArmRow = -1e9;
            size_t armVertCount = 0;
            for (size_t vi = 0; vi < pos.count; ++vi) {
                double wt = 0.0;
                for (int k = 0; k < 4; ++k)
                    if (armJointIds.count(int(std::lround(jStream.at(vi, k))))) wt += wStream.at(vi, k);
                vWeight[vi] = wt;
                vRow[vi] = frontOy - pos.at(vi, 1) * frontPpm;
                if (wt > 0.45 && pos.at(vi, 0) * targetSide > 0.12 * bodyH) {
                    minArmRow = std::min(minArmRow, vRow[vi]);
                    maxArmRow = std::max(maxArmRow, vRow[vi]);
                    ++armVertCount;
                }
            }
            if (armVertCount >= 80 && maxArmRow - minArmRow >= 45.0) {
                // Fit cross-section centers & radii `[row, cx, cz, rx, rz]` every 10 sheet rows along the forearm.
                struct ArmSec { double row, cx, cz, rx, rz; };
                std::vector<ArmSec> secs;
                for (double r = minArmRow + 6.0; r <= maxArmRow - 6.0; r += 10.0) {
                    std::vector<double> xs, zs;
                    for (size_t vi = 0; vi < pos.count; ++vi) {
                        if (vWeight[vi] > 0.45 && pos.at(vi, 0) * targetSide > 0.12 * bodyH && std::abs(vRow[vi] - r) < 6.5) {
                            xs.push_back(pos.at(vi, 0));
                            zs.push_back(pos.at(vi, 2));
                        }
                    }
                    if (xs.size() < 8) continue;
                    std::sort(xs.begin(), xs.end());
                    std::sort(zs.begin(), zs.end());
                    const double xLo = xs[xs.size() / 20], xHi = xs[xs.size() * 19 / 20];
                    const double zLo = zs[zs.size() / 20], zHi = zs[zs.size() * 19 / 20];
                    secs.push_back({r, 0.5 * (xLo + xHi), 0.5 * (zLo + zHi),
                                    std::max(0.015, 0.5 * (xHi - xLo)), std::max(0.015, 0.5 * (zHi - zLo))});
                }
                if (secs.size() >= 4) {
                    auto interpSec = [&](double row) -> ArmSec {
                        if (row <= secs.front().row) return secs.front();
                        if (row >= secs.back().row) return secs.back();
                        size_t hi = 1;
                        while (hi + 1 < secs.size() && secs[hi].row < row) ++hi;
                        const double f = std::clamp((row - secs[hi - 1].row) / std::max(1e-6, secs[hi].row - secs[hi - 1].row), 0.0, 1.0);
                        return {row,
                                secs[hi - 1].cx + (secs[hi].cx - secs[hi - 1].cx) * f,
                                secs[hi - 1].cz + (secs[hi].cz - secs[hi - 1].cz) * f,
                                secs[hi - 1].rx + (secs[hi].rx - secs[hi - 1].rx) * f,
                                secs[hi - 1].rz + (secs[hi].rz - secs[hi - 1].rz) * f};
                    };
                    std::vector<double> vAng(pos.count, 0.0), vRad(pos.count, 0.0);
                    std::vector<uint8_t> vGood(pos.count, 0);
                    for (size_t vi = 0; vi < pos.count; ++vi) {
                        const ArmSec sc = interpSec(vRow[vi]);
                        const double dx = double(targetSide) * (pos.at(vi, 0) - sc.cx) / sc.rx;
                        const double dz = (pos.at(vi, 2) - sc.cz) / sc.rz;
                        vAng[vi] = std::atan2(dx, dz) * 180.0 / std::acos(-1.0);
                        vRad[vi] = std::hypot(dx, dz);
                        if (vWeight[vi] > 0.45 && double(targetSide) * pos.at(vi, 0) > 0.12 * bodyH && vRad[vi] < 1.85)
                            vGood[vi] = 1;
                    }
                    const double r0 = minArmRow - 8.0;
                    const int ringW = 720; // 2 px per deg across [-180, 180]
                    const int ringH = std::clamp(int(std::ceil((maxArmRow - r0 + 8.0) * 2.0)), 64, 520);
                    constexpr double pScale = 2.0;
                    std::vector<RGB> ring(size_t(ringW) * size_t(ringH), {0, 0, 0});
                    std::vector<double> ringDep(size_t(ringW) * size_t(ringH), -100.0);
                    const auto curSnap = art.rgba;
                    auto sampleCurUV = [&](Point2 t) -> RGB {
                        RGB col{};
                        const double x = std::clamp(t[0] * w - 0.5, 0.0, double(w - 1));
                        const double y = std::clamp(t[1] * h - 0.5, 0.0, double(h - 1));
                        const int a = int(x), b = int(y);
                        for (int j = 0; j < 2; ++j)
                            for (int i = 0; i < 2; ++i) {
                                const double wt = (i ? x - a : 1.0 - x + a) * (j ? y - b : 1.0 - y + b);
                                const auto* c = &curSnap[size_t(4 * (std::min(h - 1, b + j) * w + std::min(w - 1, a + i)))];
                                for (size_t n = 0; n < 3; ++n) col[n] += c[n] * wt;
                            }
                        return col;
                    };

                    for (size_t f = 0; f + 2 < inds.count; f += 3) {
                        const size_t i0 = size_t(inds.at(f, 0)), i1 = size_t(inds.at(f + 1, 0)), i2 = size_t(inds.at(f + 2, 0));
                        if (!vGood[i0] || !vGood[i1] || !vGood[i2]) continue;
                        std::array<Point2, 3> pol = {
                            Point2{(vAng[i0] + 180.0) * pScale, (vRow[i0] - r0) * pScale},
                            Point2{(vAng[i1] + 180.0) * pScale, (vRow[i1] - r0) * pScale},
                            Point2{(vAng[i2] + 180.0) * pScale, (vRow[i2] - r0) * pScale},
                        };
                        const double minX = std::min({pol[0][0], pol[1][0], pol[2][0]});
                        const double maxX = std::max({pol[0][0], pol[1][0], pol[2][0]});
                        if (maxX - minX > ringW * 0.5) {
                            for (auto& q : pol) if (q[0] < ringW * 0.5) q[0] += ringW;
                        }
                        const int xl = int(std::floor(std::min({pol[0][0], pol[1][0], pol[2][0]})));
                        const int xh = int(std::ceil(std::max({pol[0][0], pol[1][0], pol[2][0]})));
                        const int yl = std::max(0, int(std::floor(std::min({pol[0][1], pol[1][1], pol[2][1]}))));
                        const int yh = std::min(ringH - 1, int(std::ceil(std::max({pol[0][1], pol[1][1], pol[2][1]}))));
                        const double ab = pol[1][0] - pol[0][0], ay = pol[1][1] - pol[0][1];
                        const double ac = pol[2][0] - pol[0][0], cy = pol[2][1] - pol[0][1];
                        const double den = ab * cy - ay * ac;
                        if (std::abs(den) < 1e-7) continue;
                        for (int y = yl; y <= yh; ++y) {
                            for (int x = xl; x <= xh; ++x) {
                                const double s = ((x - pol[0][0]) * cy - (y - pol[0][1]) * ac) / den;
                                const double t = (ab * (y - pol[0][1]) - ay * (x - pol[0][0])) / den;
                                const double b0 = 1.0 - s - t;
                                if (s < -1e-4 || t < -1e-4 || b0 < -1e-4) continue;
                                const int wx = ((x % ringW) + ringW) % ringW;
                                const double rad = b0 * vRad[i0] + s * vRad[i1] + t * vRad[i2];
                                const size_t idx = size_t(y) * size_t(ringW) + size_t(wx);
                                if (rad > ringDep[idx]) {
                                    ringDep[idx] = rad;
                                    const Point2 uvc = {b0 * uv.at(i0, 0) + s * uv.at(i1, 0) + t * uv.at(i2, 0),
                                                        b0 * uv.at(i0, 1) + s * uv.at(i1, 1) + t * uv.at(i2, 1)};
                                    ring[idx] = sampleCurUV(uvc);
                                }
                            }
                        }
                    }

                    // Measure bright cloth stripe course center `courseRow(deg)` across angles `-30..+175 deg` (in 5-deg bins).
                    auto brightBandRow = [&](double degCenter, double& outRow, double& outContrast) -> bool {
                        std::vector<double> colLuma(size_t(ringH), 0.0), colCnt(size_t(ringH), 0.0);
                        for (int dy = int(std::lround(0.12 * ringH)); dy < int(std::lround(0.88 * ringH)); ++dy) {
                            for (int da = -4; da <= 4; ++da) {
                                int px = int(std::lround((degCenter + da * 0.5 + 180.0) * pScale));
                                px = ((px % ringW) + ringW) % ringW;
                                const size_t idx = size_t(dy) * size_t(ringW) + size_t(px);
                                if (ringDep[idx] > -50.0) {
                                    colLuma[size_t(dy)] += lumaRGB(ring[idx]);
                                    colCnt[size_t(dy)] += 1.0;
                                }
                            }
                        }
                        std::vector<double> validL;
                        for (size_t y = 0; y < size_t(ringH); ++y)
                            if (colCnt[y] >= 3.0) { colLuma[y] /= colCnt[y]; validL.push_back(colLuma[y]); }
                        if (validL.size() < 24) return false;
                        std::sort(validL.begin(), validL.end());
                        const double medL = validL[validL.size() / 2];
                        const double p85L = validL[validL.size() * 85 / 100];
                        outContrast = p85L - medL;
                        if (outContrast < 11.0) return false;
                        const double thresh = medL + 0.55 * outContrast;
                        double wSum = 0.0, rSum = 0.0;
                        for (size_t y = 0; y < size_t(ringH); ++y) {
                            if (colCnt[y] >= 3.0 && colLuma[y] > thresh) {
                                const double wv = colLuma[y] - thresh;
                                wSum += wv;
                                rSum += wv * (r0 + double(y) / pScale);
                            }
                        }
                        if (wSum <= 1e-6) return false;
                        outRow = rSum / wSum;
                        return true;
                    };

                    double rowFront = 0, conFront = 0, rowRear = 0, conRear = 0;
                    const bool okF = brightBandRow(22.0, rowFront, conFront);
                    const bool okB = brightBandRow(152.0, rowRear, conRear);
                    double maxLateralDev = 0.0, maxStep5Deg = 0.0;
                    if (okF && okB && std::abs(rowFront - rowRear) <= 28.0) {
                        double prevR = rowFront;
                        bool hasPrev = false;
                        for (double deg = 25.0; deg <= 150.0; deg += 5.0) {
                            double rObs = 0, cObs = 0;
                            if (!brightBandRow(deg, rObs, cObs)) continue;
                            const double rExp = rowFront + (rowRear - rowFront) * std::clamp((deg - 22.0) / (152.0 - 22.0), 0.0, 1.0);
                            if (deg >= 45.0 && deg <= 135.0) maxLateralDev = std::max(maxLateralDev, std::abs(rObs - rExp));
                            if (hasPrev) maxStep5Deg = std::max(maxStep5Deg, std::abs(rObs - prevR));
                            prevR = rObs;
                            hasPrev = true;
                        }
                    }
                    // Only intervene when a genuine lateral projection jump (> 10 sheet px) exists between front & rear of this sleeve!
                    if (okF && okB && (maxLateralDev > 10.0 || maxStep5Deg > 9.0)) {
                        auto lineAt = [&](double theta) {
                            const double u = std::clamp((theta - 26.0) / (148.0 - 26.0), 0.0, 1.0);
                            return rowFront + (rowRear - rowFront) * (u * u * (3.0 - 2.0 * u));
                        };
                        auto sampleRing = [&](double deg, double row, RGB& outCol) -> bool {
                            double fx = (deg + 180.0) * pScale;
                            while (fx < 0.0) fx += ringW;
                            while (fx >= ringW) fx -= ringW;
                            const double fy = std::clamp((row - r0) * pScale, 0.0, double(ringH - 1.001));
                            const int x0i = int(fx), y0i = int(fy);
                            const int x1i = (x0i + 1) % ringW, y1i = std::min(ringH - 1, y0i + 1);
                            const double tx = fx - x0i, ty = fy - y0i;
                            double wTot = 0.0;
                            outCol = {0, 0, 0};
                            for (int dy = 0; dy < 2; ++dy)
                                for (int dx = 0; dx < 2; ++dx) {
                                    const size_t idx = size_t(dy ? y1i : y0i) * size_t(ringW) + size_t(dx ? x1i : x0i);
                                    if (ringDep[idx] <= -50.0) continue;
                                    const double wt = (dx ? tx : 1.0 - tx) * (dy ? ty : 1.0 - ty);
                                    wTot += wt;
                                    for (int c = 0; c < 3; ++c) outCol[size_t(c)] += wt * ring[idx][size_t(c)];
                                }
                            if (wTot < 0.90) return false;
                            for (double& v : outCol) v /= wTot;
                            return true;
                        };
                        // Precompute local 5x5 low-pass on `ring` so high-frequency cloth weave is preserved without copying rivets.
                        std::vector<RGB> ringHi(ring.size(), {0, 0, 0});
                        for (int y = 2; y + 2 < ringH; ++y) {
                            for (int x = 0; x < ringW; ++x) {
                                const size_t cIdx = size_t(y) * size_t(ringW) + size_t(x);
                                if (ringDep[cIdx] <= -50.0) continue;
                                RGB avg{};
                                double cnt = 0.0;
                                for (int dy = -2; dy <= 2; ++dy)
                                    for (int dx = -2; dx <= 2; ++dx) {
                                        const int wx = ((x + dx) % ringW + ringW) % ringW;
                                        const size_t nIdx = size_t(y + dy) * size_t(ringW) + size_t(wx);
                                        if (ringDep[nIdx] > -50.0) {
                                            for (int c = 0; c < 3; ++c) avg[size_t(c)] += ring[nIdx][size_t(c)];
                                            cnt += 1.0;
                                        }
                                    }
                                if (cnt > 0.0) {
                                    for (int c = 0; c < 3; ++c)
                                        ringHi[cIdx][size_t(c)] = std::clamp(ring[cIdx][size_t(c)] - avg[size_t(c)] / cnt, -16.0, 16.0);
                                }
                            }
                        }
                        auto sampleHi = [&](double deg, double row) -> RGB {
                            int px = int(std::lround((deg + 180.0) * pScale));
                            px = ((px % ringW) + ringW) % ringW;
                            const int py = std::clamp(int(std::lround((row - r0) * pScale)), 0, ringH - 1);
                            return ringHi[size_t(py) * size_t(ringW) + size_t(px)];
                        };

                        const double angStart = 32.0, angFull = 48.0, angEnd = 132.0, angStop = 150.0;
                        const double fLim = 14.0, bLim = 166.0;
                        const double rowLo = minArmRow + 4.0, rowHi = maxArmRow - 4.0;
                        std::vector<uint8_t> occNonTarget(size_t(w) * size_t(h), 0);
                        std::vector<uint8_t> sleeveChanged(size_t(w) * size_t(h), 0);
                        std::vector<int> sleeveActive;

                        for (size_t f = 0; f + 2 < inds.count; f += 3) {
                            const size_t i0 = size_t(inds.at(f, 0)), i1 = size_t(inds.at(f + 1, 0)), i2 = size_t(inds.at(f + 2, 0));
                            const bool sel = vGood[i0] && vGood[i1] && vGood[i2] &&
                                             std::min({vAng[i0], vAng[i1], vAng[i2]}) < angStop + 5.0 &&
                                             std::max({vAng[i0], vAng[i1], vAng[i2]}) > angStart - 5.0 &&
                                             std::max({vAng[i0], vAng[i1], vAng[i2]}) - std::min({vAng[i0], vAng[i1], vAng[i2]}) < 140.0;
                            const std::array<Point2, 3> uvTri = {
                                Point2{uv.at(i0, 0) * w - 0.5, uv.at(i0, 1) * h - 0.5},
                                Point2{uv.at(i1, 0) * w - 0.5, uv.at(i1, 1) * h - 0.5},
                                Point2{uv.at(i2, 0) * w - 0.5, uv.at(i2, 1) * h - 0.5},
                            };
                            if (!sel) {
                                rasterTri2D(uvTri, w, h, [&](int x, int y, RGB) { occNonTarget[size_t(y * w + x)] = 1; });
                                continue;
                            }
                            rasterTri2D(uvTri, w, h, [&](int x, int y, RGB b) {
                                const double deg = b[0] * vAng[i0] + b[1] * vAng[i1] + b[2] * vAng[i2];
                                const double row = b[0] * vRow[i0] + b[1] * vRow[i1] + b[2] * vRow[i2];
                                const double wt = b[0] * vWeight[i0] + b[1] * vWeight[i1] + b[2] * vWeight[i2];
                                const double mAng = sStep(angStart, angFull, deg) * (1.0 - sStep(angEnd, angStop, deg));
                                const double mRow = sStep(rowLo, rowLo + 12.0, row) * (1.0 - sStep(rowHi - 12.0, rowHi, row));
                                const double amt = mAng * mRow * sStep(0.45, 0.75, wt);
                                if (amt <= 0.002) return;

                                // Monotone exponential donor angle compression prevents rivet duplication and weave reflection.
                                const double dFront = angStart + (fLim - angStart) * (1.0 - std::exp(-std::max(0.0, deg - angStart) / (angStart - fLim)));
                                const double dRear = angStop - (angStop - bLim) * (1.0 - std::exp(-std::max(0.0, angStop - deg) / (bLim - angStop)));
                                const double tgtCourse = lineAt(deg);
                                RGB ca{}, cb{};
                                const bool va = sampleRing(dFront, row + (lineAt(dFront) - tgtCourse), ca);
                                const bool vb = sampleRing(dRear, row + (lineAt(dRear) - tgtCourse), cb);
                                if (!va && !vb) return;
                                double tBlend = sStep(76.0, 112.0, deg);
                                if (va && !vb) tBlend = 0.0;
                                else if (vb && !va) tBlend = 1.0;

                                const double qf = std::clamp((deg - 58.0) * 0.90 + 8.0, -10.0, 32.0);
                                const double qb = std::clamp(148.0 + (deg - 95.0) * 0.85, 138.0, 172.0);
                                const RGB gf = sampleHi(qf, row + (lineAt(qf) - tgtCourse));
                                const RGB gb = sampleHi(qb, row + (lineAt(qb) - tgtCourse));
                                const int ix = y * w + x;
                                bool mod = false;
                                for (size_t c = 0; c < 3; ++c) {
                                    const double baseC = ca[c] * (1.0 - tBlend) + cb[c] * tBlend;
                                    const double grC = gf[c] * (1.0 - tBlend) + gb[c] * tBlend;
                                    const double regC = std::clamp(baseC + 0.88 * grC, 0.0, 255.0);
                                    const uint8_t oldB = curSnap[size_t(4 * ix) + c];
                                    const uint8_t newB = uint8_t(std::clamp(int(std::lround((1.0 - amt) * oldB + amt * regC)), 0, 255));
                                    art.rgba[size_t(4 * ix) + c] = newB;
                                    mod |= (newB != oldB);
                                }
                                if (mod && !sleeveChanged[size_t(ix)]) {
                                    sleeveChanged[size_t(ix)] = 1;
                                    sleeveActive.push_back(ix);
                                    ++changedSleeve;
                                }
                            });
                        }
                        // Pad 5 px into unoccupied UV chart margins only (protected non-target charts untouched!).
                        for (int ringIt = 0; ringIt < 5; ++ringIt) {
                            std::vector<int> next;
                            for (int ix : sleeveActive) {
                                const int x = ix % w, y = ix / w;
                                for (const auto& d : std::array<std::array<int, 2>, 4>{{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}}) {
                                    const int nx = x + d[0], ny = y + d[1];
                                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                                    const int n = ny * w + nx;
                                    if (occNonTarget[size_t(n)] || sleeveChanged[size_t(n)]) continue;
                                    for (size_t c = 0; c < 3; ++c) art.rgba[size_t(n * 4) + c] = art.rgba[size_t(ix * 4) + c];
                                    sleeveChanged[size_t(n)] = 1;
                                    next.push_back(n);
                                    ++paddedSleeve;
                                }
                            }
                            sleeveActive.swap(next);
                        }
                        if (changedSleeve > 0) {
                            sleeveReport = {{"limb", sidePrefix},
                                            {"front_course_row_px", std::round(rowFront * 100.0) / 100.0},
                                            {"rear_course_row_px", std::round(rowRear * 100.0) / 100.0},
                                            {"max_lateral_deviation_before_px", std::round(maxLateralDev * 100.0) / 100.0},
                                            {"registered_surface_texels", changedSleeve},
                                            {"texture_padding_texels", paddedSleeve},
                                            {"protected_opposite_limb", true}};
                            g["asset"]["extras"]["registered_limb_projection"] = sleeveReport;
                        }
                    }
                }
            }
        }
    }

    if (!changedSkin && !changedSleeve) {
        if (!explicitPoly) {
            e.write(outputGlb);
            return {{"schema", "forge.projection-seam-repair/1"}, {"ok", true}, {"skipped", poly.empty() ? "no_projection_seam_detected" : "no_texels_changed"}};
        }
        throw std::runtime_error("No owned texel in the projection-seam target region");
    }
    e.replaceImage(size_t(imageIndex), forge::detail::png(w, h, 4, 8, art.rgba), "image/png");
    if (changedSkin > 0) {
        g["asset"]["extras"]["reviewed_cheek_transfer"] = {{"owner", owner},
                                                           {"donor", "opposite observed cheek"},
                                                           {"inferred_side_x", targetSide},
                                                           {"observed_side_x", donorSide},
                                                           {"changed_surface_texels", changedSkin},
                                                           {"padded_texels", padded}};
    }
    e.write(outputGlb);
    J outReport = {{"schema", "forge.projection-seam-repair/1"},
                   {"ok", true},
                   {"owner", owner},
                   {"inferred", true},
                   {"changed_surface_texels", changedSkin + changedSleeve},
                   {"cheek_changed_surface_texels", changedSkin},
                   {"sleeve_changed_surface_texels", changedSleeve},
                   {"padded_texels", padded + paddedSleeve},
                   {"changed_image", imageIndex},
                   {"size", {w, h}},
                   {"target_x", targetSide},
                   {"source_x", donorSide}};
    if (!sleeveReport.empty()) outReport["sleeve_course_registration"] = sleeveReport;
    return outReport;
}

// ---------------------------------------------------------------------------
// 4. Enclosed Cloth Pinhole Alpha-MASK Cutouts (`applyClothPinholeMasks`)
// ---------------------------------------------------------------------------
nlohmann::json applyClothPinholeMasks(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& rawSpec, const std::string& outputGlb) {
    (void)views;
    (void)baseDir;
    const J& spec = (rawSpec.is_object() && rawSpec.contains("tabard_pinholes")) ? rawSpec.at("tabard_pinholes") : rawSpec;
    Editor ed(inputGlb);
    auto& g = ed.json;
    if (g.contains("asset") && g["asset"].contains("extras") && g["asset"]["extras"].contains("reviewed_cloth_pinhole_masks")) {
        ed.write(outputGlb);
        return {{"schema", "forge.cloth-pinhole-masks/1"}, {"ok", true}, {"skipped", "already_applied"}};
    }

    auto countImageRefs = [&](size_t imIdx) -> size_t {
        size_t cnt = 0;
        for (const auto& m : g.value("materials", J::array())) {
            if (!m.contains("pbrMetallicRoughness")) continue;
            const auto& pbr = m["pbrMetallicRoughness"];
            if (pbr.contains("baseColorTexture")) {
                const size_t ti = pbr["baseColorTexture"].at("index").get<size_t>();
                if (g.at("textures").at(ti).at("source").get<size_t>() == imIdx) ++cnt;
            }
        }
        return cnt;
    };

    J panelsOut = J::array();

    // Mode A: Explicit reviewed stencil coordinates (`owners`: { meshName: [{source_xy, pixels}, ...] })
    if (spec.is_object() && spec.contains("owners") && spec.at("owners").is_object()) {
        for (auto it = spec.at("owners").begin(); it != spec.at("owners").end(); ++it) {
            const std::string owner = it.key();
            auto meshIt = std::find_if(g.at("meshes").begin(), g.at("meshes").end(),
                                       [&](const J& q) { return q.value("name", std::string()) == owner; });
            if (meshIt == g.at("meshes").end() || meshIt->at("primitives").size() != 1) continue;
            auto& mat = g["materials"].at(meshIt->at("primitives")[0].at("material").get<size_t>());
            if (!mat.contains("pbrMetallicRoughness") || !mat["pbrMetallicRoughness"].contains("baseColorTexture")) continue;
            const size_t tex = mat["pbrMetallicRoughness"]["baseColorTexture"].at("index").get<size_t>();
            const size_t im = g.at("textures").at(tex).at("source").get<size_t>();
            if (countImageRefs(im) != 1) continue;
            ReviewImage art = decodeImage(ed, int(im));
            const int x0 = it.value().is_object() ? it.value().value("crop_x0", 0) : 0;
            const int y0 = it.value().is_object() ? it.value().value("crop_y0", 0) : 0;
            const J& list = it.value().is_array() ? it.value() : it.value().at("sites");
            std::set<size_t> changed;
            J sites = J::array();
            for (const auto& mask : list) {
                size_t count = 0;
                for (const auto& p : mask.at("pixels")) {
                    const int x = p[0].get<int>() - x0, y = p[1].get<int>() - y0;
                    if (x < 0 || y < 0 || x >= art.width || y >= art.height) continue;
                    const size_t k = size_t(y * art.width + x);
                    if (art.rgba[4 * k + 3] != 0) {
                        art.rgba[4 * k + 3] = 0;
                        changed.insert(k);
                        ++count;
                    }
                }
                if (count > 0) sites.push_back({{"source_xy", mask.value("source_xy", J::array())}, {"newly_open_alpha_texels", count}});
            }
            if (!changed.empty()) {
                mat["alphaMode"] = "MASK";
                mat["alphaCutoff"] = 0.5;
                ed.replaceImage(im, detail::png(size_t(art.width), size_t(art.height), 4, 8, art.rgba), "image/png");
                panelsOut.push_back({{"owner", owner}, {"image_index", im}, {"changed_alpha_texels", changed.size()}, {"sites", sites}});
            }
        }
    } else {
        // Mode B: General enclosed worn-rim pinhole detector on detached `forge_cloth` panels!
        // Only small interior dark openings (`4..68` texels) strictly inside occupied UV triangles (away from open mesh hems!)
        // and surrounded by a brighter worn rim (`rimLuma - holeLuma >= 12.5`) become glTF `MASK` alpha cutouts.
        std::set<int> clothMeshes;
        for (const auto& n : g.value("nodes", J::array())) {
            if (n.value("mesh", -1) >= 0 && n.contains("extras") && n["extras"].is_object() && n["extras"].value("forge_cloth", false))
                clothMeshes.insert(n.at("mesh").get<int>());
        }
        for (int mIdx : clothMeshes) {
            const auto& mesh = g.at("meshes").at(size_t(mIdx));
            if (mesh.at("primitives").size() != 1) continue;
            const auto& prim = mesh.at("primitives")[0];
            if (!prim.contains("material") || !prim.at("attributes").contains("TEXCOORD_0") || !prim.contains("indices")) continue;
            auto& mat = g["materials"].at(prim.at("material").get<size_t>());
            if (!mat.contains("pbrMetallicRoughness") || !mat["pbrMetallicRoughness"].contains("baseColorTexture")) continue;
            const size_t tex = mat["pbrMetallicRoughness"]["baseColorTexture"].at("index").get<size_t>();
            const size_t im = g.at("textures").at(tex).at("source").get<size_t>();
            if (countImageRefs(im) != 1) continue;

            ReviewImage art = decodeImage(ed, int(im));
            const int w = art.width, h = art.height;
            if (w < 24 || h < 24) continue;
            const auto uvS = ed.read(prim.at("attributes").at("TEXCOORD_0"));
            const auto idS = ed.read(prim.at("indices"));
            std::vector<uint8_t> occ(size_t(w) * size_t(h), 0);
            for (size_t f = 0; f + 2 < idS.count; f += 3) {
                std::array<Point2, 3> tri{};
                for (int k = 0; k < 3; ++k) {
                    const size_t vi = size_t(idS.at(f + size_t(k), 0));
                    tri[size_t(k)] = {uvS.at(vi, 0) * w - 0.5, uvS.at(vi, 1) * h - 0.5};
                }
                const int xl = std::max(0, int(std::floor(std::min({tri[0][0], tri[1][0], tri[2][0]}))));
                const int xh = std::min(w - 1, int(std::ceil(std::max({tri[0][0], tri[1][0], tri[2][0]}))));
                const int yl = std::max(0, int(std::floor(std::min({tri[0][1], tri[1][1], tri[2][1]}))));
                const int yh = std::min(h - 1, int(std::ceil(std::max({tri[0][1], tri[1][1], tri[2][1]}))));
                const double ab = tri[1][0] - tri[0][0], ay = tri[1][1] - tri[0][1];
                const double ac = tri[2][0] - tri[0][0], cy = tri[2][1] - tri[0][1];
                const double den = ab * cy - ay * ac;
                if (std::abs(den) < 1e-7) continue;
                for (int y = yl; y <= yh; ++y)
                    for (int x = xl; x <= xh; ++x) {
                        const double s = ((x - tri[0][0]) * cy - (y - tri[0][1]) * ac) / den;
                        const double t = (ab * (y - tri[0][1]) - ay * (x - tri[0][0])) / den;
                        if (s >= -1e-4 && t >= -1e-4 && 1.0 - s - t >= -1e-4) occ[size_t(y * w + x)] = 1;
                    }
            }
            // Erode `occ` by 5 texels so existing open mesh hems/notches and UV borders are excluded!
            std::vector<uint8_t> deepOcc(size_t(w) * size_t(h), 0);
            std::vector<double> lumas;
            for (int y = 5; y + 5 < h; ++y) {
                for (int x = 5; x + 5 < w; ++x) {
                    bool allIn = true;
                    for (int dy = -5; dy <= 5 && allIn; ++dy)
                        for (int dx = -5; dx <= 5 && allIn; ++dx)
                            if (!occ[size_t((y + dy) * w + (x + dx))]) allIn = false;
                    if (allIn) {
                        deepOcc[size_t(y * w + x)] = 1;
                        lumas.push_back(luma8(&art.rgba[size_t(y * w + x) * 4]));
                    }
                }
            }
            if (lumas.size() < 200) continue;
            std::sort(lumas.begin(), lumas.end());
            const double medL = lumas[lumas.size() / 2];
            const double darkCut = std::min(25.0, medL * 0.48);
            if (medL < 18.0) continue;

            std::vector<uint8_t> vis(size_t(w) * size_t(h), 0);
            std::set<size_t> changed;
            J sites = J::array();
            for (int y = 5; y + 5 < h; ++y) {
                for (int x = 5; x + 5 < w; ++x) {
                    const size_t start = size_t(y * w + x);
                    if (!deepOcc[start] || vis[start] || luma8(&art.rgba[4 * start]) > darkCut) continue;
                    std::vector<size_t> blob;
                    std::queue<size_t> q;
                    q.push(start);
                    vis[start] = 1;
                    bool touchesShallow = false;
                    double blobLumaSum = 0.0;
                    int sxSum = 0, sySum = 0;
                    while (!q.empty()) {
                        const size_t u = q.front();
                        q.pop();
                        blob.push_back(u);
                        blobLumaSum += luma8(&art.rgba[4 * u]);
                        const int ux = int(u % size_t(w)), uy = int(u / size_t(w));
                        sxSum += ux;
                        sySum += uy;
                        if (!deepOcc[u]) touchesShallow = true;
                        for (const auto& d : std::array<std::array<int, 2>, 4>{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}}) {
                            const int nx = ux + d[0], ny = uy + d[1];
                            if (nx < 1 || ny < 1 || nx + 1 >= w || ny + 1 >= h) { touchesShallow = true; continue; }
                            const size_t np = size_t(ny * w + nx);
                            if (vis[np] || luma8(&art.rgba[4 * np]) > darkCut) continue;
                            vis[np] = 1;
                            q.push(np);
                        }
                    }
                    if (touchesShallow || blob.size() < 4 || blob.size() > 68) continue;
                    // Verify brighter worn fabric rim (`1..3` texels around `blob`)!
                    std::set<size_t> blobSet(blob.begin(), blob.end()), rimSet;
                    for (size_t u : blob) {
                        const int ux = int(u % size_t(w)), uy = int(u / size_t(w));
                        for (int dy = -3; dy <= 3; ++dy)
                            for (int dx = -3; dx <= 3; ++dx) {
                                if (dx * dx + dy * dy > 9) continue;
                                const size_t rp = size_t((uy + dy) * w + (ux + dx));
                                if (!blobSet.count(rp) && occ[rp]) rimSet.insert(rp);
                            }
                    }
                    if (rimSet.size() < 8) continue;
                    double rimLumaSum = 0.0;
                    for (size_t rp : rimSet) rimLumaSum += luma8(&art.rgba[4 * rp]);
                    const double blobMean = blobLumaSum / double(blob.size());
                    const double rimMean = rimLumaSum / double(rimSet.size());
                    if (rimMean - blobMean < 12.0) continue; // dark weave shading, not a worn-rim puncture!
                    for (size_t u : blob) {
                        art.rgba[4 * u + 3] = 0;
                        changed.insert(u);
                    }
                    sites.push_back({{"uv_texel_center", {sxSum / int(blob.size()), sySum / int(blob.size())}},
                                     {"newly_open_alpha_texels", blob.size()},
                                     {"rim_contrast_8bit", std::round((rimMean - blobMean) * 10.0) / 10.0}});
                }
            }
            if (!changed.empty()) {
                mat["alphaMode"] = "MASK";
                mat["alphaCutoff"] = 0.5;
                ed.replaceImage(im, detail::png(size_t(w), size_t(h), 4, 8, art.rgba), "image/png");
                panelsOut.push_back({{"owner", mesh.value("name", std::string())},
                                     {"image_index", im},
                                     {"changed_alpha_texels", changed.size()},
                                     {"sites", sites}});
            }
        }
    }

    if (panelsOut.empty()) {
        ed.write(outputGlb);
        return {{"schema", "forge.cloth-pinhole-masks/1"}, {"ok", true}, {"skipped", "no_enclosed_pinholes_found"}};
    }
    J record = {{"method", "glTF MASK on enclosed worn-rim cloth pinholes; existing open mesh hems and RGB values preserved"},
                {"panels", panelsOut}};
    g["asset"]["extras"]["reviewed_cloth_pinhole_masks"] = record;
    ed.write(outputGlb);
    record["schema"] = "forge.cloth-pinhole-masks/1";
    record["ok"] = true;
    return record;
}

} // namespace forge
