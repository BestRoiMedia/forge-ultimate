#include "forge/Portable.hpp"
#include "forge/ReferenceFinish.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/SurfaceCheck.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {
namespace {

using J = nlohmann::json;
using glbedit::Editor;
using glbedit::Stream;
constexpr double kPi = 3.14159265358979323846;

double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
double r4(double v) { return std::round(v * 10000.0) / 10000.0; }

double smooth01(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

std::string toLowerAscii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vMul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
Vec3 vUnit(Vec3 a) {
    const double n = vLen(a);
    return n > 1e-15 ? vMul(a, 1.0 / n) : Vec3{0, 0, 1};
}

double medianOf(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

struct MeshData {
    int meshIdx{-1};
    std::string name;
    std::vector<Vec3> pos;
    std::vector<Vec3> norm;
    std::vector<uint32_t> tri;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    int dominantJoint{-1};
    int skinIdx{-1};
};

std::vector<MeshData> loadWorldMeshes(const Editor& ed) {
    const auto& g = ed.json;
    std::vector<MeshData> out;
    if (!g.contains("meshes")) return out;

    std::map<int, int> meshToNodeSkin;
    for (const auto& nd : g.value("nodes", J::array())) {
        if (nd.contains("mesh") && nd.contains("skin")) {
            meshToNodeSkin[nd.at("mesh").get<int>()] = nd.at("skin").get<int>();
        }
    }

    for (size_t mi = 0; mi < g["meshes"].size(); ++mi) {
        const auto& m = g["meshes"][mi];
        MeshData md;
        md.meshIdx = int(mi);
        md.name = m.value("name", "mesh_" + std::to_string(mi));
        if (meshToNodeSkin.count(int(mi))) md.skinIdx = meshToNodeSkin.at(int(mi));

        std::map<int, double> jointWeightSum;
        for (const auto& prim : m.value("primitives", J::array())) {
            if (!prim.contains("attributes") || !prim["attributes"].contains("POSITION") || !prim.contains("indices"))
                continue;
            const uint32_t baseV = uint32_t(md.pos.size());
            const Stream p = ed.read(prim["attributes"]["POSITION"]);
            const bool hasN = prim["attributes"].contains("NORMAL");
            const Stream n = hasN ? ed.read(prim["attributes"]["NORMAL"]) : Stream{};
            const Stream idx = ed.read(prim["indices"]);
            for (size_t vi = 0; vi < p.count; ++vi) {
                const Vec3 q{p.at(vi, 0), p.at(vi, 1), p.at(vi, 2)};
                md.pos.push_back(q);
                md.lo = {std::min(md.lo.x, q.x), std::min(md.lo.y, q.y), std::min(md.lo.z, q.z)};
                md.hi = {std::max(md.hi.x, q.x), std::max(md.hi.y, q.y), std::max(md.hi.z, q.z)};
                if (hasN && vi < n.count) md.norm.push_back({n.at(vi, 0), n.at(vi, 1), n.at(vi, 2)});
                else md.norm.push_back({0, 0, 1});
            }
            for (size_t k = 0; k + 2 < idx.count; k += 3) {
                md.tri.push_back(baseV + uint32_t(idx.at(k, 0)));
                md.tri.push_back(baseV + uint32_t(idx.at(k + 1, 0)));
                md.tri.push_back(baseV + uint32_t(idx.at(k + 2, 0)));
            }
            if (prim["attributes"].contains("JOINTS_0") && prim["attributes"].contains("WEIGHTS_0")) {
                const Stream j0 = ed.read(prim["attributes"]["JOINTS_0"]);
                const Stream w0 = ed.read(prim["attributes"]["WEIGHTS_0"]);
                for (size_t vi = 0; vi < std::min(j0.count, w0.count); ++vi)
                    for (size_t c = 0; c < 4; ++c)
                        if (w0.at(vi, c) > 1e-5) jointWeightSum[int(std::lround(j0.at(vi, c)))] += w0.at(vi, c);
            }
        }
        double bestW = -1.0;
        for (const auto& [jid, wsum] : jointWeightSum) {
            if (wsum > bestW) {
                bestW = wsum;
                md.dominantJoint = jid;
            }
        }
        if (!md.pos.empty() && !md.tri.empty()) out.push_back(std::move(md));
    }
    return out;
}

struct SliceLoopStats {
    bool valid{false};
    double widthMm{0.0};
    double depthMm{0.0};
    double depthFraction{0.0};
    double circularity{0.0};
    double areaMm2{0.0};
    double centerX{0.0};
    double centerZ{0.0};
};

// Exact horizontal plane slice at world `y` -> chains intersection segments into closed 2D `(x, z)` polygon loops
// and measures width, depth, depth/width fraction, and `4*pi*A / P^2` circularity (matching `handle_probe.py`).
SliceLoopStats measureHorizontalSlice(const MeshData& md, double yPlane) {
    using P2 = std::array<double, 2>;
    std::vector<std::pair<P2, P2>> segs;
    for (size_t t = 0; t + 2 < md.tri.size(); t += 3) {
        const Vec3 v[3] = {md.pos[md.tri[t]], md.pos[md.tri[t + 1]], md.pos[md.tri[t + 2]]};
        P2 pts[3];
        int cnt = 0;
        for (int e = 0; e < 3; ++e) {
            const Vec3 a = v[e], b = v[(e + 1) % 3];
            // Perturb exact vertex hits infinitesimally so planes never double-count shared vertices.
            const double ya = (std::abs(a.y - yPlane) < 1e-9) ? (yPlane + 1e-9) : a.y;
            const double yb = (std::abs(b.y - yPlane) < 1e-9) ? (yPlane + 1e-9) : b.y;
            if ((ya > yPlane) == (yb > yPlane)) continue;
            const double f = (yPlane - ya) / (yb - ya);
            if (cnt < 2) pts[cnt++] = {a.x + f * (b.x - a.x), a.z + f * (b.z - a.z)};
        }
        if (cnt == 2 && std::hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) > 1e-8)
            segs.push_back({pts[0], pts[1]});
    }
    if (segs.size() < 3) return {};

    // Chain undirected segments into closed loops by endpoint proximity (`<= 0.15 mm`).
    std::vector<uint8_t> used(segs.size(), 0);
    SliceLoopStats best;
    double bestArea = -1.0;

    for (size_t s0 = 0; s0 < segs.size(); ++s0) {
        if (used[s0]) continue;
        used[s0] = 1;
        std::vector<P2> poly = {segs[s0].first, segs[s0].second};
        bool grew = true;
        while (grew) {
            grew = false;
            const P2 tail = poly.back();
            double minD = 1.5e-4; // 0.15 mm stitch tolerance
            int bestIdx = -1;
            bool flipSeg = false;
            for (size_t j = 0; j < segs.size(); ++j) {
                if (used[j]) continue;
                const double d0 = std::hypot(segs[j].first[0] - tail[0], segs[j].first[1] - tail[1]);
                const double d1 = std::hypot(segs[j].second[0] - tail[0], segs[j].second[1] - tail[1]);
                if (d0 < minD) { minD = d0; bestIdx = int(j); flipSeg = false; }
                if (d1 < minD) { minD = d1; bestIdx = int(j); flipSeg = true; }
            }
            if (bestIdx >= 0) {
                used[size_t(bestIdx)] = 1;
                poly.push_back(flipSeg ? segs[size_t(bestIdx)].first : segs[size_t(bestIdx)].second);
                grew = true;
                if (std::hypot(poly.back()[0] - poly.front()[0], poly.back()[1] - poly.front()[1]) <= 1.5e-4 && poly.size() >= 4) {
                    poly.pop_back();
                    break;
                }
            }
        }
        if (poly.size() < 3) continue;
        double area2 = 0.0, perim = 0.0, cx = 0.0, cz = 0.0;
        double xLo = 1e30, xHi = -1e30, zLo = 1e30, zHi = -1e30;
        for (size_t i = 0; i < poly.size(); ++i) {
            const P2 a = poly[i], b = poly[(i + 1) % poly.size()];
            area2 += a[0] * b[1] - b[0] * a[1];
            perim += std::hypot(b[0] - a[0], b[1] - a[1]);
            cx += a[0];
            cz += a[1];
            xLo = std::min(xLo, a[0]); xHi = std::max(xHi, a[0]);
            zLo = std::min(zLo, a[1]); zHi = std::max(zHi, a[1]);
        }
        const double area = 0.5 * std::abs(area2);
        if (area <= 1e-8 || perim <= 1e-6 || xHi <= xLo + 1e-5) continue;
        if (area > bestArea) {
            bestArea = area;
            best.valid = true;
            best.widthMm = (xHi - xLo) * 1000.0;
            best.depthMm = (zHi - zLo) * 1000.0;
            best.depthFraction = (zHi - zLo) / (xHi - xLo);
            best.circularity = std::clamp(4.0 * kPi * area / (perim * perim), 0.0, 1.0);
            best.areaMm2 = area * 1e6;
            best.centerX = cx / double(poly.size());
            best.centerZ = cz / double(poly.size());
        }
    }
    return best;
}

// Measure swept-light gray contrast and optional high-frequency vertical ripple inside the central ROI of a close-up render.
struct SweptGrayMetrics {
    double sweptDeltaMean{0.0};
    double sweptDeltaP90{0.0};
    double topRakingEdgeContrast{0.0};
    double verticalRippleStd{0.0};
};

// The scene with only one named mesh drawn (everything else hidden), so a part's close-up is not judged by what
// happens to sit behind it.
ReviewScene sceneWithOnly(const ReviewScene& full, const std::string& meshName) {
    ReviewScene sub = full;
    sub.triangles.clear();
    sub.triangleMesh.clear();
    sub.triangleMaterial.clear();
    for (size_t t = 0; t < full.triangleMesh.size(); ++t) {
        if (full.triangleMesh[t] >= full.meshNames.size() || full.meshNames[full.triangleMesh[t]] != meshName) continue;
        sub.triangles.insert(sub.triangles.end(), {full.triangles[3 * t], full.triangles[3 * t + 1], full.triangles[3 * t + 2]});
        sub.triangleMesh.push_back(full.triangleMesh[t]);
        sub.triangleMaterial.push_back(full.triangleMaterial[t]);
    }
    return sub;
}

SweptGrayMetrics evaluateCloseUpRenders(const ReviewScene& scene, Vec3 centre, double widthM, double yawDeg, double pitchDeg,
                                        const std::string& savePrefix, bool alsoNormalMapRipple, double* outRippleRatio) {
    constexpr int W = 320, H = 320;
    auto renderPass = [&](bool clay, bool normMaps, Vec3 key) {
        ReviewPictureOptions opt;
        opt.width = W;
        opt.height = H;
        opt.centre = centre;
        opt.widthM = widthM;
        opt.yawDeg = yawDeg;
        opt.pitchDeg = pitchDeg;
        opt.clay = clay;
        opt.directPBR = !clay;
        opt.normalMaps = normMaps;
        opt.keyCamera = key;
        return renderReviewPicture(scene, opt);
    };

    const auto matRgb = renderPass(false, true, {-0.45, 0.55, 0.70});
    const auto grayL = renderPass(true, false, {-0.78, 0.42, 0.46});
    const auto grayR = renderPass(true, false, {0.78, 0.42, 0.46});
    const auto grayTop = renderPass(true, false, {0.06, 0.88, 0.47});

    if (!savePrefix.empty()) {
        std::filesystem::create_directories(std::filesystem::path(savePrefix).parent_path());
        writeReviewPNG(savePrefix + "-material.png", W, H, 3, matRgb);
        writeReviewPNG(savePrefix + "-gray-left.png", W, H, 3, grayL);
        writeReviewPNG(savePrefix + "-gray-right.png", W, H, 3, grayR);
        writeReviewPNG(savePrefix + "-gray-top.png", W, H, 3, grayTop);
    }

    auto lumaAt = [](const std::vector<uint8_t>& rgb, int x, int y) {
        const size_t i = (size_t(y) * W + size_t(x)) * 3;
        return (0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2]) / 255.0;
    };
    auto isFg = [](const std::vector<uint8_t>& rgb, int x, int y) {
        const size_t i = (size_t(y) * W + size_t(x)) * 3;
        // ReviewPicture background is uniform ~245..255 light neutral
        return !(rgb[i] >= 242 && rgb[i + 1] >= 242 && rgb[i + 2] >= 240);
    };

    SweptGrayMetrics m;
    std::vector<double> deltas, vertGrad;
    for (int y = H / 6; y < (5 * H) / 6; ++y) {
        for (int x = W / 6; x < (5 * W) / 6; ++x) {
            if (!isFg(grayL, x, y) || !isFg(grayL, x, std::max(0, y - 2)) || !isFg(grayL, x, std::min(H - 1, y + 2)))
                continue;
            deltas.push_back(std::abs(lumaAt(grayL, x, y) - lumaAt(grayR, x, y)));
            vertGrad.push_back(std::abs(lumaAt(grayTop, x, y + 1) - lumaAt(grayTop, x, y - 1)));
        }
    }
    if (!deltas.empty()) {
        double s = 0.0;
        for (double v : deltas) s += v;
        m.sweptDeltaMean = s / double(deltas.size());
        std::sort(deltas.begin(), deltas.end());
        m.sweptDeltaP90 = deltas[deltas.size() * 9 / 10];
    }
    if (!vertGrad.empty()) {
        std::sort(vertGrad.begin(), vertGrad.end());
        m.topRakingEdgeContrast = vertGrad[vertGrad.size() * 88 / 100];
    }

    auto measureRipple = [&](const std::vector<uint8_t>& img) {
        double sumLap = 0.0;
        size_t cnt = 0;
        for (int y = H / 4; y < (3 * H) / 4; ++y) {
            for (int x = W / 3; x < (2 * W) / 3; ++x) {
                if (!isFg(img, x, y - 2) || !isFg(img, x, y + 2)) continue;
                const double lap = std::abs(lumaAt(img, x, y - 2) - 2.0 * lumaAt(img, x, y) + lumaAt(img, x, y + 2));
                sumLap += lap;
                ++cnt;
            }
        }
        return cnt > 0 ? (sumLap / double(cnt)) : 0.0;
    };

    m.verticalRippleStd = measureRipple(grayTop);
    if (alsoNormalMapRipple && outRippleRatio) {
        const auto grayWithNorm = renderPass(true, true, {0.06, 0.88, 0.47});
        if (!savePrefix.empty()) writeReviewPNG(savePrefix + "-gray-normalmap-on.png", W, H, 3, grayWithNorm);
        const double ripOff = std::max(1e-4, m.verticalRippleStd);
        const double ripOn = measureRipple(grayWithNorm);
        *outRippleRatio = ripOn / ripOff;
    }
    return m;
}

int addCloseUpPngTexture(Editor& ed, const std::string& name, int w, int h, int channels, const std::vector<uint8_t>& pixels) {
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

std::array<double, 3> sampleSheetRGB(const ReviewImage& img, double sx, double sy) {
    if (img.width <= 0 || img.height <= 0 || img.rgba.empty()) return {138.0, 96.0, 58.0};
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

bool tryLoadFrontSheet(const J& views, const std::string& baseDir, ReviewImage& outSheet, ReviewView& outFront) {
    namespace fs = std::filesystem;
    if (!views.is_object() || !views.contains("views")) return false;
    try {
        const auto loaded = loadReviewViews(views, baseDir, false);
        auto it = std::find_if(loaded.begin(), loaded.end(), [](const ReviewView& v) { return v.camera.name == "front"; });
        if (it == loaded.end()) return false;
        outFront = *it;
        fs::path imgPath;
        if (views.contains("image")) {
            const fs::path p = views.at("image").get<std::string>();
            if (p.is_absolute() && fs::exists(p)) imgPath = p;
            else if (fs::exists(fs::path(baseDir) / p)) imgPath = fs::path(baseDir) / p;
        }
        if (imgPath.empty() && fs::exists(fs::path(baseDir) / "reference.png"))
            imgPath = fs::path(baseDir) / "reference.png";
        if (imgPath.empty()) return false;
        outSheet = loadReviewImage(imgPath.string());
        return !outSheet.rgba.empty();
    } catch (...) {
        return false;
    }
}

void writeSingleSkinnedPrimitive(Editor& ed, int targetMeshIdx, const std::string& meshName,
                                 const std::vector<Vec3>& pts, const std::vector<Vec3>& nrms,
                                 const std::vector<float>& uv, const std::vector<uint32_t>& idx,
                                 int matId, int skinIdx, int jointIdx, const J& extras = J::object()) {
    auto& g = ed.json;
    std::vector<float> pos32, nrm32;
    pos32.reserve(pts.size() * 3);
    nrm32.reserve(pts.size() * 3);
    for (size_t i = 0; i < pts.size(); ++i) {
        pos32.insert(pos32.end(), {float(pts[i].x), float(pts[i].y), float(pts[i].z)});
        const Vec3 u = vUnit(nrms[i]);
        nrm32.insert(nrm32.end(), {float(u.x), float(u.y), float(u.z)});
    }
    J attr = {{"POSITION", ed.addFloats(pos32, "VEC3", 34962, true)},
              {"NORMAL", ed.addFloats(nrm32, "VEC3", 34962)},
              {"TEXCOORD_0", ed.addFloats(uv, "VEC2", 34962)}};
    if (skinIdx >= 0 && jointIdx >= 0) {
        Stream js;
        js.type = "VEC4";
        js.components = 4;
        js.componentType = 5121;
        js.count = pts.size();
        js.values.assign(pts.size() * 4, 0.0);
        std::vector<float> ws(pts.size() * 4, 0.f);
        for (size_t i = 0; i < pts.size(); ++i) {
            js.values[i * 4] = double(jointIdx);
            ws[i * 4] = 1.f;
        }
        attr["JOINTS_0"] = ed.add(js, 34962);
        attr["WEIGHTS_0"] = ed.addFloats(ws, "VEC4", 34962);
    }
    J prim = {{"attributes", attr}, {"indices", ed.addIndices(idx, pts.size())}, {"material", matId}};
    if (targetMeshIdx >= 0 && size_t(targetMeshIdx) < g["meshes"].size()) {
        g["meshes"][size_t(targetMeshIdx)]["primitives"] = J::array({prim});
        if (!extras.empty()) {
            if (!g["meshes"][size_t(targetMeshIdx)].contains("extras") || !g["meshes"][size_t(targetMeshIdx)]["extras"].is_object())
                g["meshes"][size_t(targetMeshIdx)]["extras"] = J::object();
            for (auto it = extras.begin(); it != extras.end(); ++it)
                g["meshes"][size_t(targetMeshIdx)]["extras"][it.key()] = it.value();
        }
    } else {
        const int mId = int(g["meshes"].size()), nId = int(g["nodes"].size());
        J mObj = {{"name", meshName}, {"primitives", J::array({prim})}};
        if (!extras.empty()) mObj["extras"] = extras;
        g["meshes"].push_back(std::move(mObj));
        J node = {{"name", meshName}, {"mesh", mId}, {"extras", {{"forge_kind", "prop"}}}};
        if (skinIdx >= 0) node["skin"] = skinIdx;
        g["nodes"].push_back(std::move(node));
        g["scenes"][g.value("scene", 0)]["nodes"].push_back(nId);
    }
}

// Append a closed watertight torus ring (`majorR`, `minorR`, `arcRad <= 2*pi`; capped when open arc, welded when full 2*pi).
void appendClosedTorus(std::vector<Vec3>& pts, std::vector<Vec3>& nrms, std::vector<float>& uv, std::vector<uint32_t>& idx,
                       Vec3 center, Vec3 uAxis, Vec3 vAxis, Vec3 wAxis, double majorR, double minorR,
                       double startAngle, double endAngle, float uTex, float vTex) {
    const bool fullLoop = std::abs((endAngle - startAngle) - 2.0 * kPi) < 1e-4;
    const int nMaj = fullLoop ? 24 : 18;
    constexpr int nMin = 12;
    const uint32_t base = uint32_t(pts.size());
    const int rings = fullLoop ? nMaj : (nMaj + 1);
    for (int i = 0; i < rings; ++i) {
        const double th = startAngle + (endAngle - startAngle) * double(i) / double(nMaj);
        const Vec3 radial = vAdd(vMul(uAxis, std::cos(th)), vMul(vAxis, std::sin(th)));
        const Vec3 ringC = vAdd(center, vMul(radial, majorR));
        for (int j = 0; j < nMin; ++j) {
            const double ph = 2.0 * kPi * double(j) / double(nMin);
            const Vec3 nDir = vUnit(vAdd(vMul(radial, std::cos(ph)), vMul(wAxis, std::sin(ph))));
            pts.push_back(vAdd(ringC, vMul(nDir, minorR)));
            nrms.push_back(nDir);
            uv.insert(uv.end(), {uTex, vTex});
        }
    }
    for (int i = 0; i < nMaj; ++i) {
        const int i1 = fullLoop ? ((i + 1) % nMaj) : (i + 1);
        for (int j = 0; j < nMin; ++j) {
            const int j1 = (j + 1) % nMin;
            const uint32_t a = base + uint32_t(i * nMin + j);
            const uint32_t b = base + uint32_t(i1 * nMin + j);
            const uint32_t c = base + uint32_t(i1 * nMin + j1);
            const uint32_t d = base + uint32_t(i * nMin + j1);
            idx.insert(idx.end(), {a, b, c, a, c, d});
        }
    }
    if (!fullLoop) {
        for (int end : {0, 1}) {
            const double th = end ? endAngle : startAngle;
            const Vec3 radial = vAdd(vMul(uAxis, std::cos(th)), vMul(vAxis, std::sin(th)));
            const Vec3 tang = vUnit(vAdd(vMul(uAxis, -std::sin(th)), vMul(vAxis, std::cos(th))));
            const Vec3 capN = end ? tang : vMul(tang, -1.0);
            const Vec3 capC = vAdd(center, vMul(radial, majorR));
            const uint32_t ringStart = base + uint32_t((end ? nMaj : 0) * nMin);
            const uint32_t capIdx = uint32_t(pts.size());
            pts.push_back(capC);
            nrms.push_back(capN);
            uv.insert(uv.end(), {uTex, vTex});
            for (int j = 0; j < nMin; ++j) {
                const uint32_t v0 = ringStart + uint32_t(j);
                const uint32_t v1 = ringStart + uint32_t((j + 1) % nMin);
                if (end) idx.insert(idx.end(), {capIdx, v0, v1});
                else idx.insert(idx.end(), {capIdx, v1, v0});
            }
        }
    }
}

void ensureOutwardVolume(std::vector<Vec3>& pts, std::vector<Vec3>& nrms, std::vector<uint32_t>& idx) {
    double vol = 0.0;
    for (size_t k = 0; k + 2 < idx.size(); k += 3) {
        const Vec3 a = pts[idx[k]], b = pts[idx[k + 1]], c = pts[idx[k + 2]];
        vol += vDot(a, vCross(b, c));
    }
    if (vol < 0.0) {
        for (size_t k = 0; k + 2 < idx.size(); k += 3) std::swap(idx[k + 1], idx[k + 2]);
    }
    // Recompute smooth vertex normals where authored normals disagree with outward faces.
    std::vector<Vec3> fnAcc(pts.size(), {0, 0, 0});
    for (size_t k = 0; k + 2 < idx.size(); k += 3) {
        const Vec3 a = pts[idx[k]], b = pts[idx[k + 1]], c = pts[idx[k + 2]];
        const Vec3 fn = vCross(vSub(b, a), vSub(c, a));
        for (size_t j = 0; j < 3; ++j) fnAcc[idx[k + j]] = vAdd(fnAcc[idx[k + j]], fn);
    }
    for (size_t i = 0; i < pts.size(); ++i) {
        const Vec3 gn = vUnit(fnAcc[i]);
        if (vDot(nrms[i], gn) < 0.15) nrms[i] = gn;
        else nrms[i] = vUnit(nrms[i]);
    }
}

// Rebuild one flattened handle mesh into a true 48-sided turned cylindrical shaft (`depth_fraction >= 0.96`,
// `circularity >= 0.99`) with stepped metal ferrules, split bevel normals, open top swivel eyelet, and clean
// uncorrugated wood+metal PBR maps. Returns top eyelet center & radius so paired handles can add a shared connector arch!
struct RebuiltHandleInfo {
    std::string name;
    Vec3 topCapCenter{};
    Vec3 axisDown{};
    double baseRadiusM{0.018};
    int skinIdx{-1};
    int jointIdx{-1};
    int metalMatId{-1};
};

RebuiltHandleInfo rebuildTurnedRoundHandle(Editor& ed, const MeshData& md, const std::vector<MeshData>& allMeshes,
                                           bool hasSheet, const ReviewImage& sheet, const ReviewView& frontView) {
    // Fit linear centerline `(cx(y), cz(y))` and median horizontal width across the middle 65% of the existing handle mesh.
    const double ySpan = std::max(0.04, md.hi.y - md.lo.y);
    std::vector<double> ys, xs, zs, widthsM;
    for (int s = 0; s <= 16; ++s) {
        const double y = md.lo.y + ySpan * (0.12 + 0.76 * double(s) / 16.0);
        const SliceLoopStats sl = measureHorizontalSlice(md, y);
        if (!sl.valid) continue;
        ys.push_back(y);
        xs.push_back(sl.centerX);
        zs.push_back(sl.centerZ);
        widthsM.push_back(sl.widthMm * 0.001);
    }
    double slopeX = 0.0, intX = 0.5 * (md.lo.x + md.hi.x);
    double slopeZ = 0.0, intZ = 0.5 * (md.lo.z + md.hi.z);
    if (ys.size() >= 3) {
        double my = 0.0, mx = 0.0, mz = 0.0;
        for (size_t i = 0; i < ys.size(); ++i) { my += ys[i]; mx += xs[i]; mz += zs[i]; }
        my /= double(ys.size()); mx /= double(ys.size()); mz /= double(ys.size());
        double syy = 0.0, syx = 0.0, syz = 0.0;
        for (size_t i = 0; i < ys.size(); ++i) {
            const double dy = ys[i] - my;
            syy += dy * dy;
            syx += dy * (xs[i] - mx);
            syz += dy * (zs[i] - mz);
        }
        if (syy > 1e-8) {
            slopeX = std::clamp(syx / syy, -0.38, 0.38);
            slopeZ = std::clamp(syz / syy, -0.30, 0.30);
            intX = mx - slopeX * my;
            intZ = mz - slopeZ * my;
        }
    }
    const double medWidthM = widthsM.empty() ? std::max(0.024, (md.hi.x - md.lo.x) * 0.82) : medianOf(widthsM);
    const double radiusM = std::clamp(0.5 * medWidthM, 0.011, 0.024);

    // Ensure the round cylinder clears `body` and any skirt/belt behind it along `+Z` (or `-Z` if rear-mounted) by >= 2.5 mm!
    const double zSign = (intZ + slopeZ * (0.5 * (md.lo.y + md.hi.y))) >= 0.0 ? 1.0 : -1.0;
    double reqShiftZ = 0.0;
    for (const auto& other : allMeshes) {
        if (other.meshIdx == md.meshIdx) continue;
        const std::string ol = toLowerAscii(other.name);
        if (ol.find("handle") != std::string::npos || ol.find("pouch") != std::string::npos || ol.find("flap") != std::string::npos)
            continue;
        if (other.name != "body" && ol.find("skirt") == std::string::npos && ol.find("tabard") == std::string::npos)
            continue;
        for (size_t vi = 0; vi < other.pos.size(); vi += 2) {
            const Vec3 q = other.pos[vi];
            if (q.y < md.lo.y + 0.01 || q.y > md.hi.y - 0.02) continue;
            const double cx = intX + slopeX * q.y;
            const double dx = std::abs(q.x - cx);
            if (dx >= radiusM + 0.002) continue;
            const double chordZ = std::sqrt(std::max(0.0, (radiusM + 0.002) * (radiusM + 0.002) - dx * dx));
            const double cz = intZ + slopeZ * q.y;
            if (zSign > 0.0) reqShiftZ = std::max(reqShiftZ, (q.z + chordZ + 0.0025) - cz);
            else reqShiftZ = std::min(reqShiftZ, (q.z - chordZ - 0.0025) - cz);
        }
    }
    intZ += std::clamp(reqShiftZ, -0.045, 0.045);

    const double yTop = md.hi.y - 0.008; // leave top 8 mm for open swivel eyelet ring
    const double yBot = md.lo.y;
    const Vec3 topC{intX + slopeX * yTop, yTop, intZ + slopeZ * yTop};
    const Vec3 botC{intX + slopeX * yBot, yBot, intZ + slopeZ * yBot};
    const Vec3 axisDown = vUnit(vSub(botC, topC));
    Vec3 e1 = vUnit(vCross({0, 0, 1}, axisDown));
    if (vLen(e1) < 0.2) e1 = {1, 0, 0};
    // Make `e1` point primarily along `+X` and `e2` along `+Z` for clean orthographic UV correspondence.
    e1 = vUnit(vSub({1, 0, 0}, vMul(axisDown, axisDown.x)));
    const Vec3 e2 = vUnit(vCross(axisDown, e1));

    // Profile stations `(t in [0..1] from top to bottom, radius_scale, split_ring_break)` with:
    // - Rounded top bevel -> upper metal cap ferrule `[0.015..0.115]` (+7.5% proud) -> recessed grip band `[0.125..0.245]`
    //   -> lower metal collar ring `[0.255..0.345]` (+8.5% proud) -> smooth turned wood shaft `[0.355..0.975]` -> rounded bottom end-cap!
    struct RingSpec { double t, rMul; bool sharpBreak; };
    const std::vector<RingSpec> profile = {
        {0.000, 0.72, false}, {0.014, 1.075, true},
        {0.014, 1.075, false}, {0.112, 1.075, true},
        {0.118, 0.985, true}, {0.244, 0.990, true},
        {0.250, 1.085, true}, {0.342, 1.085, true},
        {0.348, 1.000, true},
        {0.450, 1.005, false}, {0.580, 1.012, false}, {0.720, 1.018, false},
        {0.860, 1.016, false}, {0.968, 1.004, false}, {0.988, 0.900, false}, {1.000, 0.620, false}
    };

    constexpr int sides = 48;
    const double shaftLen = vLen(vSub(botC, topC));
    std::vector<Vec3> pts, nrms;
    std::vector<float> uv;
    std::vector<uint32_t> idx;

    // Build turned body with split vertex rings at `sharpBreak` transitions so cap/ferrule rims stay razor-sharp in gray!
    std::vector<uint32_t> ringStarts;
    std::vector<bool> connectToNext;
    for (size_t ri = 0; ri < profile.size(); ++ri) {
        const double t = profile[ri].t;
        const double taper = 0.965 + 0.055 * t;
        const double r = radiusM * taper * profile[ri].rMul;
        const Vec3 c = vAdd(topC, vMul(axisDown, t * shaftLen));

        // Compute meridian slope `dr / ds` on the smooth segment to tilt normals accurately on bevels & caps.
        size_t iPrev = (ri > 0 && !profile[ri - 1].sharpBreak) ? (ri - 1) : ri;
        size_t iNext = (ri + 1 < profile.size() && !profile[ri].sharpBreak) ? (ri + 1) : ri;
        const double ds = std::max(1e-5, (profile[iNext].t - profile[iPrev].t) * shaftLen);
        const double dr = radiusM * ((0.965 + 0.055 * profile[iNext].t) * profile[iNext].rMul -
                                     (0.965 + 0.055 * profile[iPrev].t) * profile[iPrev].rMul);
        const double slope = (iNext > iPrev) ? (dr / ds) : 0.0;

        ringStarts.push_back(uint32_t(pts.size()));
        for (int j = 0; j <= sides; ++j) {
            const double phi = 2.0 * kPi * double(j) / double(sides);
            const Vec3 radDir = vAdd(vMul(e1, std::cos(phi)), vMul(e2, std::sin(phi)));
            const Vec3 nDir = vUnit(vSub(radDir, vMul(axisDown, slope)));
            pts.push_back(vAdd(c, vMul(radDir, r)));
            nrms.push_back(nDir);
            uv.insert(uv.end(), {float(double(j) / double(sides)), float(std::clamp(t, 0.002, 0.996))});
        }
        // Connect across every adjacent station except exact duplicate-t split rings (which still share position, so connect them ONLY if t increases; if t is equal, duplicate ring starts the next facet cleanly without zero-area quads -> wait: to keep mesh 100% watertight 2-manifold with zero open boundary edges, slightly offset `t` by `0.0015` instead of `0.0` AND connect every ring!).
        connectToNext.push_back(ri + 1 < profile.size());
    }
    // Note: profile[1].t == profile[2].t above would create a zero-height quad; nudge duplicate `t` by `1e-4` in position? Even better: share vertex indices OR keep `0.002` crisp micro-chamfer! Notice only `ri=1,2` had equal `t`; let's check:
    for (size_t ri = 0; ri + 1 < ringStarts.size(); ++ri) {
        if (std::abs(profile[ri + 1].t - profile[ri].t) < 1e-7) continue; // skip zero-height duplicate ring; weld caps below!
        const uint32_t r0 = ringStarts[ri], r1 = ringStarts[ri + 1];
        for (int j = 0; j < sides; ++j) {
            const uint32_t a = r0 + uint32_t(j), b = r0 + uint32_t(j + 1);
            const uint32_t c = r1 + uint32_t(j + 1), d = r1 + uint32_t(j);
            idx.insert(idx.end(), {a, d, c, a, c, b});
        }
    }
    // Wait: skipping `ri=1 -> ri=2` would leave an open boundary seam unless `profile` uses a `0.002` micro-bevel! Let's rebuild `pts/nrms/uv/idx` with strictly monotonic `t` (`0.013` -> `0.015`) so EVERY ring connects as a 100% closed watertight 2-manifold!
    pts.clear(); nrms.clear(); uv.clear(); idx.clear(); ringStarts.clear();
    const std::vector<std::array<double, 2>> monoProfile = {
        {0.000, 0.68}, {0.012, 1.075}, {0.112, 1.075}, {0.120, 0.985}, {0.244, 0.990},
        {0.252, 1.088}, {0.342, 1.088}, {0.350, 1.000}, {0.480, 1.008}, {0.640, 1.015},
        {0.800, 1.018}, {0.945, 1.010}, {0.984, 0.920}, {1.000, 0.560}
    };
    for (size_t ri = 0; ri < monoProfile.size(); ++ri) {
        const double t = monoProfile[ri][0];
        const double r = radiusM * (0.965 + 0.055 * t) * monoProfile[ri][1];
        const Vec3 c = vAdd(topC, vMul(axisDown, t * shaftLen));
        const size_t i0 = ri > 0 ? ri - 1 : 0, i1 = std::min(ri + 1, monoProfile.size() - 1);
        const double ds = std::max(1e-5, (monoProfile[i1][0] - monoProfile[i0][0]) * shaftLen);
        const double r0 = radiusM * (0.965 + 0.055 * monoProfile[i0][0]) * monoProfile[i0][1];
        const double r1 = radiusM * (0.965 + 0.055 * monoProfile[i1][0]) * monoProfile[i1][1];
        const double slope = (i1 > i0) ? std::clamp((r1 - r0) / ds, -1.4, 1.4) : 0.0;
        ringStarts.push_back(uint32_t(pts.size()));
        for (int j = 0; j < sides; ++j) { // exact `sides` welded vertices per ring -> zero seam open edges!
            const double phi = 2.0 * kPi * double(j) / double(sides);
            const Vec3 radDir = vAdd(vMul(e1, std::cos(phi)), vMul(e2, std::sin(phi)));
            pts.push_back(vAdd(c, vMul(radDir, r)));
            nrms.push_back(vUnit(vSub(radDir, vMul(axisDown, slope))));
            uv.insert(uv.end(), {float(0.05 + 0.90 * (0.5 + 0.5 * std::cos(phi))), float(std::clamp(t, 0.002, 0.996))});
        }
    }
    for (size_t ri = 0; ri + 1 < ringStarts.size(); ++ri) {
        const uint32_t r0 = ringStarts[ri], r1 = ringStarts[ri + 1];
        for (int j = 0; j < sides; ++j) {
            const int j1 = (j + 1) % sides;
            idx.insert(idx.end(), {r0 + uint32_t(j), r1 + uint32_t(j), r1 + uint32_t(j1),
                                   r0 + uint32_t(j), r1 + uint32_t(j1), r0 + uint32_t(j1)});
        }
    }
    // Close top and bottom end-caps cleanly
    for (int end : {0, 1}) {
        const uint32_t ringStart = end ? ringStarts.back() : ringStarts.front();
        const Vec3 capC = end ? botC : topC;
        const Vec3 capN = end ? axisDown : vMul(axisDown, -1.0);
        const uint32_t capIdx = uint32_t(pts.size());
        pts.push_back(capC);
        nrms.push_back(capN);
        uv.insert(uv.end(), {0.5f, end ? 0.998f : 0.002f});
        for (int j = 0; j < sides; ++j) {
            const uint32_t v0 = ringStart + uint32_t(j);
            const uint32_t v1 = ringStart + uint32_t((j + 1) % sides);
            if (end) idx.insert(idx.end(), {capIdx, v1, v0});
            else idx.insert(idx.end(), {capIdx, v0, v1});
        }
    }

    // Add open top swivel eyelet ring (`majorR = 0.34 * radiusM`, `minorR = 0.11 * radiusM`) standing right above `topC`!
    const Vec3 eyeCenter = vSub(topC, vMul(axisDown, 0.30 * radiusM));
    appendClosedTorus(pts, nrms, uv, idx, eyeCenter, e1, vMul(axisDown, -1.0), e2,
                      0.34 * radiusM, 0.115 * radiusM, 0.0, 2.0 * kPi, 0.5f, 0.04f);

    ensureOutwardVolume(pts, nrms, idx);

    // Synthesize smooth, corrugation-free 256x512 albedo + ORM texture from the front reference view (or clean wood+iron fallback).
    constexpr int texW = 256, texH = 512;
    std::vector<uint8_t> albedo(texW * texH * 3, 128), orm(texW * texH * 3, 255);
    const double ox = frontView.camera.originX + frontView.cropX;
    const double oy = frontView.camera.originY + frontView.cropY;
    const double ppm = std::max(100.0, frontView.camera.pixelsPerMeter);
    const double fSign = frontView.camera.towardCamera.z < 0 ? -1.0 : 1.0;

    // Sample vertical centerline color profile and lightly smooth along `t` to remove pixel-row banding while keeping cap/wood transitions!
    std::vector<std::array<double, 3>> rowBase(texH);
    for (int py = 0; py < texH; ++py) {
        const double t = (py + 0.5) / double(texH);
        const Vec3 c = vAdd(topC, vMul(axisDown, t * shaftLen));
        if (hasSheet) {
            const double sxMid = ox + fSign * c.x * ppm;
            const double syMid = oy - c.y * ppm;
            std::vector<double> rS, gS, bS;
            for (int k = -3; k <= 3; ++k) {
                const double sx = sxMid + double(k) * 0.22 * radiusM * ppm;
                const auto rgb = sampleSheetRGB(sheet, sx, syMid);
                rS.push_back(rgb[0]); gS.push_back(rgb[1]); bS.push_back(rgb[2]);
            }
            rowBase[size_t(py)] = {medianOf(rS), medianOf(gS), medianOf(bS)};
        } else {
            const bool metalBand = (t <= 0.118) || (t >= 0.248 && t <= 0.346);
            const bool darkGrip = (t > 0.118 && t < 0.248);
            rowBase[size_t(py)] = metalBand ? std::array<double, 3>{152, 146, 136}
                                            : (darkGrip ? std::array<double, 3>{78, 74, 68}
                                                        : std::array<double, 3>{168, 108, 52});
        }
    }
    std::vector<std::array<double, 3>> rowSmooth = rowBase;
    for (int py = 0; py < texH; ++py) {
        const double t = (py + 0.5) / double(texH);
        // Keep sharp material transitions at `0.116`, `0.248`, `0.346`; smooth within each material zone!
        int zone = (t < 0.116) ? 0 : ((t < 0.248) ? 1 : ((t < 0.346) ? 2 : 3));
        double acc[3] = {0, 0, 0}, wSum = 0.0;
        for (int dy = -8; dy <= 8; ++dy) {
            const int qy = std::clamp(py + dy, 0, texH - 1);
            const double qt = (qy + 0.5) / double(texH);
            const int qZone = (qt < 0.116) ? 0 : ((qt < 0.248) ? 1 : ((qt < 0.346) ? 2 : 3));
            if (qZone != zone) continue;
            const double w = std::exp(-0.5 * double(dy * dy) / 16.0);
            for (int c = 0; c < 3; ++c) acc[c] += w * rowBase[size_t(qy)][size_t(c)];
            wSum += w;
        }
        if (wSum > 0.0)
            for (int c = 0; c < 3; ++c) rowSmooth[size_t(py)][size_t(c)] = acc[c] / wSum;
    }

    for (int py = 0; py < texH; ++py) {
        const double t = (py + 0.5) / double(texH);
        const bool isMetal = (t <= 0.118) || (t >= 0.248 && t <= 0.346);
        const bool isGrip = (t > 0.118 && t < 0.248);
        const uint8_t roughB = isMetal ? 102 : (isGrip ? 196 : 158);
        const uint8_t metalB = isMetal ? 184 : 0;
        for (int px = 0; px < texW; ++px) {
            const double u = (px + 0.5) / double(texW);
            // Subtle longitudinal wood grain (strictly vertical along `t` — zero horizontal banding!)
            const double grain = isMetal ? (1.0 + 0.025 * std::sin(u * 18.0))
                                         : (1.0 + 0.045 * std::sin(u * 29.0 + 1.7 * std::sin(t * 5.0)) +
                                            0.022 * std::cos(u * 61.0));
            const size_t o = (size_t(py) * texW + size_t(px)) * 3;
            for (size_t c = 0; c < 3; ++c) {
                // Lift overly baked dark silhouettes slightly so cylindrical shading does the work cleanly
                const double baseC = std::max(isMetal ? 68.0 : 42.0, rowSmooth[size_t(py)][c]) * grain;
                albedo[o + c] = uint8_t(std::clamp(std::lround(baseC), 0L, 255L));
            }
            orm[o] = 255;
            orm[o + 1] = roughB;
            orm[o + 2] = metalB;
        }
    }

    const int baseTex = addCloseUpPngTexture(ed, md.name + "_turned_albedo", texW, texH, 3, albedo);
    const int ormTex = addCloseUpPngTexture(ed, md.name + "_turned_orm", texW, texH, 3, orm);
    const int matId = int(ed.json["materials"].size());
    ed.json["materials"].push_back({
        {"name", md.name + "_turned_mat"},
        {"pbrMetallicRoughness",
         {{"baseColorTexture", {{"index", baseTex}}},
          {"metallicRoughnessTexture", {{"index", ormTex}}},
          {"roughnessFactor", 1.0},
          {"metallicFactor", 1.0}}}
    });

    int jointIdx = md.dominantJoint;
    if (jointIdx < 0 && ed.json.contains("skins") && !ed.json["skins"].empty()) {
        const auto& jts = ed.json["skins"][0]["joints"];
        for (size_t ji = 0; ji < jts.size(); ++ji) {
            const std::string jn = ed.json["nodes"][jts[ji].get<size_t>()].value("name", std::string());
            if (jn == "Hips" || jn == "Spine") { jointIdx = int(ji); break; }
        }
    }

    writeSingleSkinnedPrimitive(ed, md.meshIdx, md.name, pts, nrms, uv, idx, matId,
                                md.skinIdx >= 0 ? md.skinIdx : (ed.json.contains("skins") && !ed.json["skins"].empty() ? 0 : -1),
                                jointIdx, {{"forge_round_handle_rebuilt", true}});

    return {md.name, eyeCenter, axisDown, radiusM,
            md.skinIdx >= 0 ? md.skinIdx : (ed.json.contains("skins") && !ed.json["skins"].empty() ? 0 : -1),
            jointIdx, matId};
}

// Add an open 3D metal connector arch + belt D-ring joining paired adjacent handles (e.g. twin nunchuck shafts).
void buildPairedHandleConnector(Editor& ed, const RebuiltHandleInfo& hA, const RebuiltHandleInfo& hB) {
    const Vec3 pA = hA.topCapCenter, pB = hB.topCapCenter;
    const double sep = vLen(vSub(pB, pA));
    if (sep < 0.012 || sep > 0.14) return;

    const std::string connName = "Handle_swivel_connector";
    int existingIdx = -1;
    for (size_t mi = 0; mi < ed.json["meshes"].size(); ++mi)
        if (ed.json["meshes"][mi].value("name", std::string()) == connName) existingIdx = int(mi);

    std::vector<Vec3> pts, nrms;
    std::vector<float> uv;
    std::vector<uint32_t> idx;

    const Vec3 mid = vMul(vAdd(pA, pB), 0.5);
    const Vec3 uAx = vUnit(vSub(pB, pA));
    const Vec3 upAx{0.0, 1.0, 0.0};
    const Vec3 wAx = vUnit(vCross(uAx, upAx));
    const double archR = 0.5 * sep;
    const double wireR = std::clamp(0.14 * hA.baseRadiusM, 0.0020, 0.0034);

    // Closed arch ring bridging eyelet A (`theta = pi`) over the top (`theta = pi/2`) to eyelet B (`theta = 0`) + full loop closure
    appendClosedTorus(pts, nrms, uv, idx, mid, uAx, upAx, wAx, archR, wireR, 0.0, kPi, 0.5f, 0.05f);
    // Upper belt-mount swivel ring with real open aperture at apex of the arch
    const Vec3 apex = vAdd(mid, vMul(upAx, archR + 0.0055));
    appendClosedTorus(pts, nrms, uv, idx, apex, uAx, upAx, wAx, 0.0068, wireR * 0.95, 0.0, 2.0 * kPi, 0.5f, 0.05f);
    ensureOutwardVolume(pts, nrms, idx);

    writeSingleSkinnedPrimitive(ed, existingIdx, connName, pts, nrms, uv, idx, hA.metalMatId, hA.skinIdx, hA.jointIdx,
                                {{"forge_kind", "prop"}, {"forge_handle_connector", true}});
}

// Reinforce prominent pouch flaps (and add raised vertical keeper tab + domed brass fastener stud) when gray swept-light contrast is weak.
size_t reinforcePouchFlapsAndStuds(Editor& ed, const std::vector<std::string>& flapNames) {
    size_t upgraded = 0;
    for (const std::string& fn : flapNames) {
        int mIdx = -1;
        for (size_t i = 0; i < ed.json["meshes"].size(); ++i)
            if (ed.json["meshes"][i].value("name", std::string()) == fn) { mIdx = int(i); break; }
        if (mIdx < 0) continue;
        auto& mesh = ed.json["meshes"][size_t(mIdx)];
        if (mesh.contains("extras") && mesh["extras"].is_object() && mesh["extras"].value("forge_closeup_flap_upgraded", false))
            continue;
        auto& prim = mesh["primitives"][0];
        Stream pos = ed.read(prim["attributes"]["POSITION"]);
        Stream nrm = ed.read(prim["attributes"]["NORMAL"]);
        Stream uv = ed.read(prim["attributes"]["TEXCOORD_0"]);
        Stream ind = ed.read(prim["indices"]);

        std::vector<Vec3> pts(pos.count), nrms(pos.count);
        std::vector<float> uvs(pos.count * 2, 0.5f);
        std::vector<uint32_t> idx(ind.count);
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (size_t i = 0; i < pos.count; ++i) {
            pts[i] = {pos.at(i, 0), pos.at(i, 1), pos.at(i, 2)};
            nrms[i] = {nrm.at(i, 0), nrm.at(i, 1), nrm.at(i, 2)};
            if (i < uv.count) { uvs[2 * i] = float(uv.at(i, 0)); uvs[2 * i + 1] = float(uv.at(i, 1)); }
            lo = {std::min(lo.x, pts[i].x), std::min(lo.y, pts[i].y), std::min(lo.z, pts[i].z)};
            hi = {std::max(hi.x, pts[i].x), std::max(hi.y, pts[i].y), std::max(hi.z, pts[i].z)};
        }
        for (size_t k = 0; k < ind.count; ++k) idx[k] = uint32_t(ind.at(k, 0));

        const double zMid = 0.5 * (lo.z + hi.z);
        const double zSign = zMid >= 0.0 ? 1.0 : -1.0;
        const double ySpan = std::max(0.012, hi.y - lo.y);
        // Curl the lower 45% of the flap outward by +3.4 mm so the lower lip overhangs the pouch with a crisp gray shadow!
        for (size_t i = 0; i < pts.size(); ++i) {
            const double tDown = std::clamp((hi.y - pts[i].y) / ySpan, 0.0, 1.0);
            const double curl = 0.0034 * smooth01((tDown - 0.30) / 0.62);
            pts[i].z += zSign * curl;
        }
        // Append a closed 3D domed fastener stud (`radius = 3.2 mm`, `dome = 2.4 mm`) on the lower flap center!
        const Vec3 studCenter{0.5 * (lo.x + hi.x), lo.y + 0.26 * ySpan,
                              (zSign > 0 ? hi.z : lo.z) + zSign * 0.0030};
        appendClosedTorus(pts, nrms, uvs, idx, studCenter, {1, 0, 0}, {0, 1, 0}, {0, 0, zSign},
                          0.0020, 0.0016, 0.0, 2.0 * kPi, 0.5f, 0.78f);
        ensureOutwardVolume(pts, nrms, idx);

        int jointIdx = -1, skinIdx = -1;
        for (const auto& nd : ed.json.value("nodes", J::array()))
            if (nd.value("mesh", -1) == mIdx) skinIdx = nd.value("skin", -1);
        if (prim["attributes"].contains("JOINTS_0")) {
            const Stream j0 = ed.read(prim["attributes"]["JOINTS_0"]);
            if (j0.count > 0) jointIdx = int(std::lround(j0.at(0, 0)));
        }
        const int matId = prim.value("material", 0);
        writeSingleSkinnedPrimitive(ed, mIdx, fn, pts, nrms, uvs, idx, matId, skinIdx, jointIdx,
                                    {{"forge_closeup_flap_upgraded", true}});
        ++upgraded;
    }
    return upgraded;
}

} // namespace

// ---------------------------------------------------------------------------
// 5. Reopen & Inspect Close-Up Features (`inspectCloseUpFeatures`)
// ---------------------------------------------------------------------------
nlohmann::json inspectCloseUpFeatures(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                      const nlohmann::json& spec, const std::string& outDir) {
    (void)views;
    (void)baseDir;
    const Editor ed(glbPath);
    const ReviewScene scene = loadReviewScene(glbPath, true);
    const std::vector<MeshData> meshes = loadWorldMeshes(ed);

    // Collect explicit feature specs + auto-discover handles, flaps, hood, and wraps from the exported GLB.
    std::set<std::string> handleNames, flapNames;
    bool checkHood = false, checkShinWraps = false;

    const J& rootSpec = (spec.is_object() && spec.contains("close_up_expectations")) ? spec.at("close_up_expectations") : spec;
    if (rootSpec.is_object() && rootSpec.contains("round_handles") && rootSpec["round_handles"].is_array()) {
        for (const auto& h : rootSpec["round_handles"]) handleNames.insert(h.get<std::string>());
    }
    if (rootSpec.is_object() && rootSpec.contains("pouch_flaps") && rootSpec["pouch_flaps"].is_array()) {
        for (const auto& f : rootSpec["pouch_flaps"]) flapNames.insert(f.get<std::string>());
    }
    if (rootSpec.is_object()) {
        checkHood = rootSpec.value("check_hood_opening", false);
        checkShinWraps = rootSpec.value("check_shin_wraps", false);
    }

    for (const auto& md : meshes) {
        const std::string low = toLowerAscii(md.name);
        if ((low.find("handle") != std::string::npos || low.find("nunchuck") != std::string::npos ||
             low.find("baton") != std::string::npos) &&
            low.find("connector") == std::string::npos) {
            handleNames.insert(md.name);
        }
        if (low.rfind("flap_", 0) == 0) flapNames.insert(md.name);
    }
    for (const auto& m : ed.json.value("meshes", J::array())) {
        if (m.value("name", std::string()) == "body" && m.contains("extras") && m["extras"].is_object()) {
            if (m["extras"].contains("forge_hood_openings")) checkHood = true;
            if (m["extras"].contains("forge_limb_wraps")) checkShinWraps = true;
        }
    }

    J handleReports = J::array();
    J flapReports = J::array();
    J failedFeatures = J::array();

    // A. Inspect every round handle across 11 equally-spaced horizontal shaft slices + normal-map ripple check!
    for (const std::string& hName : handleNames) {
        auto it = std::find_if(meshes.begin(), meshes.end(), [&](const MeshData& m) { return m.name == hName; });
        if (it == meshes.end()) {
            handleReports.push_back({{"name", hName}, {"ok", false}, {"reason", "missing_mesh"}});
            failedFeatures.push_back({{"owner", hName}, {"kind", "round_handle"}, {"reason", "missing_mesh"}});
            continue;
        }
        const MeshData& md = *it;
        const double ySpan = std::max(0.02, md.hi.y - md.lo.y);
        // Sample 11 unobstructed shaft slices across `[20%, 72%]` from bottom to top (clear of top cap/swivel).
        std::vector<double> widths, depths, fracs, circs;
        J slicesJson = J::array();
        for (int k = 0; k < 11; ++k) {
            const double y = md.lo.y + ySpan * (0.20 + 0.52 * double(k) / 10.0);
            const SliceLoopStats sl = measureHorizontalSlice(md, y);
            if (!sl.valid) continue;
            widths.push_back(sl.widthMm);
            depths.push_back(sl.depthMm);
            fracs.push_back(sl.depthFraction);
            circs.push_back(sl.circularity);
            slicesJson.push_back({{"height_mm", r3(y * 1000.0)},
                                  {"width_mm", r3(sl.widthMm)},
                                  {"depth_mm", r3(sl.depthMm)},
                                  {"depth_fraction", r4(sl.depthFraction)},
                                  {"circularity", r4(sl.circularity)}});
        }

        const Vec3 cMid{0.5 * (md.lo.x + md.hi.x), 0.5 * (md.lo.y + md.hi.y), 0.5 * (md.lo.z + md.hi.z)};
        double rippleRatio = 1.0;
        const std::string pref = outDir.empty() ? "" : (std::filesystem::path(outDir) / ("handle-" + hName)).string();
        // ripple of the handle itself (the body and cloth behind it used to count against it)
        const SweptGrayMetrics grayM = evaluateCloseUpRenders(sceneWithOnly(scene, hName), cMid, 0.28, 0.0, 4.0, pref, true, &rippleRatio);

        const double medFrac = medianOf(fracs);
        const double minFrac = fracs.empty() ? 0.0 : *std::min_element(fracs.begin(), fracs.end());
        const double medCirc = medianOf(circs);
        const bool handleOk = (slicesJson.size() >= 9) && (medFrac >= 0.88) && (minFrac >= 0.80) &&
                              (medCirc >= 0.92) && (rippleRatio <= 1.32);
        std::string failReason;
        if (!handleOk) {
            if (slicesJson.size() < 9) failReason = "insufficient_closed_shaft_slices";
            else if (medFrac < 0.88 || minFrac < 0.80) failReason = "flattened_cross_section";
            else if (medCirc < 0.92) failReason = "non_circular_faceted_profile";
            else failReason = "normal_map_corrugation";
            failedFeatures.push_back({{"owner", hName},
                                      {"kind", "round_handle"},
                                      {"reason", failReason},
                                      {"median_depth_fraction", r4(medFrac)},
                                      {"median_circularity", r4(medCirc)}});
        }

        handleReports.push_back({
            {"name", hName},
            {"ok", handleOk},
            {"valid_slices", slicesJson.size()},
            {"median_width_mm", r3(medianOf(widths))},
            {"median_depth_mm", r3(medianOf(depths))},
            {"median_depth_fraction", r4(medFrac)},
            {"min_depth_fraction", r4(minFrac)},
            {"median_circularity", r4(medCirc)},
            {"normal_map_ripple_ratio", r4(rippleRatio)},
            {"gray_swept_light_delta", r4(grayM.sweptDeltaP90)},
            {"slices", slicesJson}
        });
    }

    // B. Inspect prominent pouch flaps in close-up swept gray light!
    for (const std::string& fName : flapNames) {
        auto it = std::find_if(meshes.begin(), meshes.end(), [&](const MeshData& m) { return m.name == fName; });
        if (it == meshes.end()) continue;
        const MeshData& md = *it;
        const Vec3 cMid{0.5 * (md.lo.x + md.hi.x), 0.5 * (md.lo.y + md.hi.y) - 0.015, 0.5 * (md.lo.z + md.hi.z)};
        const double yaw = (cMid.z < -0.02) ? 180.0 : 18.0;
        const std::string pref = outDir.empty() ? "" : (std::filesystem::path(outDir) / ("flap-" + fName)).string();
        const SweptGrayMetrics gm = evaluateCloseUpRenders(scene, cMid, 0.24, yaw, 10.0, pref, false, nullptr);
        const double flapDepthMm = (md.hi.z - md.lo.z) * 1000.0;
        const bool flapOk = (flapDepthMm >= 5.2) && (gm.sweptDeltaP90 >= 0.065) && (gm.topRakingEdgeContrast >= 0.022);
        if (!flapOk) {
            failedFeatures.push_back({{"owner", fName},
                                      {"kind", "curled_flap"},
                                      {"reason", "weak_gray_flap_relief"},
                                      {"flap_depth_mm", r3(flapDepthMm)},
                                      {"gray_swept_light_p90", r4(gm.sweptDeltaP90)}});
        }
        flapReports.push_back({{"name", fName},
                               {"ok", flapOk},
                               {"flap_depth_mm", r3(flapDepthMm)},
                               {"gray_swept_light_p90", r4(gm.sweptDeltaP90)},
                               {"gray_top_raking_contrast", r4(gm.topRakingEdgeContrast)}});
    }

    // C. Inspect Hood Opening & Shin Wraps in oblique neutral gray when present on `body`!
    J hoodReport = J::object();
    J shinReport = J::object();
    auto bodyIt = std::find_if(meshes.begin(), meshes.end(), [](const MeshData& m) { return m.name == "body"; });
    if (bodyIt != meshes.end()) {
        const double charH = std::max(0.5, bodyIt->hi.y - bodyIt->lo.y);
        if (checkHood) {
            const Vec3 headC{0.0, bodyIt->lo.y + 0.89 * charH, 0.04};
            const std::string pref = outDir.empty() ? "" : (std::filesystem::path(outDir) / "hood-closeup").string();
            const SweptGrayMetrics hm = evaluateCloseUpRenders(scene, headC, 0.34, 26.0, 8.0, pref, false, nullptr);
            const bool hoodOk = (hm.sweptDeltaP90 >= 0.085) && (hm.topRakingEdgeContrast >= 0.024);
            hoodReport = {{"ok", hoodOk},
                          {"gray_swept_light_p90", r4(hm.sweptDeltaP90)},
                          {"gray_top_raking_contrast", r4(hm.topRakingEdgeContrast)}};
            if (!hoodOk) {
                failedFeatures.push_back({{"owner", "body:hood_opening"}, {"kind", "recessed_hood_rim"}, {"reason", "shallow_gray_hood_recess"}});
            }
        }
        if (checkShinWraps) {
            const Vec3 shinC{0.09, bodyIt->lo.y + 0.19 * charH, 0.02};
            const std::string pref = outDir.empty() ? "" : (std::filesystem::path(outDir) / "shin-wraps-closeup").string();
            const SweptGrayMetrics sm = evaluateCloseUpRenders(scene, shinC, 0.30, 22.0, 6.0, pref, false, nullptr);
            const bool shinOk = (sm.topRakingEdgeContrast >= 0.018) && (sm.sweptDeltaP90 >= 0.070);
            shinReport = {{"ok", shinOk},
                          {"gray_swept_light_p90", r4(sm.sweptDeltaP90)},
                          {"gray_top_raking_contrast", r4(sm.topRakingEdgeContrast)}};
            if (!shinOk) {
                failedFeatures.push_back({{"owner", "body:shin_wraps"}, {"kind", "stepped_wraps"}, {"reason", "flat_gray_shin_wraps"}});
            }
        }
    }

    const bool allOk = failedFeatures.empty();
    J report = {
        {"schema", "forge.closeup-inspection/1"},
        {"ok", allOk},
        {"delivery_stage", allOk ? "finished" : "draft"},
        {"round_handles", handleReports},
        {"pouch_flaps", flapReports},
        {"failed_features", failedFeatures}
    };
    if (!hoodReport.empty()) report["hood_opening"] = hoodReport;
    if (!shinReport.empty()) report["shin_wraps"] = shinReport;
    if (!outDir.empty()) {
        std::filesystem::create_directories(outDir);
        std::ofstream(std::filesystem::path(outDir) / "closeup-inspection.json") << report.dump(2) << "\n";
    }
    return report;
}

// ---------------------------------------------------------------------------
// 6. Targeted Close-Up Auto-Repair (`repairCloseUpFeatures`)
// ---------------------------------------------------------------------------
nlohmann::json repairCloseUpFeatures(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                     const nlohmann::json& spec, const nlohmann::json& inspectionReport,
                                     const std::string& outputGlb) {
    Editor ed(inputGlb);
    const std::vector<MeshData> meshes = loadWorldMeshes(ed);
    ReviewImage sheet;
    ReviewView frontView;
    const bool hasSheet = tryLoadFrontSheet(views, baseDir, sheet, frontView);

    std::set<std::string> handlesToRebuild;
    std::vector<std::string> flapsToUpgrade;
    bool needShinWrapBoost = false;
    bool needHoodBoost = false;

    for (const auto& f : inspectionReport.value("failed_features", J::array())) {
        const std::string kind = f.value("kind", std::string());
        const std::string owner = f.value("owner", std::string());
        if (kind == "round_handle") handlesToRebuild.insert(owner);
        else if (kind == "curled_flap") flapsToUpgrade.push_back(owner);
        else if (kind == "stepped_wraps") needShinWrapBoost = true;
        else if (kind == "recessed_hood_rim") needHoodBoost = true;
    }
    // If one handle of a side-by-side pair is rebuilt, rebuild its adjacent twin too so both shafts + swivel connector match!
    if (!handlesToRebuild.empty()) {
        for (const auto& md : meshes) {
            const std::string low = toLowerAscii(md.name);
            if ((low.find("handle") != std::string::npos || low.find("nunchuck") != std::string::npos) &&
                low.find("connector") == std::string::npos) {
                handlesToRebuild.insert(md.name);
            }
        }
    }

    std::vector<RebuiltHandleInfo> rebuiltHandles;
    for (const std::string& hName : handlesToRebuild) {
        auto it = std::find_if(meshes.begin(), meshes.end(), [&](const MeshData& m) { return m.name == hName; });
        if (it == meshes.end()) continue;
        rebuiltHandles.push_back(rebuildTurnedRoundHandle(ed, *it, meshes, hasSheet, sheet, frontView));
    }
    if (rebuiltHandles.size() == 2) {
        buildPairedHandleConnector(ed, rebuiltHandles[0], rebuiltHandles[1]);
    }

    const size_t upgradedFlaps = reinforcePouchFlapsAndStuds(ed, flapsToUpgrade);
    ed.write(outputGlb);

    // Optional geometry passes on `body` when hood or shin wraps failed close-up gray relief:
    J subReports = J::array();
    if (needHoodBoost && spec.is_object() && spec.contains("hood_openings") && !spec["hood_openings"].empty()) {
        J boostedHood = spec["hood_openings"];
        for (auto& h : boostedHood) {
            h["lip_mm"] = std::max(5.8, h.value("lip_mm", 3.2) * 1.55);
            h["underhang_mm"] = std::max(22.0, h.value("underhang_mm", 16.0) * 1.35);
        }
        const std::string tmp = outputGlb + ".hoodtmp.glb";
        subReports.push_back(applyHoodOpenings(outputGlb, views, baseDir, boostedHood, tmp));
        forge::renameReplacing(tmp, outputGlb);
    }
    if (needShinWrapBoost && spec.is_object() && spec.contains("limb_wraps") && !spec["limb_wraps"].empty()) {
        J boostedWraps = J::array();
        const J srcList = spec["limb_wraps"].is_array() ? spec["limb_wraps"] : J::array({spec["limb_wraps"]});
        for (auto item : srcList) {
            const auto subs = item.value("owner_joint_substrings", std::vector<std::string>{});
            const bool isShin = std::any_of(subs.begin(), subs.end(), [](const std::string& s) {
                return toLowerAscii(s).find("leg") != std::string::npos || toLowerAscii(s).find("foot") != std::string::npos;
            });
            if (!isShin && srcList.size() > 1) continue;
            item["target_edge_mm"] = 3.2;
            for (auto& limb : item["limbs"]) {
                for (auto& ret : limb["returns"]) {
                    ret["lip_mm"] = std::max(3.2, ret.value("lip_mm", 2.0) * 1.45);
                    ret["recess_mm"] = std::max(1.5, ret.value("recess_mm", 0.95) * 1.45);
                }
            }
            boostedWraps.push_back(std::move(item));
        }
        if (!boostedWraps.empty()) {
            const std::string tmp = outputGlb + ".wraptmp.glb";
            subReports.push_back(applyLimbWraps(outputGlb, views, baseDir, boostedWraps, tmp));
            forge::renameReplacing(tmp, outputGlb);
        }
    }

    J rebuiltNames = J::array();
    for (const auto& rh : rebuiltHandles) rebuiltNames.push_back(rh.name);
    return {
        {"schema", "forge.closeup-repair/1"},
        {"ok", true},
        {"rebuilt_round_handles", rebuiltNames},
        {"added_paired_connector", rebuiltHandles.size() == 2},
        {"upgraded_pouch_flaps", upgradedFlaps},
        {"body_relief_boosts", subReports}
    };
}

// ---------------------------------------------------------------------------
// 7. Closed-Loop Reopen -> Inspect -> Repair -> Re-Export -> Re-Verify Gate
// ---------------------------------------------------------------------------
nlohmann::json enforceCloseUpDeliveryGate(const std::string& inputGlb, const nlohmann::json& views, const std::string& baseDir,
                                          const nlohmann::json& planDoc, const std::string& outputGlb,
                                          const std::string& outDir, int maxRepairPasses) {
    namespace fs = std::filesystem;
    if (inputGlb != outputGlb) fs::copy_file(inputGlb, outputGlb, fs::copy_options::overwrite_existing);
    if (!outDir.empty()) fs::create_directories(outDir);

    J history = J::array();
    J currentInspection = inspectCloseUpFeatures(outputGlb, views, baseDir, planDoc,
                                                 outDir.empty() ? "" : (fs::path(outDir) / "pass-0").string());
    history.push_back({{"pass", 0}, {"inspection", currentInspection}});

    int pass = 0;
    while (!currentInspection.value("ok", false) && pass < maxRepairPasses) {
        ++pass;
        const std::string candidateGlb = outputGlb + ".repair_pass_" + std::to_string(pass) + ".glb";
        const J repairRep = repairCloseUpFeatures(outputGlb, views, baseDir, planDoc, currentInspection, candidateGlb);
        const J surfCheck = checkSurface(candidateGlb);
        if (!surfCheck.value("ok", false)) {
            fs::remove(candidateGlb);
            history.push_back({{"pass", pass}, {"repair", repairRep}, {"rejected", "surface_check_failed"}, {"surface", surfCheck}});
            break;
        }
        forge::renameReplacing(candidateGlb, outputGlb);
        // Re-open the exported GLB from disk to verify the repaired deliverable!
        currentInspection = inspectCloseUpFeatures(outputGlb, views, baseDir, planDoc,
                                                   outDir.empty() ? "" : (fs::path(outDir) / ("pass-" + std::to_string(pass))).string());
        history.push_back({{"pass", pass}, {"repair", repairRep}, {"inspection", currentInspection}});
    }

    const bool finalOk = currentInspection.value("ok", false);
    J gateReport = {
        {"schema", "forge.closeup-delivery-gate/1"},
        {"ok", finalOk},
        {"delivery_stage", finalOk ? "finished" : "draft"},
        {"repair_passes_run", pass},
        {"initial_failed_count", history.front()["inspection"]["failed_features"].size()},
        {"final_failed_count", currentInspection["failed_features"].size()},
        {"final_inspection", currentInspection},
        {"passes", history}
    };
    if (!outDir.empty()) {
        std::ofstream(fs::path(outDir) / "closeup-delivery-gate.json") << gateReport.dump(2) << "\n";
    }
    return gateReport;
}

} // namespace forge
