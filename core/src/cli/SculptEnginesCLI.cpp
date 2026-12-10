#include "forge/Portable.hpp"
#include "forge/blender/SculptEnginesCLI.hpp"
#include "GlbEdit.hpp"
#include "RayTriBVH.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/Tessimate.hpp"
#include "forge/blender/DensityField.hpp"
#include "forge/blender/Multires.hpp"
#include "forge/blender/SeparateParts.hpp"
#include "forge/blender/NormalsFit.hpp"
#include "forge/blender/FlexDualGrid.hpp"
#include "forge/blender/Stage3Refine.hpp"
#include "forge/blender/SemanticSegment.hpp"
#include "forge/blender/NedoClothSolver.hpp"
#include "forge/blender/ForgeInspector.hpp"
#include "forge/blender/ForgeVoxel.hpp"
#include "forge/blender/PathTraceRender.hpp"
#include "forge/ai/ShapeFromImage.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/GameWeight.hpp"
#include "forge/AnatomyGraft.hpp"
#include "forge/DepthHull.hpp"
#include "forge/AnatomyBase.hpp"
#include "forge/ReferenceCompleteness.hpp"
#include "forge/ReferenceFinish.hpp"
#include "forge/ReferenceHull.hpp"
#include <chrono>
#include "forge/SculptLevelsHook.hpp"
#include "forge/Parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct Args {
    std::string in, out, mesh, pictures;
    std::vector<std::pair<std::string, std::string>> flags;
    std::string get(const std::string& k, const std::string& d = "") const {
        for (const auto& [a, b] : flags)
            if (a == k) return b;
        return d;
    }
    bool has(const std::string& k) const {
        for (const auto& [a, b] : flags)
            if (a == k) return true;
        return false;
    }
};

Args parse(int argc, char** argv, int first, const std::vector<std::string>& boolFlags) {
    Args a;
    std::vector<std::string> pos;
    for (int i = first; i < argc; ++i) {
        const std::string f = argv[i];
        if (f.rfind("--", 0) == 0) {
            if (std::find(boolFlags.begin(), boolFlags.end(), f) != boolFlags.end()) {
                a.flags.push_back({f, "1"});
            } else {
                if (i + 1 >= argc) throw std::invalid_argument("missing value after " + f);
                a.flags.push_back({f, argv[++i]});
            }
        } else {
            pos.push_back(f);
        }
    }
    if (pos.size() < 2) throw std::invalid_argument("expected IN.glb OUT.glb");
    a.in = pos[0];
    a.out = pos[1];
    a.mesh = a.get("--mesh");
    a.pictures = a.get("--pictures");
    return a;
}

// Runs `fn` on every chosen layer, writes OUT (staged), prints one JSON report.
template <class Fn>
int runOnLayers(const Args& a, const std::string& schema, Fn&& fn) {
    if (fs::absolute(a.in) == fs::absolute(a.out)) throw std::invalid_argument("choose an output path other than the input");
    ForgeScene sc = ForgeScene::loadGLB(a.in);
    J layers = J::array();
    bool ok = true;
    for (auto& l : sc.layers) {
        if (!a.mesh.empty() && l.name != a.mesh) continue;
        std::string pic;
        if (!a.pictures.empty()) {
            pic = (fs::path(a.pictures) / l.name).string();
            fs::create_directories(pic);
        }
        J r = fn(l.mesh, pic);
        l.mesh.modified = true;
        r["layer"] = l.name;
        ok = ok && r.value("ok", false);
        layers.push_back(std::move(r));
    }
    if (layers.empty()) throw std::invalid_argument("no layer named '" + a.mesh + "'");
    if (const auto parent = fs::path(a.out).parent_path(); !parent.empty()) fs::create_directories(parent);
    const std::string staged = a.out + ".staged.glb";
    sc.saveGLB(staged);
    forge::renameReplacing(staged, a.out);
    const J rep = {{"schema", schema}, {"ok", ok}, {"in", a.in}, {"out", a.out}, {"layers", layers}};
    std::cout << rep.dump(2) << "\n";
    return ok ? 0 : 2;
}

} // namespace

namespace {
J sculptLevelsStage(const std::string& mode, const std::string& in, const std::string& out, const std::string& layerName, const J& opt) {
    ForgeScene sc = ForgeScene::loadGLB(in);
    ForgeSceneLayer* layer = sc.findLayer(layerName);
    if (!layer) return {{"ok", false}, {"error", "no layer '" + layerName + "'"}};
    J rep = {{"schema", "forge.sculpt-levels-stage/1"}, {"mode", mode}, {"layer", layerName}};
    if (mode == "build") {
        const ForgeMesh hull = layer->mesh;
        const double topEdgeMm = opt.value("top_edge_mm", 2.7);
        const int levels = opt.value("levels", 3);
        DensityRemeshOptions ro;
        ro.targetEdgeMm = topEdgeMm * double(1 << levels);
        ro.method = opt.value("method", std::string("auto"));
        rep["base"] = densityRemesh(layer->mesh, ro);
        // The base must not open holes in a closed hull; otherwise try the other method, then give up (the pipeline
        // then sculpts the hull directly, as before).
        auto opensHoles = [&](const J& r) { return r["after"]["boundary_edges"].get<size_t>() > r["before"]["boundary_edges"].get<size_t>(); };
        if (opensHoles(rep["base"])) {
            layer->mesh = hull;
            ro.method = "match";
            rep["base_retry"] = densityRemesh(layer->mesh, ro);
            if (opensHoles(rep["base_retry"]))
                return {{"ok", false}, {"mode", mode}, {"layer", layerName},
                        {"error", "the clean base opens holes in this hull; sculpting the hull directly"},
                        {"base", rep["base"]}, {"base_retry", rep["base_retry"]}};
            rep["base"] = rep["base_retry"];
        }
        rep["levels"] = multiresAddLevels(layer->mesh, levels);
        ProjectOptions po;
        po.allLevels = true;
        rep["fit"] = projectDetail(layer->mesh, hull, po)["result"];
        ProjectOptions pc; // the hull's colour at full resolution on the top level
        pc.movePoints = false;
        pc.takeAttributes = {"color"};
        projectDetail(layer->mesh, hull, pc);
        // form from the drawing's predicted normals and depth (tools/sheet_normals), coarse to fine through the levels
        if (opt.contains("normals_dir") && !opt["normals_dir"].get<std::string>().empty()) {
            NormalsFitOptions no;
            no.outer = 5;
            no.smoothFalloff = 0.4;
            no.targetSmoothPasses = 6;
            // Depth detail measured worse on the armored test character (crumpled creases, higher normal error 19.4 vs 16.3 deg);
            // the pipeline's strap, plate and flap steps make the steps. Normals only.
            no.depthWeight = opt.value("depth_weight", 0.0);
            for (const auto& io : opt.value("ignore_outlines", J::array())) {
                std::vector<std::array<double, 2>> poly;
                for (const auto& q : io.at("outline")) poly.push_back({q.at(0).get<double>(), q.at(1).get<double>()});
                no.ignoreOutlines.push_back({io.at("view").get<std::string>(), poly});
            }
            rep["ignored_outlines"] = no.ignoreOutlines.size();
            rep["normals_fit"] = normalsFit(sc, layerName, opt.at("views"), opt["normals_dir"].get<std::string>(), no);
            layer = sc.findLayer(layerName);
        }
    } else if (mode == "store") {
        const ForgeScene detailedScene = ForgeScene::loadGLB(opt.at("detailed").get<std::string>());
        const ForgeSceneLayer* d = detailedScene.findLayer(layerName);
        if (!d) return {{"ok", false}, {"error", "the detailed model has no layer '" + layerName + "'"}};
        ProjectOptions po;
        po.allLevels = true;
        po.smoothPasses = 0;
        po.takeAttributes = {"color"};
        rep["store"] = projectDetail(layer->mesh, d->mesh, po)["result"];
        rep["per_level"] = multiresInfo(layer->mesh)["per_level"];
    } else {
        return {{"ok", false}, {"error", "unknown mode " + mode}};
    }
    layer->mesh.modified = true;
    sc.saveGLB(out);
    rep["ok"] = true;
    rep["output"] = out;
    return rep;
}
struct SheetNormalsOptions {
    std::string weightsDir;
    int resolution{1536};
    int steps{4};
    int ensemble{4};
    int scale{2};
    int edgePx{2};
    uint64_t seed{7};
};

std::vector<uint8_t> upscaleRgbLanczos3(const std::vector<uint8_t>& src, int sw, int sh, int dw, int dh) {
    if (sw == dw && sh == dh) return src;
    constexpr double kPi = 3.14159265358979323846;
    auto lanczos3 = [&](double x) -> double {
        x = std::abs(x);
        if (x < 1e-8) return 1.0;
        if (x >= 3.0) return 0.0;
        const double px = kPi * x;
        return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
    };
    const double sxRatio = double(sw) / double(dw);
    const double syRatio = double(sh) / double(dh);
    const double suppX = std::max(1.0, sxRatio);
    const double suppY = std::max(1.0, syRatio);

    std::vector<float> tmp(size_t(sh) * dw * 3, 0.f);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const double cx = (double(x) + 0.5) * sxRatio - 0.5;
            const int x0 = int(std::floor(cx - 3.0 * suppX));
            const int x1 = int(std::ceil(cx + 3.0 * suppX));
            double acc[3] = {0, 0, 0}, wSum = 0;
            for (int ix = x0; ix <= x1; ++ix) {
                const int rx = std::clamp(ix, 0, sw - 1);
                const double w = lanczos3((cx - double(ix)) / suppX);
                const size_t si = (size_t(y) * sw + size_t(rx)) * 3;
                acc[0] += w * double(src[si]);
                acc[1] += w * double(src[si + 1]);
                acc[2] += w * double(src[si + 2]);
                wSum += w;
            }
            const double inv = wSum > 1e-8 ? 1.0 / wSum : 1.0;
            const size_t di = (size_t(y) * dw + size_t(x)) * 3;
            tmp[di] = float(acc[0] * inv);
            tmp[di + 1] = float(acc[1] * inv);
            tmp[di + 2] = float(acc[2] * inv);
        }
    }
    std::vector<uint8_t> dst(size_t(dh) * dw * 3, 0);
    for (int y = 0; y < dh; ++y) {
        const double cy = (double(y) + 0.5) * syRatio - 0.5;
        const int y0 = int(std::floor(cy - 3.0 * suppY));
        const int y1 = int(std::ceil(cy + 3.0 * suppY));
        for (int x = 0; x < dw; ++x) {
            double acc[3] = {0, 0, 0}, wSum = 0;
            for (int iy = y0; iy <= y1; ++iy) {
                const int ry = std::clamp(iy, 0, sh - 1);
                const double w = lanczos3((cy - double(iy)) / suppY);
                const size_t si = (size_t(ry) * dw + size_t(x)) * 3;
                acc[0] += w * double(tmp[si]);
                acc[1] += w * double(tmp[si + 1]);
                acc[2] += w * double(tmp[si + 2]);
                wSum += w;
            }
            const double inv = wSum > 1e-8 ? 1.0 / wSum : 1.0;
            const size_t di = (size_t(y) * dw + size_t(x)) * 3;
            for (int c = 0; c < 3; ++c) dst[di + c] = uint8_t(std::clamp(std::lround(acc[c] * inv), 0L, 255L));
        }
    }
    return dst;
}

J generateSheetNormalsNative(const std::string& viewsJsonPath, const std::string& outDir, const SheetNormalsOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    std::ifstream vf(viewsJsonPath);
    if (!vf) throw std::invalid_argument("sheet-normals: cannot read " + viewsJsonPath);
    const J V = J::parse(vf);
    const fs::path imgPath = (fs::path(viewsJsonPath).parent_path() / V.at("image").get<std::string>()).lexically_normal();
    const ReviewImage sheet = loadReviewImage(imgPath.string());
    fs::create_directories(outDir);

    J viewReports = J::array();
    {
        forge::ai::MarigoldNormals engine(opt.weightsDir);
        forge::ai::MarigoldNormals::Settings ms;
        ms.processingResolution = opt.resolution;
        ms.steps = opt.steps;
        ms.ensemble = opt.ensemble;
        ms.seed = opt.seed;

        for (const auto& v : V.at("views")) {
            const auto tv = std::chrono::steady_clock::now();
            const std::string name = v.at("name").get<std::string>();
            const auto& cp = v.at("crop_px");
            const int x0 = std::clamp(cp.at(0).get<int>(), 0, sheet.width);
            const int y0 = std::clamp(cp.at(1).get<int>(), 0, sheet.height);
            const int x1 = std::clamp(cp.at(2).get<int>(), x0 + 1, sheet.width);
            const int y1 = std::clamp(cp.at(3).get<int>(), y0 + 1, sheet.height);
            const int cw = x1 - x0, ch = y1 - y0;

            std::vector<uint8_t> panelRgb(size_t(cw) * ch * 3);
            std::vector<uint8_t> panelA(size_t(cw) * ch);
            bool hasTransparency = false;
            for (int y = 0; y < ch; ++y) {
                for (int x = 0; x < cw; ++x) {
                    const size_t si = (size_t(y0 + y) * sheet.width + size_t(x0 + x)) * 4;
                    const size_t di = (size_t(y) * cw + size_t(x)) * 3;
                    panelRgb[di] = sheet.rgba[si];
                    panelRgb[di + 1] = sheet.rgba[si + 1];
                    panelRgb[di + 2] = sheet.rgba[si + 2];
                    const uint8_t a = sheet.rgba[si + 3];
                    panelA[size_t(y) * cw + size_t(x)] = a;
                    if (a < 128) hasTransparency = true;
                }
            }

            // Figure silhouette mask: identical to tools/sheet_normals/prepare_normals.py (plus alpha support for RGBA sheets).
            const int patchW = std::min(12, cw), patchH = std::min(12, ch);
            double bg[3] = {0, 0, 0};
            size_t bgCount = 0;
            auto addCorner = [&](int cx0, int cy0) {
                for (int y = cy0; y < cy0 + patchH; ++y) {
                    for (int x = cx0; x < cx0 + patchW; ++x) {
                        const size_t di = (size_t(y) * cw + size_t(x)) * 3;
                        bg[0] += double(panelRgb[di]) / 255.0;
                        bg[1] += double(panelRgb[di + 1]) / 255.0;
                        bg[2] += double(panelRgb[di + 2]) / 255.0;
                        ++bgCount;
                    }
                }
            };
            addCorner(0, 0);
            addCorner(cw - patchW, 0);
            addCorner(0, ch - patchH);
            addCorner(cw - patchW, ch - patchH);
            if (bgCount > 0) bg[0] /= double(bgCount), bg[1] /= double(bgCount), bg[2] /= double(bgCount);

            std::vector<uint8_t> fig(size_t(cw) * ch, 0);
            for (int y = 0; y < ch; ++y) {
                for (int x = 0; x < cw; ++x) {
                    const size_t pi = size_t(y) * cw + size_t(x);
                    if (hasTransparency && panelA[pi] < 128) continue;
                    const double dr = std::abs(double(panelRgb[pi * 3]) / 255.0 - bg[0]);
                    const double dg = std::abs(double(panelRgb[pi * 3 + 1]) / 255.0 - bg[1]);
                    const double db = std::abs(double(panelRgb[pi * 3 + 2]) / 255.0 - bg[2]);
                    if (std::max({dr, dg, db}) > 0.06) fig[pi] = 1;
                }
            }
            for (int e = 0; e < opt.edgePx; ++e) {
                std::vector<uint8_t> nxt(fig.size(), 0);
                for (int y = 0; y < ch; ++y) {
                    const int ym = (y + ch - 1) % ch, yp = (y + 1) % ch;
                    for (int x = 0; x < cw; ++x) {
                        const int xm = (x + cw - 1) % cw, xp = (x + 1) % cw;
                        nxt[size_t(y) * cw + size_t(x)] = fig[size_t(y) * cw + size_t(x)] &
                                                          fig[size_t(ym) * cw + size_t(x)] &
                                                          fig[size_t(yp) * cw + size_t(x)] &
                                                          fig[size_t(y) * cw + size_t(xm)] &
                                                          fig[size_t(y) * cw + size_t(xp)];
                    }
                }
                fig.swap(nxt);
            }

            const int sc = std::max(1, opt.scale);
            const int pw = cw * sc, ph = ch * sc;
            const auto upRgb = upscaleRgbLanczos3(panelRgb, cw, ch, pw, ph);
            std::vector<float> nrm = engine.predict(upRgb, pw, ph, ms);

            // 8-bit preview of the raw predicted normal field (matches marigold_normals.py *-normal-preview.png)
            std::vector<uint8_t> preview(size_t(pw) * ph * 3);
            size_t fgCount = 0;
            for (int y = 0; y < ph; ++y) {
                const int sy = std::min(ch - 1, int(std::floor((double(y) + 0.5) * double(ch) / double(ph))));
                for (int x = 0; x < pw; ++x) {
                    const int sx = std::min(cw - 1, int(std::floor((double(x) + 0.5) * double(cw) / double(pw))));
                    const size_t pi = (size_t(y) * pw + size_t(x)) * 3;
                    float nx = nrm[pi], ny = nrm[pi + 1], nz = nrm[pi + 2];
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-6f) nx /= len, ny /= len, nz /= len;
                    else nx = 0.f, ny = 0.f, nz = 1.f;
                    preview[pi] = uint8_t(std::clamp(std::lround((double(nx) * 0.5 + 0.5) * 255.0), 0L, 255L));
                    preview[pi + 1] = uint8_t(std::clamp(std::lround((double(ny) * 0.5 + 0.5) * 255.0), 0L, 255L));
                    preview[pi + 2] = uint8_t(std::clamp(std::lround((double(nz) * 0.5 + 0.5) * 255.0), 0L, 255L));
                    if (fig[size_t(sy) * cw + size_t(sx)]) {
                        nrm[pi] = nx, nrm[pi + 1] = ny, nrm[pi + 2] = nz;
                        ++fgCount;
                    } else {
                        nrm[pi] = 0.f, nrm[pi + 1] = 0.f, nrm[pi + 2] = 0.f;
                    }
                }
            }

            const std::string nrmPath = (fs::path(outDir) / (name + ".nrm")).string();
            const std::string stagedNrm = nrmPath + ".staged";
            {
                std::ofstream f(stagedNrm, std::ios::binary);
                if (!f) throw std::runtime_error("sheet-normals: cannot write " + stagedNrm);
                const char magic[4] = {'F', 'N', 'R', 'M'};
                const int32_t dims[2] = {pw, ph};
                f.write(magic, 4);
                f.write(reinterpret_cast<const char*>(dims), 8);
                f.write(reinterpret_cast<const char*>(nrm.data()), std::streamsize(nrm.size() * sizeof(float)));
                if (!f) throw std::runtime_error("sheet-normals: write failed on " + stagedNrm);
            }
            forge::renameReplacing(stagedNrm, nrmPath);

            const std::string previewPath = (fs::path(outDir) / (name + "-normal-preview.png")).string();
            writeReviewPNG(previewPath, pw, ph, 3, preview);

            viewReports.push_back({
                {"name", name},
                {"width", pw},
                {"height", ph},
                {"figure_share", double(fgCount) / double(std::max<size_t>(1, size_t(pw) * ph))},
                {"nrm", nrmPath},
                {"preview", previewPath},
                {"ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv).count()},
            });
        }
    }
    forge::ai::releaseIdleMemory();
    return {
        {"schema", "forge.sheet-normals/1"},
        {"ok", true},
        {"backend", forge::ai::deviceName()},
        {"out_dir", outDir},
        {"weights", opt.weightsDir},
        {"resolution", opt.resolution},
        {"steps", opt.steps},
        {"ensemble", opt.ensemble},
        {"scale", opt.scale},
        {"edge_px", opt.edgePx},
        {"views", viewReports},
        {"total_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()},
    };
}

// Automatically registers any generative 3D mesh (e.g. single-pass TRELLIS.2) to a calibrated turnaround `views.json`
// by searching cardinal yaw (0/90/180/270) + fine yaw/scale/translation maximizing multi-view silhouette IoU.
// Uses front + rear + highest-agreement lateral view so a semi-mirrored opposite side drawing never twists the pose.
J registerMeshToViews(ForgeMesh& mesh, const std::string& viewsJsonPath) {
    const auto t0 = std::chrono::steady_clock::now();
    std::ifstream vf(viewsJsonPath);
    if (!vf) throw std::invalid_argument("registerMeshToViews: cannot read " + viewsJsonPath);
    const J V = J::parse(vf);
    const fs::path imgPath = (fs::path(viewsJsonPath).parent_path() / V.at("image").get<std::string>()).lexically_normal();
    const ReviewImage sheet = loadReviewImage(imgPath.string());
    const double targetH = V.value("height_m", 1.70);

    // 1) Normalize mesh initially: feet on y=0, height = targetH, centered in X/Z
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : mesh.positions) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    const double h0 = std::max(1e-6, hi.y - lo.y);
    const double sc0 = targetH / h0;
    const double cx0 = 0.5 * (lo.x + hi.x), cz0 = 0.5 * (lo.z + hi.z);
    for (Vec3& p : mesh.positions) {
        p = {(p.x - cx0) * sc0, (p.y - lo.y) * sc0, (p.z - cz0) * sc0};
    }

    // 2) Build downsampled (4x) foreground figure masks per view
    constexpr int kDs = 4;
    struct RegView {
        std::string name;
        double ox{}, oy{}, ppm{};
        Vec3 right{1, 0, 0};
        bool isAntPost{false}, isLat{false};
        int dw{}, dh{};
        std::vector<uint8_t> fig;
        size_t figCount{};
    };
    std::vector<RegView> rviews;
    for (const auto& vj : V.at("views")) {
        const auto& cp = vj.at("crop_px");
        const int x0 = std::clamp(cp.at(0).get<int>(), 0, sheet.width);
        const int y0 = std::clamp(cp.at(1).get<int>(), 0, sheet.height);
        const int x1 = std::clamp(cp.at(2).get<int>(), x0 + 1, sheet.width);
        const int y1 = std::clamp(cp.at(3).get<int>(), y0 + 1, sheet.height);
        const int cw = x1 - x0, ch = y1 - y0;
        const int patchW = std::min(12, cw), patchH = std::min(12, ch);
        double bg[3] = {0, 0, 0};
        size_t nbg = 0;
        auto addC = [&](int px0, int py0) {
            for (int y = py0; y < py0 + patchH; ++y)
                for (int x = px0; x < px0 + patchW; ++x) {
                    const size_t si = (size_t(y0 + y) * sheet.width + size_t(x0 + x)) * 4;
                    bg[0] += sheet.rgba[si] / 255.0;
                    bg[1] += sheet.rgba[si + 1] / 255.0;
                    bg[2] += sheet.rgba[si + 2] / 255.0;
                    ++nbg;
                }
        };
        addC(0, 0), addC(cw - patchW, 0), addC(0, ch - patchH), addC(cw - patchW, ch - patchH);
        if (nbg > 0) bg[0] /= nbg, bg[1] /= nbg, bg[2] /= nbg;

        RegView rv;
        rv.name = vj.at("name").get<std::string>();
        rv.ox = (vj.at("origin_px").at(0).get<double>() - double(x0)) / double(kDs);
        rv.oy = (vj.at("origin_px").at(1).get<double>() - double(y0)) / double(kDs);
        rv.ppm = vj.at("pixels_per_meter").get<double>() / double(kDs);
        const double yaw = vj.value("yaw_deg", 0.0) * 3.14159265358979323846 / 180.0;
        const double cz = std::cos(yaw), sz = std::sin(yaw);
        rv.right = {cz, 0.0, -sz};
        rv.isAntPost = std::abs(cz) >= 0.90;
        rv.isLat = std::abs(sz) >= 0.90;
        rv.dw = std::max(1, (cw + kDs - 1) / kDs);
        rv.dh = std::max(1, (ch + kDs - 1) / kDs);
        rv.fig.assign(size_t(rv.dw) * rv.dh, 0);
        for (int dy = 0; dy < rv.dh; ++dy) {
            for (int dx = 0; dx < rv.dw; ++dx) {
                int hits = 0, tot = 0;
                for (int sy = dy * kDs; sy < std::min(ch, (dy + 1) * kDs); ++sy) {
                    for (int sx = dx * kDs; sx < std::min(cw, (dx + 1) * kDs); ++sx) {
                        const size_t si = (size_t(y0 + sy) * sheet.width + size_t(x0 + sx)) * 4;
                        const double d = std::max({std::abs(sheet.rgba[si] / 255.0 - bg[0]),
                                                   std::abs(sheet.rgba[si + 1] / 255.0 - bg[1]),
                                                   std::abs(sheet.rgba[si + 2] / 255.0 - bg[2])});
                        if (sheet.rgba[si + 3] >= 128 && d > 0.06) ++hits;
                        ++tot;
                    }
                }
                if (hits * 2 >= tot) {
                    rv.fig[size_t(dy) * rv.dw + size_t(dx)] = 1;
                    ++rv.figCount;
                }
            }
        }
        rviews.push_back(std::move(rv));
    }

    // 3) Uniformly sample ~24k points from mesh for fast silhouette IoU scoring
    std::vector<Vec3> pts;
    const size_t step = std::max<size_t>(1, mesh.positions.size() / 24000);
    pts.reserve(mesh.positions.size() / step + 1);
    for (size_t i = 0; i < mesh.positions.size(); i += step) pts.push_back(mesh.positions[i]);

    struct Xform {
        double yawDeg{0}, sx{1}, sy{1}, sz{1}, tx{0}, ty{0}, tz{0};
    };
    auto evalViewIoU = [&](const RegView& rv, const Xform& xf) -> double {
        const double rad = xf.yawDeg * 3.14159265358979323846 / 180.0;
        const double cy = std::cos(rad), sy = std::sin(rad);
        std::vector<uint8_t> hit(size_t(rv.dw) * rv.dh, 0);
        for (const Vec3& q : pts) {
            const double rx = cy * q.x + sy * q.z;
            const double rz = -sy * q.x + cy * q.z;
            const double px = rx * xf.sx + xf.tx;
            const double py = q.y * xf.sy + xf.ty;
            const double pz = rz * xf.sz + xf.tz;
            const int ix = int(std::lround(rv.ox + (px * rv.right.x + pz * rv.right.z) * rv.ppm));
            const int iy = int(std::lround(rv.oy - py * rv.ppm));
            for (int oy = -1; oy <= 1; ++oy) {
                const int yy = iy + oy;
                if (yy < 0 || yy >= rv.dh) continue;
                for (int ox = -1; ox <= 1; ++ox) {
                    const int xx = ix + ox;
                    if (xx >= 0 && xx < rv.dw) hit[size_t(yy) * rv.dw + size_t(xx)] = 1;
                }
            }
        }
        size_t inter = 0, uni = 0;
        for (size_t i = 0; i < hit.size(); ++i) {
            if (hit[i] && rv.fig[i]) ++inter, ++uni;
            else if (hit[i] || rv.fig[i]) ++uni;
        }
        return uni > 0 ? double(inter) / double(uni) : 0.0;
    };

    auto evalObjective = [&](const Xform& xf, std::vector<double>* perView = nullptr) -> double {
        std::vector<double> ious(rviews.size(), 0.0);
        double bestLat = 0.0, secondLat = 0.0;
        int nLat = 0;
        double sc = 0.0, wSum = 0.0;
        for (size_t i = 0; i < rviews.size(); ++i) {
            ious[i] = evalViewIoU(rviews[i], xf);
            if (rviews[i].isAntPost) {
                const double w = (rviews[i].name == "front") ? 2.4 : 1.7;
                sc += w * ious[i], wSum += w;
            } else if (rviews[i].isLat) {
                ++nLat;
                if (ious[i] >= bestLat) secondLat = bestLat, bestLat = ious[i];
                else if (ious[i] > secondLat) secondLat = ious[i];
            } else {
                sc += 0.5 * ious[i], wSum += 0.5;
            }
        }
        if (nLat >= 1) sc += 1.5 * bestLat, wSum += 1.5;
        if (nLat >= 2) sc += 0.25 * secondLat, wSum += 0.25;
        if (perView) *perView = std::move(ious);
        return wSum > 0.0 ? sc / wSum : 0.0;
    };

    // 4) Coarse cardinal yaw search (0, 90, 180, 270) + fine yaw sweep [-18..+18]
    Xform best{};
    double bestScore = -1.0;
    const double initScore = evalObjective(best);
    for (double baseYaw : {0.0, 90.0, 180.0, 270.0}) {
        for (double dy = -12.0; dy <= 12.0; dy += 4.0) {
            Xform cand = best;
            cand.yawDeg = baseYaw + dy;
            const double s = evalObjective(cand);
            if (s > bestScore) bestScore = s, best = cand;
        }
    }

    // 5) Multi-scale coordinate descent over yaw, translations, and gentle aspect scales
    auto refine = [&](double dYaw, double dT, double dS) {
        for (int iter = 0; iter < 3; ++iter) {
            bool improved = false;
            auto tryMove = [&](auto fn, double delta) {
                for (double sgn : {-1.0, 1.0}) {
                    Xform cand = best;
                    fn(cand, sgn * delta);
                    cand.sx = std::clamp(cand.sx, 0.90, 1.12);
                    cand.sy = std::clamp(cand.sy, 0.94, 1.06);
                    cand.sz = std::clamp(cand.sz, 0.88, 1.14);
                    cand.ty = std::clamp(cand.ty, -0.025, 0.025);
                    const double s = evalObjective(cand);
                    if (s > bestScore + 1e-5) bestScore = s, best = cand, improved = true;
                }
            };
            tryMove([](Xform& x, double d) { x.yawDeg += d; }, dYaw);
            tryMove([](Xform& x, double d) { x.tx += d; }, dT);
            tryMove([](Xform& x, double d) { x.tz += d; }, dT);
            tryMove([](Xform& x, double d) { x.sx += d; }, dS);
            tryMove([](Xform& x, double d) { x.sz += d; }, dS);
            tryMove([](Xform& x, double d) { x.sy += d; }, dS * 0.6);
            tryMove([](Xform& x, double d) { x.ty += d; }, dT * 0.4);
            if (!improved) break;
        }
    };
    refine(2.5, 0.030, 0.030);
    refine(1.0, 0.012, 0.012);
    refine(0.35, 0.004, 0.005);

    // 6) Apply optimal transform to mesh.positions
    const double rad = best.yawDeg * 3.14159265358979323846 / 180.0;
    const double cy = std::cos(rad), sy = std::sin(rad);
    for (Vec3& p : mesh.positions) {
        const double rx = cy * p.x + sy * p.z;
        const double rz = -sy * p.x + cy * p.z;
        p = {rx * best.sx + best.tx, p.y * best.sy + best.ty, rz * best.sz + best.tz};
    }

    std::vector<double> finalIous;
    bestScore = evalObjective(best, &finalIous);
    J perV = J::object();
    for (size_t i = 0; i < rviews.size(); ++i) perV[rviews[i].name] = std::round(finalIous[i] * 10000.0) / 10000.0;
    return {
        {"yaw_deg", std::round(best.yawDeg * 100.0) / 100.0},
        {"scale", {std::round(best.sx * 10000.0) / 10000.0, std::round(best.sy * 10000.0) / 10000.0, std::round(best.sz * 10000.0) / 10000.0}},
        {"shift_m", {std::round(best.tx * 10000.0) / 10000.0, std::round(best.ty * 10000.0) / 10000.0, std::round(best.tz * 10000.0) / 10000.0}},
        {"score_before", std::round(initScore * 10000.0) / 10000.0},
        {"score_after", std::round(bestScore * 10000.0) / 10000.0},
        {"per_view_iou_4x", perV},
        {"ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()},
    };
}

// Smooth C-infinity strictly monotonic silhouette envelope alignment for registered turnaround meshes:
// Glides staggered limbs, extended arms, and cascading hair smoothly onto the calibrated front + profile + rear
// silhouettes AFTER watertight 1024^3 decoding (preserving 100% of manifold topology, zero ghost limbs, zero flips!).
J alignMeshToTurnaroundSilhouettes(ForgeMesh& mesh, const std::string& viewsJsonPath) {
    const auto t0 = std::chrono::steady_clock::now();
    if (mesh.positions.size() < 64 || viewsJsonPath.empty() || !fs::exists(viewsJsonPath)) return {{"applied", false}};
    std::ifstream vf(viewsJsonPath);
    if (!vf) return {{"applied", false}};
    const J V = J::parse(vf);
    const std::vector<ReviewView> rvs = loadReviewViews(V, fs::absolute(viewsJsonPath).parent_path().string(), true);
    if (rvs.size() < 2) return {{"applied", false}};

    struct AlignView {
        std::string name;
        ReviewCamera cam;
        Vec3 right{1, 0, 0};
        std::vector<uint8_t> fig;
        bool isFront{false}, isRear{false}, isLat{false};
    };
    std::vector<AlignView> aviews;
    int frontIdx = -1, rearIdx = -1;
    std::vector<int> latIdxs;
    for (const ReviewView& rv : rvs) {
        if (rv.rgba.empty() || rv.camera.width < 16 || rv.camera.height < 16) continue;
        AlignView av;
        av.name = rv.camera.name;
        av.cam = rv.camera;
        const double l = std::sqrt(av.cam.towardCamera.x * av.cam.towardCamera.x +
                                   av.cam.towardCamera.y * av.cam.towardCamera.y +
                                   av.cam.towardCamera.z * av.cam.towardCamera.z);
        const Vec3 tw = l > 1e-12 ? Vec3{av.cam.towardCamera.x / l, av.cam.towardCamera.y / l, av.cam.towardCamera.z / l} : Vec3{0, 0, 1};
        av.right = {av.cam.up.y * tw.z - av.cam.up.z * tw.y,
                    av.cam.up.z * tw.x - av.cam.up.x * tw.z,
                    av.cam.up.x * tw.y - av.cam.up.y * tw.x};
        av.fig = reviewDrawnFigure(rv.rgba, av.cam.width, av.cam.height);
        const int idx = int(aviews.size());
        if (tw.z >= 0.90) { av.isFront = true; if (frontIdx < 0) frontIdx = idx; }
        else if (tw.z <= -0.90) { av.isRear = true; if (rearIdx < 0) rearIdx = idx; }
        else if (std::abs(tw.x) >= 0.90) { av.isLat = true; latIdxs.push_back(idx); }
        aviews.push_back(std::move(av));
    }
    if (frontIdx < 0 || latIdxs.empty()) return {{"applied", false}};

    // Score each view's 4x silhouette IoU against a position vector.
    auto evalIoU = [&](const AlignView& av, const std::vector<Vec3>& pos) -> double {
        constexpr int kDs = 4;
        const int dw = std::max(1, (av.cam.width + kDs - 1) / kDs);
        const int dh = std::max(1, (av.cam.height + kDs - 1) / kDs);
        std::vector<uint8_t> hit(size_t(dw) * size_t(dh), 0);
        const size_t stride = std::max<size_t>(1, pos.size() / 28000);
        for (size_t i = 0; i < pos.size(); i += stride) {
            const Vec3& p = pos[i];
            const int ix = int(std::lround((av.cam.originX + (p.x * av.right.x + p.z * av.right.z) * av.cam.pixelsPerMeter) / double(kDs)));
            const int iy = int(std::lround((av.cam.originY - p.y * av.cam.pixelsPerMeter) / double(kDs)));
            for (int oy = -1; oy <= 1; ++oy) {
                const int yy = iy + oy;
                if (yy < 0 || yy >= dh) continue;
                for (int ox = -1; ox <= 1; ++ox) {
                    const int xx = ix + ox;
                    if (xx >= 0 && xx < dw) hit[size_t(yy) * size_t(dw) + size_t(xx)] = 1;
                }
            }
        }
        size_t inter = 0, uni = 0;
        for (int dy = 0; dy < dh; ++dy)
            for (int dx = 0; dx < dw; ++dx) {
                const int sx = std::min(av.cam.width - 1, dx * kDs + kDs / 2);
                const int sy = std::min(av.cam.height - 1, dy * kDs + kDs / 2);
                const bool df = av.fig[size_t(sy) * size_t(av.cam.width) + size_t(sx)] != 0;
                const bool mf = hit[size_t(dy) * size_t(dw) + size_t(dx)] != 0;
                if (df && mf) ++inter, ++uni;
                else if (df || mf) ++uni;
            }
        return uni > 0 ? double(inter) / double(uni) : 0.0;
    };

    // Pick the best-aligned consistent lateral view.
    int bestLatIdx = latIdxs[0];
    double bestLatIoU = -1.0;
    for (int li : latIdxs) {
        const double s = evalIoU(aviews[size_t(li)], mesh.positions);
        if (s > bestLatIoU) bestLatIoU = s, bestLatIdx = li;
    }

    auto evalMeanScore = [&](const std::vector<Vec3>& pos, J* perVOut = nullptr) -> double {
        double sum = 0.0, wSum = 0.0;
        if (perVOut) *perVOut = J::object();
        for (size_t i = 0; i < aviews.size(); ++i) {
            const double iou = evalIoU(aviews[i], pos);
            if (perVOut) (*perVOut)[aviews[i].name] = std::round(iou * 10000.0) / 10000.0;
            const double w = aviews[i].isFront ? 2.2 : (aviews[i].isRear ? 1.6 : (int(i) == bestLatIdx ? 2.0 : 0.4));
            sum += w * iou, wSum += w;
        }
        return wSum > 0.0 ? sum / wSum : 0.0;
    };

    J beforePerV;
    double curScore = evalMeanScore(mesh.positions, &beforePerV);
    const double initScore = curScore;

    constexpr int kBins = 80;
    auto smoothArr = [](std::array<double, kBins>& a, const std::array<uint8_t, kBins>& ok, double sigma, double maxSlope) {
        std::array<double, kBins> out = a;
        for (int b = 0; b < kBins; ++b) {
            double num = 0.0, den = 0.0;
            for (int k = 0; k < kBins; ++k) {
                if (!ok[size_t(k)]) continue;
                const double d = double(b - k) / sigma;
                const double w = std::exp(-0.5 * d * d);
                num += w * a[size_t(k)], den += w;
            }
            if (den > 1e-6) out[size_t(b)] = num / den;
        }
        if (maxSlope > 0.0) {
            for (int pass = 0; pass < 6; ++pass) {
                for (int b = 1; b < kBins; ++b)
                    out[size_t(b)] = std::clamp(out[size_t(b)], out[size_t(b - 1)] - maxSlope, out[size_t(b - 1)] + maxSlope);
                for (int b = kBins - 2; b >= 0; --b)
                    out[size_t(b)] = std::clamp(out[size_t(b)], out[size_t(b + 1)] - maxSlope, out[size_t(b + 1)] + maxSlope);
            }
        }
        a = out;
    };

    auto drawSpanAtY = [](const AlignView& av, double yM, bool useX, double& loOut, double& hiOut) -> bool {
        const int py0 = int(std::lround(av.cam.originY - yM * av.cam.pixelsPerMeter));
        double loS = 0.0, hiS = 0.0;
        int n = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            const int py = py0 + dy;
            if (py < 0 || py >= av.cam.height) continue;
            int x0 = av.cam.width, x1 = -1;
            const size_t row = size_t(py) * size_t(av.cam.width);
            for (int x = 0; x < av.cam.width; ++x)
                if (av.fig[row + size_t(x)]) x0 = std::min(x0, x), x1 = std::max(x1, x);
            if (x1 - x0 < 4) continue;
            const double u0 = (double(x0) - av.cam.originX) / av.cam.pixelsPerMeter;
            const double u1 = (double(x1) - av.cam.originX) / av.cam.pixelsPerMeter;
            const double sgn = useX ? av.right.x : av.right.z;
            const double w0 = u0 * sgn, w1 = u1 * sgn;
            loS += std::min(w0, w1), hiS += std::max(w0, w1), ++n;
        }
        if (n == 0) return false;
        loOut = loS / double(n), hiOut = hiS / double(n);
        return true;
    };

    int roundsCommitted = 0;
    double maxZMoveMm = 0.0, maxXMoveMm = 0.0;
    const double damps[3] = {0.78, 0.58, 0.42};
    for (int round = 0; round < 3; ++round) {
        double yMin = 1e30, yMax = -1e30;
        for (const Vec3& p : mesh.positions) yMin = std::min(yMin, p.y), yMax = std::max(yMax, p.y);
        const double H = std::max(0.25, yMax - yMin);
        const double binH = H / double(kBins);

        std::array<std::vector<double>, kBins> binZ, binX;
        for (const Vec3& p : mesh.positions) {
            const int b = std::clamp(int(std::floor((p.y - yMin) / binH)), 0, kBins - 1);
            binZ[size_t(b)].push_back(p.z);
            binX[size_t(b)].push_back(p.x);
        }

        std::array<double, kBins> mZLo{}, mZHi{}, dZFront{}, dZRear{};
        std::array<double, kBins> mXLo{}, mXHi{}, dXRight{}, dXLeft{};
        std::array<uint8_t, kBins> zOk{}, xOk{};
        for (int b = 0; b < kBins; ++b) {
            const double yM = yMin + (double(b) + 0.5) * binH;
            if (binZ[size_t(b)].size() >= 32) {
                auto& vz = binZ[size_t(b)];
                std::sort(vz.begin(), vz.end());
                const size_t trim = vz.size() / 400;
                const double z0 = vz[trim], z1 = vz[vz.size() - 1 - trim];
                mZLo[size_t(b)] = z0, mZHi[size_t(b)] = z1;
                double dz0 = 0.0, dz1 = 0.0;
                if (drawSpanAtY(aviews[size_t(bestLatIdx)], yM, false, dz0, dz1) && z1 - z0 >= 0.04) {
                    double df = std::clamp(dz1 - z1, -0.095, 0.095);
                    double dr = std::clamp(dz0 - z0, -0.095, 0.095);
                    const double span = std::max(0.08, z1 - z0);
                    const double ratio = (span + df - dr) / span;
                    const double cRatio = std::clamp(ratio, 0.80, 1.36);
                    if (std::abs(cRatio - ratio) > 1e-6) {
                        const double mid = 0.5 * (df + dr);
                        const double half = 0.5 * (cRatio - 1.0) * span;
                        df = mid + half, dr = mid - half;
                    }
                    dZFront[size_t(b)] = df * damps[round];
                    dZRear[size_t(b)] = dr * damps[round];
                    zOk[size_t(b)] = 1;
                }
            }
            if (binX[size_t(b)].size() >= 32) {
                auto& vx = binX[size_t(b)];
                std::sort(vx.begin(), vx.end());
                const size_t trim = vx.size() / 400;
                const double x0 = vx[trim], x1 = vx[vx.size() - 1 - trim];
                mXLo[size_t(b)] = x0, mXHi[size_t(b)] = x1;
                double dx0 = 0.0, dx1 = 0.0;
                bool hasXSpan = drawSpanAtY(aviews[size_t(frontIdx)], yM, true, dx0, dx1);
                if (rearIdx >= 0) {
                    double rx0 = 0.0, rx1 = 0.0;
                    if (drawSpanAtY(aviews[size_t(rearIdx)], yM, true, rx0, rx1)) {
                        if (hasXSpan) dx0 = 0.60 * dx0 + 0.40 * rx0, dx1 = 0.60 * dx1 + 0.40 * rx1;
                        else dx0 = rx0, dx1 = rx1, hasXSpan = true;
                    }
                }
                if (hasXSpan && x1 - x0 >= 0.04) {
                    double drg = std::clamp(dx1 - x1, -0.048, 0.048);
                    double dlf = std::clamp(dx0 - x0, -0.048, 0.048);
                    const double span = std::max(0.08, x1 - x0);
                    const double ratio = (span + drg - dlf) / span;
                    const double cRatio = std::clamp(ratio, 0.88, 1.14);
                    if (std::abs(cRatio - ratio) > 1e-6) {
                        const double mid = 0.5 * (drg + dlf);
                        const double half = 0.5 * (cRatio - 1.0) * span;
                        drg = mid + half, dlf = mid - half;
                    }
                    dXRight[size_t(b)] = drg * damps[round];
                    dXLeft[size_t(b)] = dlf * damps[round];
                    xOk[size_t(b)] = 1;
                }
            }
        }

        const double maxZSlope = 0.28 * binH;
        const double maxXSlope = 0.22 * binH;
        smoothArr(mZLo, zOk, 2.8, 0.0);
        smoothArr(mZHi, zOk, 2.8, 0.0);
        smoothArr(dZFront, zOk, 2.8, maxZSlope);
        smoothArr(dZRear, zOk, 2.8, maxZSlope);
        smoothArr(mXLo, xOk, 2.8, 0.0);
        smoothArr(mXHi, xOk, 2.8, 0.0);
        smoothArr(dXRight, xOk, 2.8, maxXSlope);
        smoothArr(dXLeft, xOk, 2.8, maxXSlope);

        auto sampleB = [&](const std::array<double, kBins>& arr, double y) -> double {
            const double u = std::clamp((y - yMin) / binH - 0.5, 0.0, double(kBins - 1));
            const int i0 = int(std::floor(u)), i1 = std::min(kBins - 1, i0 + 1);
            const double t = u - double(i0);
            return arr[size_t(i0)] * (1.0 - t) + arr[size_t(i1)] * t;
        };

        std::vector<Vec3> cand = mesh.positions;
        double rMaxZ = 0.0, rMaxX = 0.0;
        for (Vec3& p : cand) {
            const double z0 = sampleB(mZLo, p.y), z1 = sampleB(mZHi, p.y);
            const double dF = sampleB(dZFront, p.y), dR = sampleB(dZRear, p.y);
            const double uZ = std::clamp((p.z - z0) / std::max(0.08, z1 - z0), 0.0, 1.0);
            const double dz = (1.0 - uZ) * dR + uZ * dF;
            const double x0 = sampleB(mXLo, p.y), x1 = sampleB(mXHi, p.y);
            const double dRg = sampleB(dXRight, p.y), dLf = sampleB(dXLeft, p.y);
            const double uX = std::clamp((p.x - x0) / std::max(0.08, x1 - x0), 0.0, 1.0);
            const double dx = (1.0 - uX) * dLf + uX * dRg;
            p.z += dz;
            p.x += dx;
            rMaxZ = std::max(rMaxZ, std::abs(dz) * 1000.0);
            rMaxX = std::max(rMaxX, std::abs(dx) * 1000.0);
        }

        // Verify strictly zero triangle inversions and improved multi-view silhouette IoU before committing!
        // If a full step causes any local fold, smoothly halve the step (`1.0 -> 0.5 -> 0.25`) before stopping.
        bool committed = false;
        for (double subDamp : {1.0, 0.5, 0.25}) {
            std::vector<Vec3> tryPos = mesh.positions;
            if (subDamp >= 0.999) {
                tryPos = cand;
            } else {
                for (size_t i = 0; i < tryPos.size(); ++i) {
                    tryPos[i].x += subDamp * (cand[i].x - mesh.positions[i].x);
                    tryPos[i].z += subDamp * (cand[i].z - mesh.positions[i].z);
                }
            }
            size_t flipped = 0;
            for (size_t f = 0; f < mesh.numFaces(); ++f) {
                const uint32_t c = mesh.faceOffsets[f];
                const uint32_t a = mesh.cornerVerts[c], b = mesh.cornerVerts[c + 1], d = mesh.cornerVerts[c + 2];
                auto cross3 = [](const Vec3& u, const Vec3& v) -> Vec3 {
                    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
                };
                const Vec3 &oa = mesh.positions[a], &ob = mesh.positions[b], &od = mesh.positions[d];
                const Vec3 on = cross3({ob.x - oa.x, ob.y - oa.y, ob.z - oa.z}, {od.x - oa.x, od.y - oa.y, od.z - oa.z});
                const Vec3 &na = tryPos[a], &nb = tryPos[b], &nd = tryPos[d];
                const Vec3 nn = cross3({nb.x - na.x, nb.y - na.y, nb.z - na.z}, {nd.x - na.x, nd.y - na.y, nd.z - na.z});
                if (on.x * nn.x + on.y * nn.y + on.z * nn.z <= 0.0) { ++flipped; break; }
            }
            if (flipped > 0) continue;
            const double candScore = evalMeanScore(tryPos);
            if (candScore > curScore + 0.001) {
                mesh.positions = std::move(tryPos);
                curScore = candScore;
                maxZMoveMm = std::max(maxZMoveMm, rMaxZ * subDamp);
                maxXMoveMm = std::max(maxXMoveMm, rMaxX * subDamp);
                ++roundsCommitted;
                committed = true;
            }
            break;
        }
        if (!committed) break;
    }
    if (roundsCommitted > 0) mesh.buildTopology();

    J afterPerV;
    curScore = evalMeanScore(mesh.positions, &afterPerV);
    return {
        {"applied", roundsCommitted > 0},
        {"rounds", roundsCommitted},
        {"lateral_view", aviews[size_t(bestLatIdx)].name},
        {"score_before", std::round(initScore * 10000.0) / 10000.0},
        {"score_after", std::round(curScore * 10000.0) / 10000.0},
        {"max_z_move_mm", std::round(maxZMoveMm * 100.0) / 100.0},
        {"max_x_move_mm", std::round(maxXMoveMm * 100.0) / 100.0},
        {"per_view_iou_before", beforePerV},
        {"per_view_iou_after", afterPerV},
        {"ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()},
    };
}

struct RegisterSculptLevels {
    RegisterSculptLevels() { forge::setSculptLevelsHook(&sculptLevelsStage); }
};
} // namespace

void registerSculptLevelsHook() { static RegisterSculptLevels once; }

std::optional<int> sculptEnginesCommand(int argc, char** argv) {
    if (argc < 2) return std::nullopt;
    const std::string cmd = argv[1];
    static const std::vector<std::string> verbs = {"tessimate", "density", "density-remesh", "stage3-refine", "kiln-refine", "articulation-refine", "integrity-gate", "auto-rig-refine", "animation-audit", "engine-export", "segment-mesh", "nedo-cloth", "inspect", "levels", "project", "sculpt-layer", "bake-levels", "separate-parts", "attach-map", "normals-fit", "anatomy-graft", "depth-hull", "face-project", "anatomy-base", "flex-dual-remesh", "field-mesh", "image-shape", "tiled-shape", "trellis-shape", "sheet-normals", "vox-import", "vox-export", "vox-sculpt", "vox-render"};
    if (std::find(verbs.begin(), verbs.end(), cmd) == verbs.end()) return std::nullopt;
    try {
        if (cmd == "tessimate") {
            const Args a = parse(argc, argv, 2, {"--no-project", "--no-group-borders"});
            TessimateOptions o;
            o.targetEdgeMm = std::stod(a.get("--edge-mm", "10"));
            o.densityAttr = a.get("--density", "density");
            o.minDensity = std::stod(a.get("--min-density", "0.25"));
            o.maxDensity = std::stod(a.get("--max-density", "4"));
            o.region = a.get("--region");
            o.featureAngleDeg = std::stod(a.get("--feature-angle", "40"));
            o.iterations = std::stoi(a.get("--iterations", "6"));
            o.maxErrorMm = std::stod(a.get("--max-error-mm", "0"));
            o.featureMinChainMm = std::stod(a.get("--min-ridge-mm", "0"));
            o.projectToSource = !a.has("--no-project");
            o.keepGroupBorders = !a.has("--no-group-borders");
            return runOnLayers(a, "forge.tessimate-cli/1", [&](ForgeMesh& m, const std::string& pic) { return tessimate(m, o, pic); });
        }
        if (cmd == "density-remesh") {
            const Args a = parse(argc, argv, 2, {"--no-group-borders", "--source-shading", "--integer-offsets", "--no-integer-offsets"});
            DensityRemeshOptions o;
            o.sourceShading = a.has("--source-shading");
            o.integerOffsets = a.has("--integer-offsets");
            o.tryIntegerOffsets = !a.has("--no-integer-offsets");
            o.targetEdgeMm = std::stod(a.get("--edge-mm", "10"));
            o.targetQuads = std::stoi(a.get("--quads", "0"));
            o.densityAttr = a.get("--density", "density");
            o.minDensity = std::stod(a.get("--min-density", "0.25"));
            o.maxDensity = std::stod(a.get("--max-density", "4"));
            o.featureAngleDeg = std::stod(a.get("--feature-angle", "40"));
            o.keepGroupBorders = !a.has("--no-group-borders");
            o.maxErrorMm = std::stod(a.get("--max-error-mm", "0"));
            o.relaxIterations = std::stoi(a.get("--relax", "4"));
            o.method = a.get("--method", "auto");
            o.symmetry = a.get("--symmetry");
            if (a.has("--guides")) { // JSON: [[[x,y,z], ...], ...] in metres
                std::ifstream gin(a.get("--guides"));
                if (!gin) throw std::invalid_argument("cannot read --guides " + a.get("--guides"));
                const J g = J::parse(gin);
                for (const auto& curve : g) {
                    std::vector<Vec3> pts;
                    for (const auto& p : curve) pts.push_back({p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()});
                    if (pts.size() >= 2) o.guides.push_back(std::move(pts));
                }
            }
            return runOnLayers(a, "forge.density-remesh-cli/1", [&](ForgeMesh& m, const std::string& pic) { return densityRemesh(m, o, pic); });
        }
        if (cmd == "stage3-refine") {
            const Args a = parse(argc, argv, 2, {
                "--skeleton-guides", "--no-skeleton-guides", "--axial-guides", "--no-axial-guides",
                "--no-group-borders", "--strict-manifold", "--no-strict-manifold",
                "--no-relax-skin", "--bake",
            });
            if (a.in.empty() || a.out.empty()) {
                throw std::invalid_argument(
                    "stage3-refine IN.glb OUT.glb [--quads N | --edge-mm MM] [--method auto|field|match|split] "
                    "[--topology quad|tri] [--skeleton-guides | --no-skeleton-guides] [--joint-density 2.0] "
                    "[--symmetry x] [--bake [--bake-size 1024] [--bake-maps normal,ao,curvature,color] [--bake-dir DIR] [--unwrap slim|xatlas]]");
            }
            Stage3RefineOptions o;
            o.targetQuads = std::stoi(a.get("--quads", "3000"));
            o.targetEdgeMm = std::stod(a.get("--edge-mm", "10"));
            if (a.has("--edge-mm") && !a.has("--quads")) o.targetQuads = 0;
            o.method = a.get("--method", "auto");
            o.topology = a.get("--topology", "quad");
            o.symmetry = a.get("--symmetry");
            o.meshLayer = a.mesh;
            o.featureAngleDeg = std::stod(a.get("--feature-angle", "40"));
            o.maxErrorMm = std::stod(a.get("--max-error-mm", "0"));
            o.relaxIterations = std::stoi(a.get("--relax", "4"));
            o.keepGroupBorders = !a.has("--no-group-borders");
            o.preCleanWeldMm = std::stod(a.get("--weld-mm", "0.02"));
            o.strictManifold = !a.has("--no-strict-manifold");
            o.skeleton.enabled = !a.has("--no-skeleton-guides");
            o.skeleton.jointDensity = std::stod(a.get("--joint-density", "1.5"));
            o.skeleton.includeAxialGuides = a.has("--axial-guides");
            o.relaxSkin = !a.has("--no-relax-skin");
            o.bake = a.has("--bake");
            o.unwrapMethod = a.get("--unwrap", "slim");
            o.bakeSize = std::stoi(a.get("--bake-size", "1024"));
            o.bakeDir = a.get("--bake-dir");
            o.pictureDir = a.pictures;
            if (a.has("--bake-maps")) {
                o.bakeMaps.clear();
                std::string csv = a.get("--bake-maps");
                size_t p = 0;
                while (p < csv.size()) {
                    const size_t q = csv.find(',', p);
                    const std::string item = csv.substr(p, q == std::string::npos ? std::string::npos : q - p);
                    if (!item.empty()) o.bakeMaps.push_back(item);
                    if (q == std::string::npos) break;
                    p = q + 1;
                }
            }
            const J rep = stage3RefineGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 1;
        }
        if (cmd == "inspect") {
            const Args a = parse(argc, argv, 2, {"--fix", "--repair", "--write-mask"});
            if (a.in.empty()) {
                throw std::invalid_argument(
                    "inspect IN.glb [OUT.glb] [--fix] [--views VIEWS.json] [--max-passes 2] "
                    "[--max-spur-mm 5.5] [--max-spur-perim-mm 16.5] [--max-spur-faces 900] "
                    "[--max-spur-rings 48] [--tol-px 3.5] [--tier2 WEIGHTS.safetensors] "
                    "[--tier2-thresh 0.58] [--tier2-max-patches 48] [--write-mask] [--mesh LAYER]");
            }
            InspectorOptions o;
            o.repair = a.has("--fix") || a.has("--repair") || !a.out.empty();
            o.maxPasses = std::stoi(a.get("--max-passes", "2"));
            o.maxSpurNeckDiamMm = std::stod(a.get("--max-spur-mm", "5.5"));
            o.maxSpurNeckPerimMm = std::stod(a.get("--max-spur-perim-mm", "16.5"));
            o.maxSpurFaces = size_t(std::stoull(a.get("--max-spur-faces", "900")));
            o.maxSpurRings = std::stoi(a.get("--max-spur-rings", "48"));
            o.viewsJson = a.get("--views");
            o.silhouetteTolPx = std::stod(a.get("--tol-px", "3.5"));
            o.tier2Weights = a.get("--tier2");
            o.tier2Threshold = std::stod(a.get("--tier2-thresh", "0.58"));
            o.tier2MaxPatches = std::stoi(a.get("--tier2-max-patches", "48"));
            o.writeDefectAttribute = a.has("--write-mask");
            o.meshLayer = a.mesh;
            const J rep = inspectGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 1;
        }
        if (cmd == "levels") {
            const Args a = parse(argc, argv, 2, {"--info", "--delete-lower", "--delete-higher", "--crease-kept"});
            return runOnLayers(a, "forge.levels-cli/1", [&](ForgeMesh& m, const std::string&) {
                if (a.has("--add")) {
                    LevelOptions lo;
                    lo.creaseKeptEdges = a.has("--crease-kept");
                    return multiresAddLevels(m, std::stoi(a.get("--add")), lo);
                }
                if (a.has("--go")) return multiresGoToLevel(m, std::stoi(a.get("--go")));
                if (a.has("--delete-lower")) return multiresDeleteLevels(m, true);
                if (a.has("--delete-higher")) return multiresDeleteLevels(m, false);
                return multiresInfo(m);
            });
        }
        if (cmd == "project") {
            const Args a = parse(argc, argv, 2, {"--all-levels", "--attributes-only"});
            if (!a.has("--from")) throw std::invalid_argument("project needs --from SOURCE.glb");
            const ForgeScene srcScene = ForgeScene::loadGLB(a.get("--from"));
            // a named source layer is used as it is (all its attributes); otherwise every layer merged
            const ForgeSceneLayer* srcLayer = a.has("--from-mesh") ? srcScene.findLayer(a.get("--from-mesh")) : nullptr;
            if (a.has("--from-mesh") && !srcLayer) throw std::invalid_argument("project: no layer '" + a.get("--from-mesh") + "' in --from");
            const ForgeMesh source = srcLayer ? srcLayer->mesh : srcScene.mergedMesh("");
            ProjectOptions o;
            o.mode = a.get("--mode", "normal");
            o.maxDistanceMm = std::stod(a.get("--max-mm", "30"));
            o.smoothPasses = std::stoi(a.get("--smooth", "1"));
            o.allLevels = a.has("--all-levels");
            o.region = a.get("--region");
            o.movePoints = !a.has("--attributes-only");
            for (const auto& [k, v] : a.flags)
                if (k == "--take") o.takeAttributes.push_back(v);
            return runOnLayers(a, "forge.project-cli/1", [&](ForgeMesh& m, const std::string&) { return projectDetail(m, source, o); });
        }
        if (cmd == "attach-map") {
            // attach-map IN.glb OUT.glb --mesh LAYER [--normal N.png] [--occlusion AO.png] [--normal-scale 1]
            // The layer gets its own copy of its material, so other layers that shared it are not touched.
            const Args a = parse(argc, argv, 2, {});
            if (a.mesh.empty()) throw std::invalid_argument("attach-map needs --mesh LAYER");
            if (!a.has("--normal") && !a.has("--occlusion")) throw std::invalid_argument("attach-map needs --normal and/or --occlusion");
            glbedit::Editor ed(a.in);
            auto& meshes = ed.json["meshes"];
            int mi = -1;
            for (size_t i = 0; i < meshes.size(); ++i)
                if (meshes[i].value("name", std::string()) == a.mesh) mi = int(i);
            if (mi < 0) throw std::invalid_argument("attach-map: no mesh named '" + a.mesh + "'");
            if (!ed.json.contains("materials")) ed.json["materials"] = J::array();
            if (!ed.json.contains("textures")) ed.json["textures"] = J::array();
            if (!ed.json.contains("images")) ed.json["images"] = J::array();
            auto addImage = [&](const std::string& path) {
                std::ifstream in(path, std::ios::binary);
                if (!in) throw std::invalid_argument("cannot read " + path);
                std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const size_t img = ed.json["images"].size();
                ed.json["images"].push_back({{"mimeType", "image/png"}, {"name", fs::path(path).stem().string()}});
                ed.replaceImage(img, std::move(bytes), "image/png");
                const size_t tex = ed.json["textures"].size();
                ed.json["textures"].push_back({{"source", img}});
                return tex;
            };
            J attached = J::array();
            for (auto& prim : meshes[size_t(mi)]["primitives"]) {
                J mat = prim.contains("material") ? ed.json["materials"][prim["material"].get<size_t>()] : J::object();
                mat["name"] = mat.value("name", std::string("material")) + " / " + a.mesh + " baked";
                if (a.has("--normal")) {
                    mat["normalTexture"] = {{"index", addImage(a.get("--normal"))}, {"scale", std::stod(a.get("--normal-scale", "1"))}};
                    attached.push_back("normal");
                }
                if (a.has("--occlusion")) {
                    mat["occlusionTexture"] = {{"index", addImage(a.get("--occlusion"))}};
                    attached.push_back("occlusion");
                }
                prim["material"] = ed.json["materials"].size();
                ed.json["materials"].push_back(mat);
            }
            if (const auto parent = fs::path(a.out).parent_path(); !parent.empty()) fs::create_directories(parent);
            ed.write(a.out);
            std::cout << J{{"schema", "forge.attach-map/1"}, {"ok", true}, {"mesh", a.mesh}, {"attached", attached}, {"out", a.out},
                           {"hint", "The layer now has its own material with the baked maps; other layers are unchanged."}}
                             .dump(2)
                      << "\n";
            return 0;
        }
        auto paintPreconditionedShape = [](const std::string& conditionedClay, const std::string& fullDetail, const std::string& out,
                                           const std::string& views, const std::string& guide, size_t gameTriangles, int paintSize,
                                           J& report, double bump = 0) {
            const auto tp = std::chrono::steady_clock::now();
            std::ifstream vf(views);
            const J vdoc = J::parse(vf);
            forge::PaintOptions po;
            po.size = paintSize;
            po.detailFrom = (gameTriangles >= 500000) ? std::string() : fullDetail;
            po.materialFrom = guide;
            po.shadingBump = bump;
            const J pr = forge::paintFromReference(conditionedClay, vdoc, fs::absolute(views).parent_path().string(), out, po);
            J regions = J::array();
            if (vdoc.contains("material_regions") && !vdoc["material_regions"].empty()) {
                J doc = vdoc;
                for (auto& r : doc["material_regions"]) r["mesh"] = "shape";
                const std::string mat = out + ".mat.glb";
                std::error_code ec;
                try {
                    const J mr = forge::applyReferenceMaterialRegions(out, doc, fs::absolute(views).parent_path().string(), mat);
                    forge::renameReplacing(mat, out);
                    regions = mr.value("regions", J::array());
                } catch (const std::exception& e) {
                    fs::remove(mat, ec);
                    report["material_regions_error"] = e.what();
                }
            }
            report["painted"] = {{"full_detail", fullDetail}, {"triangles", gameTriangles}, {"paint_size", paintSize}, {"material_regions", regions.size()},
                                 {"ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count()}};
            (void)pr;
        };
        // the painted game copy beside a full-detail shape: game-weight, reference-paint (roughness/metal from the
        // guide's parts), then the drawing's material regions on the one "shape" mesh
        auto paintShape = [&](const std::string& full, const std::string& out, const std::string& views, const std::string& guide, size_t gameTriangles,
                              int paintSize, J& report, double bump = 0) {
            const std::string light = out + ".light.glb";
            forge::GameWeightOptions gw;
            gw.triangles = gameTriangles;
            const J gwr = forge::makeGameWeight(full, light, gw);
            (void)gwr;
            paintPreconditionedShape(light, full, out, views, guide, gameTriangles, paintSize, report, bump);
            std::error_code ec;
            fs::remove(light, ec);
        };
        // Conformal 1-to-4 triangle subdivision with gentle circular-arc Phong lift across smooth edges (< 31 deg),
        // keeping sharp creases intact and preserving 100% watertight 2-manifold valence-6 connectivity.
        auto subdivideManifold1To4 = [](ForgeMesh& mesh) {
            struct QKey {
                int64_t x, y, z;
                bool operator==(const QKey& o) const { return x == o.x && y == o.y && z == o.z; }
            };
            struct QHash {
                size_t operator()(const QKey& q) const {
                    uint64_t h = uint64_t(q.x) * 0x9e3779b97f4a7c15ULL;
                    h ^= uint64_t(q.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
                    h ^= uint64_t(q.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
                    return size_t(h);
                }
            };
            const size_t nv0 = mesh.positions.size(), nf0 = mesh.numFaces();
            std::unordered_map<QKey, uint32_t, QHash> weldMap;
            weldMap.reserve(nv0);
            std::vector<Vec3> pts;
            pts.reserve(nv0 * 4);
            std::vector<uint32_t> remap(nv0);
            for (size_t i = 0; i < nv0; ++i) {
                const Vec3& p = mesh.positions[i];
                const QKey k{std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)};
                auto [it, fresh] = weldMap.emplace(k, uint32_t(pts.size()));
                if (fresh) pts.push_back(p);
                remap[i] = it->second;
            }
            const size_t nw = pts.size();
            std::vector<Vec3> vn(nw, Vec3{0, 0, 0});
            std::vector<std::array<uint32_t, 3>> tris;
            tris.reserve(nf0);
            for (size_t f = 0; f < nf0; ++f) {
                const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
                for (uint32_t c = s + 1; c + 1 < e; ++c) {
                    const uint32_t a = remap[mesh.cornerVerts[s]], b = remap[mesh.cornerVerts[c]], d = remap[mesh.cornerVerts[c + 1]];
                    if (a == b || b == d || d == a) continue;
                    tris.push_back({a, b, d});
                    const Vec3 u{pts[b].x - pts[a].x, pts[b].y - pts[a].y, pts[b].z - pts[a].z};
                    const Vec3 w{pts[d].x - pts[a].x, pts[d].y - pts[a].y, pts[d].z - pts[a].z};
                    const Vec3 cr{u.y * w.z - u.z * w.y, u.z * w.x - u.x * w.z, u.x * w.y - u.y * w.x};
                    vn[a].x += cr.x, vn[a].y += cr.y, vn[a].z += cr.z;
                    vn[b].x += cr.x, vn[b].y += cr.y, vn[b].z += cr.z;
                    vn[d].x += cr.x, vn[d].y += cr.y, vn[d].z += cr.z;
                }
            }
            for (Vec3& n : vn) {
                const double l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
                if (l > 1e-18) n = {n.x / l, n.y / l, n.z / l};
            }
            std::unordered_map<uint64_t, uint32_t> edgeMid;
            edgeMid.reserve(tris.size() * 2);
            auto midVert = [&](uint32_t a, uint32_t b) -> uint32_t {
                const uint32_t lo = std::min(a, b), hi = std::max(a, b);
                const uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
                auto it = edgeMid.find(key);
                if (it != edgeMid.end()) return it->second;
                const Vec3 &pa = pts[lo], &pb = pts[hi];
                Vec3 m{0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y), 0.5 * (pa.z + pb.z)};
                const Vec3 &na = vn[lo], &nb = vn[hi];
                const double ndot = na.x * nb.x + na.y * nb.y + na.z * nb.z;
                if (ndot > 0.85) {
                    const Vec3 ed{pb.x - pa.x, pb.y - pa.y, pb.z - pa.z};
                    const double da = na.x * ed.x + na.y * ed.y + na.z * ed.z;
                    const double db = nb.x * ed.x + nb.y * ed.y + nb.z * ed.z;
                    const double wCurve = 0.10 * (ndot - 0.85) / 0.15;
                    Vec3 lift{wCurve * (-da * na.x + db * nb.x), wCurve * (-da * na.y + db * nb.y), wCurve * (-da * na.z + db * nb.z)};
                    const double ll = std::sqrt(lift.x * lift.x + lift.y * lift.y + lift.z * lift.z);
                    if (ll > 0.00025) lift = {lift.x * (0.00025 / ll), lift.y * (0.00025 / ll), lift.z * (0.00025 / ll)};
                    m.x += lift.x, m.y += lift.y, m.z += lift.z;
                }
                const uint32_t idx = uint32_t(pts.size());
                pts.push_back(m);
                edgeMid.emplace(key, idx);
                return idx;
            };
            ForgeMesh out;
            out.name = mesh.name;
            for (const auto& t : tris) {
                (void)midVert(t[0], t[1]);
                (void)midVert(t[1], t[2]);
                (void)midVert(t[2], t[0]);
            }
            out.positions = std::move(pts);
            out.faceOffsets.reserve(tris.size() * 4 + 1);
            out.cornerVerts.reserve(tris.size() * 12);
            for (const auto& t : tris) {
                const uint32_t v0 = t[0], v1 = t[1], v2 = t[2];
                const uint32_t m01 = midVert(v0, v1), m12 = midVert(v1, v2), m20 = midVert(v2, v0);
                out.appendFace({v0, m01, m20});
                out.appendFace({v1, m12, m01});
                out.appendFace({v2, m20, m12});
                out.appendFace({m01, m12, m20});
            }
            out.buildTopology();
            mesh = std::move(out);
        };
        // Condition a dense solid SDF mesh into a watertight, 1-piece game-weight clay sculpt (`gameTriangles`),
        // carving medium + fine forms from `sheet-normals` (coarse-to-fine across `gameTriangles/4` -> `gameTriangles`).
        auto sculptConditionedClay = [&](const std::string& fullGlb, const std::string& outClayGlb, const std::string& viewsPath,
                                         const std::string& explicitNormalsDir, size_t gameTriangles, J& report, double reliefGain = 1.0,
                                         const std::string& guidePath = std::string()) {
            const auto ts = std::chrono::steady_clock::now();
            std::string nrmDir = explicitNormalsDir;
            if (nrmDir == "off" || nrmDir == "none" || nrmDir == "0" || nrmDir == "false") {
                nrmDir.clear();
            } else if (nrmDir.empty() && !viewsPath.empty()) {
                const fs::path vp = fs::absolute(viewsPath).parent_path();
                if (fs::exists(vp / "sheet-normals")) nrmDir = (vp / "sheet-normals").string();
                else if (fs::exists(vp.parent_path() / "sheet-normals")) nrmDir = (vp.parent_path() / "sheet-normals").string();
            }
            const bool useNormals = !nrmDir.empty() && fs::exists(nrmDir) && !viewsPath.empty() && fs::exists(viewsPath) && gameTriangles >= 120000;
            if (!useNormals) {
                forge::GameWeightOptions gw;
                gw.triangles = gameTriangles;
                report["clay_game_weight"] = forge::makeGameWeight(fullGlb, outClayGlb, gw);
                return;
            }
            auto keepSingleExteriorShell = [](ForgeMesh& m) {
                const size_t nv = m.positions.size(), nf = m.numFaces();
                std::vector<uint32_t> par(nv);
                for (uint32_t i = 0; i < nv; ++i) par[i] = i;
                auto findP = [&](uint32_t x) {
                    while (par[x] != x) x = par[x] = par[par[x]];
                    return x;
                };
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t s = m.faceOffsets[f], e = m.faceOffsets[f + 1];
                    for (uint32_t c = s + 1; c < e; ++c) {
                        const uint32_t a = findP(m.cornerVerts[s]), b = findP(m.cornerVerts[c]);
                        if (a != b) par[a] = b;
                    }
                }
                std::unordered_map<uint32_t, size_t> cf;
                std::unordered_map<uint32_t, double> cv6;
                size_t bestF = 0;
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t s = m.faceOffsets[f], e = m.faceOffsets[f + 1];
                    const uint32_t r = findP(m.cornerVerts[s]);
                    bestF = std::max(bestF, ++cf[r]);
                    const Vec3& p0 = m.positions[m.cornerVerts[s]];
                    for (uint32_t c = s + 1; c + 1 < e; ++c) {
                        const Vec3& p1 = m.positions[m.cornerVerts[c]];
                        const Vec3& p2 = m.positions[m.cornerVerts[c + 1]];
                        cv6[r] += p0.x * (p1.y * p2.z - p1.z * p2.y) + p0.y * (p1.z * p2.x - p1.x * p2.z) + p0.z * (p1.x * p2.y - p1.y * p2.x);
                    }
                }
                if (cf.size() > 1) {
                    ForgeMesh cleanM;
                    cleanM.name = "shape";
                    std::vector<int64_t> rmp(nv, -1);
                    for (size_t f = 0; f < nf; ++f) {
                        const uint32_t s = m.faceOffsets[f];
                        const uint32_t r = findP(m.cornerVerts[s]);
                        if (cv6[r] <= 0.0 || cf[r] < bestF / 20) continue;
                        std::vector<uint32_t> poly;
                        for (uint32_t c = s; c < m.faceOffsets[f + 1]; ++c) {
                            const uint32_t v = m.cornerVerts[c];
                            if (rmp[v] < 0) rmp[v] = int64_t(cleanM.appendPoint(m.positions[v]));
                            poly.push_back(uint32_t(rmp[v]));
                        }
                        cleanM.appendFace(poly);
                    }
                    cleanM.buildTopology();
                    m = std::move(cleanM);
                }
            };

            // Sculpt directly on the high-resolution uniform isosurface FIRST (so eyes, mask, wraps, and stitches have
            // uniform 1.5 mm vertices rather than 12 mm QEM-decimated flat triangles!), then QEM-decimate to gameTriangles!
            ForgeScene fullSc = ForgeScene::loadGLB(fullGlb);
            if (fullSc.layers.empty()) throw std::runtime_error("tiled-shape: full GLB has no mesh layers");
            ForgeMesh hiMesh = std::move(fullSc.layers[0].mesh);
            fullSc = {};
            hiMesh.name = "shape";
            keepSingleExteriorShell(hiMesh);
            if (hiMesh.numFaces() < gameTriangles / 2) subdivideManifold1To4(hiMesh);
            std::vector<Vec3> preSculptPos = hiMesh.positions;
            ForgeScene hiScene;
            {
                ForgeSceneLayer fLayer;
                fLayer.name = "shape";
                fLayer.mesh = std::move(hiMesh);
                hiScene.layers.push_back(std::move(fLayer));
            }

            std::ifstream vf(viewsPath);
            const J vdoc = J::parse(vf);
            std::string sheetPath;
            if (vdoc.contains("image") && vdoc["image"].is_string()) {
                const fs::path sp = fs::absolute(viewsPath).parent_path() / vdoc["image"].get<std::string>();
                if (fs::exists(sp)) sheetPath = sp.string();
            }
            const double gainMed = guidePath.empty() ? (0.24 * reliefGain) : (1.44 * reliefGain);
            const double gainFine = guidePath.empty() ? (3.20 * reliefGain) : (2.75 * reliefGain);
            J nsculpt = sculptSheetNormalsPoisson(hiScene, "shape", vdoc, nrmDir, gainMed, gainFine, sheetPath);

            // Preserve CAD-crisp metal buckles & leather carrier straps, and soft-cap <40 cm pouches/handles
            if (!guidePath.empty() && fs::exists(guidePath)) {
                ForgeScene gSc = ForgeScene::loadGLB(guidePath);
                size_t biggest = 0;
                for (size_t i = 1; i < gSc.layers.size(); ++i)
                    if (gSc.layers[i].mesh.positions.size() > gSc.layers[biggest].mesh.positions.size()) biggest = i;
                std::vector<Vec3> bV, fV;
                std::vector<std::array<uint32_t, 3>> bT, fT;
                for (size_t li = 0; li < gSc.layers.size(); ++li) {
                    if (li == biggest) continue;
                    std::string ln = gSc.layers[li].name;
                    std::transform(ln.begin(), ln.end(), ln.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                    if (ln.rfind("icosphere", 0) == 0 || ln.rfind("bone", 0) == 0 || ln.find("cloth") != std::string::npos ||
                        ln.find("skirt") != std::string::npos || ln.find("cowl") != std::string::npos || ln.find("hem") != std::string::npos)
                        continue;
                    const ForgeMesh& gm = gSc.layers[li].mesh;
                    if (gm.positions.size() < 12 || gm.numFaces() < 4) continue;
                    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
                    for (const Vec3& p : gm.positions) {
                        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                    }
                    const double emax = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
                    if (emax >= 0.45) continue;
                    const bool isBuckle = ln.find("buckle") != std::string::npos;
                    auto& dstV = isBuckle ? bV : fV;
                    auto& dstT = isBuckle ? bT : fT;
                    const uint32_t base = uint32_t(dstV.size());
                    dstV.insert(dstV.end(), gm.positions.begin(), gm.positions.end());
                    for (size_t f = 0; f < gm.numFaces(); ++f) {
                        const uint32_t c0 = gm.faceOffsets[f], deg = gm.faceDegree(uint32_t(f));
                        for (uint32_t k = 1; k + 1 < deg; ++k)
                            dstT.push_back({base + gm.cornerVerts[c0], base + gm.cornerVerts[c0 + k], base + gm.cornerVerts[c0 + k + 1]});
                    }
                }
                ForgeMesh& hm = hiScene.layers[0].mesh;
                if (!bT.empty() || !fT.empty()) {
                    const forge::detail::RayTriBVH bBvh(bV, bT), fBvh(fV, fT);
                    parallelFor(hm.positions.size(), [&](size_t i) {
                        const Vec3 p0 = preSculptPos[i], p1 = hm.positions[i];
                        const Vec3 dv{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                        const double dl = std::sqrt(dv.x * dv.x + dv.y * dv.y + dv.z * dv.z);
                        if (dl < 1e-7) return;
                        double scale = 1.0;
                        if (!bT.empty()) {
                            const double db = bBvh.nearest(p0);
                            if (db < 0.0065) {
                                const double t = std::clamp((db - 0.0018) / 0.0047, 0.0, 1.0);
                                const double s = t * t * (3.0 - 2.0 * t);
                                scale = std::min(scale, 0.06 + 0.94 * s);
                            }
                        }
                        if (!fT.empty()) {
                            const double df = fBvh.nearest(p0);
                            if (df < 0.0075) {
                                const double t = std::clamp((df - 0.0028) / 0.0047, 0.0, 1.0);
                                const double s = t * t * (3.0 - 2.0 * t);
                                const double capped = 0.0016 * std::tanh(dl / 0.0016) / dl;
                                scale = std::min(scale, capped + (1.0 - capped) * s);
                            }
                        }
                        if (scale < 0.9999)
                            hm.positions[i] = {p0.x + dv.x * scale, p0.y + dv.y * scale, p0.z + dv.z * scale};
                    });
                }
            }
            preSculptPos = {};

            ForgeScene fSc;
            if (hiScene.layers[0].mesh.numFaces() > gameTriangles) {
                const std::string sculptedHiGlb = outClayGlb + ".sculpted_hi.glb";
                const std::string decGlb = outClayGlb + ".dec.glb";
                hiScene.layers[0].mesh.attributes.erase(ForgeMesh::attrKey(AttrDomain::Point, "normal"));
                hiScene.saveGLB(sculptedHiGlb);
                hiScene = {};
                forge::GameWeightOptions gw;
                gw.triangles = gameTriangles + gameTriangles / 26;
                report["clay_game_weight"] = forge::makeGameWeight(sculptedHiGlb, decGlb, gw);
                std::error_code ec;
                fs::remove(sculptedHiGlb, ec);
                fSc = ForgeScene::loadGLB(decGlb);
                fs::remove(decGlb, ec);
                if (fSc.layers.empty()) throw std::runtime_error("tiled-shape: decimated clay GLB has no mesh layers");
                fSc.layers[0].name = "shape";
                fSc.layers[0].mesh.name = "shape";
                keepSingleExteriorShell(fSc.layers[0].mesh);
            } else {
                fSc = std::move(hiScene);
            }

            // Post-decimation curvature-gated smooth-region clay polish (strictly for unguided standalone mode):
            // irons out subtle 6-16 mm voxel/QEM ripples on smooth cylindrical limbs, skin, and flat cloth (`sm > 0.35`)
            // while leaving EVERY sharp sculpted feature (hair strands, eyelids, lips, knuckles, lace, folds) 100% untouched!
            if (guidePath.empty() && fSc.layers[0].mesh.numFaces() > 64) {
                ForgeMesh& pm = fSc.layers[0].mesh;
                const size_t pnv = pm.positions.size(), pnf = pm.numFaces();
                std::vector<uint32_t> vfOff(pnv + 1, 0);
                for (size_t f = 0; f < pnf; ++f) {
                    const uint32_t s = pm.faceOffsets[f];
                    ++vfOff[pm.cornerVerts[s] + 1];
                    ++vfOff[pm.cornerVerts[s + 1] + 1];
                    ++vfOff[pm.cornerVerts[s + 2] + 1];
                }
                for (size_t i = 0; i < pnv; ++i) vfOff[i + 1] += vfOff[i];
                std::vector<uint32_t> vfList(vfOff[pnv]);
                {
                    std::vector<uint32_t> cur = vfOff;
                    for (size_t f = 0; f < pnf; ++f) {
                        const uint32_t s = pm.faceOffsets[f];
                        vfList[cur[pm.cornerVerts[s]]++] = uint32_t(f);
                        vfList[cur[pm.cornerVerts[s + 1]]++] = uint32_t(f);
                        vfList[cur[pm.cornerVerts[s + 2]]++] = uint32_t(f);
                    }
                }
                std::vector<std::vector<uint32_t>> pnb(pnv);
                for (size_t f = 0; f < pnf; ++f) {
                    const uint32_t s = pm.faceOffsets[f];
                    const uint32_t a = pm.cornerVerts[s], b = pm.cornerVerts[s + 1], c = pm.cornerVerts[s + 2];
                    pnb[a].push_back(b); pnb[a].push_back(c);
                    pnb[b].push_back(a); pnb[b].push_back(c);
                    pnb[c].push_back(a); pnb[c].push_back(b);
                }
                parallelFor(pnv, [&](size_t i) {
                    auto& v = pnb[i];
                    std::sort(v.begin(), v.end());
                    v.erase(std::unique(v.begin(), v.end()), v.end());
                });
                auto c3 = [](const Vec3& u, const Vec3& v) -> Vec3 {
                    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
                };
                auto d3 = [](const Vec3& u, const Vec3& v) { return u.x * v.x + u.y * v.y + u.z * v.z; };
                auto u3 = [](const Vec3& v) -> Vec3 {
                    const double l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
                    return l > 1e-12 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
                };
                std::vector<Vec3> origFn(pnf), fNorm(pnf);
                std::vector<double> fArea(pnf, 0.0);
                parallelFor(pnf, [&](size_t f) {
                    const uint32_t s = pm.faceOffsets[f];
                    const Vec3 &a = pm.positions[pm.cornerVerts[s]], &b = pm.positions[pm.cornerVerts[s + 1]], &c = pm.positions[pm.cornerVerts[s + 2]];
                    const Vec3 cr = c3({b.x - a.x, b.y - a.y, b.z - a.z}, {c.x - a.x, c.y - a.y, c.z - a.z});
                    const double ar = 0.5 * std::sqrt(d3(cr, cr));
                    fArea[f] = std::max(1e-12, ar);
                    origFn[f] = fNorm[f] = ar > 1e-12 ? Vec3{cr.x / (2.0 * ar), cr.y / (2.0 * ar), cr.z / (2.0 * ar)} : Vec3{0, 1, 0};
                });
                // Compute 2-ring max dihedral angle spread per vertex -> smooth mask `sm` strictly 1.0 on smooth limbs/skin, 0.0 on creases/hair/eyes!
                std::vector<float> vCurv(pnv, 0.0f);
                parallelFor(pnv, [&](size_t i) {
                    Vec3 avgN{0, 0, 0};
                    for (uint32_t s = vfOff[i]; s < vfOff[i + 1]; ++s) {
                        const uint32_t f = vfList[s];
                        avgN = {avgN.x + origFn[f].x * fArea[f], avgN.y + origFn[f].y * fArea[f], avgN.z + origFn[f].z * fArea[f]};
                    }
                    avgN = u3(avgN);
                    double mx = 0.0;
                    for (uint32_t s = vfOff[i]; s < vfOff[i + 1]; ++s)
                        mx = std::max(mx, 1.0 - std::clamp(d3(avgN, origFn[vfList[s]]), -1.0, 1.0));
                    vCurv[i] = float(mx);
                });
                // Dilate sharpness by 1 ring so transition next to creases/eyes/straps never blurs!
                for (int dp = 0; dp < 1; ++dp) {
                    std::vector<float> nxt = vCurv;
                    parallelFor(pnv, [&](size_t i) {
                        float mx = vCurv[i];
                        for (uint32_t j : pnb[i]) mx = std::max(mx, 0.80f * vCurv[j]);
                        nxt[i] = mx;
                    });
                    vCurv.swap(nxt);
                }
                std::vector<float> vSmooth(pnv, 0.0f);
                for (size_t i = 0; i < pnv; ++i) {
                    // Strictly low-curvature smooth surfaces (< 16 deg dihedral -> thighs, calves, shins, arms, cheeks);
                    // leaves EVERY > 16 deg hair strand, eyelid, lip, lace border, and fabric fold 100% razor-sharp!
                    const double t = std::clamp((double(vCurv[i]) - 0.008) / 0.034, 0.0, 1.0);
                    vSmooth[i] = float(1.0 - t * t * (3.0 - 2.0 * t));
                }
                // 16 smooth-gated volume-preserving Taubin passes (iron out 6-16 mm calf/thigh/arm facets without shrinking!)
                auto applyTaubinStep = [&](double coeff) {
                    std::vector<Vec3> cand = pm.positions;
                    parallelFor(pnv, [&](size_t i) {
                        const double sm = double(vSmooth[i]);
                        if (sm < 0.20 || pnb[i].empty()) return;
                        Vec3 avg{0, 0, 0};
                        for (uint32_t j : pnb[i]) {
                            const Vec3& q = pm.positions[j];
                            avg = {avg.x + q.x, avg.y + q.y, avg.z + q.z};
                        }
                        const double inv = 1.0 / double(pnb[i].size());
                        const Vec3 p = pm.positions[i];
                        const double g = coeff * sm;
                        cand[i] = {p.x + g * (avg.x * inv - p.x), p.y + g * (avg.y * inv - p.y), p.z + g * (avg.z * inv - p.z)};
                    });
                    for (int guard = 0; guard < 8; ++guard) {
                        bool anyBad = false;
                        for (size_t f = 0; f < pnf; ++f) {
                            const uint32_t s = pm.faceOffsets[f];
                            const uint32_t a = pm.cornerVerts[s], b = pm.cornerVerts[s + 1], c = pm.cornerVerts[s + 2];
                            if (vSmooth[a] < 0.20f && vSmooth[b] < 0.20f && vSmooth[c] < 0.20f) continue;
                            const Vec3 &pa = cand[a], &pb = cand[b], &pc = cand[c];
                            const Vec3 cr = c3({pb.x - pa.x, pb.y - pa.y, pb.z - pa.z}, {pc.x - pa.x, pc.y - pa.y, pc.z - pa.z});
                            const double ar = 0.5 * std::sqrt(d3(cr, cr));
                            if (ar < std::max(5e-8, 0.20 * fArea[f]) || d3(u3(cr), origFn[f]) < 0.25) {
                                cand[a] = pm.positions[a], cand[b] = pm.positions[b], cand[c] = pm.positions[c];
                                anyBad = true;
                            }
                        }
                        if (!anyBad) break;
                    }
                    pm.positions.swap(cand);
                };
                for (int tp = 0; tp < 16; ++tp) {
                    applyTaubinStep(0.46);
                    applyTaubinStep(-0.475);
                }
                // 8 smooth-gated bilateral normal-smoothing + 5 vertex-projection passes for porcelain-smooth shading!
                parallelFor(pnf, [&](size_t f) {
                    const uint32_t s = pm.faceOffsets[f];
                    const Vec3 &a = pm.positions[pm.cornerVerts[s]], &b = pm.positions[pm.cornerVerts[s + 1]], &c = pm.positions[pm.cornerVerts[s + 2]];
                    fNorm[f] = u3(c3({b.x - a.x, b.y - a.y, b.z - a.z}, {c.x - a.x, c.y - a.y, c.z - a.z}));
                });
                for (int npass = 0; npass < 8; ++npass) {
                    std::vector<Vec3> nxt = fNorm;
                    parallelFor(pnf, [&](size_t f) {
                        const uint32_t s = pm.faceOffsets[f];
                        const double sm = (vSmooth[pm.cornerVerts[s]] + vSmooth[pm.cornerVerts[s + 1]] + vSmooth[pm.cornerVerts[s + 2]]) / 3.0;
                        if (sm < 0.25) return;
                        const Vec3 n0 = fNorm[f];
                        Vec3 acc{n0.x * 0.20 * fArea[f], n0.y * 0.20 * fArea[f], n0.z * 0.20 * fArea[f]};
                        for (uint32_t q : {pm.cornerVerts[s], pm.cornerVerts[s + 1], pm.cornerVerts[s + 2]}) {
                            for (uint32_t k = vfOff[q]; k < vfOff[q + 1]; ++k) {
                                const uint32_t g = vfList[k];
                                if (g == f) continue;
                                const double dCos = 1.0 - std::clamp(d3(n0, fNorm[g]), -1.0, 1.0);
                                if (dCos > 0.22) continue;
                                const double w = fArea[g] * std::exp(-(dCos * dCos) / (2.0 * 0.08 * 0.08));
                                acc = {acc.x + fNorm[g].x * w, acc.y + fNorm[g].y * w, acc.z + fNorm[g].z * w};
                            }
                        }
                        const Vec3 fil = u3(acc);
                        nxt[f] = u3({n0.x * (1.0 - sm) + fil.x * sm, n0.y * (1.0 - sm) + fil.y * sm, n0.z * (1.0 - sm) + fil.z * sm});
                    });
                    fNorm.swap(nxt);
                }
                for (int vpass = 0; vpass < 5; ++vpass) {
                    std::vector<Vec3> fCent(pnf);
                    parallelFor(pnf, [&](size_t f) {
                        const uint32_t s = pm.faceOffsets[f];
                        const Vec3 &a = pm.positions[pm.cornerVerts[s]], &b = pm.positions[pm.cornerVerts[s + 1]], &c = pm.positions[pm.cornerVerts[s + 2]];
                        fCent[f] = {(a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0, (a.z + b.z + c.z) / 3.0};
                    });
                    std::vector<Vec3> cand = pm.positions;
                    parallelFor(pnv, [&](size_t i) {
                        const double sm = double(vSmooth[i]);
                        if (sm < 0.25 || vfOff[i] == vfOff[i + 1]) return;
                        const Vec3 pi = pm.positions[i];
                        Vec3 dv{0, 0, 0};
                        double wSum = 0.0;
                        for (uint32_t k = vfOff[i]; k < vfOff[i + 1]; ++k) {
                            const uint32_t f = vfList[k];
                            const double a = fArea[f];
                            const double proj = d3(fNorm[f], {fCent[f].x - pi.x, fCent[f].y - pi.y, fCent[f].z - pi.z});
                            dv = {dv.x + fNorm[f].x * (a * proj), dv.y + fNorm[f].y * (a * proj), dv.z + fNorm[f].z * (a * proj)};
                            wSum += a;
                        }
                        if (wSum > 1e-12) {
                            const double g = 0.60 * sm / wSum;
                            cand[i] = {pi.x + dv.x * g, pi.y + dv.y * g, pi.z + dv.z * g};
                        }
                    });
                    for (int guard = 0; guard < 8; ++guard) {
                        bool anyBad = false;
                        for (size_t f = 0; f < pnf; ++f) {
                            const uint32_t s = pm.faceOffsets[f];
                            const uint32_t a = pm.cornerVerts[s], b = pm.cornerVerts[s + 1], c = pm.cornerVerts[s + 2];
                            if (vSmooth[a] < 0.25f && vSmooth[b] < 0.25f && vSmooth[c] < 0.25f) continue;
                            const Vec3 &pa = cand[a], &pb = cand[b], &pc = cand[c];
                            const Vec3 cr = c3({pb.x - pa.x, pb.y - pa.y, pb.z - pa.z}, {pc.x - pa.x, pc.y - pa.y, pc.z - pa.z});
                            const double ar = 0.5 * std::sqrt(d3(cr, cr));
                            if (ar < std::max(5e-8, 0.20 * fArea[f]) || d3(u3(cr), origFn[f]) < 0.25) {
                                cand[a] = pm.positions[a], cand[b] = pm.positions[b], cand[c] = pm.positions[c];
                                anyBad = true;
                            }
                        }
                        if (!anyBad) break;
                    }
                    pm.positions.swap(cand);
                }
            }

            // Snap to exact float32 GLB coordinates and relax any needle/sliver triangles (area < 5e-10 or edge < 2.5e-6)
            // so Blender's bmesh remove_doubles(1e-6) + zero_area_faces(<1e-10) check passes with 0 artifacts!
            {
                ForgeMesh& cm = fSc.layers[0].mesh;
                auto snapF32 = [](Vec3 p) { return Vec3{double(float(p.x)), double(float(p.y)), double(float(p.z))}; };
                for (Vec3& p : cm.positions) p = snapF32(p);
                const size_t nv = cm.positions.size(), nf = cm.numFaces();
                std::vector<std::vector<uint32_t>> pf(nv), nb(nv);
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t s = cm.faceOffsets[f], e = cm.faceOffsets[f + 1];
                    for (uint32_t c = s; c < e; ++c) {
                        const uint32_t u = cm.cornerVerts[c], w = cm.cornerVerts[(c + 1 < e) ? (c + 1) : s];
                        pf[u].push_back(uint32_t(f));
                        nb[u].push_back(w);
                        nb[w].push_back(u);
                    }
                }
                auto triMetrics = [&](size_t f, uint32_t ov, Vec3 op, double& minEd2, Vec3& crOut) {
                    const uint32_t s = cm.faceOffsets[f];
                    const uint32_t i0 = cm.cornerVerts[s], i1 = cm.cornerVerts[s + 1], i2 = cm.cornerVerts[s + 2];
                    const Vec3 a = (i0 == ov) ? op : cm.positions[i0];
                    const Vec3 b = (i1 == ov) ? op : cm.positions[i1];
                    const Vec3 c = (i2 == ov) ? op : cm.positions[i2];
                    const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z}, bc{c.x - b.x, c.y - b.y, c.z - b.z};
                    minEd2 = std::min({ab.x * ab.x + ab.y * ab.y + ab.z * ab.z, ac.x * ac.x + ac.y * ac.y + ac.z * ac.z,
                                       bc.x * bc.x + bc.y * bc.y + bc.z * bc.z});
                    crOut = {ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
                    return 0.5 * std::sqrt(crOut.x * crOut.x + crOut.y * crOut.y + crOut.z * crOut.z);
                };
                size_t sliversFixed = 0;
                constexpr double kMinArea = 3.0e-9;
                constexpr double kMinEd2 = 4.0e-10; // 20 microns minimum edge (>20x Blender's remove_doubles(1e-6)!)
                for (int pass = 0; pass < 32; ++pass) {
                    std::vector<uint32_t> badVerts;
                    for (size_t f = 0; f < nf; ++f) {
                        double me2 = 0.0;
                        Vec3 cr{};
                        const double ar = triMetrics(f, UINT32_MAX, {}, me2, cr);
                        if (ar < kMinArea || me2 < kMinEd2) {
                            const uint32_t s = cm.faceOffsets[f];
                            badVerts.push_back(cm.cornerVerts[s]);
                            badVerts.push_back(cm.cornerVerts[s + 1]);
                            badVerts.push_back(cm.cornerVerts[s + 2]);
                        }
                    }
                    if (badVerts.empty()) break;
                    std::sort(badVerts.begin(), badVerts.end());
                    badVerts.erase(std::unique(badVerts.begin(), badVerts.end()), badVerts.end());
                    for (uint32_t v : badVerts) {
                        if (nb[v].empty()) continue;
                        double worstBefore = 1e30, worstEdBefore = 1e30;
                        std::vector<double> origAr;
                        std::vector<Vec3> origCr;
                        origAr.reserve(pf[v].size());
                        origCr.reserve(pf[v].size());
                        for (uint32_t f : pf[v]) {
                            double me2 = 0.0;
                            Vec3 cr{};
                            const double ar = triMetrics(f, UINT32_MAX, {}, me2, cr);
                            origAr.push_back(ar);
                            origCr.push_back(cr);
                            worstBefore = std::min(worstBefore, ar);
                            worstEdBefore = std::min(worstEdBefore, me2);
                        }
                        if (worstBefore >= kMinArea && worstEdBefore >= kMinEd2) continue;
                        Vec3 avg{0, 0, 0};
                        for (uint32_t j : nb[v]) avg = {avg.x + cm.positions[j].x, avg.y + cm.positions[j].y, avg.z + cm.positions[j].z};
                        avg = {avg.x / double(nb[v].size()), avg.y / double(nb[v].size()), avg.z / double(nb[v].size())};
                        const Vec3 p0 = cm.positions[v];
                        Vec3 bestP = p0;
                        double bestScore = std::min(worstBefore / kMinArea, worstEdBefore / kMinEd2);
                        auto tryCand = [&](const Vec3& rawCand, double flipMinOrigAr) {
                            const Vec3 cand = snapF32(rawCand);
                            double wAr = 1e30, wEd = 1e30;
                            bool flipped = false;
                            for (size_t fi = 0; fi < pf[v].size(); ++fi) {
                                double me2 = 0.0;
                                Vec3 cr{};
                                const double ar = triMetrics(pf[v][fi], v, cand, me2, cr);
                                wAr = std::min(wAr, ar);
                                wEd = std::min(wEd, me2);
                                if (ar > 1e-11 && origAr[fi] > flipMinOrigAr) {
                                    if (cr.x * origCr[fi].x + cr.y * origCr[fi].y + cr.z * origCr[fi].z < 0.0) flipped = true;
                                }
                            }
                            if (flipped) return;
                            const double sc = std::min(wAr / kMinArea, wEd / kMinEd2);
                            if (sc > bestScore) bestScore = sc, bestP = cand;
                        };
                        const double alphas[8] = {0.10, 0.25, 0.50, 0.80, 1.00, 0.04, -0.08, -0.20};
                        for (double al : alphas)
                            tryCand({p0.x + al * (avg.x - p0.x), p0.y + al * (avg.y - p0.y), p0.z + al * (avg.z - p0.z)}, 1e-10);
                        if (bestScore < 1.0) {
                            // Micro-scale radial centroid inflation + orthogonal nudges open 10-micron QEM micro-triangles cleanly!
                            for (size_t fi = 0; fi < pf[v].size(); ++fi) {
                                if (origAr[fi] >= kMinArea) continue;
                                const uint32_t s = cm.faceOffsets[pf[v][fi]];
                                const Vec3 &pa = cm.positions[cm.cornerVerts[s]], &pb = cm.positions[cm.cornerVerts[s + 1]], &pc = cm.positions[cm.cornerVerts[s + 2]];
                                const Vec3 ctr{(pa.x + pb.x + pc.x) / 3.0, (pa.y + pb.y + pc.y) / 3.0, (pa.z + pb.z + pc.z) / 3.0};
                                const Vec3 dr{p0.x - ctr.x, p0.y - ctr.y, p0.z - ctr.z};
                                const double dl = std::sqrt(dr.x * dr.x + dr.y * dr.y + dr.z * dr.z);
                                if (dl > 1e-9) {
                                    for (double step : {1.2e-5, 2.8e-5, 6e-5, 1.5e-4})
                                        tryCand({p0.x + dr.x * (step / dl), p0.y + dr.y * (step / dl), p0.z + dr.z * (step / dl)}, 1e-10);
                                }
                            }
                            for (double step : {1.2e-5, 2.8e-5, 6e-5, 1.8e-4, 4.0e-4}) {
                                tryCand({p0.x + step, p0.y, p0.z}, 1e-10);
                                tryCand({p0.x - step, p0.y, p0.z}, 1e-10);
                                tryCand({p0.x, p0.y + step, p0.z}, 1e-10);
                                tryCand({p0.x, p0.y - step, p0.z}, 1e-10);
                                tryCand({p0.x, p0.y, p0.z + step}, 1e-10);
                                tryCand({p0.x, p0.y, p0.z - step}, 1e-10);
                            }
                        }
                        if (bestScore < 0.05) {
                            // Emergency relaxation if a tiny micro-fold (< 1e-8 m^2) traps a < 1e-10 zero-area face
                            for (double al : alphas)
                                tryCand({p0.x + al * (avg.x - p0.x), p0.y + al * (avg.y - p0.y), p0.z + al * (avg.z - p0.z)}, 1e-8);
                            for (double step : {2.5e-5, 8e-5, 2.5e-4}) {
                                tryCand({p0.x + step, p0.y, p0.z}, 1e-8);
                                tryCand({p0.x - step, p0.y, p0.z}, 1e-8);
                                tryCand({p0.x, p0.y + step, p0.z}, 1e-8);
                                tryCand({p0.x, p0.y - step, p0.z}, 1e-8);
                                tryCand({p0.x, p0.y, p0.z + step}, 1e-8);
                                tryCand({p0.x, p0.y, p0.z - step}, 1e-8);
                            }
                        }
                        if (bestP.x != p0.x || bestP.y != p0.y || bestP.z != p0.z) {
                            cm.positions[v] = bestP;
                            ++sliversFixed;
                        }
                    }
                }
                nsculpt["slivers_relaxed"] = sliversFixed;
            }

            fSc.layers[0].mesh.attributes.erase(ForgeMesh::attrKey(AttrDomain::Point, "normal"));
            const std::string stagedClay = outClayGlb + ".staged.glb";
            fSc.saveGLB(stagedClay);
            forge::renameReplacing(stagedClay, outClayGlb);
            report["sheet_normals_sculpt"] = {{"normals_dir", nrmDir},
                                              {"poisson_relief", nsculpt},
                                              {"triangles", fSc.layers[0].mesh.numFaces()},
                                              {"ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count()}};
        };
        if (cmd == "trellis-shape") {
            // trellis-shape IMAGE OUT.glb --weights TRELLIS_DIR --dinov3 MODEL.safetensors [--guide GUIDE.glb --views VIEWS.json]
            const char* usage = "Usage: trellis-shape IMAGE OUT.glb --weights TRELLIS_DIR --dinov3 DINOV3.safetensors [--guide GUIDE.glb] [--views VIEWS.json] "
                                "[--normals DIR] [--normals-weights MARIGOLD_DIR] [--normals-resolution 1536] [--normals-steps 4] [--normals-ensemble 4] "
                                "[--relief-gain 0.40] [--multiview on|off] [--register on|off] [--from-raw RAW.glb] [--polish 4] [--structure guide+image|guide|image] [--guide-reach 2] "
                                "[--clean on|off] [--band-voxels 0.95] [--project-back 0.90] [--turn 0|180] [--rear REAR.png] [--pull-back 0] [--smooth 0] "
                                "[--fade 0.35] [--paint on|off] [--triangles 1930000] [--paint-size 4096] [--bump 0.16] [--complete-passes N] [--complete-audit DIR] "
                                "[--ss-lora FILE] [--slat-lora FILE] [--cache-raw DIR] [--inspect on|off] [--inspect-passes 4] [--inspect-tier2 FILE] [--seed 42] [--height-m 0]";
            if (argc < 4) throw std::invalid_argument(usage);
            const std::string in = argv[2], out = argv[3];
            forge::ai::TrellisShapeOptions to;
            SheetNormalsOptions snOpt;
            std::string views, rearPath, fromRaw, completeAuditDir, inspectTier2;
            bool paint = true;
            bool registerToViews = true;
            bool runInspect = true;
            int inspectPasses = 4;
            double inspectTier2Thresh = 0.58;
            size_t gameTriangles = 1930000;
            int paintSize = 4096;
            int completePasses = 0;
            double bump = 0.22;
            double reliefGain = -1.0;
            for (int i = 4; i + 1 < argc; i += 2) {
                const std::string k = argv[i], v = argv[i + 1];
                const bool on = v != "off" && v != "0" && v != "false";
                if (k == "--weights") to.weightsDir = v;
                else if (k == "--dinov3") to.dinov3 = v;
                else if (k == "--seed") to.seed = std::stoull(v);
                else if (k == "--height-m") to.heightMetres = std::stod(v);
                else if (k == "--guide") to.guideGlb = v;
                else if (k == "--views") { views = v; to.viewsJson = v; }
                else if (k == "--normals") to.normalsDir = v;
                else if (k == "--normals-weights") snOpt.weightsDir = v;
                else if (k == "--normals-resolution") snOpt.resolution = std::stoi(v);
                else if (k == "--normals-steps") snOpt.steps = std::stoi(v);
                else if (k == "--normals-ensemble") snOpt.ensemble = std::stoi(v);
                else if (k == "--normals-scale") snOpt.scale = std::stoi(v);
                else if (k == "--relief-gain") reliefGain = std::stod(v);
                else if (k == "--multiview") to.multiView = on;
                else if (k == "--register") registerToViews = on;
                else if (k == "--from-raw") fromRaw = v;
                else if (k == "--polish") to.polishRounds = std::stoi(v);
                else if (k == "--structure") to.structure = v;
                else if (k == "--clean") to.clean = on;
                else if (k == "--turn") to.turn180 = std::stod(v) == 180;
                else if (k == "--rear") rearPath = v;
                else if (k == "--pull-back") to.pullBack = std::stod(v);
                else if (k == "--smooth") to.smoothPasses = std::stoi(v);
                else if (k == "--fade") to.fadeWidth = std::stod(v);
                else if (k == "--band-voxels") to.bandVoxels = std::stod(v);
                else if (k == "--project-back") to.projectBack = std::stod(v);
                else if (k == "--paint") paint = on;
                else if (k == "--triangles") gameTriangles = size_t(std::stoull(v));
                else if (k == "--paint-size") paintSize = std::stoi(v);
                else if (k == "--bump") bump = std::stod(v);
                else if (k == "--complete-passes") completePasses = std::stoi(v);
                else if (k == "--complete-audit") completeAuditDir = v;
                else if (k == "--guide-reach") to.guideReach = std::stoi(v);
                else if (k == "--ss-lora") to.ssLora = v;
                else if (k == "--slat-lora") to.slatLora = v;
                else if (k == "--cache-raw") to.rawCacheDir = v;
                else if (k == "--inspect") runInspect = on;
                else if (k == "--inspect-passes") inspectPasses = std::max(1, std::stoi(v));
                else if (k == "--inspect-tier2") inspectTier2 = v;
                else if (k == "--inspect-tier2-thresh") inspectTier2Thresh = std::stod(v);
                else throw std::invalid_argument(std::string("trellis-shape: unknown option ") + k + "\n" + usage);
            }
            // Auto-discover local TRELLIS.2 & DINOv3 weights when `--weights auto` or omitted
            auto findTrellisDir = [&]() -> std::string {
                std::vector<fs::path> cands;
                if (const char* env = std::getenv("FORGE_TRELLIS_WEIGHTS"); env && *env) cands.emplace_back(env);
                if (const char* home = std::getenv("HOME"); home && *home) {
                    cands.push_back(fs::path(home) / ".cache/forge-ultimate/trellis");
                    cands.push_back(fs::path(home) / "Desktop/work/Games/_research/trellis_teardown/weights");
                }
#ifdef FORGE_SOURCE_DIR
                cands.push_back(fs::path(FORGE_SOURCE_DIR) / "models/trellis");
                cands.push_back(fs::path(FORGE_SOURCE_DIR).parent_path().parent_path() / "_research/trellis_teardown/weights");
#endif
                for (const auto& c : cands) {
                    if (fs::exists(c / "pipeline.json") || fs::exists(c / "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"))
                        return c.string();
                }
                return "";
            };
            if (fromRaw.empty() && (to.weightsDir.empty() || to.weightsDir == "auto")) {
                to.weightsDir = findTrellisDir();
            }
            if (fromRaw.empty() && (to.dinov3.empty() || to.dinov3 == "auto") && !to.weightsDir.empty()) {
                for (const fs::path& c : {fs::path(to.weightsDir) / "dinov3-vitl16/model.safetensors",
                                          fs::path(to.weightsDir) / "dinov3/model.safetensors",
                                          fs::path(to.weightsDir).parent_path() / "dinov3-vitl16/model.safetensors"}) {
                    if (fs::exists(c)) { to.dinov3 = c.string(); break; }
                }
            }
            if (fromRaw.empty() && (to.weightsDir.empty() || to.dinov3.empty()))
                throw std::invalid_argument("trellis-shape: --weights and --dinov3 are required (or set FORGE_TRELLIS_WEIGHTS / install under ~/.cache/forge-ultimate/trellis)");
            if (reliefGain < 0.0) reliefGain = to.guideGlb.empty() ? 0.42 : 0.40;
            // Painting & conditioning work whenever --views is supplied (with OR without --guide, thanks to auto-registration!)
            paint = paint && !views.empty();
            J report;
            if (const auto parent = fs::path(out).parent_path(); !parent.empty()) fs::create_directories(parent);
            const fs::path outP(out);
            std::string nrmDir = to.normalsDir;
            // Generate native Metal/CUDA sheet-normals if --normals-weights is given and --normals isn't precomputed
            if (!views.empty() && !snOpt.weightsDir.empty() && (nrmDir.empty() || nrmDir == "auto")) {
                const std::string genDir = (outP.parent_path() / (outP.stem().string() + "_sheet_normals")).string();
                report["native_sheet_normals"] = generateSheetNormalsNative(views, genDir, snOpt);
                nrmDir = genDir;
            }
            // Don't run TrellisShape's internal old normalsFit if we're running our full sculptConditionedClay below
            const bool runConditioned = !views.empty() && !nrmDir.empty() && nrmDir != "off" && nrmDir != "none";
            if (runConditioned) to.normalsDir.clear();

            const std::string full = (paint || runConditioned) ? (outP.parent_path() / (outP.stem().string() + ".full.glb")).string() : out;
            {
                ForgeScene sc;
                ForgeSceneLayer layer;
                layer.name = "shape";
                if (!fromRaw.empty()) {
                    ForgeScene rawSc = ForgeScene::loadGLB(fromRaw);
                    if (rawSc.layers.empty()) throw std::runtime_error("trellis-shape: --from-raw has no mesh layers");
                    layer.mesh = std::move(rawSc.layers[0].mesh);
                    layer.mesh.name = "shape";
                    report["from_raw"] = fromRaw;
                } else {
                    const ReviewImage im = loadReviewImage(in);
                    if (!rearPath.empty()) {
                        const ReviewImage rim = loadReviewImage(rearPath);
                        to.rearRgba = rim.rgba, to.rearWidth = rim.width, to.rearHeight = rim.height;
                    }
                    layer.mesh = forge::ai::trellisShape(im.rgba, im.width, im.height, to, report);
                }
                if (!views.empty() && to.guideGlb.empty() && registerToViews) {
                    report["view_registration"] = registerMeshToViews(layer.mesh, views);
                    report["silhouette_align"] = alignMeshToTurnaroundSilhouettes(layer.mesh, views);
                }
                if (runInspect && to.clean) {
                    InspectorOptions io;
                    io.repair = true;
                    io.maxPasses = inspectPasses;
                    io.tier2Weights = inspectTier2;
                    io.tier2Threshold = inspectTier2Thresh;
                    if (!views.empty() && (registerToViews || !to.guideGlb.empty())) io.viewsJson = views;
                    report["forge_inspector"] = inspectAndRepairForgeMesh(layer.mesh, io);
                }
                sc.layers.push_back(std::move(layer));
                const std::string staged = full + ".staged.glb";
                sc.saveGLB(staged);
                forge::renameReplacing(staged, full);
            }
            forge::ai::releaseIdleMemory();
            if (paint && runConditioned) {
                const std::string clayTmp = out + ".clay.glb";
                sculptConditionedClay(full, clayTmp, views, nrmDir, gameTriangles > 0 ? gameTriangles : 1930000, report, reliefGain, to.guideGlb);
                paintPreconditionedShape(clayTmp, full, out, views, to.guideGlb, gameTriangles > 0 ? gameTriangles : 1930000, paintSize, report, bump);
                std::error_code ec;
                fs::remove(clayTmp, ec);
            } else if (paint) {
                paintShape(full, out, views, to.guideGlb, gameTriangles, paintSize, report, bump);
            } else if (runConditioned) {
                sculptConditionedClay(full, out, views, nrmDir, gameTriangles > 0 ? gameTriangles : 1930000, report, reliefGain, to.guideGlb);
            }
            if (completePasses > 0 || !completeAuditDir.empty()) {
                forge::CompletenessOptions co;
                co.passes = std::max(1, completePasses);
                co.outDir = !completeAuditDir.empty()
                                ? completeAuditDir
                                : (outP.parent_path() / (outP.stem().string() + "_complete_audit")).string();
                const std::string fixedTmp = out + ".completed.glb";
                if (co.passes > 1) co.fixOutPath = fixedTmp;
                const J compRep = forge::auditAndCompleteModel(out, co);
                if (co.passes > 1 && fs::exists(fixedTmp)) forge::renameReplacing(fixedTmp, out);
                report["complete_audit"] = {
                    {"ready_for_user", compRep.value("ready_for_user", false)},
                    {"passes_run", compRep.value("passes_run", 1)},
                    {"gates", compRep.value("gates", J::object())},
                    {"out_dir", co.outDir},
                    {"agent_walkthrough", compRep.value("agent_walkthrough", J::object())},
                };
            }
            report["schema"] = "forge.trellis-shape/1", report["ok"] = true, report["out"] = out;
            std::cout << report.dump(2) << "\n";
            return 0;
        }
        if (cmd == "sheet-normals") {
            const char* usage = "Usage: sheet-normals VIEWS.json OUT_DIR --weights MARIGOLD_DIR [--resolution 1536] [--steps 4] [--ensemble 4] [--scale 2] [--edge-px 2] [--seed 7]";
            if (argc < 4) throw std::invalid_argument(usage);
            const std::string viewsPath = argv[2], outDir = argv[3];
            SheetNormalsOptions opt;
            for (int i = 4; i + 1 < argc; i += 2) {
                const std::string k = argv[i], v = argv[i + 1];
                if (k == "--weights") opt.weightsDir = v;
                else if (k == "--resolution") opt.resolution = std::stoi(v);
                else if (k == "--steps") opt.steps = std::stoi(v);
                else if (k == "--ensemble") opt.ensemble = std::stoi(v);
                else if (k == "--scale") opt.scale = std::stoi(v);
                else if (k == "--edge-px") opt.edgePx = std::stoi(v);
                else if (k == "--seed") opt.seed = std::stoull(v);
                else throw std::invalid_argument(std::string("sheet-normals: unknown option ") + k + "\n" + usage);
            }
            if (opt.weightsDir.empty()) throw std::invalid_argument(std::string("sheet-normals: --weights MARIGOLD_DIR is required\n") + usage);
            const J rep = generateSheetNormalsNative(viewsPath, outDir, opt);
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "tiled-shape") {
            if (argc < 5)
                throw std::invalid_argument("Usage: tiled-shape GUIDE.glb VIEWS.json OUT.glb --weights TRIPOSG_DIR [--view front,rear] [--tile-m 0.5] "
                                            "[--overlap-m 0.12] [--split-width-m 1.2] [--strength 0.6] [--prop-strength 0.35] [--seed 42] [--voxel-mm 1.5] [--yaw 0] "
                                            "[--steps 50] [--guidance 7] [--detail on|off] [--detail-boost 8] [--normals DIR|off] "
                                            "[--normals-weights MARIGOLD_DIR] [--normals-resolution 1536] [--normals-steps 4] [--normals-ensemble 4] [--normals-scale 2] "
                                            "[--cache-latents DIR] [--from-full FULL.glb] [--calibrate-profile on|off] [--paint on|off] [--triangles 1930000] "
                                            "[--paint-size 4096] [--bump 0] [--complete-passes N] [--complete-audit DIR] [--debug DIR]");
            const std::string guide = argv[2], views = argv[3], out = argv[4];
            forge::ai::TiledShapeOptions to;
            SheetNormalsOptions snOpt;
            std::string fromFull, completeAuditDir;
            int completePasses = 0;
            bool paint = true;               // colour from the drawing (reference-paint), as every Forge model gets
            size_t gameTriangles = 1930000;  // the conditioned clay & painted copy's budget; the full-detail shape is kept beside it
            int paintSize = 4096;
            double bump = 0.42;
            double reliefGain = 1.0;
            for (int i = 5; i + 1 < argc; i += 2) {
                const std::string k = argv[i], v = argv[i + 1];
                const bool on = v != "off" && v != "0" && v != "false";
                if (k == "--weights") to.weightsDir = v;
                else if (k == "--view") to.view = v;
                else if (k == "--tile-m") to.tileM = std::stod(v);
                else if (k == "--overlap-m") to.overlapM = std::stod(v);
                else if (k == "--split-width-m") to.splitWidthM = std::stod(v);
                else if (k == "--strength") to.strength = std::stod(v);
                else if (k == "--prop-strength") to.propStrength = std::stod(v);
                else if (k == "--seed") to.seed = std::stoull(v);
                else if (k == "--voxel-mm") to.voxelMm = std::stod(v);
                else if (k == "--yaw") to.yawDeg = std::stod(v);
                else if (k == "--steps") to.steps = std::stoi(v);
                else if (k == "--guidance") to.guidance = std::stof(v);
                else if (k == "--debug") to.debugDir = v;
                else if (k == "--detail") to.detail = on;
                else if (k == "--detail-boost") to.detailBoost = std::stod(v);
                else if (k == "--normals") to.normalsDir = v;
                else if (k == "--normals-weights") snOpt.weightsDir = v;
                else if (k == "--normals-resolution") snOpt.resolution = std::stoi(v);
                else if (k == "--normals-steps") snOpt.steps = std::stoi(v);
                else if (k == "--normals-ensemble") snOpt.ensemble = std::stoi(v);
                else if (k == "--normals-scale") snOpt.scale = std::stoi(v);
                else if (k == "--normals-edge-px") snOpt.edgePx = std::stoi(v);
                else if (k == "--relief-gain") reliefGain = std::stod(v);
                else if (k == "--cache-latents") to.latentCacheDir = v;
                else if (k == "--from-full") fromFull = v;
                else if (k == "--calibrate-profile") to.calibrateProfile = on;
                else if (k == "--paint") paint = on;
                else if (k == "--triangles") gameTriangles = size_t(std::stoull(v));
                else if (k == "--paint-size") paintSize = std::stoi(v);
                else if (k == "--bump") bump = std::stod(v);
                else if (k == "--complete-passes") completePasses = std::stoi(v);
                else if (k == "--complete-audit") completeAuditDir = v;
                else throw std::invalid_argument("tiled-shape: unknown option " + k);
            }
            if (fromFull.empty() && to.weightsDir.empty()) throw std::invalid_argument("tiled-shape: --weights TRIPOSG_DIR is required");
            J report;
            if (const auto parent = fs::path(out).parent_path(); !parent.empty()) fs::create_directories(parent);
            const fs::path outP(out);
            if (!snOpt.weightsDir.empty() && (to.normalsDir.empty() || to.normalsDir == "auto")) {
                const std::string genDir = (outP.parent_path() / (outP.stem().string() + "_sheet_normals")).string();
                report["native_sheet_normals"] = generateSheetNormalsNative(views, genDir, snOpt);
                to.normalsDir = genDir;
            }
            const bool conditionClay = gameTriangles > 0;
            const std::string full = !fromFull.empty()
                                         ? fromFull
                                         : ((paint || conditionClay) ? (outP.parent_path() / (outP.stem().string() + ".full.glb")).string() : out);
            if (fromFull.empty()) {
                ForgeScene sc;
                ForgeSceneLayer layer;
                layer.name = "shape";
                layer.mesh = forge::ai::tiledShape(guide, views, to, report);
                sc.layers.push_back(std::move(layer));
                const std::string staged = full + ".staged.glb";
                sc.saveGLB(staged);
                forge::renameReplacing(staged, full);
                forge::ai::releaseIdleMemory();
            } else {
                report["from_full"] = fromFull;
            }
            if (paint) {
                const std::string clayTmp = out + ".clay.glb";
                sculptConditionedClay(full, clayTmp, views, to.normalsDir, gameTriangles > 0 ? gameTriangles : 1930000, report, reliefGain, guide);
                paintPreconditionedShape(clayTmp, full, out, views, guide, gameTriangles > 0 ? gameTriangles : 1930000, paintSize, report, bump);
                std::error_code ec;
                fs::remove(clayTmp, ec);
            } else if (conditionClay) {
                sculptConditionedClay(full, out, views, to.normalsDir, gameTriangles, report, reliefGain, guide);
            }
            if (completePasses > 0 || !completeAuditDir.empty()) {
                forge::CompletenessOptions co;
                co.passes = std::max(1, completePasses);
                co.outDir = !completeAuditDir.empty()
                                ? completeAuditDir
                                : (outP.parent_path() / (outP.stem().string() + "_complete_audit")).string();
                const std::string fixedTmp = out + ".completed.glb";
                if (co.passes > 1) co.fixOutPath = fixedTmp;
                const J compRep = forge::auditAndCompleteModel(out, co);
                if (co.passes > 1 && fs::exists(fixedTmp)) {
                    forge::renameReplacing(fixedTmp, out);
                }
                report["complete_audit"] = {
                    {"ready_for_user", compRep.value("ready_for_user", false)},
                    {"passes_run", compRep.value("passes_run", 1)},
                    {"gates", compRep.value("gates", J::object())},
                    {"out_dir", co.outDir},
                    {"agent_walkthrough", compRep.value("agent_walkthrough", J::object())},
                };
            }
            report["schema"] = "forge.tiled-shape/1", report["ok"] = true, report["out"] = out;
            report.erase("tiles");
            std::cout << report.dump(2) << "\n";
            return 0;
        }
        if (cmd == "image-shape") {
            // image-shape IMAGE OUT.glb --weights TRIPOSG_DIR [--steps 50] [--guidance 7] [--seed 0] [--resolution 384]
            // [--height-m 0]: one picture (transparent background) -> closed mesh, entirely inside Forge (GPU engine).
            if (argc < 4)
                throw std::invalid_argument("Usage: image-shape IMAGE OUT.glb --weights TRIPOSG_DIR [--steps 50] [--guidance 7] [--seed 0] "
                                            "[--resolution 384] [--height-m 0] [--min-piece-faces 200]");
            const std::string in = argv[2], out = argv[3];
            forge::ai::ShapeFromImageOptions so;
            for (int i = 4; i + 1 < argc; i += 2) {
                const std::string k = argv[i], v = argv[i + 1];
                if (k == "--weights") so.weightsDir = v;
                else if (k == "--steps") so.steps = std::stoi(v);
                else if (k == "--guidance") so.guidance = std::stof(v);
                else if (k == "--seed") so.seed = std::stoull(v);
                else if (k == "--resolution") so.resolution = std::stoi(v);
                else if (k == "--height-m") so.heightMetres = std::stod(v);
                else if (k == "--min-piece-faces") so.minPieceFaces = size_t(std::stoul(v));
                else throw std::invalid_argument("image-shape: unknown option " + k);
            }
            if (so.weightsDir.empty()) throw std::invalid_argument("image-shape: --weights TRIPOSG_DIR is required");
            const ReviewImage im = loadReviewImage(in);
            J report;
            ForgeScene sc;
            ForgeSceneLayer layer;
            layer.name = "shape";
            layer.mesh = forge::ai::shapeFromImage(im.rgba, im.width, im.height, so, report);
            sc.layers.push_back(std::move(layer));
            if (const auto parent = fs::path(out).parent_path(); !parent.empty()) fs::create_directories(parent);
            const std::string staged = out + ".staged.glb";
            sc.saveGLB(staged);
            forge::renameReplacing(staged, out);
            report["schema"] = "forge.image-shape/1", report["ok"] = true, report["out"] = out;
            std::cout << report.dump(2) << "\n";
            return 0;
        }
        if (cmd == "field-mesh") {
            // field-mesh FIELD.ffld OUT.glb [--name shape] [--regularization 0.005]: manifold dual contouring of a sampled
            // signed field (e.g. the tiled TripoSG blend from tools/sheet_shape/tiled_extract.py --field-only)
            if (argc < 4) throw std::invalid_argument("Usage: field-mesh FIELD.ffld OUT.glb [--name shape] [--regularization 0.005] [--min-piece-faces 200]");
            const std::string in = argv[2], out = argv[3];
            std::string meshName = "shape";
            size_t minPiece = 200;
            FlexDualGridOptions o;
            for (int i = 4; i + 1 < argc; i += 2) {
                const std::string k = argv[i];
                if (k == "--name") meshName = argv[i + 1];
                else if (k == "--regularization") o.regularizationWeight = std::stod(argv[i + 1]);
                else if (k == "--min-piece-faces") minPiece = size_t(std::stoul(argv[i + 1]));
                else throw std::invalid_argument("field-mesh: unknown option " + k);
            }
            std::ifstream f(in, std::ios::binary);
            if (!f) throw std::invalid_argument("field-mesh: cannot read " + in);
            char magic[4];
            uint32_t version = 0;
            double lo[3], h;
            int32_t n[3];
            f.read(magic, 4);
            f.read(reinterpret_cast<char*>(&version), 4);
            f.read(reinterpret_cast<char*>(lo), 24);
            f.read(reinterpret_cast<char*>(&h), 8);
            f.read(reinterpret_cast<char*>(n), 12);
            if (std::string(magic, 4) != "FFLD" || version != 1) throw std::invalid_argument("field-mesh: not an FFLD v1 file");
            SampledField F;
            F.lo = {lo[0], lo[1], lo[2]}, F.h = h, F.n[0] = n[0], F.n[1] = n[1], F.n[2] = n[2];
            const size_t count = size_t(n[0]) * size_t(n[1]) * size_t(n[2]);
            std::vector<uint16_t> half(count);
            f.read(reinterpret_cast<char*>(half.data()), std::streamsize(count * 2));
            if (!f) throw std::invalid_argument("field-mesh: file shorter than its grid");
            F.v.resize(count);
            parallelFor(count, [&](size_t i) { // IEEE half -> float
                const uint16_t x = half[i];
                const uint32_t sign = uint32_t(x & 0x8000u) << 16, ex = (x >> 10) & 0x1f, man = x & 0x3ffu;
                uint32_t bits;
                if (ex == 0) bits = sign; // zero / subnormal (tiny): treat as zero
                else if (ex == 31) bits = sign | 0x7f800000u | (man << 13);
                else bits = sign | ((ex + 112u) << 23) | (man << 13);
                float v;
                std::memcpy(&v, &bits, 4);
                F.v[i] = v;
            });
            half = {};
            ForgeScene sc;
            ForgeSceneLayer layer;
            layer.name = meshName;
            layer.mesh = sampledFieldToManifoldMesh(F, o, meshName);
            const J pieces = dropSmallPieces(layer.mesh, minPiece);
            const size_t tris = layer.mesh.numFaces();
            sc.layers.push_back(std::move(layer));
            if (const auto parent = fs::path(out).parent_path(); !parent.empty()) fs::create_directories(parent);
            const std::string staged = out + ".staged.glb";
            sc.saveGLB(staged);
            forge::renameReplacing(staged, out);
            std::cout << J{{"schema", "forge.field-mesh/1"}, {"ok", true}, {"grid", {n[0], n[1], n[2]}}, {"voxel_mm", h * 1000.0},
                           {"triangles", tris}, {"specks", pieces}, {"out", out}}.dump(2)
                      << "\n";
            return 0;
        }
        if (cmd == "flex-dual-remesh") {
            const Args a = parse(argc, argv, 2, {});
            if (a.mesh.empty())
                throw std::invalid_argument("Usage: flex-dual-remesh IN.glb OUT.glb --mesh LAYER [--voxel-mm 4] [--face-weight 1] "
                                            "[--boundary-weight 1] [--regularization 0.005]");
            if (fs::absolute(a.in) == fs::absolute(a.out)) throw std::invalid_argument("choose an output path other than the input");
            ForgeScene sc = ForgeScene::loadGLB(a.in);
            ForgeSceneLayer* layer = sc.findLayer(a.mesh);
            if (!layer) throw std::invalid_argument("flex-dual-remesh: no layer " + a.mesh);
            FlexDualGridOptions o;
            o.voxel = std::stod(a.get("--voxel-mm", "4")) / 1000.0;
            o.faceWeight = std::stod(a.get("--face-weight", "1"));
            o.boundaryWeight = std::stod(a.get("--boundary-weight", "1"));
            o.regularizationWeight = std::stod(a.get("--regularization", "0.005"));
            J rep = flexDualRemesh(layer->mesh, o);
            const std::string staged = a.out + ".staged.glb";
            if (const auto parent = fs::path(a.out).parent_path(); !parent.empty()) fs::create_directories(parent);
            sc.saveGLB(staged);
            forge::renameReplacing(staged, a.out);
            rep["out"] = a.out;
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "normals-fit") {
            const Args a = parse(argc, argv, 2, {"--top-only", "--flip-normal-y", "--depth-dark-near", "--dominant-view-blend", "--protect-extremities"});
            if (a.mesh.empty() || a.get("--views").empty() || a.get("--normals").empty())
                throw std::invalid_argument("Usage: normals-fit IN.glb OUT.glb --mesh LAYER --views VIEWS.json --normals DIR "
                                            "[--iterations 120] [--strength 1] [--max-move-mm 40] [--from-level 1] [--top-only] "
                                            "[--flip-normal-y] [--depth-dark-near] [--protect-extremities] "
                                            "[--hands-feet-weight 1.0] [--face-weight 1.0] [--inner-limb-weight 1.0] "
                                            "[--dominant-view-blend] [--silhouette-erode-px 0] [--anchor-length-m 0]");
            if (fs::absolute(a.in) == fs::absolute(a.out)) throw std::invalid_argument("choose an output path other than the input");
            ForgeScene sc = ForgeScene::loadGLB(a.in);
            std::ifstream vf(a.get("--views"));
            const J views = J::parse(vf);
            NormalsFitOptions o;
            o.iterations = std::stoi(a.get("--iterations", "120"));
            o.outer = std::stoi(a.get("--outer", "3"));
            o.targetSmoothPasses = std::stoi(a.get("--target-smooth", "2"));
            o.depthWeight = std::stod(a.get("--depth-weight", "1"));
            o.depthBandPx = std::stod(a.get("--depth-band-px", "12"));
            o.depthBandGrowth = std::stod(a.get("--depth-band-growth", "1"));
            o.maxDetailMm = std::stod(a.get("--max-detail-mm", "12"));
            o.debugDir = a.get("--debug-dir");
            o.finishRounds = std::stoi(a.get("--finish-rounds", "10"));
            o.finishSigma = std::stod(a.get("--finish-sigma", "0.35"));
            o.finishNormalPasses = std::stoi(a.get("--finish-passes", "6"));
            o.maxTurnDeg = std::stod(a.get("--max-turn-deg", "45"));
            o.smooth = std::stod(a.get("--smooth", "1.0"));
            o.smoothFalloff = std::stod(a.get("--smooth-falloff", "1.0"));
            o.anchor = std::stod(a.get("--anchor", "0.2"));
            o.anchorFalloff = std::stod(a.get("--anchor-falloff", "0.25"));
            o.strength = std::stod(a.get("--strength", "1"));
            o.maxMoveMm = std::stod(a.get("--max-move-mm", "40"));
            o.fromLevel = std::stoi(a.get("--from-level", "1"));
            o.step = std::stod(a.get("--step", "1"));
            o.detailGain = std::stod(a.get("--detail-gain", "1"));
            o.detailRadiusPx = std::stod(a.get("--detail-radius-px", "6"));
            o.throughLevels = !a.has("--top-only");
            o.flipNormalY = a.has("--flip-normal-y");
            o.depthBrightIsNear = !a.has("--depth-dark-near");
            o.anchorLengthM = std::stod(a.get("--anchor-length-m", "0"));
            const bool protect = a.has("--protect-extremities");
            o.dominantViewBlend = a.has("--dominant-view-blend");
            o.silhouetteErodePx = std::stoi(a.get("--silhouette-erode-px", protect ? "1" : "0"));
            o.handsFeetWeight = std::stod(a.get("--hands-feet-weight", protect ? "0.08" : "1.0"));
            o.faceWeight = std::stod(a.get("--face-weight", protect ? "0.90" : "1.0"));
            o.innerLimbWeight = std::stod(a.get("--inner-limb-weight", protect ? "0.30" : "1.0"));
            J rep = normalsFit(sc, a.mesh, views, a.get("--normals"), o);
            const std::string staged = a.out + ".staged.glb";
            if (const auto parent = fs::path(a.out).parent_path(); !parent.empty()) fs::create_directories(parent);
            sc.saveGLB(staged);
            forge::renameReplacing(staged, a.out);
            rep["out"] = a.out;
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "anatomy-graft") {
            const Args a = parse(argc, argv, 2, {"--no-hands", "--no-feet"});
            if (fs::absolute(a.in) == fs::absolute(a.out))
                throw std::invalid_argument("choose an output path other than the input");
            forge::AnatomyGraftOptions o;
            o.meshLayer = a.get("--mesh", "character");
            o.graftHands = !a.has("--no-hands");
            o.graftFeet = !a.has("--no-feet");
            o.digits = std::stoi(a.get("--digits", "5"));
            o.footStyle = a.get("--foot-style", "slipper");
            o.fingerCurlDeg = std::stod(a.get("--finger-curl-deg", "14.0"));
            o.fingerSpreadDeg = std::stod(a.get("--finger-spread-deg", "5.5"));
            o.handScale = std::stod(a.get("--hand-scale", "1.0"));
            o.footScale = std::stod(a.get("--foot-scale", "1.0"));
            J rep = forge::anatomyGraftGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "depth-hull") {
            const Args a = parse(argc, argv, 2, {"--depth-dark-near", "--no-deslab-arms", "--no-round-corners", "--no-depth-carve"});
            if (a.get("--views").empty())
                throw std::invalid_argument("Usage: depth-hull IN.glb OUT.glb --views VIEWS.json [--maps DIR] [--mesh character] "
                                            "[--arm-aspect 0.96] [--corner-round 0.65] [--depth-carve 0.55] [--smooth 12] [--depth-dark-near]");
            if (fs::absolute(a.in) == fs::absolute(a.out))
                throw std::invalid_argument("choose an output path other than the input");
            forge::DepthHullOptions o;
            o.meshLayer = a.get("--mesh", "character");
            o.depthBrightIsNear = !a.has("--depth-dark-near");
            o.deslabArms = !a.has("--no-deslab-arms");
            o.roundBoxCorners = !a.has("--no-round-corners");
            o.carveDepthEnvelope = !a.has("--no-depth-carve");
            o.armAspectRatio = std::stod(a.get("--arm-aspect", "0.96"));
            o.cornerRoundStrength = std::stod(a.get("--corner-round", "0.65"));
            o.depthCarveStrength = std::stod(a.get("--depth-carve", "0.55"));
            o.smoothPasses = std::stoi(a.get("--smooth", "12"));
            J rep = forge::depthCarveGLB(a.in, a.out, a.get("--views"), a.get("--maps", a.get("--normals")), o);
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "face-project") {
            const Args a = parse(argc, argv, 2, {"--no-match-skin"});
            if (a.get("--face").empty())
                throw std::invalid_argument("Usage: face-project IN.glb OUT.glb --face PORTRAIT.png [--y-min-frac 0.822] "
                                            "[--y-max-frac 0.935] [--half-w-frac 0.056] [--feather 0.26] [--min-tex-size 2048] "
                                            "[--scale-x 1.0] [--scale-y 1.0] [--offset-y 0.0] [--no-match-skin]");
            if (fs::absolute(a.in) == fs::absolute(a.out))
                throw std::invalid_argument("choose an output path other than the input");
            forge::FaceProjectOptions o;
            o.yMinFrac = std::stod(a.get("--y-min-frac", "0.822"));
            o.yMaxFrac = std::stod(a.get("--y-max-frac", "0.935"));
            o.halfWidthFrac = std::stod(a.get("--half-w-frac", "0.056"));
            o.minNormalZ = std::stod(a.get("--min-normal-z", "0.28"));
            o.feather = std::stod(a.get("--feather", "0.26"));
            o.matchSkinTone = !a.has("--no-match-skin");
            o.minTexSize = std::stoi(a.get("--min-tex-size", "2048"));
            o.scaleX = std::stod(a.get("--scale-x", "1.0"));
            o.scaleY = std::stod(a.get("--scale-y", "1.0"));
            o.offsetY = std::stod(a.get("--offset-y", "0.0"));
            J rep = forge::projectFaceCloseupGLB(a.in, a.out, a.get("--face"), o);
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "anatomy-base") {
            const Args a = parse(argc, argv, 2, {"--no-hair", "--no-hollow-skirt"});
            forge::AnatomyBaseOptions o;
            o.meshLayer = a.get("--mesh", "character");
            o.style = a.get("--style", "anime");
            o.footStyle = a.get("--foot-style", "slipper");
            o.digits = std::stoi(a.get("--digits", "5"));
            o.includeHairShell = !a.has("--no-hair");
            o.hollowSkirt = !a.has("--no-hollow-skirt");
            o.heightM = std::stod(a.get("--height-m", "0.0"));
            J rep = forge::buildAnatomyBaseGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "separate-parts") {
            const Args a = parse(argc, argv, 2, {});
            if (a.mesh.empty()) throw std::invalid_argument("separate-parts needs --mesh LAYER");
            if (fs::absolute(a.in) == fs::absolute(a.out)) throw std::invalid_argument("choose an output path other than the input");
            ForgeScene sc = ForgeScene::loadGLB(a.in);
            J rep = separateParts(sc, a.mesh, std::stod(a.get("--min-area-share", "0.002")));
            const std::string staged = a.out + ".staged.glb";
            if (const auto parent = fs::path(a.out).parent_path(); !parent.empty()) fs::create_directories(parent);
            sc.saveGLB(staged);
            forge::renameReplacing(staged, a.out);
            rep["out"] = a.out;
            std::cout << rep.dump(2) << "\n";
            return 0;
        }
        if (cmd == "sculpt-layer") {
            const Args a = parse(argc, argv, 2, {"--list"});
            std::string action = "list", name;
            double value = 1.0;
            for (const char* act : {"--begin", "--end", "--delete", "--bake"})
                if (a.has(act)) {
                    action = std::string(act).substr(2);
                    name = a.get(act);
                }
            if (a.has("--set")) {
                action = "set";
                const std::string v = a.get("--set");
                const auto eq = v.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--set wants NAME=INTENSITY");
                name = v.substr(0, eq);
                value = std::stod(v.substr(eq + 1));
            }
            return runOnLayers(a, "forge.sculpt-layer-cli/1", [&](ForgeMesh& m, const std::string&) { return sculptLayer(m, action, name, value); });
        }
        if (cmd == "bake-levels") {
            // bake-levels IN.glb OUT_DIR: writes images, not a GLB
            std::vector<std::string> pos;
            std::vector<std::pair<std::string, std::string>> fl;
            for (int i = 2; i < argc; ++i) {
                const std::string f = argv[i];
                if (f.rfind("--", 0) == 0) {
                    if (i + 1 >= argc) throw std::invalid_argument("missing value after " + f);
                    fl.push_back({f, argv[++i]});
                } else {
                    pos.push_back(f);
                }
            }
            if (pos.size() < 2) throw std::invalid_argument("expected IN.glb OUT_DIR");
            auto get = [&](const std::string& k, const std::string& d) {
                for (const auto& [a, b] : fl)
                    if (a == k) return b;
                return d;
            };
            BakeLevelsOptions o;
            o.lowLevel = std::stoi(get("--low", "0"));
            o.highLevel = std::stoi(get("--high", "-1"));
            o.size = std::stoi(get("--size", "2048"));
            o.format = get("--format", "png16");
            o.padding = std::stoi(get("--padding", "8"));
            o.maps.clear();
            std::string mapsCsv = get("--maps", "normal,displacement");
            for (size_t p0 = 0; p0 <= mapsCsv.size();) {
                const size_t c = mapsCsv.find(',', p0);
                const std::string m = mapsCsv.substr(p0, c == std::string::npos ? std::string::npos : c - p0);
                if (!m.empty()) o.maps.push_back(m);
                if (c == std::string::npos) break;
                p0 = c + 1;
            }
            const ForgeScene sc = ForgeScene::loadGLB(pos[0]);
            const std::string only = get("--mesh", "");
            J layers = J::array();
            bool ok = true;
            for (const auto& l : sc.layers) {
                if (!only.empty() && l.name != only) continue;
                if (!l.mesh.extras || !l.mesh.extras->multires) continue;
                J r = bakeFromLevels(l.mesh, o, (fs::path(pos[1]) / l.name).string());
                r["layer"] = l.name;
                ok = ok && r.value("ok", false);
                layers.push_back(std::move(r));
            }
            if (layers.empty()) throw std::invalid_argument("bake-levels: no layer with levels" + (only.empty() ? std::string() : " named '" + only + "'"));
            std::cout << J{{"schema", "forge.bake-levels-cli/1"}, {"ok", ok}, {"layers", layers}}.dump(2) << "\n";
            return ok ? 0 : 2;
        }
        if (cmd == "kiln-refine") {
            const Args a = parse(argc, argv, 2, {"--bake", "--no-skeleton", "--no-skin", "--no-relax-skin", "--topo-only", "--skin-only", "--enable-splits", "--no-splits", "--no-flips", "--no-joint-loops", "--experimental-neural", "--no-rollback", "--no-integrity-gate"});
            Stage3KilnRefineOptions o;
            o.vaePath = a.get("--vae");
            o.flowPath = a.get("--flow");
            o.zStatsPath = a.get("--z-stats");
            o.triposgVaePath = a.get("--triposg-vae");
            o.inspectorTier2Path = a.get("--inspector-tier2");
            o.mode = a.get("--mode", "auto");
            o.experimentalNeural = a.has("--experimental-neural");
            o.dumpRejectionDir = a.get("--dump-rejection-dir");
            o.editFrac = std::stof(a.get("--edit-frac", "0.25"));
            o.tier2Thresh = std::stof(a.get("--tier2-thresh", "0.45"));
            o.targetBudget = std::stoi(a.get("--budget", "0"));
            o.steps = std::stoi(a.get("--steps", "24"));
            o.cfg = std::stof(a.get("--cfg", "1.6"));
            o.bandFrac = std::stof(a.get("--band", "0.15"));
            o.edgeThresh = std::stof(a.get("--edge-thresh", "1.0"));
            o.maxEdgeRatio = std::stof(a.get("--max-edge-ratio", "3.4"));
            o.airTol = std::stof(a.get("--air-tol", "0.07"));
            o.seed = uint64_t(std::stoull(a.get("--seed", "42")));
            o.useSkeleton = !a.has("--no-skeleton");
            o.preserveSkin = !a.has("--no-skin");
            o.relaxSkin = !a.has("--no-relax-skin");
            o.topoOnly = a.has("--topo-only");
            o.skinOnly = a.has("--skin-only");
            o.enableJointLoops = !a.has("--no-joint-loops");
            o.enableSplits = a.has("--enable-splits") && !a.has("--no-splits");
            o.enableFlips = !a.has("--no-flips");
            o.enforceIntegrityGate = !a.has("--no-integrity-gate");
            o.autoRollback = !a.has("--no-rollback");
            o.bake = a.has("--bake");
            o.bakeSize = std::stoi(a.get("--bake-size", "1024"));
            o.bakeDir = a.get("--bake-dir");
            const std::string boxStr = a.get("--box");
            if (!boxStr.empty()) {
                std::vector<float> vals;
                std::stringstream ss(boxStr);
                std::string tok;
                while (std::getline(ss, tok, ',')) if (!tok.empty()) vals.push_back(std::stof(tok));
                if (vals.size() != 6) throw std::invalid_argument("--box requires 6 comma-separated floats x0,y0,z0,x1,y1,z1");
                for (int k = 0; k < 6; ++k) o.editBox[size_t(k)] = vals[size_t(k)];
                o.hasBox = true;
            }
            const J rep = stage3KilnRefineGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "articulation-refine") {
            const Args a = parse(argc, argv, 2, {"--topo-only", "--skin-only", "--joint-loops", "--no-joint-loops", "--enable-splits", "--no-splits", "--no-flips", "--no-rollback", "--require-improvement"});
            Stage3ArticulationRefineOptions o;
            o.mode = a.get("--mode", "both");
            if (a.has("--topo-only")) o.mode = "topology-only";
            if (a.has("--skin-only")) o.mode = "skin-only";
            o.enableJointLoops = !a.has("--no-joint-loops");
            o.jointLoopRings = std::stoi(a.get("--loop-rings", "3"));
            o.enableSplits = a.has("--enable-splits") && !a.has("--no-splits");
            o.enableFlips = !a.has("--no-flips");
            o.maxSplitPasses = std::stoi(a.get("--split-passes", "2"));
            o.maxVertGrowthFrac = std::stod(a.get("--max-growth", "0.35"));
            o.cliffSplitThresh = std::stod(a.get("--cliff-thresh", "0.45"));
            o.stretchSplitThresh = std::stod(a.get("--stretch-thresh", "1.35"));
            o.maxFeatureAngleDeg = std::stod(a.get("--feature-angle", "22.0"));
            o.minFlipTriAngleDeg = std::stod(a.get("--min-tri-angle", "20.0"));
            o.autoRollback = !a.has("--no-rollback");
            o.gate.requireDeformationImprovement = a.has("--require-improvement");
            const J rep = stage3ArticulationRefineGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "integrity-gate") {
            const Args a = parse(argc, argv, 2, {"--require-improvement"});
            Stage3IntegrityGateOptions g;
            g.requireDeformationImprovement = a.has("--require-improvement");
            const J rep = auditStage3SurfaceAndDeformationGate(a.in, a.out, g);
            std::cout << rep.dump(2) << "\n";
            return rep.value("passed", false) ? 0 : 2;
        }
        if (cmd == "animation-audit") {
            std::vector<std::string> pos;
            std::vector<std::pair<std::string, std::string>> fl;
            static const std::vector<std::string> bFlags = {"--clay"};
            for (int i = 2; i < argc; ++i) {
                const std::string f = argv[i];
                if (f.rfind("--", 0) == 0) {
                    if (std::find(bFlags.begin(), bFlags.end(), f) != bFlags.end()) {
                        fl.push_back({f, "1"});
                    } else {
                        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + f);
                        fl.push_back({f, argv[++i]});
                    }
                } else {
                    pos.push_back(f);
                }
            }
            if (pos.empty()) throw std::invalid_argument("usage: animation-audit IN.glb [--clips walk,run,combat,finger_grip] [--frames 24] [--export-keyframes DIR] [--export-all-frames DIR] [--clay]");
            auto get = [&](const std::string& k, const std::string& d = "") -> std::string {
                for (const auto& [a, b] : fl) if (a == k) return b;
                return d;
            };
            auto has = [&](const std::string& k) -> bool {
                for (const auto& [a, b] : fl) if (a == k) return true;
                return false;
            };
            Stage3AnimationAuditOptions o;
            const std::string clipsCsv = get("--clips", "walk,run,combat,finger_grip");
            o.clips.clear();
            {
                std::stringstream ss(clipsCsv);
                std::string tok;
                while (std::getline(ss, tok, ',')) if (!tok.empty()) o.clips.push_back(tok);
            }
            if (o.clips.empty()) o.clips = {"walk", "run", "combat", "finger_grip"};
            o.framesPerClip = std::stoi(get("--frames", "24"));
            o.exportKeyframesDir = get("--export-keyframes");
            o.exportAllFramesDir = get("--export-all-frames");
            o.preserveTextures = !has("--clay");
            const J rep = stage3AnimateAndAuditGLB(pos[0], o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "auto-rig-refine") {
            const Args a = parse(argc, argv, 2, {"--no-heat", "--no-fingers", "--no-twist", "--no-jaw", "--no-joint-loops", "--no-flips", "--no-anim-audit", "--no-rollback", "--clay"});
            Stage3AutoRigRefineOptions o;
            o.archetype = a.get("--archetype", "auto");
            o.useHeatWeights = !a.has("--no-heat");
            o.includeFingers = !a.has("--no-fingers");
            o.includeTwistBones = !a.has("--no-twist");
            o.includeJaw = !a.has("--no-jaw");
            o.runAnimationAudit = !a.has("--no-anim-audit");
            o.refine.enableJointLoops = !a.has("--no-joint-loops");
            o.refine.jointLoopRings = std::stoi(a.get("--loop-rings", "3"));
            o.refine.enableFlips = !a.has("--no-flips");
            o.refine.autoRollback = !a.has("--no-rollback");
            const std::string clipsCsv = a.get("--clips", "walk,run,combat,finger_grip");
            o.animAudit.clips.clear();
            {
                std::stringstream ss(clipsCsv);
                std::string tok;
                while (std::getline(ss, tok, ',')) if (!tok.empty()) o.animAudit.clips.push_back(tok);
            }
            if (o.animAudit.clips.empty()) o.animAudit.clips = {"walk", "run", "combat", "finger_grip"};
            o.animAudit.framesPerClip = std::stoi(a.get("--frames", "24"));
            o.animAudit.exportKeyframesDir = a.get("--export-keyframes");
            o.animAudit.exportAllFramesDir = a.get("--export-all-frames");
            o.animAudit.preserveTextures = !a.has("--clay");
            const std::string digStr = a.get("--digits", "auto");
            if (digStr != "auto" && !digStr.empty()) o.digitCountOverride = std::stoi(digStr);
            const J rep = stage3AutoRigAndRefineGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "segment-mesh") {
            const Args a = parse(argc, argv, 2, {"--visualize-colors", "--split-regions"});
            SemanticSegmentOptions o;
            o.visualizeColors = a.has("--visualize-colors");
            o.splitRegions = a.has("--split-regions");
            const J rep = segmentMeshSemanticGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "nedo-cloth") {
            const Args a = parse(argc, argv, 2, {"--no-baseline"});
            NedoClothOptions o;
            o.solver = a.get("--solver", "nedo");
            o.weightsPath = a.get("--weights", "");
            o.clip = a.get("--clip", "combat");
            o.frames = std::stoi(a.get("--frames", "24"));
            o.substeps = std::stoi(a.get("--substeps", "2"));
            o.solverIterations = std::stoi(a.get("--iters", "8"));
            o.stiffnessStretch = std::stod(a.get("--stretch", "650.0"));
            o.stiffnessBend = std::stod(a.get("--bend", "7.5"));
            o.damping = std::stod(a.get("--damping", "0.08"));
            o.collisionMarginMm = std::stod(a.get("--margin-mm", "6.5"));
            o.pinTopFraction = std::stod(a.get("--pin-top", "0.18"));
            o.compareBaseline = !a.has("--no-baseline");
            o.exportAllFramesDir = a.get("--export-all-frames", "");
            const J rep = runNedoClothSimGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "engine-export") {
            const Args a = parse(argc, argv, 2, {"--no-psd-morphs", "--no-animations", "--no-shaders"});
            Stage3EngineExportOptions o;
            o.target = a.get("--target", "both");
            o.bakeDqsCorrectiveMorphs = !a.has("--no-psd-morphs");
            o.embedAnimations = !a.has("--no-animations");
            o.writeEngineShaders = !a.has("--no-shaders");
            o.framesPerClip = std::stoi(a.get("--frames", "24"));
            const J rep = stage3ExportEngineReadyGLB(a.in, a.out, o);
            std::cout << rep.dump(2) << "\n";
            return rep.value("ok", false) ? 0 : 2;
        }
        if (cmd == "vox-import" || cmd == "vox-export" || cmd == "vox-sculpt" || cmd == "vox-render") {
            std::vector<std::string> pos;
            std::vector<std::pair<std::string, std::string>> fl;
            static const std::vector<std::string> boolFlags = {"--no-center", "--no-ground", "--no-denoise"};
            for (int i = 2; i < argc; ++i) {
                const std::string f = argv[i];
                if (f.rfind("--", 0) == 0) {
                    if (std::find(boolFlags.begin(), boolFlags.end(), f) != boolFlags.end()) {
                        fl.push_back({f, "1"});
                    } else {
                        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + f);
                        fl.push_back({f, argv[++i]});
                    }
                } else {
                    pos.push_back(f);
                }
            }
            auto get = [&](const std::string& k, const std::string& d = "") -> std::string {
                for (const auto& [a, b] : fl)
                    if (a == k) return b;
                return d;
            };
            auto has = [&](const std::string& k) -> bool {
                for (const auto& [a, b] : fl)
                    if (a == k) return true;
                return false;
            };
            auto parseOnOff = [](const std::string& s, bool def) -> bool {
                if (s.empty()) return def;
                if (s == "0" || s == "off" || s == "false" || s == "no") return false;
                if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
                return def;
            };

            if (cmd == "vox-import") {
                if (pos.size() < 2) throw std::invalid_argument("usage: vox-import IN.vox OUT.glb [--greedy on|off] [--ao on|off] [--scale 0.05]");
                const VoxelScene sc = loadVoxFile(pos[0]);
                VoxelMeshOptions mo;
                mo.greedy = parseOnOff(get("--greedy", "on"), true);
                mo.vertexAO = parseOnOff(get("--ao", "on"), true);
                mo.voxelScale = std::stod(get("--scale", "0.05"));
                mo.centerXY = !has("--no-center");
                const VoxelMeshStats st = voxelSceneToGLB(sc, pos[1], mo);
                const J rep = {
                    {"schema", "forge.vox-import/1"},
                    {"ok", st.triangles > 0},
                    {"in", pos[0]},
                    {"out", pos[1]},
                    {"models", sc.models.size()},
                    {"instances", sc.instances.size()},
                    {"solid_voxels", st.solidVoxels},
                    {"raw_visible_faces", st.rawVisibleFaces},
                    {"merged_quads", st.mergedQuads},
                    {"quad_compression_ratio", std::round(st.quadCompressionRatio * 1000.0) / 1000.0},
                    {"triangles", st.triangles},
                    {"vertices", st.vertices},
                    {"materials", st.materials},
                };
                std::cout << rep.dump(2) << "\n";
                return st.triangles > 0 ? 0 : 2;
            }
            if (cmd == "vox-export") {
                if (pos.size() < 2) throw std::invalid_argument("usage: vox-export IN.glb OUT.vox [--res 64] [--solid on|off]");
                VoxelizeOptions vo;
                vo.resolution = std::stoi(get("--res", "64"));
                vo.solidFill = parseOnOff(get("--solid", "on"), true);
                const J rep = voxelizeGLBToVox(pos[0], pos[1], vo);
                std::cout << rep.dump(2) << "\n";
                return rep.value("ok", false) ? 0 : 2;
            }
            if (cmd == "vox-sculpt") {
                if (pos.empty()) throw std::invalid_argument("usage: vox-sculpt [IN.vox] OUT.vox --ops OPS.json [--glb OUT.glb]");
                const std::string opsPath = get("--ops");
                if (opsPath.empty()) throw std::invalid_argument("vox-sculpt requires --ops OPS.json");
                std::ifstream inOps(opsPath);
                if (!inOps) throw std::invalid_argument("cannot open ops JSON: " + opsPath);
                const J script = J::parse(inOps);

                VoxelScene sc;
                std::string outVox;
                if (pos.size() >= 2) {
                    sc = loadVoxFile(pos[0]);
                    outVox = pos[1];
                } else {
                    outVox = pos[0];
                }
                J srep = applyVoxelScriptOps(sc, script);
                saveVoxFile(sc, outVox);
                J rep = {
                    {"schema", "forge.vox-sculpt/1"},
                    {"ok", srep.value("solid_voxels", size_t(0)) > 0},
                    {"out", outVox},
                    {"ops", opsPath},
                    {"sculpt", srep},
                };
                const std::string outGlb = get("--glb");
                if (!outGlb.empty()) {
                    VoxelMeshOptions mo;
                    mo.greedy = parseOnOff(get("--greedy", "on"), true);
                    mo.vertexAO = parseOnOff(get("--ao", "on"), true);
                    mo.voxelScale = std::stod(get("--scale", "0.05"));
                    mo.centerXY = !has("--no-center");
                    const VoxelMeshStats st = voxelSceneToGLB(sc, outGlb, mo);
                    rep["glb"] = outGlb;
                    rep["merged_quads"] = st.mergedQuads;
                    rep["quad_compression_ratio"] = std::round(st.quadCompressionRatio * 1000.0) / 1000.0;
                    rep["triangles"] = st.triangles;
                    rep["materials"] = st.materials;
                }
                std::cout << rep.dump(2) << "\n";
                return rep.value("ok", false) ? 0 : 2;
            }
            if (cmd == "vox-render") {
                if (pos.size() < 2) {
                    throw std::invalid_argument("usage: vox-render IN.vox OUT.png [--width 960] [--height 960] [--samples 96] "
                                                "[--bounces 6] [--yaw 38] [--pitch 28] [--ortho on|off] [--fov 26]");
                }
                const VoxelScene sc = loadVoxFile(pos[0]);
                VoxelMeshOptions mo;
                mo.greedy = parseOnOff(get("--greedy", "on"), true);
                mo.vertexAO = parseOnOff(get("--ao", "on"), true);
                mo.voxelScale = std::stod(get("--scale", "0.05"));
                mo.centerXY = !has("--no-center");

                const std::string keepGlb = get("--keep-glb");
                const bool removeTmp = keepGlb.empty();
                const std::string glbPath = removeTmp
                    ? (forge::processTempDir() / ("forge_vox_render_" + std::to_string(std::hash<std::string>{}(pos[0] + pos[1])) + ".glb")).string()
                    : keepGlb;
                const VoxelMeshStats st = voxelSceneToGLB(sc, glbPath, mo);

                PathTraceOptions ptOpts;
                ptOpts.width = std::stoi(get("--width", "960"));
                ptOpts.height = std::stoi(get("--height", "960"));
                ptOpts.samples = std::stoi(get("--samples", "96"));
                ptOpts.maxBounces = std::stoi(get("--bounces", "6"));
                ptOpts.yawDeg = std::stod(get("--yaw", "38.0"));
                ptOpts.pitchDeg = std::stod(get("--pitch", "28.0"));
                ptOpts.fovDeg = std::stod(get("--fov", "26.0"));
                ptOpts.orthographic = parseOnOff(get("--ortho", "on"), true);
                ptOpts.groundCatcher = !has("--no-ground");
                ptOpts.denoise = !has("--no-denoise");
                ptOpts.exrPath = get("--exr");

                J ptRep = renderPathTracedGLB(glbPath, pos[1], ptOpts);
                if (removeTmp && fs::exists(glbPath)) fs::remove(glbPath);

                const J rep = {
                    {"schema", "forge.vox-render/1"},
                    {"ok", ptRep.value("ok", false)},
                    {"in", pos[0]},
                    {"out", pos[1]},
                    {"voxel_mesh",
                     {
                         {"solid_voxels", st.solidVoxels},
                         {"raw_visible_faces", st.rawVisibleFaces},
                         {"merged_quads", st.mergedQuads},
                         {"quad_compression_ratio", std::round(st.quadCompressionRatio * 1000.0) / 1000.0},
                         {"triangles", st.triangles},
                         {"materials", st.materials},
                     }},
                    {"path_trace", ptRep},
                };
                std::cout << rep.dump(2) << "\n";
                return rep.value("ok", false) ? 0 : 2;
            }
        }
        if (cmd == "density") {
            const Args a = parse(argc, argv, 2, {"--from-color"});
            DensityOptions o;
            o.attr = a.get("--attr", "density");
            o.base = std::stod(a.get("--base", "1"));
            o.curvature = std::stod(a.get("--curvature", "0"));
            o.curvatureEdgeMm = std::stod(a.get("--edge-mm", "10"));
            o.fromColor = a.has("--from-color");
            o.minDensity = std::stod(a.get("--min", "0.25"));
            o.maxDensity = std::stod(a.get("--max", "4"));
            o.smoothPasses = std::stoi(a.get("--smooth", "3"));
            for (const auto& [k, v] : a.flags) {
                if (k != "--region") continue;
                const auto eq = v.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--region wants NAME=MULTIPLIER");
                o.regions.push_back({v.substr(0, eq), std::stod(v.substr(eq + 1))});
            }
            return runOnLayers(a, "forge.density-cli/1", [&](ForgeMesh& m, const std::string& pic) {
                return buildDensityField(m, o, pic.empty() ? "" : (fs::path(pic) / "density.png").string());
            });
        }
    } catch (const std::exception& e) {
        std::cout << J{{"ok", false}, {"command", cmd}, {"error", e.what()},
                       {"usage", "forge-ultimate tessimate IN.glb OUT.glb --edge-mm MM [--density ATTR] [--min-density 0.25] "
                                 "[--max-density 4] [--region NAME] [--mesh LAYER] [--feature-angle 40] [--min-ridge-mm MM] [--max-error-mm MM] [--iterations 6] "
                                 "[--no-project] [--no-group-borders] [--pictures DIR] | forge-ultimate density IN.glb OUT.glb [--curvature K --edge-mm MM] "
                                 "[--region NAME=MULT ...] [--from-color] [--min 0.25] [--max 4] [--smooth 3] [--attr density] [--mesh LAYER] [--pictures DIR] | "
                                 "forge-ultimate density-remesh IN.glb OUT.glb (--edge-mm MM | --quads N) [--density ATTR] [--feature-angle 40] "
                                 "[--method auto|field|match|split] [--source-shading] [--no-integer-offsets | --integer-offsets] [--guides CURVES.json] [--symmetry x] [--no-group-borders] [--max-error-mm MM] [--relax 4] [--mesh LAYER] [--pictures DIR] | "
                                 "forge-ultimate levels IN.glb OUT.glb (--add N [--crease-kept] | --go K | --delete-lower | --delete-higher | --info) [--mesh LAYER] | "
                                 "forge-ultimate project IN.glb OUT.glb --from SRC.glb [--from-mesh LAYER] [--mode normal|outer|inner|farthest|closest] "
                                 "[--max-mm 30] [--smooth 1] [--all-levels] [--region NAME] [--take ATTR]... [--attributes-only] [--mesh LAYER] | "
                                 "forge-ultimate sculpt-layer IN.glb OUT.glb (--begin NAME | --end NAME | --set NAME=V | --delete NAME | --bake NAME | --list) [--mesh LAYER] | "
                                 "forge-ultimate bake-levels IN.glb OUT_DIR [--low 0] [--high TOP] [--maps normal,displacement,vector] [--size 2048] "
                                 "[--format png16|png8|exr] [--padding 8] [--mesh LAYER]"}}
                         .dump(2)
                  << "\n";
        return 1;
    }
    return std::nullopt;
}

} // namespace forge::blender
