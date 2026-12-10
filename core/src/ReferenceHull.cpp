#include "forge/ReferenceHull.hpp"
#include "forge/Parallel.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "BodySections.hpp"
#include "AttachmentBands.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/UV.hpp"
#include "RayTriBVH.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <set>

namespace forge {
namespace {
using J = nlohmann::json;
constexpr double kPi = 3.14159265358979323846;
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalized(Vec3 a) {
    const double n = std::sqrt(dot(a, a));
    return n > 1e-20 ? a * (1 / n) : Vec3{0, 1, 0};
}
double round3(double v) { return std::round(v * 1000) / 1000; }
double srgbToLinear(double v) { return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4); }

double yawOfRole(const std::string& role) {
    if (role == "front") return 0;
    if (role == "profile" || role == "side" || role == "left") return 90;
    if (role == "rear" || role == "back") return 180;
    if (role == "right") return 270;
    if (role == "three-quarter" || role == "three_quarter" || role == "oblique") return 36;
    try {
        return std::stod(role);
    } catch (const std::exception&) {
        throw std::invalid_argument("Unknown view role " + role + ": use front, profile, rear, three-quarter, right, or a yaw in degrees");
    }
}

// One drawing as a carving stencil: which pixels are figure, and how the world maps onto it.
struct Stencil {
    int width{}, height{};
    std::vector<uint8_t> figure;
    double originX{}, originY{}, scale{};
    Vec3 right{1, 0, 0}, toward{0, 0, 1};
    bool inside(Vec3 p) const {
        const int x = int(std::floor(originX + dot(p, right) * scale)), y = int(std::floor(originY - p.y * scale));
        return x >= 0 && y >= 0 && x < width && y < height && figure[size_t(y) * size_t(width) + size_t(x)];
    }
};
void aim(Stencil& stencil, double yawDegrees) {
    const double yaw = yawDegrees * kPi / 180;
    stencil.toward = {std::sin(yaw), 0, std::cos(yaw)};
    stencil.right = {std::cos(yaw), 0, -std::sin(yaw)};
}
std::vector<uint8_t> grown(const std::vector<uint8_t>& mask, int w, int h) {
    std::vector<uint8_t> out = mask;
    for (int y = 1; y + 1 < h; ++y)
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = size_t(y) * size_t(w) + size_t(x);
            if (!mask[i] && (mask[i - 1] || mask[i + 1] || mask[i - size_t(w)] || mask[i + size_t(w)])) out[i] = 1;
        }
    return out;
}

// How much space lies inside every stencil at once, on a coarse grid.
size_t sharedVolume(const std::vector<Stencil>& stencils, double halfWidth, double height, double step) {
    size_t count = 0;
    for (double y = step / 2; y < height; y += step)
        for (double z = -halfWidth; z < halfWidth; z += step)
            for (double x = -halfWidth; x < halfWidth; x += step) {
                bool in = true;
                for (const Stencil& stencil : stencils)
                    if (!stencil.inside({x, y, z})) {
                        in = false;
                        break;
                    }
                count += in;
            }
    return count;
}
} // namespace

namespace {
// Where the mirror image of a point is, limb by limb. A character rarely stands perfectly
// evenly, so reflecting through the middle of the body lands a right hand beside the left one
// rather than on it. Here each height is split into the separate stretches of body found there
// (an arm, the trunk, the other arm), and a point is reflected onto the matching stretch on the
// other side, about that stretch's own middle.
class LimbMirror {
  public:
    // Stretches are read off the model drawn from the front, so they do not depend on how
    // finely the model is triangulated.
    explicit LimbMirror(const ReviewScene& scene) {
        Vec3 least{1e30, 1e30, 1e30}, most{-1e30, -1e30, -1e30};
        for (const Vec3& p : scene.positions) least = {std::min(least.x, p.x), std::min(least.y, p.y), std::min(least.z, p.z)}, most = {std::max(most.x, p.x), std::max(most.y, p.y), std::max(most.z, p.z)};
        if (scene.positions.empty()) return;
        ReviewCamera camera;
        camera.pixelsPerMeter = scale;
        camera.width = int((most.x - least.x) * scale) + 8, camera.height = int((most.y - least.y) * scale) + 8;
        camera.originX = originX = 4 - least.x * scale;
        camera.originY = originY = 4 + most.y * scale;
        const ReviewRaster raster = rasterizeReview(scene, camera);
        rows.resize(size_t(camera.height));
        for (int y = 0; y < camera.height; ++y) {
            int start = -1, gap = 0;
            double depth = 0;
            for (int x = 0; x <= camera.width; ++x) {
                const bool on = x < camera.width && raster.covered(x, y);
                if (on) {
                    if (start < 0) start = x, depth = 0;
                    depth += raster.depth[size_t(y) * size_t(camera.width) + size_t(x)];
                    gap = 0;
                } else if (start >= 0 && (++gap > 2 || x == camera.width)) {
                    const int end = x - gap;
                    if (end - start >= 3) rows[size_t(y)].push_back({(start - originX) / scale, (end + 1 - originX) / scale, depth / double(end - start + 1)});
                    start = -1, gap = 0;
                }
            }
        }
    }
    Vec3 operator()(Vec3 p) const {
        const Vec3 plain{-p.x, p.y, p.z};
        if (rows.empty()) return plain;
        // The shift from a plain mirror image, averaged over a few rows so it does not flicker.
        const int row = int(originY - p.y * scale);
        double shiftX = 0, shiftZ = 0, found = 0;
        for (int r = row - 4; r <= row + 4; ++r) {
            if (r < 0 || r >= int(rows.size())) continue;
            const Stretch* own = nullptr;
            for (const Stretch& stretch : rows[size_t(r)])
                if (p.x >= stretch.x0 - .008 && p.x <= stretch.x1 + .008) own = &stretch;
            if (!own) continue;
            const double middle = (own->x0 + own->x1) / 2;
            const Stretch* other = nullptr;
            for (const Stretch& stretch : rows[size_t(r)])
                if (!other || std::fabs((stretch.x0 + stretch.x1) / 2 + middle) < std::fabs((other->x0 + other->x1) / 2 + middle)) other = &stretch;
            if (other == own || std::fabs((other->x0 + other->x1) / 2 + middle) > .08) continue;
            shiftX += (other->x0 + other->x1) / 2 + middle, shiftZ += other->z - own->z, found += 1;
        }
        if (found < 3) return plain;
        return {-p.x + shiftX / found, p.y, p.z + shiftZ / found};
    }

  private:
    struct Stretch {
        double x0, x1, z;
    };
    double scale{260}, originX{0}, originY{0};
    std::vector<std::vector<Stretch>> rows;
};
} // namespace

nlohmann::json viewsFromSheet(const std::string& sheetPath, const SheetViewsOptions& options) {
    if (options.roles.empty()) throw std::invalid_argument("reference-views needs --roles, one per figure from left to right");
    const ReviewImage sheet = loadReviewImage(sheetPath);
    const int W = sheet.width, H = sheet.height;
    const std::vector<uint8_t> figure = reviewDrawnFigure(sheet.rgba, W, H);
    std::vector<int> column(size_t(W), 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) column[size_t(x)] += figure[size_t(y) * size_t(W) + size_t(x)];
    const size_t count = options.roles.size();
    std::vector<int> splits = options.splits;
    if (splits.empty() && count > 1) {
        // Where the figures stand apart, the cuts go down the middle of the gaps between them.
        std::vector<std::pair<int, int>> runs;
        for (int x = 0; x < W; ++x) {
            if (column[size_t(x)] < 2) continue;
            if (!runs.empty() && x - runs.back().second <= 4) runs.back().second = x;
            else runs.push_back({x, x});
        }
        runs.erase(std::remove_if(runs.begin(), runs.end(), [&](const auto& run) { return run.second - run.first < W / int(count) / 12; }), runs.end());
        if (runs.size() == count)
            for (size_t i = 0; i + 1 < count; ++i) splits.push_back((runs[i].second + runs[i + 1].first) / 2);
    }
    if (splits.empty() && count > 1) {
        // Figures may touch, so the sheet is cut at the thinnest places between them.
        std::vector<double> smooth(size_t(W), 0);
        for (int x = 0; x < W; ++x) {
            double sum = 0;
            int n = 0;
            for (int d = -3; d <= 3; ++d)
                if (x + d >= 0 && x + d < W) sum += column[size_t(x + d)], ++n;
            smooth[size_t(x)] = sum / n;
        }
        const int spacing = W / int(count) / 2;
        std::vector<uint8_t> blocked(size_t(W), 0);
        for (int x = 0; x < spacing / 2; ++x) blocked[size_t(x)] = blocked[size_t(W - 1 - x)] = 1;
        for (size_t s = 0; s + 1 < count; ++s) {
            int best = -1;
            for (int x = 0; x < W; ++x)
                if (!blocked[size_t(x)] && (best < 0 || smooth[size_t(x)] < smooth[size_t(best)])) best = x;
            if (best < 0) throw std::invalid_argument("reference-views could not find " + std::to_string(count) + " figures on the sheet: give --splits");
            splits.push_back(best);
            for (int x = std::max(0, best - spacing); x < std::min(W, best + spacing); ++x) blocked[size_t(x)] = 1;
        }
        std::sort(splits.begin(), splits.end());
    }
    if (splits.size() + 1 != count) throw std::invalid_argument("reference-views: --splits must have one fewer entry than --roles");

    struct Panel {
        int x0, x1;         // cut of the sheet
        int left, right, top, bottom; // the figure inside it
        double scale, originX, originY, yaw;
    };
    std::vector<Panel> panels;
    std::vector<Stencil> stencils;
    for (size_t i = 0; i < count; ++i) {
        Panel panel{};
        panel.x0 = i == 0 ? 0 : splits[i - 1];
        panel.x1 = i + 1 == count ? W : splits[i];
        panel.left = W, panel.right = -1, panel.top = H, panel.bottom = -1;
        std::vector<int> rows(size_t(H), 0);
        for (int y = 0; y < H; ++y)
            for (int x = panel.x0; x < panel.x1; ++x) rows[size_t(y)] += figure[size_t(y) * size_t(W) + size_t(x)];
        for (int y = 0; y < H; ++y)
            if (rows[size_t(y)] >= 3) panel.top = std::min(panel.top, y), panel.bottom = std::max(panel.bottom, y);
        for (int x = panel.x0; x < panel.x1; ++x)
            if (column[size_t(x)] >= 3) panel.left = std::min(panel.left, x), panel.right = std::max(panel.right, x);
        if (panel.bottom <= panel.top || panel.right <= panel.left) throw std::invalid_argument("reference-views found no figure in part " + std::to_string(i + 1) + " of the sheet");
        panel.scale = (panel.bottom - panel.top + 1) / options.heightM;
        panel.originX = (panel.left + panel.right + 1) / 2.0;
        panel.originY = panel.bottom + 1;
        panel.yaw = yawOfRole(options.roles[i]);
        panels.push_back(panel);
        Stencil stencil;
        stencil.width = panel.x1 - panel.x0, stencil.height = H;
        stencil.figure.resize(size_t(stencil.width) * size_t(H));
        for (int y = 0; y < H; ++y)
            for (int x = panel.x0; x < panel.x1; ++x) stencil.figure[size_t(y) * size_t(stencil.width) + size_t(x - panel.x0)] = figure[size_t(y) * size_t(W) + size_t(x)];
        stencil.figure = grown(stencil.figure, stencil.width, H);
        stencil.originX = panel.originX - panel.x0, stencil.originY = panel.originY, stencil.scale = panel.scale;
        aim(stencil, panel.yaw);
        stencils.push_back(std::move(stencil));
    }
    // The first figure fixes the body's centre line. Each later one is slid sideways to where
    // the space shared with those before it is largest: that is where the drawings agree.
    J shifts = J::array();
    double halfWidth = 0;
    for (const Panel& panel : panels) halfWidth = std::max(halfWidth, (panel.right - panel.left + 1) / panel.scale * .6);
    std::vector<Stencil> placed{stencils[0]};
    shifts.push_back(0);
    for (size_t i = 1; i < count; ++i) {
        Stencil best = stencils[i];
        size_t bestVolume = 0;
        double bestShift = 0;
        const double reach = .12 * options.heightM * panels[i].scale;
        for (double shift = -reach; shift <= reach; shift += 2) {
            Stencil trial = stencils[i];
            trial.originX += shift;
            placed.push_back(trial);
            const size_t volume = sharedVolume(placed, halfWidth, options.heightM, options.heightM / 110);
            placed.pop_back();
            // Prefer the measured middle when sliding makes no real difference (a side view only fixes depth).
            if (volume > bestVolume + bestVolume / 400 || (volume + volume / 400 >= bestVolume && std::fabs(shift) < std::fabs(bestShift))) {
                if (volume > bestVolume) bestVolume = volume;
                best = trial, bestShift = shift;
            }
        }
        panels[i].originX += bestShift;
        placed.push_back(best);
        shifts.push_back(round3(bestShift));
    }
    const std::string name = std::filesystem::path(sheetPath).filename().string();
    J views = J::array(), regions = J::array();
    const char* bands[4] = {"head", "chest and arms", "waist and hips", "legs and feet"};
    const double edges[5] = {0, .22, .43, .69, 1.0};
    for (size_t i = 0; i < count; ++i) {
        const Panel& panel = panels[i];
        std::string viewName = options.roles[i];
        views.push_back({{"name", viewName}, {"yaw_deg", panel.yaw}, {"origin_px", {round3(panel.originX), panel.originY}}, {"pixels_per_meter", round3(panel.scale)},
                         {"crop_px", {panel.x0, 0, panel.x1, H}}});
        const double tall = panel.bottom - panel.top + 1;
        for (int b = 0; b < 4; ++b)
            regions.push_back({{"name", bands[b]}, {"view", viewName},
                               {"rect_px", {panel.x0, int(std::lround(panel.top + tall * edges[b])), panel.x1, int(std::lround(panel.top + tall * edges[b + 1]))}}});
    }
    return {{"image", name}, {"height_m", options.heightM}, {"views", views}, {"regions", regions},
            {"found", {{"figures", count}, {"cuts_px", splits}, {"slid_sideways_px", shifts},
                       {"note", "Scale and floor come from each figure's own height. The centre line comes from the first figure; the others were slid to agree with it."}}}};
}

nlohmann::json buildHullFromReference(const nlohmann::json& document, const std::string& base, const std::string& outputPath, const HullOptions& options) {
    const std::vector<ReviewView> views = loadReviewViews(document, base, true);
    if (views.size() < 2) throw std::invalid_argument("reference-hull needs at least two drawn views");
    std::vector<Stencil> stencils;
    double height = 0, halfWidth = 0;
    for (const ReviewView& view : views) {
        Stencil stencil;
        stencil.width = view.camera.width, stencil.height = view.camera.height;
        stencil.figure = grown(reviewDrawnFigure(view.rgba, stencil.width, stencil.height), stencil.width, stencil.height);
        stencil.originX = view.camera.originX, stencil.originY = view.camera.originY, stencil.scale = view.camera.pixelsPerMeter;
        stencil.toward = normalized(view.camera.towardCamera);
        stencil.right = normalized(cross(view.camera.up, stencil.toward));
        for (int y = 0; y < stencil.height; ++y)
            for (int x = 0; x < stencil.width; ++x)
                if (stencil.figure[size_t(y) * size_t(stencil.width) + size_t(x)]) {
                    height = std::max(height, (stencil.originY - y) / stencil.scale);
                    halfWidth = std::max(halfWidth, std::fabs(x - stencil.originX) / stencil.scale);
                }
        stencils.push_back(std::move(stencil));
    }
    // Props the agent has traced (a sword on the back, a pouch): each is built as a part of its
    // own, and is kept out of the body. Where a traced prop lies over the body the body carries
    // on underneath; where it sticks out past the body's edge, that is not body.
    struct PropMark {
        std::string name;
        size_t view;
        std::vector<uint8_t> mask; // in that view's pixels
    };
    std::vector<PropMark> marks;
    std::vector<std::string> propNames;
    for (const auto& prop : document.is_object() ? document.value("props", J::array()) : J::array()) {
        PropMark mark;
        mark.name = prop.at("name").get<std::string>();
        mark.view = views.size();
        for (size_t i = 0; i < views.size(); ++i)
            if (views[i].camera.name == prop.at("view").get<std::string>()) mark.view = i;
        if (mark.view == views.size()) throw std::invalid_argument("reference-hull: prop " + mark.name + " names a view that is not in the views file");
        const ReviewView& view = views[mark.view];
        const int w = view.camera.width, h = view.camera.height;
        mark.mask.assign(size_t(w) * size_t(h), 0);
        std::vector<std::array<double, 2>> outline;
        for (const auto& point : prop.at("outline")) outline.push_back({point.at(0).get<double>() - view.cropX, point.at(1).get<double>() - view.cropY});
        if (outline.size() < 3) throw std::invalid_argument("reference-hull: prop " + mark.name + " needs an outline of at least three points");
        for (int y = 0; y < h; ++y) {
            std::vector<double> crossings;
            const double sy = y + .5;
            for (size_t i = 0; i < outline.size(); ++i) {
                const auto &a = outline[i], &b = outline[(i + 1) % outline.size()];
                if ((a[1] <= sy) == (b[1] <= sy)) continue;
                crossings.push_back(a[0] + (b[0] - a[0]) * (sy - a[1]) / (b[1] - a[1]));
            }
            std::sort(crossings.begin(), crossings.end());
            for (size_t c = 0; c + 1 < crossings.size(); c += 2)
                for (int x = std::max(0, int(std::ceil(crossings[c] - .5))); x <= std::min(w - 1, int(std::floor(crossings[c + 1] - .5))); ++x) mark.mask[size_t(y) * size_t(w) + size_t(x)] = 1;
        }
        if (std::find(propNames.begin(), propNames.end(), mark.name) == propNames.end()) propNames.push_back(mark.name);
        marks.push_back(std::move(mark));
    }
    // Prepare per-view dilated prop masks (closing small gaps like sword-beside-staff) so 2-view props
    // can be subtracted in 3D inside their joint intersection cylinder rather than sawing 2D X-ray
    // notches across unrelated limbs/shoulders in profile view.
    std::vector<std::vector<uint8_t>> closedPropByView(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        Stencil& stencil = stencils[i];
        std::vector<uint8_t> anyProp(stencil.figure.size(), 0);
        bool viewHasProp = false;
        for (const PropMark& mark : marks)
            if (mark.view == i)
                for (size_t k = 0; k < anyProp.size(); ++k)
                    if (mark.mask[k]) anyProp[k] = 1, viewHasProp = true;
        if (!viewHasProp) continue;
        auto morphPass = [&](std::vector<uint8_t>& mask, bool dilate, int radius) {
            std::vector<uint8_t> out = mask;
            for (int y = 0; y < stencil.height; ++y)
                for (int x = 0; x < stencil.width; ++x) {
                    const size_t idx = size_t(y) * size_t(stencil.width) + size_t(x);
                    if (dilate ? mask[idx] : !mask[idx]) continue;
                    bool hit = false;
                    for (int dy = -radius; dy <= radius && !hit; ++dy)
                        for (int dx = -radius; dx <= radius && !hit; ++dx) {
                            const int nx = x + dx, ny = y + dy;
                            if (nx < 0 || ny < 0 || nx >= stencil.width || ny >= stencil.height) {
                                if (!dilate) hit = true;
                                continue;
                            }
                            const uint8_t val = mask[size_t(ny) * size_t(stencil.width) + size_t(nx)];
                            if (dilate ? (val != 0) : (val == 0)) hit = true;
                        }
                    if (hit) out[idx] = dilate ? 1 : 0;
                }
            mask = std::move(out);
        };
        morphPass(anyProp, true, 5);
        morphPass(anyProp, false, 3);
        closedPropByView[i] = anyProp;
        // In 2D, only erase prop spans that stick completely clear of the main body silhouette (e.g.
        // sword hilts rising above the shoulder/hood where one side has no body and the span is narrow),
        // and only for single-view props; 2-view props are carved cleanly in 3D below so they never
        // cut horizontal notches across arms or waist in profile view.
        for (int y = 0; y < stencil.height; ++y)
            for (int x = 0; x < stencil.width;) {
                if (!anyProp[size_t(y) * size_t(stencil.width) + size_t(x)]) {
                    ++x;
                    continue;
                }
                int end = x;
                while (end < stencil.width && anyProp[size_t(y) * size_t(stencil.width) + size_t(end)]) ++end;
                auto body = [&](int px) { return px >= 0 && px < stencil.width && stencil.figure[size_t(y) * size_t(stencil.width) + size_t(px)] && !anyProp[size_t(y) * size_t(stencil.width) + size_t(px)]; };
                int leftCount = 0, rightCount = 0;
                for (int px = x - 1; px >= 0 && leftCount < 20 && body(px); --px) ++leftCount;
                for (int px = end; px < stencil.width && rightCount < 20 && body(px); ++px) ++rightCount;
                // Only erase in 2D if completely detached from body on BOTH sides (pure protruding weapon tip!).
                if (leftCount < 4 && rightCount < 4) {
                    for (int px = std::max(0, x - 3); px < std::min(stencil.width, end + 3); ++px)
                        stencil.figure[size_t(y) * size_t(stencil.width) + size_t(px)] = 0;
                }
                x = end;
            }
    }

    // Lines the agent has traced where two things lie against each other but are not joined (an
    // arm against the torso): the body is parted along each, right through, as that drawing sees it.
    size_t partings = 0;
    for (const auto& parting : document.is_object() ? document.value("clear_lines", J::array()) : J::array()) {
        size_t index = views.size();
        for (size_t i = 0; i < views.size(); ++i)
            if (views[i].camera.name == parting.at("view").get<std::string>()) index = i;
        if (index == views.size()) throw std::invalid_argument("reference-hull: a clear line names a view that is not in the views file");
        Stencil& stencil = stencils[index];
        const double half = parting.value("width_mm", 14.0) / 1000 * stencil.scale / 2;
        const auto& line = parting.at("line");
        for (size_t k = 0; k + 1 < line.size(); ++k) {
            const double ax = line[k].at(0).get<double>() - views[index].cropX, ay = line[k].at(1).get<double>() - views[index].cropY;
            const double bx = line[k + 1].at(0).get<double>() - views[index].cropX, by = line[k + 1].at(1).get<double>() - views[index].cropY;
            const int x0 = std::max(0, int(std::min(ax, bx) - half - 1)), x1 = std::min(stencil.width - 1, int(std::max(ax, bx) + half + 1));
            const int y0 = std::max(0, int(std::min(ay, by) - half - 1)), y1 = std::min(stencil.height - 1, int(std::max(ay, by) + half + 1));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const double px = x + .5 - ax, py = y + .5 - ay, dx = bx - ax, dy = by - ay;
                    const double t = std::clamp((px * dx + py * dy) / std::max(dx * dx + dy * dy, 1e-9), 0.0, 1.0);
                    if (std::hypot(px - dx * t, py - dy * t) <= half) stencil.figure[size_t(y) * size_t(stencil.width) + size_t(x)] = 0;
                }
        }
        ++partings;
    }

    const double v = options.voxelMm / 1000;
    if (v < .001 || v > .05) throw std::invalid_argument("reference-hull: --voxel-mm must be between 1 and 50");
    // A coarse carve finds how much room the body needs; the fine grid is fitted round that.
    Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
    {
        const double step = height / 90;
        for (double y = step / 2; y < height + step; y += step)
            for (double z = -halfWidth; z <= halfWidth; z += step)
                for (double x = -halfWidth; x <= halfWidth; x += step) {
                    bool in = true;
                    for (const Stencil& stencil : stencils)
                        if (!stencil.inside({x, y, z})) {
                            in = false;
                            break;
                        }
                    if (in) low = {std::min(low.x, x), std::min(low.y, y), std::min(low.z, z)}, high = {std::max(high.x, x), std::max(high.y, y), std::max(high.z, z)};
                }
        if (high.x < low.x) throw std::invalid_argument("reference-hull: the drawings share no space at all; the views file's cameras do not agree");
        const Vec3 margin{step + 4 * v, step + 4 * v, step + 4 * v};
        low = low - margin, high = high + margin;
    }
    const int nx = int(std::ceil((high.x - low.x) / v)) + 1, ny = int(std::ceil((high.y - low.y) / v)) + 1, nz = int(std::ceil((high.z - low.z) / v)) + 1;
    if (double(nx) * ny * nz > 1.2e8) throw std::invalid_argument("reference-hull: that voxel size needs too large a grid; use a larger --voxel-mm");
    auto at = [&](int x, int y, int z) { return (size_t(y) * size_t(nz) + size_t(z)) * size_t(nx) + size_t(x); };
    std::vector<uint8_t> solid(size_t(nx) * size_t(ny) * size_t(nz), 0);
    for (int y = 2; y < ny - 2; ++y)
        for (int z = 2; z < nz - 2; ++z)
            for (int x = 2; x < nx - 2; ++x) {
                const Vec3 p{low.x + x * v, low.y + y * v, low.z + z * v};
                bool in = true;
                for (const Stencil& stencil : stencils)
                    if (!stencil.inside(p)) {
                        in = false;
                        break;
                    }
                solid[at(x, y, z)] = in;
            }
    const bool guidedBody = options.roundLimbs && document.is_object() && document.contains("body_sections");
    guided::Volumes bodyVolumes;
    std::vector<float> guidedOccupancy;
    if (guidedBody) {
        bodyVolumes=guided::read(document.at("body_sections"),views);
        const auto fi=size_t(bodyVolumes.front-views.data());
        guided::carve(bodyVolumes, solid, guidedOccupancy, low, nx, ny, nz, v,
            [&](Vec3 point) { return stencils[fi].inside(point); });
    }
    // 3D multi-view prop subtraction: remove voxels that fall inside two orthogonal/distinct views'
    // prop masks where at least one view shows the prop sticking past the body silhouette (such as a
    // pack, sword, or staff on the back, or nunchaku on the hip). When the body is
    // explicitly sectioned, its surface already excludes the prop. Cutting here
    // would remove the torso under chest pouches and other mounted equipment.
    if (!guidedBody && !marks.empty()) {
        // Precompute per-view "exterior prop" mask (prop spans that touch or protrude to the silhouette edge).
        std::vector<std::vector<uint8_t>> exteriorProp(views.size());
        for (size_t vi = 0; vi < views.size(); ++vi) {
            if (closedPropByView[vi].empty()) continue;
            const Stencil& st = stencils[vi];
            exteriorProp[vi].assign(st.figure.size(), 0);
            for (int py = 0; py < st.height; ++py)
                for (int px = 0; px < st.width;) {
                    if (!closedPropByView[vi][size_t(py) * size_t(st.width) + size_t(px)]) {
                        ++px;
                        continue;
                    }
                    int end = px;
                    while (end < st.width && closedPropByView[vi][size_t(py) * size_t(st.width) + size_t(end)]) ++end;
                    auto body = [&](int qx) {
                        return qx >= 0 && qx < st.width && st.figure[size_t(py) * size_t(st.width) + size_t(qx)] &&
                               !closedPropByView[vi][size_t(py) * size_t(st.width) + size_t(qx)];
                    };
                    int lRun = 0, rRun = 0;
                    for (int qx = px - 1; qx >= 0 && lRun < 12 && body(qx); --qx) ++lRun;
                    for (int qx = end; qx < st.width && rRun < 12 && body(qx); ++qx) ++rRun;
                    if (lRun < 10 || rRun < 10)
                        for (int qx = px; qx < end; ++qx) exteriorProp[vi][size_t(py) * size_t(st.width) + size_t(qx)] = 1;
                    px = end;
                }
        }
        for (int y = 2; y < ny - 2; ++y)
            for (int z = 2; z < nz - 2; ++z)
                for (int x = 2; x < nx - 2; ++x) {
                    if (!solid[at(x, y, z)]) continue;
                    const Vec3 p{low.x + x * v, low.y + y * v, low.z + z * v};
                    int inClosedCount = 0, inExteriorCount = 0;
                    for (size_t vi = 0; vi < views.size(); ++vi) {
                        if (closedPropByView[vi].empty()) continue;
                        const Stencil& st = stencils[vi];
                        const int px = int(std::floor(st.originX + dot(p, st.right) * st.scale));
                        const int py = int(std::floor(st.originY - p.y * st.scale));
                        if (px < 0 || py < 0 || px >= st.width || py >= st.height) continue;
                        const size_t idx = size_t(py) * size_t(st.width) + size_t(px);
                        if (closedPropByView[vi][idx]) ++inClosedCount;
                        if (!exteriorProp[vi].empty() && exteriorProp[vi][idx]) ++inExteriorCount;
                    }
                    if (inClosedCount >= 2 && inExteriorCount >= 1) solid[at(x, y, z)] = 0;
                }
    }
    // Plates the agent has traced (a shell, a breastplate): a plate is a dome with a rim. Outlines
    // alone give the whole width of the body the plate's depth, which leaves a slab with lumps
    // beside it (behind a shoulder). The plate keeps its full depth in its middle and falls away to
    // its rim; beside it, at the heights it covers, nothing stands out further than that rim.
    for (const auto& plate : (!guidedBody && document.is_object()) ? document.value("plates", J::array()) : J::array()) {
        if (std::any_of(bodyVolumes.parts.begin(),bodyVolumes.parts.end(),[&](const auto& part){return !part.plate.empty() && part.plate==plate.value("name",std::string());})) continue;
        size_t index = views.size();
        for (size_t i = 0; i < views.size(); ++i)
            if (views[i].camera.name == plate.at("view").get<std::string>()) index = i;
        if (index == views.size()) throw std::invalid_argument("reference-hull: a plate names a view that is not in the views file");
        const Stencil& stencil = stencils[index];
        const int w = stencil.width, h = stencil.height;
        std::vector<std::array<double, 2>> outline;
        for (const auto& point : plate.at("outline")) outline.push_back({point.at(0).get<double>() - views[index].cropX, point.at(1).get<double>() - views[index].cropY});
        if (outline.size() < 3) throw std::invalid_argument("reference-hull: a plate needs an outline of at least three points");
        std::vector<float> edge(size_t(w) * size_t(h), 0);
        int rowLow = h, rowHigh = -1, colLow = w, colHigh = -1;
        for (int y = 0; y < h; ++y) {
            std::vector<double> crossings;
            const double sy = y + .5;
            for (size_t i = 0; i < outline.size(); ++i) {
                const auto &a = outline[i], &b = outline[(i + 1) % outline.size()];
                if ((a[1] <= sy) == (b[1] <= sy)) continue;
                crossings.push_back(a[0] + (b[0] - a[0]) * (sy - a[1]) / (b[1] - a[1]));
            }
            std::sort(crossings.begin(), crossings.end());
            for (size_t c = 0; c + 1 < crossings.size(); c += 2)
                for (int x = std::max(0, int(std::ceil(crossings[c] - .5))); x <= std::min(w - 1, int(std::floor(crossings[c + 1] - .5))); ++x)
                    edge[size_t(y) * size_t(w) + size_t(x)] = 1e6f, rowLow = std::min(rowLow, y), rowHigh = std::max(rowHigh, y), colLow = std::min(colLow, x), colHigh = std::max(colHigh, x);
        }
        if (rowHigh < 0) continue;
        for (int pass = 0; pass < 2; ++pass) // distance from the rim, in pixels
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx) {
                    const int x = pass ? w - 1 - xx : xx, y = pass ? h - 1 - yy : yy;
                    float& d = edge[size_t(y) * size_t(w) + size_t(x)];
                    if (d == 0) continue;
                    const int dx = pass ? 1 : -1, dy = pass ? 1 : -1;
                    auto near = [&](int ax, int ay, float cost) {
                        const float other = ax < 0 || ay < 0 || ax >= w || ay >= h ? 0 : edge[size_t(ay) * size_t(w) + size_t(ax)];
                        d = std::min(d, other + cost);
                    };
                    near(x + dx, y, 1), near(x, y + dy, 1), near(x + dx, y + dy, 1.414f), near(x - dx, y + dy, 1.414f);
                }
        const float deepestIn = *std::max_element(edge.begin(), edge.end());
        const double dome = plate.value("dome_mm", 250.0 * (colHigh - colLow + 1) / stencil.scale) / 1000; // a quarter of its width unless the plan says
        // How far out the body reaches at each height inside the outline (most of the way up the spread, so a ridge does not set it).
        std::vector<float> column(size_t(w) * size_t(h), -1e30f);
        for (int y = 2; y < ny - 2; ++y)
            for (int z = 2; z < nz - 2; ++z)
                for (int x = 2; x < nx - 2; ++x) {
                    if (!solid[at(x, y, z)]) continue;
                    const Vec3 p{low.x + x * v, low.y + y * v, low.z + z * v};
                    const int px = int(std::floor(stencil.originX + dot(p, stencil.right) * stencil.scale)), py = int(std::floor(stencil.originY - p.y * stencil.scale));
                    if (px < 0 || py < 0 || px >= w || py >= h) continue;
                    float& c = column[size_t(py) * size_t(w) + size_t(px)];
                    c = std::max(c, float(dot(p, stencil.toward)));
                }
        std::vector<double> top(size_t(h), -1e30);
        for (int y = rowLow; y <= rowHigh; ++y) {
            std::vector<float> values;
            for (int x = 0; x < w; ++x)
                if (edge[size_t(y) * size_t(w) + size_t(x)] > 0 && column[size_t(y) * size_t(w) + size_t(x)] > -1e29f) values.push_back(column[size_t(y) * size_t(w) + size_t(x)]);
            if (values.empty()) continue;
            std::sort(values.begin(), values.end());
            top[size_t(y)] = values[values.size() * 7 / 10];
        }
        for (int y = rowLow + 1; y <= rowHigh; ++y)
            if (top[size_t(y)] < -1e29) top[size_t(y)] = top[size_t(y - 1)];
        for (int y = rowHigh - 1; y >= rowLow; --y)
            if (top[size_t(y)] < -1e29) top[size_t(y)] = top[size_t(y + 1)];
        // Smooth top[y] vertically so row-to-row outline variations never carve horizontal grooves,
        // and confine rim trimming to the plate + shoulder margin (never sawing across hanging arms
        // or creating an abrupt shelf step at rowLow / rowHigh).
        for (int pass = 0; pass < 10; ++pass) {
            std::vector<double> sm = top;
            for (int y = rowLow + 1; y < rowHigh; ++y)
                if (top[size_t(y - 1)] > -1e29 && top[size_t(y)] > -1e29 && top[size_t(y + 1)] > -1e29)
                    sm[size_t(y)] = .25 * top[size_t(y - 1)] + .5 * top[size_t(y)] + .25 * top[size_t(y + 1)];
            top.swap(sm);
        }
        // Distance outside the plate outline (in pixels), so the dome tapers smoothly into the
        // surrounding back/shoulders over ~28 px instead of cutting a rectangular box step.
        std::vector<float> outside(size_t(w) * size_t(h), 1e6f);
        for (size_t k = 0; k < edge.size(); ++k)
            if (edge[k] > 0) outside[k] = 0.f;
        for (int pass = 0; pass < 2; ++pass)
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx) {
                    const int x = pass ? w - 1 - xx : xx, y = pass ? h - 1 - yy : yy, step = pass ? 1 : -1;
                    float& d = outside[size_t(y) * size_t(w) + size_t(x)];
                    if (d == 0.f) continue;
                    auto nearOut = [&](int ax, int ay, float cost) {
                        if (ax >= 0 && ay >= 0 && ax < w && ay < h) d = std::min(d, outside[size_t(ay) * size_t(w) + size_t(ax)] + cost);
                    };
                    nearOut(x + step, y, 1.f), nearOut(x, y + step, 1.f), nearOut(x + step, y + step, 1.414f), nearOut(x - step, y + step, 1.414f);
                }
        const double skirtPx = std::max(16.0, .28 * (colHigh - colLow));
        const double rowSpan = std::max(16.0, double(rowHigh - rowLow));
        for (int y = 2; y < ny - 2; ++y)
            for (int z = 2; z < nz - 2; ++z)
                for (int x = 2; x < nx - 2; ++x) {
                    if (!solid[at(x, y, z)]) continue;
                    const Vec3 p{low.x + x * v, low.y + y * v, low.z + z * v};
                    const double fpx = stencil.originX + dot(p, stencil.right) * stencil.scale;
                    const double fpy = stencil.originY - p.y * stencil.scale;
                    const int px = int(std::floor(fpx)), py = int(std::floor(fpy));
                    if (px < 0 || px >= w || py < rowLow || py > rowHigh || top[size_t(py)] < -1e29) continue;
                    const float outDist = outside[size_t(py) * size_t(w) + size_t(px)];
                    if (outDist > skirtPx) continue;
                    const double tOut = std::clamp(1.0 - double(outDist) / skirtPx, 0.0, 1.0);
                    const double fadeOut = tOut * tOut * (3.0 - 2.0 * tOut);
                    const double fadeTop = std::clamp((fpy - rowLow) / std::min(24.0, .22 * rowSpan), 0.0, 1.0);
                    const double fadeBot = std::clamp((rowHigh - fpy) / std::min(24.0, .22 * rowSpan), 0.0, 1.0);
                    const double fade = fadeOut * std::min(fadeTop, fadeBot);
                    if (fade <= 1e-4) continue;
                    const double e = std::min(1.0, double(edge[size_t(py) * size_t(w) + size_t(px)]) / std::max(1.0, .6 * double(deepestIn))); // 0 at and beyond the rim
                    const double carveDepth = fade * dome * (1 - std::sqrt(std::max(0.0, 1 - (1 - e) * (1 - e))));
                    const double limit = top[size_t(py)] - carveDepth;
                    if (dot(p, stencil.toward) > limit) solid[at(x, y, z)] = 0;
                }
    }

    // Outlines alone give every limb a box for a cross-section. At each height, each separate
    // piece (a leg, an arm, the trunk) is rounded inside its own box, and a thin piece is kept no
    // deeper than a limb of that width would be.
    if (options.roundLimbs && !guidedBody) {
        std::vector<int> label(size_t(nx) * size_t(nz));
        for (int y = 0; y < ny; ++y) {
            std::fill(label.begin(), label.end(), 0);
            const double up = low.y + y * v;
            int labels = 0;
            struct Piece {
                int minX, maxX;
                size_t count;
                std::vector<std::pair<int, int>> members;
            };
            std::vector<Piece> pieces;
            for (int z0 = 0; z0 < nz; ++z0)
                for (int x0 = 0; x0 < nx; ++x0) {
                    if (!solid[at(x0, y, z0)] || label[size_t(z0) * size_t(nx) + size_t(x0)]) continue;
                    ++labels;
                    std::vector<std::pair<int, int>> members;
                    std::queue<std::pair<int, int>> queue;
                    queue.push({x0, z0});
                    label[size_t(z0) * size_t(nx) + size_t(x0)] = labels;
                    int minX = x0, maxX = x0, minZ = z0, maxZ = z0;
                    while (!queue.empty()) {
                        const auto [x, z] = queue.front();
                        queue.pop();
                        members.push_back({x, z});
                        minX = std::min(minX, x), maxX = std::max(maxX, x), minZ = std::min(minZ, z), maxZ = std::max(maxZ, z);
                        const int next[4][2] = {{x + 1, z}, {x - 1, z}, {x, z + 1}, {x, z - 1}};
                        for (const auto& n : next) {
                            if (n[0] < 0 || n[1] < 0 || n[0] >= nx || n[1] >= nz) continue;
                            int& l = label[size_t(n[1]) * size_t(nx) + size_t(n[0])];
                            if (l || !solid[at(n[0], y, n[1])]) continue;
                            l = labels;
                            queue.push({n[0], n[1]});
                        }
                    }
                    pieces.push_back({minX, maxX, members.size(), members});
                }
            // A limb on the side no drawing looks at squarely has nothing to say how deep it is or
            // how far forward it sits; outlines leave it a slab, or two. Its twin on the other
            // side is better known, so each thin piece is measured, and the less certain of a
            // pair takes its depth from the other.
            struct Measure {
                double cx, a, cz, b;
                bool limb;
            };
            std::vector<Measure> measures(pieces.size());
            const double centreX = (0 - low.x) / v;
            for (size_t i = 0; i < pieces.size(); ++i) {
                int minZ = nz, maxZ = -1;
                double sumZ = 0;
                for (const auto& [x, z] : pieces[i].members) minZ = std::min(minZ, z), maxZ = std::max(maxZ, z), sumZ += z;
                const double a = (pieces[i].maxX - pieces[i].minX + 1) / 2.0;
                measures[i] = {(pieces[i].minX + pieces[i].maxX) / 2.0, a, sumZ / double(pieces[i].members.size()), (maxZ - minZ + 1) / 2.0, 2 * a * v < .17 * height && up > .12 * height};
            }
            std::vector<int> twin(pieces.size(), -1);
            for (size_t i = 0; i < pieces.size(); ++i) {
                if (!measures[i].limb) continue;
                for (size_t j = 0; j < pieces.size(); ++j)
                    if (j != i && measures[j].limb && std::fabs((measures[j].cx - centreX) + (measures[i].cx - centreX)) < std::max(measures[i].a, measures[j].a) &&
                        (twin[i] < 0 || measures[j].b < measures[size_t(twin[i])].b))
                        twin[i] = int(j);
            }
            // A small thin scrap directly in front of or behind a much larger thin piece is a ghost of it.
            for (size_t i = 0; i < pieces.size(); ++i)
                for (size_t j = 0; j < pieces.size(); ++j) {
                    if (i == j || pieces[i].members.empty() || pieces[j].members.empty() || !measures[i].limb || !measures[j].limb) continue;
                    const int shared = std::min(pieces[i].maxX, pieces[j].maxX) - std::max(pieces[i].minX, pieces[j].minX) + 1;
                    if (shared * 2 < pieces[i].maxX - pieces[i].minX + 1) continue;
                    // Either it is far smaller, or both answer to the same twin on the other side and
                    // this one sits further from where that twin says the limb is.
                    const bool tiny = pieces[i].count * 3 <= pieces[j].count;
                    const bool wrongDepth = twin[i] >= 0 && twin[i] == twin[j] && pieces[i].count <= pieces[j].count * 3 &&
                                            std::fabs(measures[i].cz - measures[size_t(twin[i])].cz) > std::fabs(measures[j].cz - measures[size_t(twin[i])].cz);
                    if (!tiny && !wrongDepth) continue;
                    for (const auto& [x, z] : pieces[i].members) solid[at(x, y, z)] = 0;
                    pieces[i].members.clear();
                }
            for (const Piece& piece : pieces) {
                if (piece.members.empty()) continue;
                const std::vector<std::pair<int, int>>& members = piece.members;
                int minX = nx, maxX = -1, minZ = nz, maxZ = -1;
                double sumZ = 0;
                for (const auto& [x, z] : members) minX = std::min(minX, x), maxX = std::max(maxX, x), minZ = std::min(minZ, z), maxZ = std::max(maxZ, z), sumZ += z;
                {
                    const double a = (maxX - minX + 1) / 2.0, cx = (minX + maxX) / 2.0;
                    double b = (maxZ - minZ + 1) / 2.0, cz = (minZ + maxZ) / 2.0;
                    const size_t self = size_t(&piece - pieces.data());
                    const bool limb = measures[self].limb; // not the feet, which are long front to back
                    if (limb && b > options.limbRoundness * a) {
                        b = options.limbRoundness * a;
                        cz = std::clamp(sumZ / double(members.size()), minZ + b - .5, maxZ - b + .5);
                    }
                    if (limb && twin[self] >= 0 && !pieces[size_t(twin[self])].members.empty() && measures[size_t(twin[self])].b < measures[self].b * .85) {
                        // The twin is the better known: sit at its depth, as deep as it is.
                        b = std::min(b, std::max(measures[size_t(twin[self])].b, a * .6));
                        cz = std::clamp(measures[size_t(twin[self])].cz, minZ + b - .5, maxZ - b + .5);
                    }
                    // A limb that is clearly bulkier than its twin is the one no drawing saw squarely:
                    // outlines left extra on it. It keeps only what its twin, mirrored, also has.
                    const int twinIndex = limb ? twin[self] : -1;
                    const bool shapedByTwin = twinIndex >= 0 && !pieces[size_t(twinIndex)].members.empty() && piece.count > pieces[size_t(twinIndex)].count * 6 / 5;
                    auto twinHas = [&](int x, int z) {
                        const int mx = int(std::lround(measures[size_t(twinIndex)].cx - (x - measures[self].cx)));
                        for (int dz = -1; dz <= 1; ++dz)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int tx = mx + dx, tz = z + dz;
                                if (tx >= 0 && tz >= 0 && tx < nx && tz < nz && label[size_t(tz) * size_t(nx) + size_t(tx)] == twinIndex + 1) return true;
                            }
                        return false;
                    };
                    for (const auto& [x, z] : members)
                        if (shapedByTwin ? !twinHas(x, z) : std::pow(std::fabs(x - cx) / (a + .25), 2.6) + std::pow(std::fabs(z - cz) / (b + .25), 2.6) > 1) solid[at(x, y, z)] = 0;
                }
            }
        }
    }
    // Prune isolated floating fragments or 1-voxel cantilevered silhouette fins when rounding is enabled.
    if (options.roundLimbs) {
        for (int y = 1; y + 1 < ny; ++y)
            for (int z = 1; z + 1 < nz; ++z)
                for (int x = 1; x + 1 < nx; ++x) {
                    const size_t i = at(x, y, z);
                    if (!solid[i]) continue;
                    const int sx = solid[at(x - 1, y, z)] + solid[at(x + 1, y, z)];
                    const int sy = solid[at(x, y - 1, z)] + solid[at(x, y + 1, z)];
                    const int sz = solid[at(x, y, z - 1)] + solid[at(x, y, z + 1)];
                    if (sx + sy + sz <= 1 || (sx == 0 && sz <= 1) || (sz == 0 && sx <= 1)) solid[i] = 0;
                }
        // Keep only significant 6-connected components (>= 0.5% of the main body volume) so stray
        // silhouette intersections behind weapons or corners never float in mid-air.
        std::vector<int32_t> comp(solid.size(), -1);
        std::vector<size_t> compSizes;
        std::vector<size_t> queue;
        for (size_t start = 0; start < solid.size(); ++start) {
            if (!solid[start] || comp[start] >= 0) continue;
            const int32_t id = int32_t(compSizes.size());
            comp[start] = id;
            queue = {start};
            size_t head = 0;
            while (head < queue.size()) {
                const size_t cur = queue[head++];
                const int x = int(cur % size_t(nx));
                const int z = int((cur / size_t(nx)) % size_t(nz));
                const int y = int(cur / (size_t(nx) * size_t(nz)));
                const int nbr[6][3] = {{x - 1, y, z}, {x + 1, y, z}, {x, y - 1, z}, {x, y + 1, z}, {x, y, z - 1}, {x, y, z + 1}};
                for (const auto& nb : nbr) {
                    if (nb[0] < 0 || nb[1] < 0 || nb[2] < 0 || nb[0] >= nx || nb[1] >= ny || nb[2] >= nz) continue;
                    const size_t ni = at(nb[0], nb[1], nb[2]);
                    if (solid[ni] && comp[ni] < 0) {
                        comp[ni] = id;
                        queue.push_back(ni);
                    }
                }
            }
            compSizes.push_back(queue.size());
        }
        if (compSizes.size() > 1) {
            const size_t largest = *std::max_element(compSizes.begin(), compSizes.end());
            for (size_t i = 0; i < solid.size(); ++i)
                if (solid[i] && compSizes[size_t(comp[i])] * 200 < largest) solid[i] = 0;
        }
    }
    // Light isotropic field pre-filter (preserving crisp silhouettes; volume-preserving Taubin
    // fairing on the extracted mesh removes remaining voxel stair-steps without shrinking forms).
    std::vector<float> field;
    if (guidedBody) {
        field=std::move(guidedOccupancy);
        // Keep the subvoxel isosurface, except where a later prop or plate carve
        // has explicitly removed a voxel that was inside the measured volumes.
        for (size_t i=0;i<solid.size();++i)
            if (!solid[i] && field[i]>.5f) field[i]=0.f;
    } else field.assign(solid.begin(),solid.end());
    solid.clear();
    solid.shrink_to_fit();
    {
        std::vector<float> scratch(field.size());
        const int fieldPasses = options.roundLimbs ? 3 : 2;
        for (int pass = 0; pass < fieldPasses; ++pass)
            for (int axis = 0; axis < 3; ++axis) {
                const size_t stride = axis == 0 ? 1 : axis == 1 ? size_t(nx) * size_t(nz) : size_t(nx);
                const int along = axis == 0 ? nx : axis == 1 ? ny : nz;
                for (int y = 0; y < ny; ++y)
                    for (int z = 0; z < nz; ++z)
                        for (int x = 0; x < nx; ++x) {
                            const int k = axis == 0 ? x : axis == 1 ? y : z;
                            const size_t i = at(x, y, z);
                            scratch[i] = k == 0 || k == along - 1 ? field[i] : (field[i - stride] + 2 * field[i] + field[i + stride]) / 4;
                        }
                field.swap(scratch);
            }
    }
    // Surface: one vertex in every cell the surface passes through, joined across every grid edge it cuts.
    const float iso = .5f;
    std::vector<int32_t> vertexOf(size_t(nx) * size_t(ny) * size_t(nz), -1);
    std::vector<Vec3> positions;
    for (int y = 0; y + 1 < ny; ++y)
        for (int z = 0; z + 1 < nz; ++z)
            for (int x = 0; x + 1 < nx; ++x) {
                float corner[8];
                int inside = 0;
                for (int c = 0; c < 8; ++c) {
                    corner[c] = field[at(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1))];
                    inside += corner[c] > iso;
                }
                if (inside == 0 || inside == 8) continue;
                Vec3 sum{0, 0, 0};
                int crossings = 0;
                for (int a = 0; a < 8; ++a)
                    for (int bit = 0; bit < 3; ++bit) {
                        const int b = a | (1 << bit);
                        if (b == a || (corner[a] > iso) == (corner[b] > iso)) continue;
                        const double t = (iso - corner[a]) / (corner[b] - corner[a]);
                        const Vec3 pa{double(a & 1), double((a >> 1) & 1), double((a >> 2) & 1)}, pb{double(b & 1), double((b >> 1) & 1), double((b >> 2) & 1)};
                        sum = sum + pa + (pb - pa) * t;
                        ++crossings;
                    }
                const Vec3 inCell = sum * (1.0 / crossings);
                vertexOf[at(x, y, z)] = int32_t(positions.size());
                positions.push_back({low.x + (x + inCell.x) * v, low.y + (y + inCell.y) * v, low.z + (z + inCell.z) * v});
            }
    std::vector<uint32_t> triangles;
    // Quads are collected first, then split; a quad's diagonal must not already be an edge or another quad's
    // diagonal (two quads sharing two opposite corners would put four triangles on one edge: a pinhole slit).
    std::vector<std::array<uint32_t, 4>> quads;
    std::vector<uint8_t> quadFlip;
    auto quad = [&](int32_t a, int32_t b, int32_t c, int32_t d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        quads.push_back({uint32_t(a), uint32_t(b), uint32_t(c), uint32_t(d)});
        quadFlip.push_back(flip ? 1 : 0);
    };
    auto splitQuads = [&]() {
        auto key = [](uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); };
        std::unordered_set<uint64_t> taken;
        for (const auto& q : quads)
            for (int k = 0; k < 4; ++k) taken.insert(key(q[size_t(k)], q[size_t((k + 1) % 4)]));
        for (size_t i = 0; i < quads.size(); ++i) {
            const auto [a, b, c, d] = quads[i];
            const bool useAC = !taken.count(key(a, c)) || taken.count(key(b, d));
            taken.insert(useAC ? key(a, c) : key(b, d));
            if (useAC) {
                if (quadFlip[i]) triangles.insert(triangles.end(), {a, c, b, a, d, c});
                else triangles.insert(triangles.end(), {a, b, c, a, c, d});
            } else {
                if (quadFlip[i]) triangles.insert(triangles.end(), {a, d, b, b, d, c});
                else triangles.insert(triangles.end(), {a, b, d, b, c, d});
            }
        }
        quads.clear();
        quadFlip.clear();
    };
    for (int y = 1; y + 1 < ny; ++y)
        for (int z = 1; z + 1 < nz; ++z)
            for (int x = 1; x + 1 < nx; ++x) {
                const bool here = field[at(x, y, z)] > iso;
                if (here != (field[at(x + 1, y, z)] > iso)) quad(vertexOf[at(x, y - 1, z - 1)], vertexOf[at(x, y, z - 1)], vertexOf[at(x, y, z)], vertexOf[at(x, y - 1, z)], !here);
                if (here != (field[at(x, y + 1, z)] > iso)) quad(vertexOf[at(x - 1, y, z - 1)], vertexOf[at(x - 1, y, z)], vertexOf[at(x, y, z)], vertexOf[at(x, y, z - 1)], !here);
                if (here != (field[at(x, y, z + 1)] > iso)) quad(vertexOf[at(x - 1, y - 1, z)], vertexOf[at(x, y - 1, z)], vertexOf[at(x, y, z)], vertexOf[at(x - 1, y, z)], !here);
            }
    splitQuads();
    field.clear();
    vertexOf.clear();
    if (triangles.empty()) throw std::invalid_argument("reference-hull carved nothing: check the views file");

    // Volume-preserving Taubin lambda/mu surface fairing: removes voxel stair-stepping and
    // slice-by-slice horizontal banding while preserving full anatomical & prop volume.
    auto taubinFair = [](std::vector<Vec3>& points, const std::vector<uint32_t>& faces, int iterations) {
        if (points.empty() || faces.size() < 3 || iterations <= 0) return;
        std::vector<std::vector<uint32_t>> adj(points.size());
        for (size_t t = 0; t + 2 < faces.size(); t += 3) {
            const uint32_t a = faces[t], b = faces[t + 1], c = faces[t + 2];
            auto add = [&](uint32_t u, uint32_t w) {
                if (u != w && std::find(adj[u].begin(), adj[u].end(), w) == adj[u].end()) adj[u].push_back(w);
            };
            add(a, b), add(b, a), add(b, c), add(c, b), add(c, a), add(a, c);
        }
        std::vector<Vec3> next(points.size());
        for (int it = 0; it < iterations; ++it)
            for (double factor : {.48, -.505}) {
                for (size_t i = 0; i < points.size(); ++i) {
                    if (adj[i].empty()) {
                        next[i] = points[i];
                        continue;
                    }
                    Vec3 avg{0, 0, 0};
                    for (uint32_t nb : adj[i]) avg = avg + points[nb];
                    avg = avg * (1.0 / double(adj[i].size()));
                    next[i] = points[i] + (avg - points[i]) * factor;
                }
                points.swap(next);
            }
    };
    if (options.roundLimbs) taubinFair(positions, triangles, 7);

    // The surface must face outwards; a wrong winding shows as normals pointing at the middle.
    auto faceOutwards = [](std::vector<Vec3>& points, std::vector<uint32_t>& faces) {
        Vec3 middle{0, 0, 0};
        for (const Vec3& p : points) middle = middle + p * (1.0 / double(points.size()));
        double outward = 0;
        for (size_t t = 0; t + 2 < faces.size(); t += 3) {
            const Vec3 n = cross(points[faces[t + 1]] - points[faces[t]], points[faces[t + 2]] - points[faces[t]]);
            outward += dot(n, points[faces[t]] - middle);
        }
        if (outward < 0)
            for (size_t t = 0; t + 2 < faces.size(); t += 3) std::swap(faces[t + 1], faces[t + 2]);
    };
    faceOutwards(positions, triangles);
    struct Built {
        std::string name;
        std::vector<Vec3> points;
        std::vector<uint32_t> faces;
        bool prop;
    };
    std::vector<Built> built;
    built.push_back({options.name, positions, triangles, false});

    // Each traced prop: its outline blown up into a rounded solid as thick as it is wide, set at
    // the depth a second tracing gives, or else lying on the body behind it.
    if (!propNames.empty()) {
        Mesh bodyMesh;
        bodyMesh.positions = positions, bodyMesh.triangles = triangles;
        ReviewScene bodyScene = reviewSceneFromMesh(bodyMesh, options.name);
        // The outlines the body was carved from included the props, so the body carries a ridge the
        // shape of each one. Under the props a drawing shows, the body is made to carry on as it
        // does on either side of them: the shell under a strapped-on sword is just shell.
        // A secondary trace is measurement evidence. Its projection may cross another
        // side of the body: a sheathed staff on the far shoulder must never cut the
        // near shoulder when viewed in profile. Only the owning/first view can seat it.
        std::map<std::string, size_t> owningView;
        for (const PropMark& mark : marks) owningView.emplace(mark.name, mark.view);
        for (size_t vi = 0; !guidedBody && vi < views.size(); ++vi) {
            const ReviewCamera& camera = views[vi].camera;
            const Stencil& stencil = stencils[vi];
            const int w = camera.width, h = camera.height;
            std::vector<uint8_t> under(size_t(w) * size_t(h), 0);
            bool any = false;
            for (const PropMark& mark : marks)
                if (mark.view == vi && owningView.at(mark.name) == vi)
                    for (size_t i = 0; i < under.size(); ++i)
                        if (mark.mask[i]) under[i] = 1, any = true;
            if (!any) continue;
            for (int pass = 0; pass < 5; ++pass) {
                std::vector<uint8_t> grown = under;
                for (int y = 1; y + 1 < h; ++y)
                    for (int x = 1; x + 1 < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (under[i - 1] || under[i + 1] || under[i - size_t(w)] || under[i + size_t(w)]) grown[i] = 1;
                    }
                under = std::move(grown);
            }
            const ReviewRaster raster = rasterizeReview(bodyScene, camera);
            std::vector<float> target(under.size(), std::numeric_limits<float>::quiet_NaN());
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w;) {
                    if (!under[size_t(y) * size_t(w) + size_t(x)]) {
                        ++x;
                        continue;
                    }
                    int end = x;
                    while (end < w && under[size_t(y) * size_t(w) + size_t(end)]) ++end;
                    const int l = x - 2, r = end + 1;
                    const bool hasL = l >= 0 && raster.covered(l, y), hasR = r < w && raster.covered(r, y);
                    const float dl = hasL ? raster.depth[size_t(y) * size_t(w) + size_t(l)] : 0, dr = hasR ? raster.depth[size_t(y) * size_t(w) + size_t(r)] : 0;
                    if (hasL || hasR)
                        for (int k = x; k < end; ++k) {
                            const float t = float(k - l) / float(std::max(1, r - l));
                            if (hasL && hasR) {
                                // Smoothly bridge the underlying body behind the prop without extruding
                                // an artificial shelf outward if one side catches a foreground bulge.
                                const float interp = dl + (dr - dl) * t;
                                target[size_t(y) * size_t(w) + size_t(k)] = std::fabs(dl - dr) > .06f ? std::min(interp, std::min(dl, dr) + .025f) : interp;
                            } else if (hasL) {
                                target[size_t(y) * size_t(w) + size_t(k)] = dl - .015f * t;
                            } else {
                                target[size_t(y) * size_t(w) + size_t(k)] = dr - .015f * (1.f - t);
                            }
                        }
                    x = end;
                }
            for (int pass = 0; pass < 6; ++pass) {
                std::vector<float> even = target;
                for (int y = 1; y + 1 < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (std::isnan(target[i])) continue;
                        float sum = 2 * target[i], n = 2;
                        for (size_t o : {i - size_t(w), i + size_t(w)})
                            if (!std::isnan(target[o])) sum += target[o], n += 1;
                        even[i] = sum / n;
                    }
                target = std::move(even);
            }
            for (Vec3& p : built[0].points) {
                const int x = int(std::floor(camera.originX + dot(p, stencil.right) * camera.pixelsPerMeter)), y = int(std::floor(camera.originY - p.y * camera.pixelsPerMeter));
                if (x < 0 || y < 0 || x >= w || y >= h) continue;
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (std::isnan(target[i]) || !raster.covered(x, y)) continue;
                const double depth = dot(p, stencil.toward);
                if (depth < double(raster.depth[i]) - .10 || depth <= double(target[i])) continue; // the far side of the body, or already under
                p = p - stencil.toward * (depth - double(target[i]));
            }
            bodyMesh.positions = built[0].points;
            bodyScene = reviewSceneFromMesh(bodyMesh, options.name);
        }
        for (const std::string& name : propNames) {
            const PropMark* first = nullptr;
            const PropMark* second = nullptr;
            for (const PropMark& mark : marks)
                if (mark.name == name) {
                    if (!first) first = &mark;
                    else if (!second && mark.view != first->view) second = &mark;
                }
            const ReviewCamera& camera = views[first->view].camera;
            const Stencil& stencil = stencils[first->view];
            const int w = camera.width, h = camera.height;
            const Vec3 up{0, 1, 0};
            // Distance of each pixel from the prop's edge, and the widest it gets nearby.
            std::vector<float> edge(size_t(w) * size_t(h), 0);
            for (size_t i = 0; i < edge.size(); ++i) edge[i] = first->mask[i] ? 1e6f : 0;
            for (int pass = 0; pass < 2; ++pass)
                for (int yy = 0; yy < h; ++yy)
                    for (int xx = 0; xx < w; ++xx) {
                        const int x = pass ? w - 1 - xx : xx, y = pass ? h - 1 - yy : yy;
                        float& d = edge[size_t(y) * size_t(w) + size_t(x)];
                        if (d == 0) continue;
                        const int dx = pass ? 1 : -1, dy = pass ? 1 : -1;
                        auto near = [&](int ax, int ay, float cost) {
                            const float other = ax < 0 || ay < 0 || ax >= w || ay >= h ? 0 : edge[size_t(ay) * size_t(w) + size_t(ax)];
                            d = std::min(d, other + cost);
                        };
                        near(x + dx, y, 1), near(x, y + dy, 1), near(x + dx, y + dy, 1.414f), near(x - dx, y + dy, 1.414f);
                    }
            std::vector<float> widest = edge;
            for (int pass = 0; pass < 14; ++pass) {
                std::vector<float> next = widest;
                for (int y = 1; y + 1 < h; ++y)
                    for (int x = 1; x + 1 < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (first->mask[i]) next[i] = std::max({widest[i], widest[i - 1], widest[i + 1], widest[i - size_t(w)], widest[i + size_t(w)]});
                    }
                widest = std::move(next);
            }
            // Depth of the prop's middle at each height.
            std::vector<double> middle(size_t(h) + 1, 0), deepest(size_t(h) + 1, 1e30); // deepest: half the thickness a second tracing allows
            std::vector<uint8_t> known(size_t(h) + 1, 0);
            if (second) {
                const ReviewCamera& other = views[second->view].camera;
                const Stencil& otherStencil = stencils[second->view];
                const double cross12 = dot(stencil.toward, otherStencil.right), along12 = dot(stencil.right, otherStencil.right);
                if (std::fabs(cross12) > .2)
                    for (int y = 0; y <= h; ++y) {
                        const double height = (camera.originY - y) / camera.pixelsPerMeter;
                        const int row = int(std::floor(other.originY - height * other.pixelsPerMeter));
                        if (row < 0 || row >= other.height || y >= h) continue;
                        double sum1 = 0, n1 = 0, sum2 = 0, n2 = 0;
                        for (int x = 0; x < w; ++x)
                            if (first->mask[size_t(y) * size_t(w) + size_t(x)]) sum1 += x + .5, n1 += 1;
                        for (int x = 0; x < other.width; ++x)
                            if (second->mask[size_t(row) * size_t(other.width) + size_t(x)]) sum2 += x + .5, n2 += 1;
                        if (n1 == 0 || n2 == 0) continue;
                        const double u1 = (sum1 / n1 - camera.originX) / camera.pixelsPerMeter, u2 = (sum2 / n2 - other.originX) / other.pixelsPerMeter;
                        middle[size_t(y)] = (u2 - u1 * along12) / cross12;
                        known[size_t(y)] = 1;
                        deepest[size_t(y)] = std::max(.004, n2 / other.pixelsPerMeter / 2 * std::fabs(cross12));
                    }
            }
            // Optional measured mount envelope. The two edges of each horizontal
            // band are specified in sheet pixels of a perpendicular evidence view.
            // Thickness and location then come from two directions, independently of the
            // primary silhouette's breadth. This prevents a wide pouch turning spherical.
            const J* profile = nullptr;
            double explicitDepthMm = 0.0;
            if (document.is_object() && document.contains("props")) {
                for (const auto& marked : document.at("props")) {
                    if (marked.at("name") == name) {
                        if (marked.contains("mount_profile") && !profile) profile = &marked.at("mount_profile");
                        if (marked.contains("depth_mm") && explicitDepthMm <= 0.0) explicitDepthMm = marked.at("depth_mm").get<double>();
                    }
                }
            }
            double lateralSlope = 0;
            if (profile) {
                const auto found = std::find_if(views.begin(), views.end(), [&](const ReviewView& v) {
                    return v.camera.name == profile->at("view").get<std::string>();
                });
                if (found == views.end()) throw std::invalid_argument("mount_profile names unknown view for " + name);
                const auto& evidenceCam = found->camera;
                const auto& evidenceStencil = stencils[size_t(found - views.begin())];
                const double across = dot(stencil.toward, evidenceStencil.right);
                const double along = dot(stencil.right, evidenceStencil.right);
                if (std::fabs(across) < .80)
                    throw std::invalid_argument("mount_profile needs a near-orthogonal view for " + name);
                lateralSlope = -along / across;
                const auto bands = profile->at("bands").get<std::vector<std::array<double, 3>>>();
                if (bands.size() < 2) throw std::invalid_argument("mount_profile needs at least two bands for " + name);
                for (size_t i = 0; i < bands.size(); ++i) {
                    if (!std::isfinite(bands[i][0]) || !std::isfinite(bands[i][1]) || !std::isfinite(bands[i][2]) ||
                        (i && bands[i][0] <= bands[i - 1][0]) || std::fabs(bands[i][2] - bands[i][1]) < 1)
                        throw std::invalid_argument("mount_profile needs finite ascending rows with distinct edges for " + name);
                }
                for (int y = 0; y <= h; ++y) {
                    const double metreY = (camera.originY - y) / camera.pixelsPerMeter;
                    const double sheetY = evidenceCam.originY - metreY * evidenceCam.pixelsPerMeter + found->cropY;
                    const auto upper = std::upper_bound(bands.begin(), bands.end(), sheetY,
                        [](double q, const std::array<double, 3>& sample) { return q < sample[0]; });
                    const size_t j = std::clamp<size_t>(size_t(upper - bands.begin()), 1, bands.size() - 1);
                    const double t = std::clamp((sheetY - bands[j - 1][0]) / (bands[j][0] - bands[j - 1][0]), 0.0, 1.0);
                    double limits[2];
                    for (int k = 0; k < 2; ++k) {
                        const double q = bands[j - 1][k + 1] + t * (bands[j][k + 1] - bands[j - 1][k + 1]);
                        limits[k] = (q - found->cropX - evidenceCam.originX) / (evidenceCam.pixelsPerMeter * across);
                    }
                    middle[size_t(y)] = .5 * (limits[0] + limits[1]);
                    deepest[size_t(y)] = .5 * std::fabs(limits[0] - limits[1]);
                    known[size_t(y)] = 1;
                }
            }
            bool any = std::find(known.begin(), known.end(), 1) != known.end();
            if (!any) {
                // No second tracing: the prop lies on the body behind it.
                const ReviewRaster behind = rasterizeReview(bodyScene, camera);
                const double halfExplicitM = explicitDepthMm > 0.0 ? std::max(0.002, 0.5 * explicitDepthMm * 0.001) : 0.0;
                if (halfExplicitM > 0.0) std::fill(deepest.begin(), deepest.end(), halfExplicitM);
                for (int y = 0; y < h; ++y) {
                    double far = -1e30, thick = 0;
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (!first->mask[i]) continue;
                        thick = std::max(thick, double(widest[i]));
                        if (behind.covered(x, y)) far = std::max(far, double(behind.depth[i]));
                    }
                    if (far > -1e29) {
                        middle[size_t(y)] = halfExplicitM > 0.0 ? (far + halfExplicitM - 0.002) : (far + thick / camera.pixelsPerMeter + .003);
                        known[size_t(y)] = 1;
                    }
                }
                any = std::find(known.begin(), known.end(), 1) != known.end();
                if (!any) {
                    // Lateral hip/arm parting channel fallback: if a side-mounted prop sits a few pixels outboard of the parted
                    // `body` silhouette, anchor its depth to the nearest horizontal body side-wall on the same row!
                    const int cxIn = int(std::lround(camera.originX));
                    for (int y = 0; y < h; ++y) {
                        int xPropMid = -1, cnt = 0;
                        double sumX = 0.0, thick = 0.0;
                        for (int x = 0; x < w; ++x) {
                            const size_t i = size_t(y) * size_t(w) + size_t(x);
                            if (!first->mask[i]) continue;
                            sumX += x; ++cnt;
                            thick = std::max(thick, double(widest[i]));
                        }
                        if (cnt == 0) continue;
                        xPropMid = int(std::lround(sumX / cnt));
                        const int dirIn = (cxIn >= xPropMid) ? 1 : -1;
                        for (int step = 1; step <= 48; ++step) {
                            const int sx = xPropMid + dirIn * step;
                            if (sx < 0 || sx >= w) break;
                            if (behind.covered(sx, y)) {
                                const double far = double(behind.depth[size_t(y) * size_t(w) + size_t(sx)]);
                                middle[size_t(y)] = halfExplicitM > 0.0 ? (far + halfExplicitM - 0.002) : (far + thick / camera.pixelsPerMeter + .003);
                                known[size_t(y)] = 1;
                                break;
                            }
                        }
                    }
                    any = std::find(known.begin(), known.end(), 1) != known.end();
                }
            }
            if (!any) throw std::invalid_argument("reference-hull: could not place prop " + name + " in depth; trace it in a second view");
            for (int pass = 0; pass < 2; ++pass) // carry known depths to the rows without one
                for (int i = 1; i <= h; ++i) {
                    const int y = pass ? h - i : i, from = pass ? y + 1 : y - 1;
                    if (!known[size_t(y)] && known[size_t(from)]) middle[size_t(y)] = middle[size_t(from)], known[size_t(y)] = 1;
                }
            for (int pass = 0; pass < 6; ++pass) {
                std::vector<double> even = middle;
                for (int y = 1; y < h; ++y) even[size_t(y)] = (middle[size_t(y - 1)] + 2 * middle[size_t(y)] + middle[size_t(y + 1)]) / 4;
                middle = std::move(even);
            }
            auto inside = [&](int x, int y) { return x >= 0 && y >= 0 && x < w && y < h && first->mask[size_t(y) * size_t(w) + size_t(x)]; };
            auto thickness = [&](int x, int y) { // at a pixel corner, in metres; nothing at the rim
                double sum = 0;
                for (int dy = -1; dy <= 0; ++dy)
                    for (int dx = -1; dx <= 0; ++dx) {
                        if (!inside(x + dx, y + dy)) return 0.0;
                        const size_t i = size_t(y + dy) * size_t(w) + size_t(x + dx);
                        const double d = edge[i], r = std::max(double(widest[i]), d);
                        if (profile || explicitDepthMm > 0.0) {
                            const double fraction = std::clamp(d / std::max(1.0, r), 0.0, 1.0);
                            sum += deepest[size_t(std::clamp(y, 0, h))] * camera.pixelsPerMeter *
                                   std::sqrt(std::max(0.0, 1 - std::pow(1 - fraction, 4.0)));
                        } else sum += std::sqrt(std::max(0.0, d * (2 * r - d)));
                    }
                return std::min(sum / 4 / camera.pixelsPerMeter, deepest[size_t(std::clamp(y, 0, h))]);
            };
            // The drawing it was traced on sees the prop, so nothing of the body is in front of it
            // there. It is strapped on, not sunk in: it is moved out until it clears what is under
            // it, by an amount that changes evenly along its length so a straight thing stays straight.
            if (second && !profile) {
                const ReviewRaster behind = rasterizeReview(bodyScene, camera);
                std::vector<double> need(size_t(h), 0);
                std::vector<int> rows;
                for (int y = 0; y < h; ++y) {
                    double far = -1e30, thick = 0;
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        if (!first->mask[i]) continue;
                        thick = std::max(thick, std::min(double(widest[i]) / camera.pixelsPerMeter, deepest[size_t(y)]));
                        if (behind.covered(x, y)) far = std::max(far, double(behind.depth[i]));
                    }
                    if (thick <= 0) continue;
                    rows.push_back(y);
                    if (far > -1e29) need[size_t(y)] = std::max(0.0, far + thick + .006 - middle[size_t(y)]);
                }
                double bestA = 0, bestB = 0, bestCost = 1e30, most = 0;
                auto consider = [&](double a, double b) { // push = a + b * row
                    double cost = 0;
                    for (int y : rows) {
                        const double amount = a + b * y;
                        if (amount < need[size_t(y)] - 1e-9) return;
                        cost += amount;
                    }
                    if (cost < bestCost) bestCost = cost, bestA = a, bestB = b;
                };
                for (int y : rows) most = std::max(most, need[size_t(y)]);
                consider(most, 0);
                for (size_t a = 0; a < rows.size(); a += 2)
                    for (size_t b = a + 2; b < rows.size(); b += 2) {
                        const double slope = (need[size_t(rows[b])] - need[size_t(rows[a])]) / (rows[b] - rows[a]);
                        consider(need[size_t(rows[a])] - slope * rows[a], slope);
                    }
                // It stands off a little; it does not hover. Past that, what is under it gives way.
                const double cap = .025;
                double largest = 0;
                for (int y : rows) largest = std::max(largest, bestA + bestB * y);
                const double scale = largest > cap ? cap / largest : 1;
                if (most > 0)
                    for (int y = 0; y <= h; ++y) middle[size_t(y)] += std::max(0.0, (bestA + bestB * y) * scale);
            }
            if (!guidedBody && second && !profile) {
                bool moved = false;
                for (Vec3& p : built[0].points) {
                    const int x = int(std::floor(camera.originX + dot(p, stencil.right) * camera.pixelsPerMeter)), y = int(std::floor(camera.originY - p.y * camera.pixelsPerMeter));
                    bool under = false;
                    for (int dy = -3; dy <= 3 && !under; ++dy)
                        for (int dx = -3; dx <= 3 && !under; ++dx) under = inside(x + dx, y + dy);
                    if (!under) continue;
                    const double limit = middle[size_t(std::clamp(y, 0, h))] - (inside(x, y) ? std::max(thickness(x, y), thickness(x + 1, y + 1)) : 0.0) - .006;
                    const double depth = dot(p, stencil.toward);
                    if (depth > limit && depth < limit + .15) p = p - stencil.toward * (depth - limit), moved = true;
                }
                if (moved) {
                    bodyMesh.positions = built[0].points;
                    bodyScene = reviewSceneFromMesh(bodyMesh, options.name);
                }
            }
            Built part{name, {}, {}, true};
            std::vector<int> front(size_t(w + 1) * size_t(h + 1), -1), back(front.size(), -1);
            auto corner = [&](int x, int y, bool isFront) {
                const size_t slot = size_t(y) * size_t(w + 1) + size_t(x);
                const double t = thickness(x, y);
                if (!isFront && t < 1e-7) isFront = true; // at the rim the two faces share a point
                int& index = (isFront ? front : back)[slot];
                if (index < 0) {
                    index = int(part.points.size());
                    part.points.push_back(stencil.right * ((x - camera.originX) / camera.pixelsPerMeter) + up * ((camera.originY - y) / camera.pixelsPerMeter) +
                                          stencil.toward * (middle[size_t(y)] + lateralSlope * (x - camera.originX) / camera.pixelsPerMeter + (isFront ? t : -t)));
                }
                return uint32_t(index);
            };
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    if (!inside(x, y)) continue;
                    const uint32_t a = corner(x, y, true), b = corner(x + 1, y, true), c = corner(x + 1, y + 1, true), d = corner(x, y + 1, true);
                    part.faces.insert(part.faces.end(), {a, d, c, a, c, b});
                    const uint32_t e = corner(x, y, false), f = corner(x + 1, y, false), g = corner(x + 1, y + 1, false), k = corner(x, y + 1, false);
                    part.faces.insert(part.faces.end(), {e, g, k, e, f, g});
                }
            if (part.faces.empty()) continue;
            taubinFair(part.points, part.faces, 5);
            faceOutwards(part.points, part.faces);
            built.push_back(std::move(part));
        }
    }

    if (document.is_object() && document.contains("attachment_bands")) {
        for (const auto& band : document.at("attachment_bands")) {
            attachments::add(built, band);
            faceOutwards(built.back().points,built.back().faces);
        }
    }
    // One scene of everything, so a prop hides the body behind it when colours are taken.
    Mesh mesh;
    std::vector<size_t> firstPoint;
    for (const Built& part : built) {
        firstPoint.push_back(mesh.positions.size());
        for (uint32_t index : part.faces) mesh.triangles.push_back(uint32_t(index + mesh.positions.size()));
        mesh.positions.insert(mesh.positions.end(), part.points.begin(), part.points.end());
    }
    firstPoint.push_back(mesh.positions.size());
    const ReviewScene scene = reviewSceneFromMesh(mesh, options.name);
    const std::vector<Vec3>& all = mesh.positions;
    const LimbMirror mirrored(scene);

    // A drawing's pixels inside a prop say nothing about any other part.
    std::vector<std::string> ownerNames;
    const auto owners = reviewPropOwners(document, views, &scene, ownerNames);
    std::vector<int16_t> partOf(all.size(), int16_t(-1));
    for (size_t b = 0; b < built.size(); ++b) {
        const auto found = std::find(ownerNames.begin(), ownerNames.end(), built[b].name);
        if (found != ownerNames.end())
            for (size_t p = firstPoint[b]; p < firstPoint[b + 1]; ++p) partOf[p] = int16_t(found - ownerNames.begin());
    }
    // Colour: each point takes the drawing that faces it most squarely, and can see it.
    std::vector<std::array<float, 3>> colour(all.size(), {0, 0, 0});
    std::vector<float> weight(all.size(), 0);
    std::vector<size_t> fromView(views.size(), 0);
    J outline = J::array();
    for (size_t i = 0; i < views.size(); ++i) {
        const ReviewCamera& camera = views[i].camera;
        const ReviewRaster raster = rasterizeReview(scene, camera);
        const std::vector<float> nearby = reviewNearestNearby(raster, camera.width, camera.height, 7, &owners[i]);
        const Stencil& stencil = stencils[i];
        const std::vector<uint8_t> figure = reviewDrawnFigure(views[i].rgba, camera.width, camera.height);
        size_t both = 0, either = 0;
        for (size_t k = 0; k < raster.tri.size(); ++k) {
            const bool model = raster.tri[k] != 0xffffffffu, drawn = figure[k];
            both += model && drawn, either += model || drawn;
        }
        outline.push_back({{"view", camera.name}, {"outline_match", round3(either ? double(both) / double(either) : 0)}});
        for (int mirror = 0; mirror < 2; ++mirror)
            for (size_t p = 0; p < all.size(); ++p) {
                if (mirror && weight[p] > .02f) continue; // a mirror image only fills what no drawing saw
                Vec3 at = all[p], normal = scene.normals[p];
                if (mirror) at = mirrored(at), normal.x = -normal.x;
                const double facing = dot(normal, stencil.toward);
                if (facing < .2) continue;
                const double fx = stencil.originX + dot(at, stencil.right) * stencil.scale, fy = stencil.originY - at.y * stencil.scale;
                const int x = int(std::floor(fx)), y = int(std::floor(fy));
                if (x < 1 || y < 1 || x >= camera.width - 1 || y >= camera.height - 1) continue;
                const size_t k = size_t(y) * size_t(camera.width) + size_t(x);
                if (!figure[k] || raster.tri[k] == 0xffffffffu || dot(at, stencil.toward) < double(raster.depth[k]) - (mirror ? .03 : .012)) continue;
                if (dot(at, stencil.toward) < double(nearby[k]) - .05) continue; // beside the edge of something in front
                if (owners[i][k] >= 0 && owners[i][k] != partOf[p]) continue;

                if (mirror && partOf[p] >= 0) continue; // a prop is on one side; its mirror image is something else
                // Keep off the very rim of the figure, where the page colour bleeds in.
                if (!figure[k - 1] || !figure[k + 1] || !figure[k - size_t(camera.width)] || !figure[k + size_t(camera.width)]) continue;
                const float w = float(std::pow(facing, 4)) * (mirror ? .05f : 1.f);
                const uint8_t* texel = &views[i].rgba[k * 4];
                for (int c = 0; c < 3; ++c) colour[p][size_t(c)] += w * float(srgbToLinear(texel[c] / 255.0));
                if (weight[p] == 0 && !mirror) ++fromView[i];
                weight[p] += w;
            }
    }
    // What no drawing shows takes the colour next to it on the surface.
    size_t unseen = 0;
    {
        std::vector<std::vector<uint32_t>> next(all.size());
        for (size_t t = 0; t + 2 < mesh.triangles.size(); t += 3)
            for (int k = 0; k < 3; ++k) next[mesh.triangles[t + size_t(k)]].push_back(mesh.triangles[t + size_t((k + 1) % 3)]);
        std::vector<uint8_t> known(all.size(), 0);
        for (size_t p = 0; p < all.size(); ++p) {
            if (weight[p] > 0) {
                for (float& c : colour[p]) c /= weight[p];
                known[p] = 1;
            } else
                ++unseen;
        }
        for (int round = 0; round < 300; ++round) {
            std::vector<std::pair<uint32_t, std::array<float, 3>>> found;
            for (uint32_t p = 0; p < all.size(); ++p) {
                if (known[p]) continue;
                std::array<float, 3> sum{0, 0, 0};
                float n = 0;
                for (uint32_t q : next[p])
                    if (known[q]) {
                        for (int c = 0; c < 3; ++c) sum[size_t(c)] += colour[q][size_t(c)];
                        n += 1;
                    }
                if (n > 0) found.push_back({p, {sum[0] / n, sum[1] / n, sum[2] / n}});
            }
            if (found.empty()) break;
            for (const auto& [p, value] : found) colour[p] = value, known[p] = 1;
        }
    }

    // Write the model: the body and each prop as its own part, coloured at their points.
    std::vector<uint8_t> bin;
    J bufferViews = J::array(), accessors = J::array(), meshes = J::array(), nodes = J::array(), materials = J::array(), sceneNodes = J::array();
    auto add = [&](const void* data, size_t bytes, int target, int componentType, const char* type, size_t n) {
        while (bin.size() % 4) bin.push_back(0);
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", bytes}, {"target", target}});
        const auto* raw = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), raw, raw + bytes);
        accessors.push_back({{"bufferView", bufferViews.size() - 1}, {"componentType", componentType}, {"count", n}, {"type", type}});
        return accessors.size() - 1;
    };
    Vec3 least{1e30, 1e30, 1e30}, most{-1e30, -1e30, -1e30};
    size_t triangleTotal = 0;
    for (size_t b = 0; b < built.size(); ++b) {
        const Built& part = built[b];
        std::vector<float> positionData, normalData, colourData;
        Vec3 partLeast{1e30, 1e30, 1e30}, partMost{-1e30, -1e30, -1e30};
        for (size_t i = 0; i < part.points.size(); ++i) {
            const size_t p = firstPoint[b] + i;
            positionData.insert(positionData.end(), {float(all[p].x), float(all[p].y), float(all[p].z)});
            normalData.insert(normalData.end(), {float(scene.normals[p].x), float(scene.normals[p].y), float(scene.normals[p].z)});
            colourData.insert(colourData.end(), {colour[p][0], colour[p][1], colour[p][2]});
            partLeast = {std::min(partLeast.x, double(float(all[p].x))), std::min(partLeast.y, double(float(all[p].y))), std::min(partLeast.z, double(float(all[p].z)))};
            partMost = {std::max(partMost.x, double(float(all[p].x))), std::max(partMost.y, double(float(all[p].y))), std::max(partMost.z, double(float(all[p].z)))};
        }
        least = {std::min(least.x, partLeast.x), std::min(least.y, partLeast.y), std::min(least.z, partLeast.z)};
        most = {std::max(most.x, partMost.x), std::max(most.y, partMost.y), std::max(most.z, partMost.z)};
        const size_t positionAccessor = add(positionData.data(), positionData.size() * 4, 34962, 5126, "VEC3", part.points.size());
        accessors[positionAccessor]["min"] = {partLeast.x, partLeast.y, partLeast.z};
        accessors[positionAccessor]["max"] = {partMost.x, partMost.y, partMost.z};
        const size_t normalAccessor = add(normalData.data(), normalData.size() * 4, 34962, 5126, "VEC3", part.points.size());
        const size_t colourAccessor = add(colourData.data(), colourData.size() * 4, 34962, 5126, "VEC3", part.points.size());
        const size_t indexAccessor = add(part.faces.data(), part.faces.size() * 4, 34963, 5125, "SCALAR", part.faces.size());
        triangleTotal += part.faces.size() / 3;
        materials.push_back({{"name", part.name + " colour from the drawings"}, {"pbrMetallicRoughness", {{"metallicFactor", 0.0}, {"roughnessFactor", .9}}}});
        meshes.push_back({{"name", part.name},
                          {"primitives", J::array({{{"attributes", {{"POSITION", positionAccessor}, {"NORMAL", normalAccessor}, {"COLOR_0", colourAccessor}}},
                                                    {"indices", indexAccessor}, {"material", materials.size() - 1}}})}});
        J node = {{"name", part.name}, {"mesh", meshes.size() - 1}};
        if (part.prop) node["extras"] = {{"forge_kind", "prop"}, {"authored_from", "reference-hull, traced outline"}};
        nodes.push_back(node);
        sceneNodes.push_back(nodes.size() - 1);
    }
    while (bin.size() % 4) bin.push_back(0);
    const J json = {{"asset", {{"version", "2.0"}, {"generator", "forge-ultimate reference-hull"}}}, {"scene", 0}, {"scenes", J::array({{{"nodes", sceneNodes}}})},
                    {"nodes", nodes}, {"materials", materials}, {"meshes", meshes}, {"accessors", accessors}, {"bufferViews", bufferViews},
                    {"buffers", J::array({{{"byteLength", bin.size()}}})}};
    std::string text = json.dump();
    while (text.size() % 4) text.push_back(' ');
    {
        std::ofstream out(outputPath, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write " + outputPath);
        auto u32 = [&](uint32_t value) { out.write(reinterpret_cast<const char*>(&value), 4); };
        u32(0x46546C67), u32(2), u32(uint32_t(28 + text.size() + bin.size()));
        u32(uint32_t(text.size())), u32(0x4E4F534A);
        out.write(text.data(), std::streamsize(text.size()));
        u32(uint32_t(bin.size())), u32(0x004E4942);
        out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    }
    J coloured = J::array(), partNames = J::array();
    for (size_t i = 0; i < views.size(); ++i) coloured.push_back({{"view", views[i].camera.name}, {"share_of_points", round3(double(fromView[i]) / double(all.size()))}});
    for (const Built& part : built) partNames.push_back(part.name);
    J report = {{"schema", "forge.reference-hull/2"}, {"ok", true}, {"output", outputPath}, {"parts", partNames}, {"voxel_mm", options.voxelMm},
            {"triangles", triangleTotal}, {"points", all.size()}, {"height_m", round3(most.y - least.y)},
            {"outline", outline}, {"parted_along_lines", partings}, {"first_coloured_by", coloured}, {"points_no_drawing_shows", round3(double(unseen) / double(all.size()))},
            {"reading", "A closed body that fits inside every drawn outline, rounded limb by limb, with each traced prop as a part of its own, all coloured at their "
                        "points from the drawings. The body has no separate cloth layers and no detail finer than the outline. Depth that no outline shows "
                        "(how far an arm stands off the body, the hollow of a back) is a guess, and a side no drawing shows is coloured from the mirror image of the other. "
                        "Next: reference-agreement to grade it, reference-emboss for surface detail, reference-critique and reference-panel for what is missing."}};
    if (guidedBody) {
        report["body_sections"] = {{"parts", bodyVolumes.parts.size()}, {"front_view", bodyVolumes.front->camera.name},
                                   {"profile_view", bodyVolumes.profile->camera.name}};
        report["reading"] = "The body follows the named cross sections in the front and profile drawings. Each outlined prop is its own mesh. "
                            "Sections behind an occluder depend on the author's depth estimates. The outline scores measure agreement with each drawing.";
    }
    if (options.roundLimbs) {
        report["shelf_diagnostic"] = computeTorsoShelfDiagnostic(outputPath, options.name);
    }
    return report;
}

nlohmann::json paintFromReference(const std::string& inputPath, const nlohmann::json& document, const std::string& base, const std::string& outputPath,
                                  const PaintOptions& options) {
    if (options.size < 64 || options.size > 8192) throw std::invalid_argument("reference-paint: --size must be between 64 and 8192");
    glbedit::Editor editor(inputPath);
    J& json = editor.json;
    const std::vector<ReviewView> views = loadReviewViews(document, base, true);
    const ReviewScene scene = loadReviewScene(inputPath);
    struct Seen {
        ReviewRaster raster;
        std::vector<float> nearby;
        std::vector<uint8_t> figure;
        std::vector<float> edgeFeather; // 0 at silhouette/page-halo rim -> 1 safely inside figure
        std::vector<float> occlFeather; // 0 behind foreground depth cliffs (arm/hand/pouch/nunchuck) -> 1 safely clear
        std::vector<uint8_t> farPropMask; // 1 on lateral views inside traced props belonging to the opposite hemisphere
        double farPropMinX{1e30}, farPropMaxX{-1e30}; // world X span of far-hemisphere props so mirrored lateral views never paint them onto adjacent shell rims!
        std::vector<float> hrRgb;       // super-resolved perceptual sRGB [0..1], interleaved RGB (hrW * hrH * 3)
        std::vector<float> hrLow;       // low-frequency perceptual sRGB base for multiband multi-view blending
        std::vector<float> relief;      // fine shading relief on super-resolved plate (hrW * hrH) for bump normal map
        int hrW{0}, hrH{0}, hrScale{1};
        Vec3 right, toward;
        float pxScale{1.f};
        bool isCardinal{true};
        bool isLateral{false};
    };
    auto gaussBlurRGB = [](const std::vector<float>& src, std::vector<float>& dst, int w, int h, float sigma) {
        const int rad = std::max(1, int(std::ceil(3.0f * sigma)));
        std::vector<float> ker(size_t(rad * 2 + 1), 0.f);
        double ksum = 0.0;
        const double inv2s2 = 1.0 / (2.0 * double(sigma) * double(sigma));
        for (int d = -rad; d <= rad; ++d) {
            const double v = std::exp(-double(d * d) * inv2s2);
            ker[size_t(d + rad)] = float(v);
            ksum += v;
        }
        for (float& kv : ker) kv = float(kv / ksum);
        std::vector<float> tmp(size_t(w) * size_t(h) * 3, 0.f);
        dst.assign(size_t(w) * size_t(h) * 3, 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const size_t row = Y * size_t(w);
            for (int x = 0; x < w; ++x) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f;
                for (int d = -rad; d <= rad; ++d) {
                    const int xx = std::clamp(x + d, 0, w - 1);
                    const float kv = ker[size_t(d + rad)];
                    const float* p = &src[(row + size_t(xx)) * 3];
                    a0 += kv * p[0], a1 += kv * p[1], a2 += kv * p[2];
                }
                float* o = &tmp[(row + size_t(x)) * 3];
                o[0] = a0, o[1] = a1, o[2] = a2;
            }
        });
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            const size_t row = Y * size_t(w);
            for (int x = 0; x < w; ++x) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f;
                for (int d = -rad; d <= rad; ++d) {
                    const int yy = std::clamp(y + d, 0, h - 1);
                    const float kv = ker[size_t(d + rad)];
                    const float* p = &tmp[(size_t(yy) * size_t(w) + size_t(x)) * 3];
                    a0 += kv * p[0], a1 += kv * p[1], a2 += kv * p[2];
                }
                float* o = &dst[(row + size_t(x)) * 3];
                o[0] = a0, o[1] = a1, o[2] = a2;
            }
        });
    };
    auto gaussBlur1 = [](const std::vector<float>& src, std::vector<float>& dst, int w, int h, float sigma) {
        const int rad = std::max(1, int(std::ceil(3.0f * sigma)));
        std::vector<float> ker(size_t(rad * 2 + 1), 0.f);
        double ksum = 0.0;
        const double inv2s2 = 1.0 / (2.0 * double(sigma) * double(sigma));
        for (int d = -rad; d <= rad; ++d) {
            const double v = std::exp(-double(d * d) * inv2s2);
            ker[size_t(d + rad)] = float(v);
            ksum += v;
        }
        for (float& kv : ker) kv = float(kv / ksum);
        std::vector<float> tmp(size_t(w) * size_t(h), 0.f);
        dst.assign(size_t(w) * size_t(h), 0.f);
        parallelFor(size_t(h), [&](size_t Y) {
            const size_t row = Y * size_t(w);
            for (int x = 0; x < w; ++x) {
                float acc = 0.f;
                for (int d = -rad; d <= rad; ++d) acc += ker[size_t(d + rad)] * src[row + size_t(std::clamp(x + d, 0, w - 1))];
                tmp[row + size_t(x)] = acc;
            }
        });
        parallelFor(size_t(h), [&](size_t Y) {
            const int y = int(Y);
            const size_t row = Y * size_t(w);
            for (int x = 0; x < w; ++x) {
                float acc = 0.f;
                for (int d = -rad; d <= rad; ++d) acc += ker[size_t(d + rad)] * tmp[size_t(std::clamp(y + d, 0, h - 1)) * size_t(w) + size_t(x)];
                dst[row + size_t(x)] = acc;
            }
        });
    };
    double sceneYMin = 1e30, sceneYMax = -1e30;
    for (const Vec3& p : scene.positions) sceneYMin = std::min(sceneYMin, p.y), sceneYMax = std::max(sceneYMax, p.y);
    const double sceneH = std::max(0.25, sceneYMax - sceneYMin);
    std::vector<Seen> seen;
    for (const ReviewView& view : views) {
        Seen s;
        s.raster = rasterizeReview(scene, view.camera);
        s.figure = reviewDrawnFigure(view.rgba, view.camera.width, view.camera.height);
        const int cw = view.camera.width, ch = view.camera.height;
        const size_t nPx = size_t(cw) * size_t(ch);
        s.pxScale = std::clamp(float(view.camera.pixelsPerMeter / 470.0), 0.25f, 2.0f);
        s.toward = normalized(view.camera.towardCamera);
        s.right = normalized(cross(view.camera.up, s.toward));
        s.isLateral = std::abs(s.toward.x) >= 0.90;
        s.isCardinal = std::abs(s.toward.z) >= 0.90 || s.isLateral || std::abs(s.toward.y) >= 0.90;

        // Strip anti-aliased page-background halo pixels within 2 px of `!figure` so light-grey drawing
        // background can never project onto grazing silhouettes or diffuse into occluded crevices.
        {
            std::array<std::vector<uint8_t>, 3> border;
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x)
                    if (x < 2 || y < 2 || x >= cw - 2 || y >= ch - 2) {
                        const size_t k = (size_t(y) * size_t(cw) + size_t(x)) * 4;
                        if (view.rgba[k + 3] >= 128)
                            for (int c = 0; c < 3; ++c) border[size_t(c)].push_back(view.rgba[k + size_t(c)]);
                    }
            if (!border[0].empty()) {
                int bgRgb[3] = {216, 216, 216};
                for (int c = 0; c < 3; ++c) {
                    auto& bv = border[size_t(c)];
                    std::nth_element(bv.begin(), bv.begin() + std::ptrdiff_t(bv.size() / 2), bv.end());
                    bgRgb[c] = int(bv[bv.size() / 2]);
                }
                const int haloR = std::max(1, int(std::lround(2.0f * s.pxScale)));
                std::vector<uint8_t> cleanFig = s.figure;
                for (int y = 0; y < ch; ++y)
                    for (int x = 0; x < cw; ++x) {
                        const size_t k = size_t(y) * size_t(cw) + size_t(x);
                        if (!s.figure[k]) continue;
                        const uint8_t* p = &view.rgba[k * 4];
                        const int bgDiff = std::max({std::abs(int(p[0]) - bgRgb[0]), std::abs(int(p[1]) - bgRgb[1]), std::abs(int(p[2]) - bgRgb[2])});
                        if (bgDiff >= 48) continue;
                        bool nearBg = false;
                        for (int dy = -haloR; dy <= haloR && !nearBg; ++dy) {
                            const int yy = y + dy;
                            if (yy < 0 || yy >= ch) { nearBg = true; break; }
                            for (int dx = -haloR; dx <= haloR; ++dx) {
                                const int xx = x + dx;
                                if (xx < 0 || xx >= cw || !s.figure[size_t(yy) * size_t(cw) + size_t(xx)]) { nearBg = true; break; }
                            }
                        }
                        if (nearBg) cleanFig[k] = 0;
                    }
                s.figure.swap(cleanFig);
            }
        }

        const float edgeGuard = 1.3f * s.pxScale, edgeRamp = 3.2f * s.pxScale;
        const float edgeMax = edgeGuard + edgeRamp + 1.f;
        s.edgeFeather.assign(nPx, 0.f);
        for (size_t k = 0; k < nPx; ++k) s.edgeFeather[k] = s.figure[k] ? edgeMax : 0.f;
        for (int pass = 0; pass < 2; ++pass)
            for (int yy = 0; yy < ch; ++yy)
                for (int xx = 0; xx < cw; ++xx) {
                    const int x = pass ? cw - 1 - xx : xx, y = pass ? ch - 1 - yy : yy, step = pass ? 1 : -1;
                    float& d = s.edgeFeather[size_t(y) * size_t(cw) + size_t(x)];
                    if (d <= 0.f) continue;
                    auto check = [&](int ax, int ay, float c) {
                        const float o = (ax < 0 || ay < 0 || ax >= cw || ay >= ch) ? 0.f : s.edgeFeather[size_t(ay) * size_t(cw) + size_t(ax)];
                        d = std::min(d, o + c);
                    };
                    check(x + step, y, 1.f), check(x, y + step, 1.f), check(x + step, y + step, 1.414f), check(x - step, y + step, 1.414f);
                }
        // Cel-outline silhouette rim guard: dark ink outlines (1..3.8 px inside `!figure`) would otherwise stretch
        // sideways across grazing inner legs, inner arms, and finger flanks. Detect dark outline pixels strictly
        // on the outer silhouette (`d <= 3.8 px`) that are much darker than the interior skin/cloth behind them,
        // zero them, and run a short 2.2-px feather ramp so inner thighs/arms stay silky clean while hair/eyes/lace stay sharp!
        std::vector<uint8_t> inkRim(nPx, 0);
        {
            const float inkBand = 3.8f * s.pxScale;
            const int probeR = std::max(3, int(std::lround(5.0f * s.pxScale)));
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x) {
                    const size_t k = size_t(y) * size_t(cw) + size_t(x);
                    const float d0 = s.edgeFeather[k];
                    if (d0 <= 0.f || d0 > inkBand) continue;
                    const uint8_t* p = &view.rgba[k * 4];
                    const float lum = (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) / 255.f;
                    if (lum > 0.42f) continue;
                    float maxD = d0;
                    float fillLum = lum;
                    for (int dy = -probeR; dy <= probeR; dy += 2) {
                        const int yy = y + dy;
                        if (yy < 0 || yy >= ch) continue;
                        for (int dx = -probeR; dx <= probeR; dx += 2) {
                            const int xx = x + dx;
                            if (xx < 0 || xx >= cw) continue;
                            const size_t nk = size_t(yy) * size_t(cw) + size_t(xx);
                            const float nd = s.edgeFeather[nk];
                            if (nd > maxD + 1.5f * s.pxScale) {
                                maxD = nd;
                                const uint8_t* np = &view.rgba[nk * 4];
                                fillLum = (0.2126f * np[0] + 0.7152f * np[1] + 0.0722f * np[2]) / 255.f;
                            }
                        }
                    }
                    if (fillLum - lum >= 0.14f) inkRim[k] = 1;
                }
        }
        bool anyInk = false;
        for (size_t k = 0; k < nPx; ++k)
            if (inkRim[k]) {
                s.edgeFeather[k] = 0.f;
                anyInk = true;
            }
        if (anyInk) {
            for (int pass = 0; pass < 2; ++pass)
                for (int yy = 0; yy < ch; ++yy)
                    for (int xx = 0; xx < cw; ++xx) {
                        const int x = pass ? cw - 1 - xx : xx, y = pass ? ch - 1 - yy : yy, step = pass ? 1 : -1;
                        float& d = s.edgeFeather[size_t(y) * size_t(cw) + size_t(x)];
                        if (d <= 0.f) continue;
                        auto check = [&](int ax, int ay, float c) {
                            const float o = (ax < 0 || ay < 0 || ax >= cw || ay >= ch) ? 0.f : s.edgeFeather[size_t(ay) * size_t(cw) + size_t(ax)];
                            d = std::min(d, o + c);
                        };
                        check(x + step, y, 1.f), check(x, y + step, 1.f), check(x + step, y + step, 1.414f), check(x - step, y + step, 1.414f);
                    }
        }
        const float finalGuard = anyInk ? 0.4f * s.pxScale : edgeGuard;
        const float finalRamp  = anyInk ? 2.4f * s.pxScale : edgeRamp;
        for (float& d : s.edgeFeather) {
            const float t = std::clamp((d - finalGuard) / std::max(0.5f, finalRamp), 0.f, 1.f);
            d = t * t * (3.f - 2.f * t);
        }

        // Dual-regime foreground depth-cliff occlusion guard:
        // - Deep detached limb cliffs (>55 mm on cardinal front/rear/profile, >18 mm on oblique 3/4, e.g. hanging arm/hand
        //   over outer thigh): wide 8.5..16.0 px guard eliminates 100% of limb-silhouette bleed across 2D-vs-3D pose offsets
        //   while NEVER firing falsely on the curved 18..45 mm bicep/shoulder/sleeve/cuff contours in profile!
        // - Shallow attached overhangs (18..55 mm, e.g. chin over neck scarf, frayed sleeve hem, belt/nunchucks):
        //   tight 1.8..4.0 px guard stops prop-edge sliver bleed while keeping frayed cloth, collar folds, and cuffs razor-sharp.
        // - Foreground rims get a tiny 0.7..2.0 px guard so dark background cannot fringe onto foreground fingers/props.
        {
            const float deepGuard = (s.isLateral ? 11.5f : 8.5f) * s.pxScale, deepRamp = 7.5f * s.pxScale, deepMax = deepGuard + deepRamp + 1.f;
            const float nearGuard = 1.8f * s.pxScale, nearRamp = 2.2f * s.pxScale, nearMax = nearGuard + nearRamp + 1.f;
            const float fgGuard = 0.7f * s.pxScale, fgRamp = 1.3f * s.pxScale, fgMax = fgGuard + fgRamp + 1.f;
            constexpr float kNearCliffM = 0.018f;
            const float kDeepCliffM = s.isCardinal ? 0.055f : 0.018f;
            std::vector<float> deepDist(nPx, deepMax), nearDist(nPx, nearMax), fgDist(nPx, fgMax);
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x) {
                    const size_t k = size_t(y) * size_t(cw) + size_t(x);
                    if (!s.raster.covered(x, y)) continue;
                    const float z0 = s.raster.depth[k];
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int yy = y + dy;
                        if (yy < 0 || yy >= ch) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int xx = x + dx;
                            if (xx < 0 || xx >= cw || !s.raster.covered(xx, yy)) continue;
                            const float dz = s.raster.depth[size_t(yy) * size_t(cw) + size_t(xx)] - z0;
                            if (dz > kDeepCliffM) deepDist[k] = 0.f;
                            if (dz > kNearCliffM) nearDist[k] = 0.f;
                            else if (dz < -kNearCliffM) fgDist[k] = 0.f;
                        }
                    }
                }
            auto chamferSameSurface = [&](std::vector<float>& dist) {
                for (int pass = 0; pass < 2; ++pass)
                    for (int yy = 0; yy < ch; ++yy)
                        for (int xx = 0; xx < cw; ++xx) {
                            const int x = pass ? cw - 1 - xx : xx, y = pass ? ch - 1 - yy : yy, step = pass ? 1 : -1;
                            const size_t k = size_t(y) * size_t(cw) + size_t(x);
                            if (!s.raster.covered(x, y)) continue;
                            float& d = dist[k];
                            if (d <= 0.f) continue;
                            const float z0 = s.raster.depth[k];
                            auto relax = [&](int ax, int ay, float c) {
                                if (ax < 0 || ay < 0 || ax >= cw || ay >= ch || !s.raster.covered(ax, ay)) return;
                                const size_t nk = size_t(ay) * size_t(cw) + size_t(ax);
                                if (std::abs(s.raster.depth[nk] - z0) <= kNearCliffM) d = std::min(d, dist[nk] + c);
                            };
                            relax(x + step, y, 1.f);
                            relax(x, y + step, 1.f);
                            relax(x + step, y + step, 1.414f);
                            relax(x - step, y + step, 1.414f);
                        }
            };
            chamferSameSurface(deepDist);
            chamferSameSurface(nearDist);
            chamferSameSurface(fgDist);
            s.occlFeather.assign(nPx, 1.f);
            for (size_t k = 0; k < nPx; ++k) {
                const float td = std::clamp((deepDist[k] - deepGuard) / std::max(0.5f, deepRamp), 0.f, 1.f);
                const float tn = std::clamp((nearDist[k] - nearGuard) / std::max(0.5f, nearRamp), 0.f, 1.f);
                const float tf = std::clamp((fgDist[k] - fgGuard) / std::max(0.5f, fgRamp), 0.f, 1.f);
                const float wd = td * td * (3.f - 2.f * td);
                const float wn = tn * tn * (3.f - 2.f * tn);
                const float wf = tf * tf * (3.f - 2.f * tf);
                s.occlFeather[k] = std::min(wd, wn) * wf;
            }

            // Outward-horizontal massive-cliff (>60 mm) air-gap-crossing chromaticity overhang flood on front/rear views:
            // tracks true foreground shell/weapon depth zFg, walks freely across 3D armpit air gaps (!covered inside the
            // 2D drawn silhouette), and halts the exact pixel the flood reaches the recessed upper arm's clean chromaticity.
            if (std::abs(s.toward.z) >= 0.90) {
                auto normChroma = [](float r, float g, float b) -> std::array<float, 3> {
                    const float sum = std::max(r + g + b, 0.12f);
                    return {r / sum, g / sum, b / sum};
                };
                struct CFlood {
                    int x, y, seedY, outDir;
                    float zFg;
                    std::array<float, 3> fgRgb, fgCh, armCh;
                    bool hasDistinctArm;
                };
                const int maxFlood = std::max(18, int(std::lround(52.0f * s.pxScale)));
                const int maxDyFlood = std::max(4, int(std::lround(8.0f * s.pxScale)));
                const int inScan = std::max(2, int(std::lround(5.0f * s.pxScale)));
                const int scanMax = std::max(28, int(std::lround(78.0f * s.pxScale)));
                const double ox = view.camera.originX, oy = view.camera.originY, ppm = view.camera.pixelsPerMeter;
                const double minOutPx = 0.08 * sceneH * ppm;
                const int yMinBand = std::max(1, int(std::floor(oy - (sceneYMin + 0.84 * sceneH) * ppm)));
                const int yMaxBand = std::min(ch - 1, int(std::ceil(oy - (sceneYMin + 0.62 * sceneH) * ppm)));
                std::vector<uint8_t> fMask(nPx, 0);
                std::vector<CFlood> qCur;
                for (int y = yMinBand; y < yMaxBand; ++y)
                    for (int x = 1; x + 1 < cw; ++x) {
                        if (std::abs(double(x) - ox) < minOutPx) continue;
                        const size_t k = size_t(y) * size_t(cw) + size_t(x);
                        if (!s.figure[k]) continue;
                        const int outDir = (double(x) >= ox) ? 1 : -1;
                        const int inX = x - outDir;
                        if (!s.raster.covered(inX, y)) continue;
                        const float zIn = s.raster.depth[size_t(y) * size_t(cw) + size_t(inX)];

                        // True foreground depth zFg: max of 1..5 px inboard so rounded foreground shell rims register full depth!
                        float zFg = zIn;
                        for (int st = 2; st <= inScan; ++st) {
                            const int kx = x - outDir * st;
                            if (kx >= 0 && kx < cw && s.raster.covered(kx, y))
                                zFg = std::max(zFg, s.raster.depth[size_t(y) * size_t(cw) + size_t(kx)]);
                        }
                        if (s.raster.covered(x, y)) {
                            const float z0 = s.raster.depth[k];
                            if (!(zFg - z0 > 0.060f && zIn - z0 > 0.020f)) continue;
                        }

                        // Sample foreground cliff color (inboard)
                        float sr = 0.f, sg = 0.f, sb = 0.f, sc = 0.f;
                        for (int dy = -2; dy <= 2; ++dy)
                            for (int dx = -2; dx <= 2; ++dx) {
                                const int bx = std::clamp(inX + dx, 0, cw - 1), by = std::clamp(y + dy, 0, ch - 1);
                                const size_t bk = size_t(by) * size_t(cw) + size_t(bx);
                                if (!s.raster.covered(bx, by) || !s.figure[bk] || s.raster.depth[bk] < zIn - 0.035f) continue;
                                sr += view.rgba[bk * 4] / 255.f;
                                sg += view.rgba[bk * 4 + 1] / 255.f;
                                sb += view.rgba[bk * 4 + 2] / 255.f;
                                sc += 1.f;
                            }
                        if (sc <= 0.f) continue;
                        const std::array<float, 3> fgRgb{sr / sc, sg / sc, sb / sc};
                        const std::array<float, 3> fgCh = normChroma(fgRgb[0], fgRgb[1], fgRgb[2]);

                        // Scan outward along the recessed limb row (crossing armpit gaps freely while depth <= zFg - 42 mm)
                        // to discover the limb's pure outer [62%..92%] chromaticity (unpolluted by shell overhang!).
                        std::vector<std::array<float, 3>> outerCols;
                        for (int step = 1; step <= scanMax; ++step) {
                            const int sx = x + outDir * step;
                            if (sx < 1 || sx + 1 >= cw) break;
                            const size_t sk = size_t(y) * size_t(cw) + size_t(sx);
                            if (!s.figure[sk]) break;
                            if (s.raster.covered(sx, y) && s.raster.depth[sk] > zFg - 0.042f) break;
                            outerCols.push_back({view.rgba[sk * 4] / 255.f, view.rgba[sk * 4 + 1] / 255.f, view.rgba[sk * 4 + 2] / 255.f});
                        }
                        std::array<float, 3> armCh = fgCh;
                        bool hasDistinctArm = false;
                        if (outerCols.size() >= 16) {
                            const size_t iStart = (outerCols.size() * 62) / 100;
                            const size_t iEnd = (outerCols.size() * 92) / 100;
                            if (iEnd > iStart) {
                                float ar = 0.f, ag = 0.f, ab = 0.f;
                                for (size_t q = iStart; q < iEnd; ++q) ar += outerCols[q][0], ag += outerCols[q][1], ab += outerCols[q][2];
                                const float inv = 1.f / float(iEnd - iStart);
                                armCh = normChroma(ar * inv, ag * inv, ab * inv);
                                const float dc2 = (armCh[0] - fgCh[0]) * (armCh[0] - fgCh[0]) +
                                                  (armCh[1] - fgCh[1]) * (armCh[1] - fgCh[1]) +
                                                  (armCh[2] - fgCh[2]) * (armCh[2] - fgCh[2]);
                                const float armSat = std::max({armCh[0], armCh[1], armCh[2]}) - std::min({armCh[0], armCh[1], armCh[2]});
                                hasDistinctArm = (dc2 > 0.052f * 0.052f && armSat > 0.065f);
                            }
                        }
                        // Never seed on covered pixels that already match the recessed limb's clean chromaticity!
                        if (hasDistinctArm && s.raster.covered(x, y)) {
                            const float r0 = view.rgba[k * 4] / 255.f, g0 = view.rgba[k * 4 + 1] / 255.f, b0 = view.rgba[k * 4 + 2] / 255.f;
                            const auto pCh = normChroma(r0, g0, b0);
                            const float dc2 = (pCh[0] - armCh[0]) * (pCh[0] - armCh[0]) +
                                              (pCh[1] - armCh[1]) * (pCh[1] - armCh[1]) +
                                              (pCh[2] - armCh[2]) * (pCh[2] - armCh[2]);
                            if (r0 + g0 + b0 > 0.11f && dc2 < 0.036f * 0.036f) continue;
                        }
                        fMask[k] = 1;
                        qCur.push_back({x, y, y, outDir, zFg, fgRgb, fgCh, armCh, hasDistinctArm});
                    }
                const int sameStepCap = std::max(7, int(std::lround(14.0f * s.pxScale)));
                for (int step = 0; step < maxFlood && !qCur.empty(); ++step) {
                    std::vector<CFlood> qNxt;
                    for (const CFlood& cur : qCur) {
                        auto isArmPx = [&](int px, int py) {
                            const size_t pk = size_t(py) * size_t(cw) + size_t(px);
                            const float r = view.rgba[pk * 4] / 255.f, g = view.rgba[pk * 4 + 1] / 255.f, b = view.rgba[pk * 4 + 2] / 255.f;
                            if (r + g + b <= 0.11f) return false;
                            const auto c = normChroma(r, g, b);
                            const float dc2 = (c[0] - cur.armCh[0]) * (c[0] - cur.armCh[0]) +
                                              (c[1] - cur.armCh[1]) * (c[1] - cur.armCh[1]) +
                                              (c[2] - cur.armCh[2]) * (c[2] - cur.armCh[2]);
                            return dc2 < 0.036f * 0.036f;
                        };
                        const int dxy[3][2] = {{cur.outDir, 0}, {0, -1}, {0, 1}};
                        for (const auto& d : dxy) {
                            const int nx = cur.x + d[0], ny = cur.y + d[1];
                            if (nx < 1 || ny < 1 || nx + 1 >= cw || ny + 1 >= ch) continue;
                            if (std::abs(ny - cur.seedY) > maxDyFlood) continue;
                            const size_t nk = size_t(ny) * size_t(cw) + size_t(nx);
                            if (fMask[nk] || !s.figure[nk]) continue;
                            // Cross 3D armpit air gaps (!covered) freely; only block climbing back onto foreground shell/weapon!
                            if (s.raster.covered(nx, ny) && s.raster.depth[nk] > cur.zFg - 0.042f) continue;
                            if (cur.hasDistinctArm) {
                                // 2-pixel shadow-invariant chromaticity confirmation stops cleanly the exact pixel the arm begins!
                                const int nx2 = std::clamp(nx + cur.outDir, 1, cw - 2);
                                if (s.raster.covered(nx, ny) && isArmPx(nx, ny) && isArmPx(nx2, ny)) continue;
                            } else {
                                if (step > sameStepCap) continue;
                                const float pr = view.rgba[nk * 4] / 255.f;
                                const float pg = view.rgba[nk * 4 + 1] / 255.f;
                                const float pb = view.rgba[nk * 4 + 2] / 255.f;
                                const auto c = normChroma(pr, pg, pb);
                                const float dc2 = (c[0] - cur.fgCh[0]) * (c[0] - cur.fgCh[0]) +
                                                  (c[1] - cur.fgCh[1]) * (c[1] - cur.fgCh[1]) +
                                                  (c[2] - cur.fgCh[2]) * (c[2] - cur.fgCh[2]);
                                const float d2 = (pr - cur.fgRgb[0]) * (pr - cur.fgRgb[0]) +
                                                 (pg - cur.fgRgb[1]) * (pg - cur.fgRgb[1]) +
                                                 (pb - cur.fgRgb[2]) * (pb - cur.fgRgb[2]);
                                if (d2 > 0.22f * 0.22f || dc2 > 0.045f * 0.045f) continue;
                            }
                            fMask[nk] = 1;
                            qNxt.push_back({nx, ny, cur.seedY, cur.outDir, cur.zFg, cur.fgRgb, cur.fgCh, cur.armCh, cur.hasDistinctArm});
                        }
                    }
                    qCur = std::move(qNxt);
                }
                const float fRamp = std::max(3.f, 5.5f * s.pxScale);
                std::vector<float> fDist(nPx, fRamp + 1.f);
                for (size_t k = 0; k < nPx; ++k)
                    if (fMask[k]) fDist[k] = 0.f;
                chamferSameSurface(fDist);
                for (size_t k = 0; k < nPx; ++k) {
                    const float tf = std::clamp(fDist[k] / fRamp, 0.f, 1.f);
                    s.occlFeather[k] *= tf * tf * (3.f - 2.f * tf);
                }
            }
        }

        // Build figure-masked super-resolved perceptual sRGB plate (hrRgb) + low-frequency base (hrLow) for
        // multiband multi-view projection: Lanczos-3 upscaling + 3-iteration damped Richardson-Lucy PSF deconvolution
        // + gentle AMD FidelityFX CAS recovers razor-sharp skin scales, stitching, weave, and frayed hems cleanly
        // when reference drawings have lower physical resolution than the target 4K UV atlas (zero halo ringing!).
        {
            const double targetPpm = 1350.0 * (double(options.size) / 4096.0);
            s.hrScale = (options.size >= 1024 && view.camera.pixelsPerMeter > 10.0)
                            ? std::clamp(int(std::lround(targetPpm / view.camera.pixelsPerMeter)), 1, 3)
                            : 1;
            s.hrW = cw * s.hrScale;
            s.hrH = ch * s.hrScale;

            // Dilate clean figure interior colors 6 px outward into !figure so Lanczos-3 & Gaussian blur never pull
            // bright light-grey page background across silhouettes.
            std::vector<float> srcRgb(nPx * 3, 0.f);
            std::vector<uint8_t> valid = s.figure;
            for (size_t k = 0; k < nPx; ++k)
                for (int c = 0; c < 3; ++c) srcRgb[k * 3 + size_t(c)] = float(view.rgba[k * 4 + size_t(c)]) / 255.f;
            for (int pass = 0; pass < 6; ++pass) {
                std::vector<uint8_t> nextV = valid;
                std::vector<float> nextC = srcRgb;
                for (int y = 0; y < ch; ++y)
                    for (int x = 0; x < cw; ++x) {
                        const size_t k = size_t(y) * size_t(cw) + size_t(x);
                        if (valid[k]) continue;
                        float a0 = 0.f, a1 = 0.f, a2 = 0.f, cnt = 0.f;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int yy = y + dy;
                            if (yy < 0 || yy >= ch) continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const int xx = x + dx;
                                if (xx < 0 || xx >= cw) continue;
                                const size_t nk = size_t(yy) * size_t(cw) + size_t(xx);
                                if (!valid[nk]) continue;
                                a0 += srcRgb[nk * 3], a1 += srcRgb[nk * 3 + 1], a2 += srcRgb[nk * 3 + 2], cnt += 1.f;
                            }
                        }
                        if (cnt > 0.f) {
                            const float inv = 1.f / cnt;
                            nextC[k * 3] = a0 * inv, nextC[k * 3 + 1] = a1 * inv, nextC[k * 3 + 2] = a2 * inv;
                            nextV[k] = 1;
                        }
                    }
                valid.swap(nextV);
                srcRgb.swap(nextC);
            }

            if (s.hrScale == 1) {
                s.hrRgb = std::move(srcRgb);
            } else {
                auto lanczos3 = [](double x) -> double {
                    const double ax = std::abs(x);
                    if (ax < 1e-9) return 1.0;
                    if (ax >= 3.0) return 0.0;
                    constexpr double kPi = 3.14159265358979323846;
                    const double px = kPi * ax;
                    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
                };
                std::vector<float> tmpH(size_t(s.hrW) * size_t(ch) * 3, 0.f);
                parallelFor(size_t(ch), [&](size_t Y) {
                    const size_t sRow = Y * size_t(cw), dRow = Y * size_t(s.hrW);
                    for (int ux = 0; ux < s.hrW; ++ux) {
                        const double sx = (double(ux) + 0.5) / double(s.hrScale) - 0.5;
                        const int cx = int(std::floor(sx));
                        double a0 = 0, a1 = 0, a2 = 0, wsum = 0;
                        float mn0 = 1.f, mn1 = 1.f, mn2 = 1.f, mx0 = 0.f, mx1 = 0.f, mx2 = 0.f;
                        for (int d = -2; d <= 3; ++d) {
                            const int xx = std::clamp(cx + d, 0, cw - 1);
                            const double w = lanczos3(sx - double(cx + d));
                            const float* p = &srcRgb[(sRow + size_t(xx)) * 3];
                            a0 += w * p[0], a1 += w * p[1], a2 += w * p[2], wsum += w;
                            if (d >= 0 && d <= 1) {
                                mn0 = std::min(mn0, p[0]), mx0 = std::max(mx0, p[0]);
                                mn1 = std::min(mn1, p[1]), mx1 = std::max(mx1, p[1]);
                                mn2 = std::min(mn2, p[2]), mx2 = std::max(mx2, p[2]);
                            }
                        }
                        const double inv = wsum > 1e-9 ? 1.0 / wsum : 1.0;
                        float* o = &tmpH[(dRow + size_t(ux)) * 3];
                        o[0] = std::clamp(float(a0 * inv), std::max(0.f, mn0 - 0.08f * (mx0 - mn0)), std::min(1.f, mx0 + 0.08f * (mx0 - mn0)));
                        o[1] = std::clamp(float(a1 * inv), std::max(0.f, mn1 - 0.08f * (mx1 - mn1)), std::min(1.f, mx1 + 0.08f * (mx1 - mn1)));
                        o[2] = std::clamp(float(a2 * inv), std::max(0.f, mn2 - 0.08f * (mx2 - mn2)), std::min(1.f, mx2 + 0.08f * (mx2 - mn2)));
                    }
                });
                s.hrRgb.assign(size_t(s.hrW) * size_t(s.hrH) * 3, 0.f);
                parallelFor(size_t(s.hrH), [&](size_t UY) {
                    const double sy = (double(UY) + 0.5) / double(s.hrScale) - 0.5;
                    const int cy = int(std::floor(sy));
                    double wy[6], wsum = 0.0;
                    int ys[6];
                    for (int d = -2; d <= 3; ++d) {
                        ys[d + 2] = std::clamp(cy + d, 0, ch - 1);
                        wy[d + 2] = lanczos3(sy - double(cy + d));
                        wsum += wy[d + 2];
                    }
                    const double inv = wsum > 1e-9 ? 1.0 / wsum : 1.0;
                    const size_t dRow = UY * size_t(s.hrW);
                    for (int ux = 0; ux < s.hrW; ++ux) {
                        double a0 = 0, a1 = 0, a2 = 0;
                        float mn0 = 1.f, mn1 = 1.f, mn2 = 1.f, mx0 = 0.f, mx1 = 0.f, mx2 = 0.f;
                        for (int j = 0; j < 6; ++j) {
                            const float* p = &tmpH[(size_t(ys[j]) * size_t(s.hrW) + size_t(ux)) * 3];
                            a0 += wy[j] * p[0], a1 += wy[j] * p[1], a2 += wy[j] * p[2];
                            if (j == 2 || j == 3) {
                                mn0 = std::min(mn0, p[0]), mx0 = std::max(mx0, p[0]);
                                mn1 = std::min(mn1, p[1]), mx1 = std::max(mx1, p[1]);
                                mn2 = std::min(mn2, p[2]), mx2 = std::max(mx2, p[2]);
                            }
                        }
                        float* o = &s.hrRgb[(dRow + size_t(ux)) * 3];
                        o[0] = std::clamp(float(a0 * inv), std::max(0.f, mn0 - 0.08f * (mx0 - mn0)), std::min(1.f, mx0 + 0.08f * (mx0 - mn0)));
                        o[1] = std::clamp(float(a1 * inv), std::max(0.f, mn1 - 0.08f * (mx1 - mn1)), std::min(1.f, mx1 + 0.08f * (mx1 - mn1)));
                        o[2] = std::clamp(float(a2 * inv), std::max(0.f, mn2 - 0.08f * (mx2 - mn2)), std::min(1.f, mx2 + 0.08f * (mx2 - mn2)));
                    }
                });
                tmpH = {};

                // 2-iteration damped Richardson-Lucy PSF deconvolution (recovers crisp sub-pixel scales, weave, & stitches smoothly!)
                const float rlSigma = 1.05f * (float(s.hrScale) / 3.0f);
                const std::vector<float> obs = s.hrRgb;
                std::vector<float> blurBuf, ratioBuf(obs.size(), 1.f), corrBuf;
                for (int it = 0; it < 2; ++it) {
                    gaussBlurRGB(s.hrRgb, blurBuf, s.hrW, s.hrH, rlSigma);
                    parallelFor(obs.size(), [&](size_t idx) {
                        const float b = std::max(blurBuf[idx], 1e-3f);
                        ratioBuf[idx] = std::clamp(std::max(obs[idx], 1e-3f) / b, 0.72f, 1.35f);
                    });
                    gaussBlurRGB(ratioBuf, corrBuf, s.hrW, s.hrH, rlSigma);
                    parallelFor(obs.size(), [&](size_t idx) {
                        s.hrRgb[idx] = std::clamp(s.hrRgb[idx] * (1.f + 0.74f * (corrBuf[idx] - 1.f)), 0.f, 1.f);
                    });
                }

                // Gentle AMD FidelityFX CAS (Contrast-Adaptive Sharpening, 5-tap cross, zero ringing halos!)
                std::vector<float> casOut(s.hrRgb.size(), 0.f);
                constexpr float kCasStrength = 0.36f;
                constexpr float kCasPeak = -1.f / (8.f - 3.f * kCasStrength);
                parallelFor(size_t(s.hrH), [&](size_t UY) {
                    const int y = int(UY), ym = std::max(0, y - 1), yp = std::min(s.hrH - 1, y + 1);
                    for (int x = 0; x < s.hrW; ++x) {
                        const int xm = std::max(0, x - 1), xp = std::min(s.hrW - 1, x + 1);
                        const float* pe = &s.hrRgb[(size_t(y) * size_t(s.hrW) + size_t(x)) * 3];
                        const float* pb = &s.hrRgb[(size_t(ym) * size_t(s.hrW) + size_t(x)) * 3];
                        const float* ph = &s.hrRgb[(size_t(yp) * size_t(s.hrW) + size_t(x)) * 3];
                        const float* pd = &s.hrRgb[(size_t(y) * size_t(s.hrW) + size_t(xm)) * 3];
                        const float* pf = &s.hrRgb[(size_t(y) * size_t(s.hrW) + size_t(xp)) * 3];
                        float* po = &casOut[(size_t(y) * size_t(s.hrW) + size_t(x)) * 3];
                        for (int c = 0; c < 3; ++c) {
                            const float e = pe[c], b = pb[c], h = ph[c], d = pd[c], f = pf[c];
                            const float mn = std::min({e, b, h, d, f});
                            const float mx = std::max({e, b, h, d, f});
                            const float amp = std::sqrt(std::clamp(std::min(mn, 1.f - mx) / std::max(mx, 1e-5f), 0.f, 1.f));
                            const float w = amp * kCasPeak;
                            po[c] = std::clamp((e + w * (b + d + f + h)) / (1.f + 4.f * w), 0.f, 1.f);
                        }
                    }
                });
                s.hrRgb.swap(casOut);
            }

            // Precompute smooth low-frequency perceptual base for multiband multi-view blending (~3.5 mm physical sigma).
            const float lowSigma = std::max(1.8f, 4.2f * (float(s.hrScale) / 3.0f));
            gaussBlurRGB(s.hrRgb, s.hrLow, s.hrW, s.hrH, lowSigma);
        }

        if (options.shadingBump > 0) {
            // Fine micro-relief height field on the super-resolved plate (luma minus local Gaussian average):
            // captures crisp 4K skin scales, stitching, rivets, and cloth weave without broad form shading.
            const size_t nHr = size_t(s.hrW) * size_t(s.hrH);
            std::vector<float> luma(nHr, 0.f), avg;
            parallelFor(nHr, [&](size_t k) {
                luma[k] = 0.2126f * s.hrRgb[k * 3] + 0.7152f * s.hrRgb[k * 3 + 1] + 0.0722f * s.hrRgb[k * 3 + 2];
            });
            const float bumpSigma = std::max(1.2f, float(options.bumpRadiusPx) * 0.55f * (float(s.hrScale) / 3.0f));
            gaussBlur1(luma, avg, s.hrW, s.hrH, bumpSigma);
            s.relief.assign(nHr, 0.f);
            parallelFor(size_t(s.hrH), [&](size_t UY) {
                const int oy = std::clamp(int(UY) / s.hrScale, 0, ch - 1);
                for (int ux = 0; ux < s.hrW; ++ux) {
                    const int ox = std::clamp(ux / s.hrScale, 0, cw - 1);
                    const size_t k = UY * size_t(s.hrW) + size_t(ux);
                    s.relief[k] = s.figure[size_t(oy) * size_t(cw) + size_t(ox)] ? (luma[k] - avg[k]) : 0.f;
                }
            });
        }
        s.toward = normalized(view.camera.towardCamera);
        s.right = normalized(cross(view.camera.up, s.toward));
        s.isLateral = std::abs(s.toward.x) >= 0.90;
        s.isCardinal = std::abs(s.toward.z) >= 0.90 || s.isLateral || std::abs(s.toward.y) >= 0.90;
        seen.push_back(std::move(s));
    }
    const LimbMirror mirrored(scene);
    std::vector<std::string> ownerNames;
    // A drawn prop outline reserves its pixels for the part of that name; a model without that part (one learned
    // surface) paints from them freely (measured: otherwise the weapons took the shell's colours).
    J ownedDocument = document;
    if (ownedDocument.is_object() && ownedDocument.contains("props")) {
        J kept = J::array();
        for (const auto& prop : ownedDocument["props"])
            if (std::find(scene.meshNames.begin(), scene.meshNames.end(), prop.value("name", std::string())) != scene.meshNames.end()) kept.push_back(prop);
        ownedDocument["props"] = kept;
    }
    const auto owners = reviewPropOwners(ownedDocument, views, &scene, ownerNames);
    for (size_t i = 0; i < seen.size(); ++i) seen[i].nearby = reviewNearestNearby(seen[i].raster, views[i].camera.width, views[i].camera.height, 4, &owners[i]);
    // Far-hemisphere asymmetric prop mask for lateral views: even on a single welded mesh, any traced prop in
    // `document["props"]` whose front/rear centroid sits on the opposite hemisphere (e.g. a back-mounted staff/scabbard
    // on -X viewed from +X profile) must never paint onto the near hemisphere (+X shell rim)!
    {
        std::vector<std::string> allPropNames;
        const auto allOwners = reviewPropOwners(document, views, &scene, allPropNames);
        if (!allPropNames.empty()) {
            std::vector<double> propSumX(allPropNames.size(), 0.0), propCnt(allPropNames.size(), 0.0);
            std::vector<double> propMinX(allPropNames.size(), 1e30), propMaxX(allPropNames.size(), -1e30);
            for (size_t j = 0; j < views.size(); ++j) {
                if (std::abs(seen[j].toward.z) < 0.90) continue;
                const ReviewCamera& cam = views[j].camera;
                const int cw = cam.width, ch = cam.height;
                for (int y = 0; y < ch; ++y)
                    for (int x = 0; x < cw; ++x) {
                        const int16_t pi = allOwners[j][size_t(y) * size_t(cw) + size_t(x)];
                        if (pi < 0 || size_t(pi) >= allPropNames.size()) continue;
                        const double wx = ((double(x) + 0.5 - cam.originX) / cam.pixelsPerMeter) * seen[j].right.x;
                        propSumX[size_t(pi)] += wx;
                        propCnt[size_t(pi)] += 1.0;
                        propMinX[size_t(pi)] = std::min(propMinX[size_t(pi)], wx);
                        propMaxX[size_t(pi)] = std::max(propMaxX[size_t(pi)], wx);
                    }
            }
            for (size_t i = 0; i < views.size(); ++i) {
                if (!seen[i].isLateral) continue;
                const int cw = views[i].camera.width, ch = views[i].camera.height;
                const double sgn = seen[i].toward.x > 0.0 ? 1.0 : -1.0;
                std::vector<uint8_t> mask(size_t(cw) * size_t(ch), 0);
                bool anyFar = false;
                for (size_t k = 0; k < mask.size(); ++k) {
                    const int16_t pi = allOwners[i][k];
                    if (pi >= 0 && size_t(pi) < allPropNames.size() && propCnt[size_t(pi)] > 10.0) {
                        const double avgX = propSumX[size_t(pi)] / propCnt[size_t(pi)];
                        if (avgX * sgn < -0.05) {
                            mask[k] = 1, anyFar = true;
                            seen[i].farPropMinX = std::min(seen[i].farPropMinX, propMinX[size_t(pi)]);
                            seen[i].farPropMaxX = std::max(seen[i].farPropMaxX, propMaxX[size_t(pi)]);
                        }
                    }
                }
                if (anyFar) {
                    const int dilR = std::max(2, int(std::lround(4.0f * seen[i].pxScale)));
                    std::vector<uint8_t> grown(mask.size(), 0);
                    for (int y = 0; y < ch; ++y)
                        for (int x = 0; x < cw; ++x) {
                            if (!mask[size_t(y) * size_t(cw) + size_t(x)]) continue;
                            for (int dy = -dilR; dy <= dilR; ++dy) {
                                const int yy = y + dy;
                                if (yy < 0 || yy >= ch) continue;
                                for (int dx = -dilR; dx <= dilR; ++dx) {
                                    const int xx = x + dx;
                                    if (xx >= 0 && xx < cw) grown[size_t(yy) * size_t(cw) + size_t(xx)] = 1;
                                }
                            }
                        }
                    // Also mask attached horizontal mounting straps & rear shell rim strictly across pixels recessed
                    // >= 40 mm behind the foreground arm/pouch depth cliff so far-side weapon straps never paint onto
                    // the naked near-side carapace flank!
                    const int maxStrapWalk = std::max(12, int(std::lround(28.0f * seen[i].pxScale)));
                    const int frontDir = (seen[i].right.z >= 0.0) ? 1 : -1;
                    const int rearDir = -frontDir;
                    std::vector<uint8_t> fullMask = grown;
                    for (int y = 0; y < ch; ++y) {
                        float rowMaxD = -1e9f;
                        bool hasSeed = false;
                        for (int x = 0; x < cw; ++x) {
                            const size_t k = size_t(y) * size_t(cw) + size_t(x);
                            if (seen[i].raster.covered(x, y)) rowMaxD = std::max(rowMaxD, seen[i].raster.depth[k]);
                            if (grown[k]) hasSeed = true;
                        }
                        if (!hasSeed || rowMaxD < -1e8f) continue;
                        const float recCut = rowMaxD - 0.040f;
                        for (int x = 0; x < cw; ++x) {
                            if (!grown[size_t(y) * size_t(cw) + size_t(x)]) continue;
                            for (int st = 1; st <= maxStrapWalk; ++st) {
                                const int nx = x + frontDir * st;
                                if (nx < 0 || nx >= cw) break;
                                const size_t nk = size_t(y) * size_t(cw) + size_t(nx);
                                if (seen[i].raster.covered(nx, y) && seen[i].raster.depth[nk] >= recCut) break;
                                fullMask[nk] = 1;
                            }
                            for (int st = 1; st <= maxStrapWalk; ++st) {
                                const int nx = x + rearDir * st;
                                if (nx < 0 || nx >= cw) break;
                                const size_t nk = size_t(y) * size_t(cw) + size_t(nx);
                                if (seen[i].raster.covered(nx, y) && seen[i].raster.depth[nk] >= recCut) break;
                                fullMask[nk] = 1;
                            }
                        }
                    }
                    seen[i].farPropMask = std::move(fullMask);
                }
            }
        }
    }
    // High-detail surface lookup using closest-triangle barycentric normal projection (prevents
    // cross-layer normal bleeding that occurred with inverse-distance point clouds).
    struct Detail {
        struct Tri {
            Vec3 a, b, c, na, nb, nc, faceNormal;
        };
        std::vector<Tri> tris;
        std::map<std::array<int64_t, 3>, std::vector<uint32_t>> boxes;
        double box{.012};
        std::array<int64_t, 3> key(Vec3 p) const { return {int64_t(std::floor(p.x / box)), int64_t(std::floor(p.y / box)), int64_t(std::floor(p.z / box))}; }
        bool directionAt(Vec3 p, Vec3 facing, Vec3& out) const {
            const auto centre = key(p);
            double bestDist2 = .012 * .012;
            bool foundAny = false;
            Vec3 bestNormal{0, 0, 1};
            for (int64_t dz = -1; dz <= 1; ++dz)
                for (int64_t dy = -1; dy <= 1; ++dy)
                    for (int64_t dx = -1; dx <= 1; ++dx) {
                        const auto found = boxes.find({centre[0] + dx, centre[1] + dy, centre[2] + dz});
                        if (found == boxes.end()) continue;
                        for (uint32_t ti : found->second) {
                            const Tri& tri = tris[ti];
                            if (dot(tri.faceNormal, facing) < .15) continue; // ignore opposite side of thin layers
                            // Closest point on triangle (a, b, c) with barycentrics (wa, wb, wc).
                            const Vec3 ab = tri.b - tri.a, ac = tri.c - tri.a, ap = p - tri.a;
                            const double d1 = dot(ab, ap), d2 = dot(ac, ap);
                            double wb = 0, wc = 0;
                            if (d1 <= 0 && d2 <= 0) {
                                wb = 0; wc = 0;
                            } else {
                                const Vec3 bp = p - tri.b;
                                const double d3 = dot(ab, bp), d4 = dot(ac, bp);
                                if (d3 >= 0 && d4 <= d3) {
                                    wb = 1; wc = 0;
                                } else {
                                    const double vc = d1 * d4 - d3 * d2;
                                    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
                                        wb = d1 / std::max(d1 - d3, 1e-20); wc = 0;
                                    } else {
                                        const Vec3 cp = p - tri.c;
                                        const double d5 = dot(ab, cp), d6 = dot(ac, cp);
                                        if (d6 >= 0 && d5 <= d6) {
                                            wb = 0; wc = 1;
                                        } else {
                                            const double vb = d5 * d2 - d1 * d6;
                                            if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                                                wb = 0; wc = d2 / std::max(d2 - d6, 1e-20);
                                            } else {
                                                const double va = d3 * d6 - d5 * d4;
                                                if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                                                    const double w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-20);
                                                    wb = 1.0 - w; wc = w;
                                                } else {
                                                    const double denom = 1.0 / std::max(va + vb + vc, 1e-20);
                                                    wb = vb * denom; wc = vc * denom;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            const double wa = 1.0 - wb - wc;
                            const Vec3 q = tri.a * wa + tri.b * wb + tri.c * wc;
                            const Vec3 diff = p - q;
                            const double dist2 = dot(diff, diff);
                            if (dist2 < bestDist2) {
                                const Vec3 nInterp = normalized(tri.na * wa + tri.nb * wb + tri.nc * wc);
                                if (dot(nInterp, facing) >= .15) {
                                    bestDist2 = dist2;
                                    bestNormal = nInterp;
                                    foundAny = true;
                                }
                            }
                        }
                    }
            if (!foundAny) return false;
            out = bestNormal;
            return true;
        }
    };
    std::map<std::string, Detail> detail;
    if (!options.detailFrom.empty()) {
        const ReviewScene full = loadReviewScene(options.detailFrom);
        for (size_t t = 0; t < full.triangleMesh.size(); ++t) {
            const uint32_t i0 = full.triangles[t * 3], i1 = full.triangles[t * 3 + 1], i2 = full.triangles[t * 3 + 2];
            Detail& part = detail[full.meshNames[full.triangleMesh[t]]];
            const Vec3 a = full.positions[i0], b = full.positions[i1], c = full.positions[i2];
            const Vec3 fn = normalized(cross(b - a, c - a));
            const uint32_t ti = uint32_t(part.tris.size());
            part.tris.push_back({a, b, c, full.normals[i0], full.normals[i1], full.normals[i2], fn});
            const auto kMin = part.key({std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})});
            const auto kMax = part.key({std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})});
            for (int64_t bz = kMin[2]; bz <= kMax[2]; ++bz)
                for (int64_t by = kMin[1]; by <= kMax[1]; ++by)
                    for (int64_t bx = kMin[0]; bx <= kMax[0]; ++bx)
                        part.boxes[{bx, by, bz}].push_back(ti);
        }
    }
    // Material from a guide model: exact per-triangle UV-barycentric lookup on its loaded ReviewScene,
    // ignoring untouched [255,255,255] UV gutter pixels so empty atlas space never inflates roughness or metal.
    struct GuideMaterial {
        ReviewScene scene;
        std::vector<std::array<uint32_t, 3>> tris;
        std::unique_ptr<detail::RayTriBVH> bvh;

        void sample(uint32_t gt, const Vec3& query, double& outRough, double& outMetal) const {
            outRough = 0.76;
            outMetal = 0.0;
            if (gt >= tris.size() || gt >= scene.triangleMaterial.size()) return;
            const int matIdx = scene.triangleMaterial[gt];
            if (matIdx < 0 || size_t(matIdx) >= scene.materials.size()) return;
            const ReviewSurfaceLighting& L = scene.materials[size_t(matIdx)].lighting;
            double r = L.roughness;
            double m = L.metalness;
            if (L.roughMetal.image >= 0 && size_t(L.roughMetal.image) < scene.textures.size() && !scene.uv0.empty()) {
                const ReviewTexture& tex = scene.textures[size_t(L.roughMetal.image)];
                const auto& tri = tris[gt];
                const Vec3& a = scene.positions[tri[0]];
                const Vec3& b = scene.positions[tri[1]];
                const Vec3& c = scene.positions[tri[2]];
                const Vec3 e0 = b - a, e1 = c - a, vp = query - a;
                const double d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1);
                const double d20 = dot(vp, e0), d21 = dot(vp, e1);
                const double denom = d00 * d11 - d01 * d01;
                double v = 0.333, w = 0.333;
                if (std::fabs(denom) > 1e-18) {
                    v = std::clamp((d11 * d20 - d01 * d21) / denom, 0.0, 1.0);
                    w = std::clamp((d00 * d21 - d01 * d20) / denom, 0.0, 1.0);
                    if (v + w > 1.0) {
                        const double inv = 1.0 / (v + w);
                        v *= inv, w *= inv;
                    }
                }
                const double u = 1.0 - v - w;
                const auto& uvSet = (L.roughMetal.uv == 1 && scene.uv1.size() == scene.positions.size()) ? scene.uv1 : scene.uv0;
                const double uu = u * uvSet[tri[0]][0] + v * uvSet[tri[1]][0] + w * uvSet[tri[2]][0];
                const double vv = u * uvSet[tri[0]][1] + v * uvSet[tri[1]][1] + w * uvSet[tri[2]][1];
                if (tex.width > 0 && tex.height > 0 && !tex.rgba.empty()) {
                    const int ix = std::clamp(int(std::floor((uu - std::floor(uu)) * tex.width)), 0, tex.width - 1);
                    const int iy = std::clamp(int(std::floor((vv - std::floor(vv)) * tex.height)), 0, tex.height - 1);
                    auto isUnpaintedGutter = [&](int px, int py) {
                        const uint8_t* p = &tex.rgba[(size_t(py) * size_t(tex.width) + size_t(px)) * 4];
                        return L.roughness >= 0.999 && L.metalness >= 0.999 && p[0] == 255 && p[1] == 255 && p[2] == 255;
                    };
                    int sx = ix, sy = iy;
                    bool valid = !isUnpaintedGutter(ix, iy);
                    if (!valid) {
                        for (int dy = -2; dy <= 2 && !valid; ++dy)
                            for (int dx = -2; dx <= 2 && !valid; ++dx) {
                                const int nx = std::clamp(ix + dx, 0, tex.width - 1);
                                const int ny = std::clamp(iy + dy, 0, tex.height - 1);
                                if (!isUnpaintedGutter(nx, ny)) sx = nx, sy = ny, valid = true;
                            }
                    }
                    if (valid) {
                        const uint8_t* p = &tex.rgba[(size_t(sy) * size_t(tex.width) + size_t(sx)) * 4];
                        r *= p[1] / 255.0;
                        m *= p[2] / 255.0;
                    } else {
                        r = 0.76;
                        m = 0.0;
                    }
                }
            } else if (L.roughMetal.image < 0 && r >= 0.999 && m >= 0.999) {
                // glTF's default metallicFactor=1 is meant for textured ORM; untextured fallback is dielectric.
                r = 0.76;
                m = 0.0;
            }
            // Calibrate overly chalky dielectric guide roughness (>0.80) into physically rich cloth/leather range (0.72..0.82).
            if (m < 0.25 && r > 0.80) r = 0.74 + 0.35 * (r - 0.80);
            outRough = std::clamp(r, 0.20, 0.94);
            outMetal = std::clamp(m, 0.0, 1.0);
        }
    } guide;
    if (!options.materialFrom.empty()) {
        guide.scene = loadReviewScene(options.materialFrom, true);
        guide.tris.reserve(guide.scene.triangles.size() / 3);
        for (size_t t = 0; t + 2 < guide.scene.triangles.size(); t += 3)
            guide.tris.push_back({guide.scene.triangles[t], guide.scene.triangles[t + 1], guide.scene.triangles[t + 2]});
        if (!guide.tris.empty())
            guide.bvh = std::make_unique<detail::RayTriBVH>(guide.scene.positions, guide.tris);
    }
    const auto world = editor.worldMatrices();
    for (const char* key : {"images", "textures", "materials"})
        if (!json.contains(key)) json[key] = J::array();
    J parts = J::array();
    J& meshes = json.at("meshes");
    for (size_t m = 0; m < meshes.size(); ++m)
        for (size_t p = 0; p < meshes[m]["primitives"].size(); ++p) {
            J& primitive = meshes[m]["primitives"][p];
            const std::string name = glbedit::meshNameOf(json, m);
            if (primitive.value("mode", 4) != 4 || !primitive.contains("indices")) continue;
            bool textured = false;
            if (primitive.contains("material")) {
                const J& material = json["materials"].at(primitive["material"].get<size_t>());
                textured = material.contains("pbrMetallicRoughness") && material["pbrMetallicRoughness"].contains("baseColorTexture");
            }
            if (textured) continue;
            if (primitive["attributes"].contains("JOINTS_0")) {
                parts.push_back({{"name", name}, {"left_as_it_was", "already has a skeleton; paint before rigging"}});
                continue;
            }
            const int node = glbedit::nodeOfMesh(json, m);
            const glbedit::Matrix none = glbedit::identity();
            if (node >= 0)
                for (size_t i = 0; i < 16; ++i)
                    if (std::fabs(world[size_t(node)][i] - none[i]) > 1e-9) throw std::invalid_argument("reference-paint: part " + name + " is moved by its node; that is not supported yet");
            const glbedit::Stream position = editor.read(primitive["attributes"]["POSITION"].get<size_t>());
            const glbedit::Stream index = editor.read(primitive["indices"].get<size_t>());
            Mesh mesh;
            for (size_t v = 0; v < position.count; ++v) mesh.positions.push_back({position.at(v, 0), position.at(v, 1), position.at(v, 2)});
            for (size_t i = 0; i < index.count; ++i) mesh.triangles.push_back(uint32_t(index.values[i]));
            // The part's own point colours, to fall back on, found again by place after unwrapping.
            std::map<std::array<int64_t, 3>, std::array<float, 3>> pointColour;
            if (primitive["attributes"].contains("COLOR_0")) {
                const glbedit::Stream colour = editor.read(primitive["attributes"]["COLOR_0"].get<size_t>());
                for (size_t v = 0; v < colour.count; ++v)
                    pointColour[{std::llround(mesh.positions[v].x * 2e5), std::llround(mesh.positions[v].y * 2e5), std::llround(mesh.positions[v].z * 2e5)}] = {
                        float(colour.at(v, 0)), float(colour.at(v, 1)), float(colour.at(v, 2))};
            }
            UnwrappedMesh flat = unwrapLargeMeshUV(mesh, uint32_t(options.size), 6); // huge parts: via a reduced copy
            const auto ownFound = std::find(ownerNames.begin(), ownerNames.end(), name);
            const int16_t ownIndex = ownFound == ownerNames.end() ? int16_t(-1) : int16_t(ownFound - ownerNames.begin());
            // Unwrapping splits points along chart and sharp-crease edges; each copy keeps the authored shading
            // direction closest to its crease-grouped normal and re-orthogonalizes its tangent against it.
            if (primitive["attributes"].contains("NORMAL")) {
                const glbedit::Stream normal = editor.read(primitive["attributes"]["NORMAL"].get<size_t>());
                std::map<std::array<int64_t, 3>, std::vector<Vec3>> pointNormals;
                for (size_t v = 0; v < normal.count; ++v) {
                    const Vec3 nv = normalized({normal.at(v, 0), normal.at(v, 1), normal.at(v, 2)});
                    if (dot(nv, nv) < 1e-12) continue;
                    auto& list = pointNormals[{std::llround(mesh.positions[v].x * 2e5), std::llround(mesh.positions[v].y * 2e5), std::llround(mesh.positions[v].z * 2e5)}];
                    bool seen = false;
                    for (const Vec3& existing : list)
                        if (dot(existing, nv) > 0.9999) {
                            seen = true;
                            break;
                        }
                    if (!seen) list.push_back(nv);
                }
                for (size_t v = 0; v < flat.positions.size(); ++v) {
                    const auto found = pointNormals.find({std::llround(flat.positions[v].x * 2e5), std::llround(flat.positions[v].y * 2e5), std::llround(flat.positions[v].z * 2e5)});
                    if (found == pointNormals.end() || found->second.empty()) continue;
                    const Vec3 ref = normalized(flat.normals[v]);
                    Vec3 best = found->second.front();
                    double bestDot = dot(best, ref);
                    for (size_t k = 1; k < found->second.size(); ++k) {
                        const double d = dot(found->second[k], ref);
                        if (d > bestDot) bestDot = d, best = found->second[k];
                    }
                    flat.normals[v] = best;
                    if (v < flat.tangents.size()) {
                        const Vec3 tRaw{flat.tangents[v][0], flat.tangents[v][1], flat.tangents[v][2]};
                        Vec3 ortho = tRaw - best * dot(best, tRaw);
                        if (dot(ortho, ortho) <= 1e-12) {
                            const Vec3 axis = std::fabs(best.x) > 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
                            ortho = axis - best * dot(best, axis);
                        }
                        ortho = normalized(ortho);
                        flat.tangents[v][0] = float(ortho.x);
                        flat.tangents[v][1] = float(ortho.y);
                        flat.tangents[v][2] = float(ortho.z);
                    }
                }
            }
            // When the model has no pre-baked COLOR_0 (e.g. reference-loft or imported sculpts),
            // seed linear-light colours on welded 3D vertices from the views and harmonically diffuse
            // across occluded inner-limb / dorsal / ventral regions so fallback never paints flat grey.
            // Build welded 3D vertex graph for clean, occlusion-guarded harmonic base colour & 3D exemplar anchors.
            auto keyOf = [](Vec3 p) -> std::array<int64_t, 3> {
                return {std::llround(p.x * 2e5), std::llround(p.y * 2e5), std::llround(p.z * 2e5)};
            };
            auto smoothstep01 = [](double e0, double e1, double x) -> double {
                const double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };
            auto bilerpF = [](const std::vector<float>& arr, size_t k, size_t W, double tx, double ty) -> double {
                return (double(arr[k]) * (1.0 - tx) + double(arr[k + 1]) * tx) * (1.0 - ty) +
                       (double(arr[k + W]) * (1.0 - tx) + double(arr[k + W + 1]) * tx) * ty;
            };
            auto sampleCatmullRom3 = [](const std::vector<float>& buf, int w, int h, double fx, double fy, double out[3]) {
                const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                const double tx = fx - double(ix), ty = fy - double(iy);
                auto catmull = [](double t, double wt[4]) {
                    const double t2 = t * t, t3 = t2 * t;
                    wt[0] = -0.5 * t + t2 - 0.5 * t3;
                    wt[1] = 1.0 - 2.5 * t2 + 1.5 * t3;
                    wt[2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
                    wt[3] = -0.5 * t2 + 0.5 * t3;
                };
                double wx[4], wy[4];
                catmull(tx, wx);
                catmull(ty, wy);
                int xs[4], ys[4];
                for (int d = 0; d < 4; ++d) {
                    xs[d] = std::clamp(ix + d - 1, 0, w - 1);
                    ys[d] = std::clamp(iy + d - 1, 0, h - 1);
                }
                double acc[3] = {0.0, 0.0, 0.0};
                double mn[3] = {1.0, 1.0, 1.0}, mx[3] = {0.0, 0.0, 0.0};
                for (int j = 0; j < 4; ++j) {
                    const size_t row = size_t(ys[j]) * size_t(w);
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    for (int m = 0; m < 4; ++m) {
                        const float* p = &buf[(row + size_t(xs[m])) * 3];
                        r0 += wx[m] * p[0], r1 += wx[m] * p[1], r2 += wx[m] * p[2];
                        if ((j == 1 || j == 2) && (m == 1 || m == 2)) {
                            mn[0] = std::min(mn[0], double(p[0])), mx[0] = std::max(mx[0], double(p[0]));
                            mn[1] = std::min(mn[1], double(p[1])), mx[1] = std::max(mx[1], double(p[1]));
                            mn[2] = std::min(mn[2], double(p[2])), mx[2] = std::max(mx[2], double(p[2]));
                        }
                    }
                    acc[0] += wy[j] * r0, acc[1] += wy[j] * r1, acc[2] += wy[j] * r2;
                }
                for (int c = 0; c < 3; ++c) {
                    const double rng = mx[c] - mn[c];
                    out[c] = std::clamp(acc[c], std::max(0.0, mn[c] - 0.04 * rng), std::min(1.0, mx[c] + 0.04 * rng));
                }
            };
            auto bilerp3 = [](const std::vector<float>& buf, int w, int h, double fx, double fy, double out[3]) {
                const int x0 = std::clamp(int(std::floor(fx)), 0, w - 1), y0 = std::clamp(int(std::floor(fy)), 0, h - 1);
                const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
                const double tx = std::clamp(fx - double(x0), 0.0, 1.0), ty = std::clamp(fy - double(y0), 0.0, 1.0);
                const float* p00 = &buf[(size_t(y0) * size_t(w) + size_t(x0)) * 3];
                const float* p10 = &buf[(size_t(y0) * size_t(w) + size_t(x1)) * 3];
                const float* p01 = &buf[(size_t(y1) * size_t(w) + size_t(x0)) * 3];
                const float* p11 = &buf[(size_t(y1) * size_t(w) + size_t(x1)) * 3];
                const double w00 = (1.0 - tx) * (1.0 - ty), w10 = tx * (1.0 - ty), w01 = (1.0 - tx) * ty, w11 = tx * ty;
                for (int c = 0; c < 3; ++c) out[c] = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
            };
            bool anyLateralView = false;
            for (const Seen& sv : seen) anyLateralView = anyLateralView || sv.isLateral;
            std::vector<uint8_t> allowMirror(seen.size(), 0);
            for (size_t i = 0; i < seen.size(); ++i) {
                if (anyLateralView && !seen[i].isLateral) continue; // never mirror oblique 3/4 views onto the opposite hip/limb
                const Vec3 opp{-seen[i].toward.x, seen[i].toward.y, seen[i].toward.z};
                bool hasOpp = false;
                for (size_t j = 0; j < seen.size(); ++j)
                    if (j != i && dot(seen[j].toward, opp) > 0.90) hasOpp = true;
                if (!hasOpp) allowMirror[i] = 1;
            }
            double mXMin = 1e30, mXMax = -1e30, mYMin = 1e30, mYMax = -1e30;
            for (const Vec3& p : mesh.positions) {
                mXMin = std::min(mXMin, p.x), mXMax = std::max(mXMax, p.x);
                mYMin = std::min(mYMin, p.y), mYMax = std::max(mYMax, p.y);
            }
            const double mXSym = 0.5 * (mXMin + mXMax);
            const double mBodyH = std::max(0.25, mYMax - mYMin);
            double mZHeadMax = -1e30;
            for (const Vec3& p : mesh.positions) {
                const double yf = (p.y - mYMin) / mBodyH;
                if (yf >= 0.75 && yf <= 0.94 && std::abs(p.x - mXSym) <= 0.06 * mBodyH) mZHeadMax = std::max(mZHeadMax, p.z);
            }
            bool hasAnteriorView = false;
            for (const Seen& s : seen)
                if (s.isCardinal && s.toward.z >= 0.90) hasAnteriorView = true;
            auto evalLatFaceFade = [&](const Vec3& p, const Vec3& n, double maxFrontVis) -> double {
                if (!hasAnteriorView) return 1.0;
                const double yFrac = (p.y - mYMin) / mBodyH;
                const double fyWide = smoothstep01(0.70, 0.74, yFrac) * (1.0 - smoothstep01(0.945, 0.975, yFrac));
                const double fxWide = 1.0 - smoothstep01(0.080, 0.105, std::abs(p.x - mXSym) / mBodyH);
                const double fnFront = smoothstep01(0.12, 0.32, n.z) * smoothstep01(0.05, 0.16, maxFrontVis);
                double fzBox = 0.0;
                if (mZHeadMax > -1e20) {
                    const double fyFace = smoothstep01(0.73, 0.76, yFrac) * (1.0 - smoothstep01(0.928, 0.948, yFrac));
                    const double fxFace = 1.0 - smoothstep01(0.068, 0.085, std::abs(p.x - mXSym) / mBodyH);
                    const double fzFace = 1.0 - smoothstep01(0.060, 0.072, (mZHeadMax - p.z) / mBodyH);
                    fzBox = fyFace * fxFace * fzFace;
                }
                return 1.0 - std::max(fyWide * fxWide * fnFront, fzBox);
            };
            std::vector<double> latTrust(views.size(), 1.0);
            std::vector<uint8_t> latDemoted(views.size(), 0);
            constexpr int kMirrorBins = 64;
            std::vector<std::vector<double>> mirrorDyM(seen.size());
            auto evalMirrorDy = [&](size_t vi, double y) -> double {
                if (mirrorDyM[vi].empty()) return 0.0;
                const double u = std::clamp((y - mYMin) / mBodyH * double(kMirrorBins) - 0.5, 0.0, double(kMirrorBins - 1));
                const int i0 = int(std::floor(u)), i1 = std::min(kMirrorBins - 1, i0 + 1);
                const double t = u - double(i0);
                return mirrorDyM[vi][size_t(i0)] * (1.0 - t) + mirrorDyM[vi][size_t(i1)] * t;
            };

            std::map<std::array<int64_t, 3>, uint32_t> weldMap;
            std::vector<uint32_t> wSrcVert;
            std::vector<float> wAO;
            if (pointColour.empty() && !mesh.positions.empty()) {
                std::vector<Vec3> wPos;
                std::vector<std::array<int64_t, 3>> wKey;
                std::vector<uint32_t> vToW(mesh.positions.size(), 0);
                for (size_t v = 0; v < mesh.positions.size(); ++v) {
                    const auto k = keyOf(mesh.positions[v]);
                    auto [it, inserted] = weldMap.emplace(k, uint32_t(wPos.size()));
                    if (inserted) {
                        wPos.push_back(mesh.positions[v]);
                        wKey.push_back(k);
                    }
                    vToW[v] = it->second;
                }
                std::vector<Vec3> wNorm(wPos.size(), {0, 0, 0});
                std::vector<std::vector<uint32_t>> wAdj(wPos.size());
                std::vector<std::array<uint32_t, 3>> wTris;
                wTris.reserve(mesh.triangles.size() / 3);
                for (size_t t = 0; t + 2 < mesh.triangles.size(); t += 3) {
                    const uint32_t a = vToW[mesh.triangles[t]], b = vToW[mesh.triangles[t + 1]], c = vToW[mesh.triangles[t + 2]];
                    if (a == b || b == c || c == a) continue;
                    wTris.push_back({a, b, c});
                    const Vec3 fn = cross(wPos[b] - wPos[a], wPos[c] - wPos[a]);
                    wNorm[a] = wNorm[a] + fn, wNorm[b] = wNorm[b] + fn, wNorm[c] = wNorm[c] + fn;
                    wAdj[a].push_back(b), wAdj[b].push_back(a);
                    wAdj[b].push_back(c), wAdj[c].push_back(b);
                    wAdj[c].push_back(a), wAdj[a].push_back(c);
                }

                // Compute per-height-slice 1D vertical alignment dy(y) for unphotographed mirrored lateral views
                // against direct front+rear views so asymmetric wraps, bands, and bracers align 360 deg continuously!
                for (size_t vi = 0; vi < views.size(); ++vi) {
                    if (!allowMirror[vi] || !seen[vi].isLateral || ownIndex >= 0) continue;
                    mirrorDyM[vi].assign(size_t(kMirrorBins), 0.0);
                    const double sgnLatX = seen[vi].toward.x > 0.0 ? 1.0 : -1.0;
                    struct OvVert {
                        Vec3 p;
                        double lumaDir;
                    };
                    std::vector<std::vector<OvVert>> binV(static_cast<size_t>(kMirrorBins));
                    const size_t stride = std::max<size_t>(1, wPos.size() / 60000);
                    for (size_t v = 0; v < wPos.size(); v += stride) {
                        const Vec3 p = wPos[v], n = normalized(wNorm[v]);
                        if (-(p.x - mXSym) * sgnLatX < 0.14 * mBodyH) continue;
                        Vec3 nm = n;
                        nm.x = -nm.x;
                        if (dot(nm, seen[vi].toward) < 0.20) continue;
                        double lumSum = 0.0, wSum = 0.0;
                        for (size_t vj = 0; vj < views.size(); ++vj) {
                            if (std::abs(seen[vj].toward.z) < 0.90) continue;
                            const double f = dot(n, seen[vj].toward);
                            if (f < 0.20) continue;
                            const ReviewCamera& cam = views[vj].camera;
                            const double fx = cam.originX + dot(p, seen[vj].right) * cam.pixelsPerMeter - .5;
                            const double fy = cam.originY - dot(p, cam.up) * cam.pixelsPerMeter - .5;
                            const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                            if (ix < 1 || iy < 1 || ix >= cam.width - 2 || iy >= cam.height - 2) continue;
                            const size_t W = size_t(cam.width), k = size_t(iy) * W + size_t(ix);
                            if (!seen[vj].figure[k] || !seen[vj].raster.covered(ix, iy)) continue;
                            if (dot(p, seen[vj].toward) < double(seen[vj].raster.depth[k]) - 0.012) continue;
                            if (seen[vj].edgeFeather[k] < 0.5f || seen[vj].occlFeather[k] < 0.5f) continue;
                            const uint8_t* px = &views[vj].rgba[k * 4];
                            const double lm = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]) / 255.0;
                            const double wt = f * f * double(seen[vj].occlFeather[k]);
                            lumSum += wt * lm, wSum += wt;
                        }
                        if (wSum < 0.05) continue;
                        const int b = std::clamp(int(std::floor((p.y - mYMin) / mBodyH * double(kMirrorBins))), 0, kMirrorBins - 1);
                        binV[size_t(b)].push_back({p, lumSum / wSum});
                    }
                    const ReviewCamera& mCam = views[vi].camera;
                    const size_t MW = size_t(mCam.width);
                    std::vector<uint8_t> binOk(size_t(kMirrorBins), 0);
                    for (int b = 0; b < kMirrorBins; ++b) {
                        std::vector<OvVert> win;
                        for (int db = -1; db <= 1; ++db) {
                            const int bb = b + db;
                            if (bb >= 0 && bb < kMirrorBins) win.insert(win.end(), binV[size_t(bb)].begin(), binV[size_t(bb)].end());
                        }
                        if (win.size() < 40) continue;
                        double bestCorr = 0.20, bestDy = 0.0;
                        for (int s = -38; s <= 38; ++s) {
                            const double dy = double(s) * 0.0025; // +/-95 mm
                            double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, cnt = 0;
                            for (const OvVert& o : win) {
                                Vec3 qm = mirrored(o.p);
                                const double fx = mCam.originX + dot(qm, seen[vi].right) * mCam.pixelsPerMeter - .5;
                                const double fy = mCam.originY - (dot(qm, mCam.up) - dy) * mCam.pixelsPerMeter - .5;
                                const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                                if (ix < 1 || iy < 1 || ix >= mCam.width - 2 || iy >= mCam.height - 2) continue;
                                const size_t k = size_t(iy) * MW + size_t(ix);
                                if (!seen[vi].figure[k] || seen[vi].edgeFeather[k] < 0.4f || seen[vi].occlFeather[k] < 0.4f) continue;
                                const uint8_t* px = &views[vi].rgba[k * 4];
                                const double lm = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]) / 255.0;
                                sa += o.lumaDir, sb += lm, saa += o.lumaDir * o.lumaDir, sbb += lm * lm, sab += o.lumaDir * lm, cnt += 1.0;
                            }
                            if (cnt < 28.0) continue;
                            const double va = saa - sa * sa / cnt, vb = sbb - sb * sb / cnt;
                            if (va < 1e-6 || vb < 1e-6) continue;
                            const double corr = (sab - sa * sb / cnt) / std::sqrt(va * vb) - 0.06 * std::abs(dy) / 0.095;
                            if (corr > bestCorr) bestCorr = corr, bestDy = dy;
                        }
                        if (bestCorr > 0.24) mirrorDyM[vi][size_t(b)] = bestDy, binOk[size_t(b)] = 1;
                    }
                    for (int pass = 0; pass < 2; ++pass) {
                        std::vector<double> nxt = mirrorDyM[vi];
                        std::vector<uint8_t> nxtO = binOk;
                        for (int b = 0; b < kMirrorBins; ++b) {
                            double sum = binOk[size_t(b)] ? 2.5 * mirrorDyM[vi][size_t(b)] : 0.0;
                            double w = binOk[size_t(b)] ? 2.5 : 0.0;
                            if (b > 0 && binOk[size_t(b - 1)]) sum += mirrorDyM[vi][size_t(b - 1)], w += 1.0;
                            if (b + 1 < kMirrorBins && binOk[size_t(b + 1)]) sum += mirrorDyM[vi][size_t(b + 1)], w += 1.0;
                            if (w > 0.0) nxt[size_t(b)] = sum / w, nxtO[size_t(b)] = 1;
                        }
                        mirrorDyM[vi].swap(nxt);
                        binOk.swap(nxtO);
                    }
                    // Strict Lipschitz monotonicity clamp (|d(dy)/dy| <= 0.28): guarantees y - dy(y) never stalls or folds,
                    // eliminating vertical taffy smearing while smoothly tracking forearm wrap & bracer alignment!
                    const double maxStep = 0.28 * (mBodyH / double(kMirrorBins));
                    for (int pass = 0; pass < 8; ++pass) {
                        for (int b = 1; b < kMirrorBins; ++b)
                            mirrorDyM[vi][size_t(b)] = std::clamp(mirrorDyM[vi][size_t(b)], mirrorDyM[vi][size_t(b - 1)] - maxStep,
                                                                  mirrorDyM[vi][size_t(b - 1)] + maxStep);
                        for (int b = kMirrorBins - 2; b >= 0; --b)
                            mirrorDyM[vi][size_t(b)] = std::clamp(mirrorDyM[vi][size_t(b)], mirrorDyM[vi][size_t(b + 1)] - maxStep,
                                                                  mirrorDyM[vi][size_t(b + 1)] + maxStep);
                    }
                }

                std::vector<std::array<double, 3>> wCol(wPos.size(), {0.06, 0.058, 0.055});
                std::vector<Vec3> wNormUnit(wPos.size(), {0, 1, 0});
                for (size_t v = 0; v < wPos.size(); ++v) wNormUnit[v] = normalized(wNorm[v]);

                // 3D Cross-View Lateral Consistency Scorer: when >= 2 opposing lateral views exist, measure each
                // lateral view's shared-surface RGB chromaticity conflict rate against front+rear on the 3D mesh and
                // demote an artist-mirrored / contradictory side drawing so it never bleeds across arms or thighs!
                {
                    std::vector<size_t> latIdx;
                    for (size_t vi = 0; vi < views.size(); ++vi)
                        if (seen[vi].isLateral) latIdx.push_back(vi);
                    if (latIdx.size() >= 2) {
                        std::vector<size_t> sharedCnt(views.size(), 0), conflictCnt(views.size(), 0);
                        const size_t stride = std::max<size_t>(1, wPos.size() / 18000);
                        for (size_t v = 0; v < wPos.size(); v += stride) {
                            const Vec3 p = wPos[v], n = wNormUnit[v];
                            double apR[3] = {0, 0, 0}, apW = 0.0;
                            for (size_t vj = 0; vj < views.size(); ++vj) {
                                if (!seen[vj].isCardinal || seen[vj].isLateral) continue;
                                const double f = dot(n, seen[vj].toward);
                                if (f < 0.24) continue;
                                const ReviewCamera& cam = views[vj].camera;
                                const int ix = int(std::floor(cam.originX + dot(p, seen[vj].right) * cam.pixelsPerMeter - 0.5));
                                const int iy = int(std::floor(cam.originY - dot(p, cam.up) * cam.pixelsPerMeter - 0.5));
                                if (ix < 1 || iy < 1 || ix >= cam.width - 2 || iy >= cam.height - 2) continue;
                                const size_t k = size_t(iy) * size_t(cam.width) + size_t(ix);
                                if (!seen[vj].figure[k] || !seen[vj].raster.covered(ix, iy)) continue;
                                if (dot(p, seen[vj].toward) < double(seen[vj].raster.depth[k]) - 0.012) continue;
                                if (seen[vj].edgeFeather[k] < 0.6f || seen[vj].occlFeather[k] < 0.6f) continue;
                                const uint8_t* px = &views[vj].rgba[k * 4];
                                apR[0] += f * (px[0] / 255.0), apR[1] += f * (px[1] / 255.0), apR[2] += f * (px[2] / 255.0);
                                apW += f;
                            }
                            if (apW < 0.24) continue;
                            apR[0] /= apW, apR[1] /= apW, apR[2] /= apW;
                            const double aS = apR[0] + apR[1] + apR[2] + 0.08;
                            const double aChr[3] = {apR[0] / aS, apR[1] / aS, apR[2] / aS};
                            const double aLum = 0.2126 * apR[0] + 0.7152 * apR[1] + 0.0722 * apR[2];
                            for (size_t vi : latIdx) {
                                const double f = dot(n, seen[vi].toward);
                                if (f < 0.24) continue;
                                const ReviewCamera& cam = views[vi].camera;
                                const int ix = int(std::floor(cam.originX + dot(p, seen[vi].right) * cam.pixelsPerMeter - 0.5));
                                const int iy = int(std::floor(cam.originY - dot(p, cam.up) * cam.pixelsPerMeter - 0.5));
                                if (ix < 1 || iy < 1 || ix >= cam.width - 2 || iy >= cam.height - 2) continue;
                                const size_t k = size_t(iy) * size_t(cam.width) + size_t(ix);
                                if (!seen[vi].figure[k] || !seen[vi].raster.covered(ix, iy)) continue;
                                if (dot(p, seen[vi].toward) < double(seen[vi].raster.depth[k]) - 0.012) continue;
                                if (seen[vi].edgeFeather[k] < 0.6f || seen[vi].occlFeather[k] < 0.6f) continue;
                                const uint8_t* px = &views[vi].rgba[k * 4];
                                const double lc[3] = {px[0] / 255.0, px[1] / 255.0, px[2] / 255.0};
                                const double lS = lc[0] + lc[1] + lc[2] + 0.08;
                                const double cd = std::abs(lc[0] / lS - aChr[0]) + std::abs(lc[1] / lS - aChr[1]) + std::abs(lc[2] / lS - aChr[2]);
                                const double lLum = 0.2126 * lc[0] + 0.7152 * lc[1] + 0.0722 * lc[2];
                                const double conf = std::max(cd * 1.45, std::abs(lLum - aLum) * 0.90);
                                ++sharedCnt[vi];
                                if (conf > 0.20) ++conflictCnt[vi];
                            }
                        }
                        double bestRate = 1.0;
                        for (size_t vi : latIdx)
                            if (sharedCnt[vi] >= 40) bestRate = std::min(bestRate, double(conflictCnt[vi]) / double(sharedCnt[vi]));
                        for (size_t vi : latIdx) {
                            const double rate = sharedCnt[vi] >= 40 ? double(conflictCnt[vi]) / double(sharedCnt[vi]) : 0.0;
                            if (sharedCnt[vi] >= 40 && rate > 0.14 && (rate > bestRate * 1.38 || rate - bestRate > 0.065)) {
                                // Keep harmonic base color 100% pure (latDemoted skipped in seeding), while allowing
                                // 4K texel painting ONLY on regions where this side drawing agrees with the pure base material!
                                latTrust[vi] = 0.85;
                                latDemoted[vi] = 1;
                            }
                        }
                    }
                }

                std::vector<uint8_t> known(wPos.size(), 0), queued(wPos.size(), 0);
                std::vector<uint32_t> wSeedDist(wPos.size(), 0);
                wSrcVert.assign(wPos.size(), UINT32_MAX);
                // Seed ONLY from clean, high-confidence, occlusion-guarded cardinal pixels whenever the sheet has
                // cardinal views (so differently-posed oblique 3/4 drawings NEVER contaminate harmonic base colors!):
                // stage 0: anterior/posterior (front/rear), stage 1: lateral (profile & mirrored profile, deferred on central
                // head/torso core whenever front/rear sees the surface cleanly!), stage 2: oblique (fallback only if no cardinals).
                bool hasCardinalSeed = false;
                for (const auto& sv : seen)
                    if (sv.isCardinal) hasCardinalSeed = true;
                const int maxSeedStage = hasCardinalSeed ? 2 : 3;
                parallelFor(wPos.size(), [&](size_t v) {
                    const Vec3 nrm = wNormUnit[v];
                    const double coreT = 1.0 - smoothstep01(0.065 * mBodyH, 0.105 * mBodyH, std::abs(wPos[v].x - mXSym));
                    double rgb[3] = {0, 0, 0}, tot = 0, maxCardVis = 0, maxAntPostVis = 0, maxFrontVis = 0;
                    for (int stage = 0; stage < maxSeedStage; ++stage) {
                        const double faceFade = evalLatFaceFade(wPos[v], nrm, maxFrontVis);
                        const double obGate = (stage == 2) ? ((1.0 - smoothstep01(0.03, 0.20, maxCardVis)) * faceFade) : 1.0;
                        if (obGate <= 1e-4) continue;
                        const double latCoreFade = (stage == 1) ? ((1.0 - coreT * smoothstep01(0.55, 0.78, maxAntPostVis)) * faceFade) : 1.0;
                        for (int mirror = 0; mirror < 2; ++mirror)
                            for (size_t i = 0; i < views.size(); ++i) {
                                const bool isAntPost = seen[i].isCardinal && !seen[i].isLateral;
                                if (stage == 0 && !isAntPost) continue;
                                if (stage == 1 && !seen[i].isLateral) continue;
                                if (stage == 2 && seen[i].isCardinal) continue;
                                if (seen[i].isLateral && !mirror && (latTrust[i] <= 1e-4 || latDemoted[i])) continue;
                                if (mirror && (!allowMirror[i] || ownIndex >= 0)) continue;
                                double mirrorSide = 1.0;
                                if (mirror && seen[i].isLateral) {
                                    const double sgnLatX = seen[i].toward.x > 0.0 ? 1.0 : -1.0;
                                    mirrorSide = smoothstep01(0.06 * mBodyH, 0.16 * mBodyH, -(wPos[v].x - mXSym) * sgnLatX);
                                    if (mirrorSide <= 1e-4) continue;
                                } else if (mirror && tot >= 0.03) {
                                    continue;
                                }
                                Vec3 q = wPos[v], n = nrm;
                                if (mirror) q = mirrored(q), n.x = -n.x;
                                const double facing = dot(n, seen[i].toward);
                                if (facing < (mirror && seen[i].isLateral ? 0.18 : 0.30)) continue;
                                const ReviewCamera& cam = views[i].camera;
                                const double fx = cam.originX + dot(q, seen[i].right) * cam.pixelsPerMeter - .5;
                                const double fy = cam.originY - dot(q, cam.up) * cam.pixelsPerMeter - .5;
                                const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                                if (ix < 1 || iy < 1 || ix >= cam.width - 2 || iy >= cam.height - 2) continue;
                                const size_t W = size_t(cam.width);
                                const size_t k = size_t(iy) * W + size_t(ix);
                                if (!seen[i].figure[k] || !seen[i].figure[k + 1] || !seen[i].figure[k + W] || !seen[i].figure[k + W + 1]) continue;
                                if (!seen[i].raster.covered(ix, iy) || !seen[i].raster.covered(ix + 1, iy) ||
                                    !seen[i].raster.covered(ix, iy + 1) || !seen[i].raster.covered(ix + 1, iy + 1)) continue;
                                if (seen[i].isLateral && !seen[i].farPropMask.empty() && seen[i].farPropMask[k]) {
                                    if (!mirror && (wPos[v].x - mXSym) * seen[i].toward.x > 0.02) continue;
                                    if (mirror && seen[i].farPropMinX <= seen[i].farPropMaxX &&
                                        (wPos[v].x < seen[i].farPropMinX - 0.012 || wPos[v].x > seen[i].farPropMaxX + 0.012))
                                        continue;
                                }
                                const double zAt = dot(q, seen[i].toward);
                                const double maxCornerD = double(std::max({seen[i].raster.depth[k], seen[i].raster.depth[k + 1],
                                                                           seen[i].raster.depth[k + W], seen[i].raster.depth[k + W + 1]}));
                                if (zAt < maxCornerD - (mirror ? 0.014 : 0.010)) continue;
                                const double slopeTan = std::min(2.2, std::sqrt(std::max(0.0, 1.0 - facing * facing)) / std::max(facing, 0.15));
                                if (zAt < double(seen[i].nearby[k]) - 0.022 - (4.0 * seen[i].pxScale / cam.pixelsPerMeter) * slopeTan) continue;
                                if (owners[i][k] >= 0 && owners[i][k] != ownIndex) continue;
                                const double tx = fx - ix, ty = fy - iy;
                                const double feather = bilerpF(seen[i].edgeFeather, k, W, tx, ty);
                                const double of = bilerpF(seen[i].occlFeather, k, W, tx, ty);
                                if (feather < 0.68 || of < 0.68) continue;
                                double viewW = seen[i].isCardinal ? 2.0 : (0.40 * obGate);
                                if (seen[i].isLateral && !mirror) viewW *= latCoreFade * latTrust[i];
                                if (viewW <= 1e-4) continue;
                                const double w = mirrorSide * viewW * std::pow(facing, mirror ? 3.0 : 3.4) * feather * of;
                                const double cVis = mirrorSide * facing * feather * of;
                                if (seen[i].isCardinal) maxCardVis = std::max(maxCardVis, cVis);
                                if (isAntPost && !mirror) {
                                    maxAntPostVis = std::max(maxAntPostVis, cVis);
                                    if (seen[i].toward.z >= 0.90) maxFrontVis = std::max(maxFrontVis, cVis);
                                }
                                // Vertically aligned color lookup for mirrored lateral views (geometric visibility already verified above)
                                double fyC = fy;
                                if (mirror && seen[i].isLateral) {
                                    const double dyM = evalMirrorDy(i, wPos[v].y);
                                    if (std::abs(dyM) > 1e-5) {
                                        const double candY = fy + dyM * cam.pixelsPerMeter;
                                        const int ciy = int(std::floor(candY));
                                        if (ciy < 1 || ciy >= cam.height - 2) continue;
                                        const size_t ck = size_t(ciy) * W + size_t(ix);
                                        if (!seen[i].figure[ck] || !seen[i].figure[ck + 1] || !seen[i].figure[ck + W] || !seen[i].figure[ck + W + 1] ||
                                            seen[i].edgeFeather[ck] < 0.40f)
                                            continue;
                                        fyC = candY;
                                    }
                                }
                                const int iyC = int(std::floor(fyC));
                                const double tyC = fyC - iyC;
                                const size_t kC = size_t(iyC) * W + size_t(ix);
                                for (int c = 0; c < 3; ++c) {
                                    auto sample = [&](size_t j) { return srgbToLinear(views[i].rgba[j * 4 + size_t(c)] / 255.0); };
                                    rgb[c] += w * ((sample(kC) * (1 - tx) + sample(kC + 1) * tx) * (1 - tyC) +
                                                   (sample(kC + W) * (1 - tx) + sample(kC + W + 1) * tx) * tyC);
                                }
                                tot += w;
                            }
                    }
                    if (tot >= 0.02) {
                        wCol[v] = {rgb[0] / tot, rgb[1] / tot, rgb[2] / tot};
                        known[v] = 1;
                        wSrcVert[v] = uint32_t(v);
                    }
                });
                // Real 3D geometric Ambient Occlusion (16 deterministic Fibonacci-hemisphere cosine-weighted rays via BVH,
                // smoothed 2 passes) + guide-layer ID tagging for zero cross-part color bleed during occluded fill!
                wAO.assign(wPos.size(), 1.f);
                if (!wTris.empty()) {
                    detail::RayTriBVH meshBvh(wPos, wTris);
                    const double aoMin = std::max(0.002, 0.0035 * mBodyH);
                    const double aoMax = std::max(0.06, 0.14 * mBodyH);
                    constexpr int kAoRays = 16;
                    constexpr double kGolden = 2.39996322972865332;
                    parallelFor(wPos.size(), [&](size_t v) {
                        const Vec3 p = wPos[v], n = wNormUnit[v];
                        const Vec3 up = std::abs(n.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                        const Vec3 t1 = normalized(cross(up, n));
                        const Vec3 t2 = cross(n, t1);
                        const double rot = double((v * 2654435761u) & 0xFFFFu) * (2.0 * kPi / 65536.0);
                        int open = 0;
                        const Vec3 orig = p + n * aoMin;
                        for (int r = 0; r < kAoRays; ++r) {
                            const double u = (double(r) + 0.5) / double(kAoRays);
                            const double sinT = std::sqrt(1.0 - u);
                            const double cosT = std::sqrt(u);
                            const double phi = rot + double(r) * kGolden;
                            const Vec3 dir = t1 * (sinT * std::cos(phi)) + t2 * (sinT * std::sin(phi)) + n * cosT;
                            if (!meshBvh.anyHit(orig, dir, 0.0, aoMax)) ++open;
                        }
                        wAO[v] = float(double(open) / double(kAoRays));
                    });
                    for (int sp = 0; sp < 2; ++sp) {
                        std::vector<float> nxtAo = wAO;
                        parallelFor(wPos.size(), [&](size_t v) {
                            if (wAdj[v].empty()) return;
                            double sum = double(wAO[v]) * 2.0, wt = 2.0;
                            for (uint32_t nb : wAdj[v]) {
                                const double dn = std::max(0.0, dot(wNormUnit[v], wNormUnit[nb]));
                                const double w = 0.05 + 0.95 * dn * dn;
                                sum += w * double(wAO[nb]), wt += w;
                            }
                            nxtAo[v] = float(sum / wt);
                        });
                        wAO.swap(nxtAo);
                    }
                }
                std::vector<uint16_t> wGuideMesh;
                if (guide.bvh && !guide.scene.triangleMesh.empty()) {
                    wGuideMesh.assign(wPos.size(), uint16_t(0xFFFF));
                    parallelFor(wPos.size(), [&](size_t v) {
                        uint32_t gt = UINT32_MAX;
                        const double gd = guide.bvh->nearest(wPos[v], &gt);
                        if (gt < guide.scene.triangleMesh.size() && gd < 0.035) wGuideMesh[v] = guide.scene.triangleMesh[gt];
                    });
                }
                // Material-part-, crease-, & circumference-guarded harmonic diffusion:
                // - Cross-part guide boundaries get a 65x barrier so green hands never bleed onto black skirts!
                // - Sharp overhang creases (dot^6) stop dark neck scarves from bleeding up onto green chin undersides!
                // - Shadow-fringe vertices (very dark luma in deep AO creases) are downweighted so clean bright lit skin/cloth dominates!
                std::vector<double> wSeedWeight(wPos.size(), 1.0);
                for (size_t v = 0; v < wPos.size(); ++v) {
                    if (!known[v]) continue;
                    const double lum = 0.2126 * wCol[v][0] + 0.7152 * wCol[v][1] + 0.0722 * wCol[v][2];
                    const double darkPen = 0.28 + 0.72 * smoothstep01(0.015, 0.065, lum);
                    const double aoPen = 0.35 + 0.65 * smoothstep01(0.18, 0.55, double(wAO[v]));
                    wSeedWeight[v] = darkPen * aoPen;
                }
                auto edgeNormW = [&](uint32_t a, uint32_t b) -> double {
                    const double d = std::max(0.0, dot(wNormUnit[a], wNormUnit[b]));
                    const double d2 = d * d;
                    const Vec3 dp = wPos[a] - wPos[b];
                    const double dl2 = std::max(1e-12, dot(dp, dp));
                    const double horizW = 0.20 + 0.80 * (1.0 - (dp.y * dp.y) / dl2);
                    const double partW = (!wGuideMesh.empty() && wGuideMesh[a] != wGuideMesh[b]) ? 0.015 : 1.0;
                    const bool overFlip = (wNormUnit[a].y < -0.20 && wNormUnit[b].y > 0.08) ||
                                          (wNormUnit[b].y < -0.20 && wNormUnit[a].y > 0.08);
                    const double overW = overFlip ? 0.04 : 1.0;
                    return (0.004 + 0.996 * d2 * d2 * d2) * horizW * partW * overW;
                };
                std::vector<uint32_t> frontier, filled;
                for (size_t v = 0; v < wPos.size(); ++v) {
                    if (!known[v]) continue;
                    for (uint32_t nb : wAdj[v])
                        if (!known[nb] && !queued[nb]) queued[nb] = 1, frontier.push_back(nb);
                }
                uint32_t hop = 0;
                while (!frontier.empty()) {
                    ++hop;
                    struct RingItem {
                        uint32_t v, src;
                        std::array<double, 3> col;
                    };
                    std::vector<RingItem> ring;
                    ring.reserve(frontier.size());
                    for (uint32_t v : frontier) {
                        if (known[v]) continue;
                        std::array<double, 3> sum{0, 0, 0};
                        double cnt = 0, bestW = -1.0;
                        uint32_t src = UINT32_MAX;
                        for (uint32_t nb : wAdj[v])
                            if (known[nb]) {
                                const double we = edgeNormW(v, nb) * wSeedWeight[nb];
                                for (int c = 0; c < 3; ++c) sum[size_t(c)] += we * wCol[nb][size_t(c)];
                                if (we > bestW && wSrcVert[nb] != UINT32_MAX) bestW = we, src = wSrcVert[nb];
                                cnt += we;
                            }
                        if (cnt > 0) ring.push_back({v, src, {sum[0] / cnt, sum[1] / cnt, sum[2] / cnt}});
                    }
                    if (ring.empty()) break;
                    std::vector<uint32_t> nextF;
                    for (const auto& item : ring) {
                        wCol[item.v] = item.col;
                        known[item.v] = 1;
                        wSrcVert[item.v] = item.src;
                        wSeedDist[item.v] = hop;
                        wSeedWeight[item.v] = 1.0;
                        filled.push_back(item.v);
                        for (uint32_t nb : wAdj[item.v])
                            if (!known[nb] && !queued[nb]) queued[nb] = 1, nextF.push_back(nb);
                    }
                    frontier = std::move(nextF);
                }
                for (int pass = 0; pass < 36 && !filled.empty(); ++pass) {
                    std::vector<std::array<double, 3>> nextCol = wCol;
                    for (uint32_t v : filled) {
                        std::array<double, 3> sum{0, 0, 0};
                        double cnt = 0;
                        for (uint32_t nb : wAdj[v])
                            if (known[nb]) {
                                const double we = edgeNormW(v, nb) * wSeedWeight[nb];
                                for (int c = 0; c < 3; ++c) sum[size_t(c)] += we * wCol[nb][size_t(c)];
                                cnt += we;
                            }
                        if (cnt > 0) nextCol[v] = {sum[0] / cnt, sum[1] / cnt, sum[2] / cnt};
                    }
                    wCol = std::move(nextCol);
                }
                // Ground deep occluded pockets cleanly using gentle geometric BVH AO (texelAO carries full occlusion in ORM).
                for (uint32_t v : filled) {
                    const double aoMod = 0.89 + 0.11 * std::clamp(double(wAO[v]), 0.0, 1.0);
                    for (int c = 0; c < 3; ++c) wCol[v][size_t(c)] *= aoMod;
                }
                // Any disconnected island with zero direct view hits takes the nearest known 3D colour, never neutral grey.
                std::vector<uint32_t> knownIdx;
                knownIdx.reserve(wPos.size());
                for (size_t v = 0; v < wPos.size(); ++v)
                    if (known[v]) knownIdx.push_back(uint32_t(v));
                if (!knownIdx.empty()) {
                    const size_t step = std::max<size_t>(1, knownIdx.size() / 4096);
                    for (size_t v = 0; v < wPos.size(); ++v) {
                        if (known[v]) continue;
                        double bestD2 = 1e300;
                        uint32_t bestU = knownIdx[0];
                        for (size_t s = 0; s < knownIdx.size(); s += step) {
                            const uint32_t u = knownIdx[s];
                            const Vec3 d = wPos[v] - wPos[u];
                            const double d2 = dot(d, d);
                            if (d2 < bestD2) bestD2 = d2, bestU = u;
                        }
                        wCol[v] = wCol[bestU];
                        wSrcVert[v] = wSrcVert[bestU];
                        known[v] = 1;
                    }
                }
                for (size_t v = 0; v < wPos.size(); ++v) {
                    if (known[v])
                        pointColour[wKey[v]] = {float(std::clamp(wCol[v][0], 0.0040, 0.94)),
                                                float(std::clamp(wCol[v][1], 0.0040, 0.94)),
                                                float(std::clamp(wCol[v][2], 0.0040, 0.94))};
                }
            }
            std::array<float, 3> meanFallback{.04f, .038f, .036f};
            if (!pointColour.empty()) {
                double sr = 0, sg = 0, sb = 0;
                for (const auto& kv : pointColour) sr += kv.second[0], sg += kv.second[1], sb += kv.second[2];
                const double inv = 1.0 / double(pointColour.size());
                meanFallback = {float(sr * inv), float(sg * inv), float(sb * inv)};
            }
            // Pre-map each UV-unwrapped vertex to its clean harmonic base colour, baked 3D BVH AO & welded exemplar anchor index.
            std::vector<std::array<float, 3>> flatBase(flat.positions.size(), meanFallback);
            std::vector<float> flatAO(flat.positions.size(), 1.0f);
            std::vector<uint32_t> flatWeld(flat.positions.size(), UINT32_MAX);
            std::vector<uint32_t> flatSrcVert(flat.positions.size(), UINT32_MAX);
            for (size_t v = 0; v < flat.positions.size(); ++v) {
                const auto k = keyOf(flat.positions[v]);
                const auto found = pointColour.find(k);
                if (found != pointColour.end()) flatBase[v] = found->second;
                if (!weldMap.empty()) {
                    const auto wit = weldMap.find(k);
                    if (wit != weldMap.end()) {
                        flatWeld[v] = wit->second;
                        if (wit->second < wSrcVert.size()) flatSrcVert[v] = wSrcVert[wit->second];
                        if (wit->second < wAO.size()) flatAO[v] = wAO[wit->second];
                    }
                }
            }

            const int size = options.size;
            const size_t nTex = size_t(size) * size_t(size);
            std::vector<float> paint(nTex * 3, 0.f);
            std::vector<float> basePaint(nTex * 3, 0.f);
            std::vector<float> visConf(nTex, 0.f);
            std::vector<float> texelPos(nTex * 3, 0.f);
            std::vector<int8_t> texelNorm(nTex * 3, 0);
            std::vector<uint8_t> texelAO(nTex, 255);
            std::vector<uint32_t> texelSrcVert(nTex, UINT32_MAX);
            std::vector<std::array<int16_t, 2>> cleanVertUv(wSrcVert.size(), {int16_t(-1), int16_t(-1)});
            std::vector<uint8_t> shadingMap(nTex * 3, 0); // tangent-space normal map
            for (size_t i = 0; i < shadingMap.size(); i += 3) shadingMap[i] = 128, shadingMap[i + 1] = 128, shadingMap[i + 2] = 255;
            const auto fullDetail = detail.find(name);
            const bool hasDetail = fullDetail != detail.end();
            const bool bake = (hasDetail || options.shadingBump > 0) && flat.tangents.size() == flat.positions.size();
            size_t baked = 0;
            // done states: 0=untouched, 1=gutter fallback, 2=gutter drawing, 3=inside fallback, 4=inside drawing
            std::vector<uint8_t> done(nTex, 0);
            std::vector<float> texelGuideRough(guide.bvh ? nTex : 0, -1.f);
            std::vector<float> texelGuideMetal(guide.bvh ? nTex : 0, 0.f);
            size_t fromDrawings = 0, painted = 0;
            for (size_t t = 0; t + 2 < flat.triangles.size(); t += 3) {
                const uint32_t i0 = flat.triangles[t], i1 = flat.triangles[t + 1], i2 = flat.triangles[t + 2];
                const double ax = flat.uvs[i0][0] * size, ay = flat.uvs[i0][1] * size, bx = flat.uvs[i1][0] * size, by = flat.uvs[i1][1] * size, cx = flat.uvs[i2][0] * size, cy = flat.uvs[i2][1] * size;
                const double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                const std::array<float, 3>& f0 = flatBase[i0], &f1 = flatBase[i1], &f2 = flatBase[i2];
                if (std::fabs(area) < 1e-9) {
                    const int cxp = std::clamp(int(std::floor((ax + bx + cx) / 3.0)), 0, size - 1);
                    const int cyp = std::clamp(int(std::floor((ay + by + cy) / 3.0)), 0, size - 1);
                    const size_t texel = size_t(cyp) * size_t(size) + size_t(cxp);
                    if (done[texel] == 0) {
                        for (int c = 0; c < 3; ++c) {
                            const float col = float(std::clamp(double(f0[size_t(c)] + f1[size_t(c)] + f2[size_t(c)]) / 3.0, 0.0072, 0.94));
                            paint[texel * 3 + size_t(c)] = col;
                            basePaint[texel * 3 + size_t(c)] = col;
                        }
                        const Vec3 at = (flat.positions[i0] + flat.positions[i1] + flat.positions[i2]) * (1.0 / 3.0);
                        texelPos[texel * 3] = float(at.x), texelPos[texel * 3 + 1] = float(at.y), texelPos[texel * 3 + 2] = float(at.z);
                        const Vec3 fn = normalized(flat.normals[i0] + flat.normals[i1] + flat.normals[i2]);
                        texelNorm[texel * 3] = int8_t(std::lround(std::clamp(fn.x, -1.0, 1.0) * 127.0));
                        texelNorm[texel * 3 + 1] = int8_t(std::lround(std::clamp(fn.y, -1.0, 1.0) * 127.0));
                        texelNorm[texel * 3 + 2] = int8_t(std::lround(std::clamp(fn.z, -1.0, 1.0) * 127.0));
                        const float aoAvg = (flatAO[i0] + flatAO[i1] + flatAO[i2]) * (1.f / 3.f);
                        texelAO[texel] = uint8_t(std::lround(std::clamp(0.35f + 0.65f * aoAvg, 0.32f, 1.0f) * 255.0f));
                        texelSrcVert[texel] = flatSrcVert[i0];
                        visConf[texel] = 0.f;
                        done[texel] = 3;
                    }
                    continue;
                }
                const int x0 = std::max(0, int(std::floor(std::min({ax, bx, cx})) - 1)), x1 = std::min(size - 1, int(std::ceil(std::max({ax, bx, cx})) + 1));
                const int y0 = std::max(0, int(std::floor(std::min({ay, by, cy})) - 1)), y1 = std::min(size - 1, int(std::ceil(std::max({ay, by, cy})) + 1));
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x) {
                        const double px = x + .5, py = y + .5;
                        double wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area, wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area, wc = 1 - wa - wb;
                        const bool inside = wa >= 0 && wb >= 0 && wc >= 0;
                        const size_t texel = size_t(y) * size_t(size) + size_t(x);
                        if (!inside && (done[texel] >= 2 || std::min({wa, wb, wc}) < -.8)) continue;
                        if (inside && done[texel] == 4) continue;
                        // Clamp barycentrics onto the triangle so gutter-padding texels never extrapolate behind depth buffers.
                        double cwa = std::max(0.0, wa), cwb = std::max(0.0, wb), cwc = std::max(0.0, wc);
                        const double cwSum = cwa + cwb + cwc;
                        if (cwSum > 1e-12) cwa /= cwSum, cwb /= cwSum, cwc /= cwSum;
                        else cwa = 1.0 / 3.0, cwb = 1.0 / 3.0, cwc = 1.0 / 3.0;
                        const Vec3 at = flat.positions[i0] * cwa + flat.positions[i1] * cwb + flat.positions[i2] * cwc;
                        const Vec3 normal = normalized(flat.normals[i0] * cwa + flat.normals[i1] * cwb + flat.normals[i2] * cwc);
                        double lowSum[3] = {0, 0, 0}, total = 0, directTotal = 0, maxClean = 0, maxCardVis = 0, maxAntPostVis = 0, maxFrontVis = 0, maxEffVis = 0;
                        bool hasMirrorSample = false;
                        Vec3 tiltSum{0, 0, 0};
                        double tiltWeight = 0;
                        struct Sample {
                            double c[3], low[3], hf[3], w;
                            Vec3 tilt;
                        };
                        Sample samples[32];
                        int nSamples = 0;
                        const double coreT = 1.0 - smoothstep01(0.065 * mBodyH, 0.105 * mBodyH, std::abs(at.x - mXSym));
                        auto linToSrgbD = [](double v) {
                            v = std::clamp(v, 0.0, 1.0);
                            return v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
                        };
                        const double baseSrgb[3] = {
                            linToSrgbD(double(f0[0] * cwa + f1[0] * cwb + f2[0] * cwc)),
                            linToSrgbD(double(f0[1] * cwa + f1[1] * cwb + f2[1] * cwc)),
                            linToSrgbD(double(f0[2] * cwa + f1[2] * cwb + f2[2] * cwc))};
                        const double baseSum = baseSrgb[0] + baseSrgb[1] + baseSrgb[2] + 0.08;
                        const double baseChr[3] = {baseSrgb[0] / baseSum, baseSrgb[1] / baseSum, baseSrgb[2] / baseSum};
                        const double baseLum = 0.2126 * baseSrgb[0] + 0.7152 * baseSrgb[1] + 0.0722 * baseSrgb[2];
                        bool hasCardinalTex = false;
                        for (const auto& sv : seen)
                            if (sv.isCardinal) hasCardinalTex = true;
                        double apLowSum[3] = {0.0, 0.0, 0.0}, apLowW = 0.0;
                        // Three-stage C1 visibility hierarchy:
                        // stage 0: anterior/posterior views (front/rear) paint face, eyes, mouth, chest, & carapace cleanly first.
                        // stage 1: lateral views (profile/mirrored-profile) paint arms, side cheeks, & side walls cleanly,
                        //          yielding inside the anterior face volume & central core where front/rear owns the features!
                        // stage 2: oblique views (3/4) fill strictly true cardinal blind spots (zero double-exposed face features!).
                        for (int stage = 0; stage < 3; ++stage) {
                            const double faceFade = evalLatFaceFade(at, normal, maxFrontVis);
                            const double obGate = (stage == 2) ? ((1.0 - smoothstep01(0.03, 0.20, maxCardVis)) * faceFade) : 1.0;
                            if (obGate <= 1e-4) continue;
                            const double latCoreFade = (stage == 1) ? ((1.0 - coreT * smoothstep01(0.55, 0.78, maxAntPostVis)) * faceFade) : 1.0;
                            for (int mirror = 0; mirror < 2; ++mirror) {
                                const double fallbackMirrorGate = mirror ? (1.0 - smoothstep01(0.03, 0.24, directTotal)) : 1.0;
                                for (size_t i = 0; i < views.size(); ++i) {
                                    const bool isAntPost = seen[i].isCardinal && !seen[i].isLateral;
                                    if (stage == 0 && !isAntPost) continue;
                                    if (stage == 1 && !seen[i].isLateral) continue;
                                    if (stage == 2 && seen[i].isCardinal) continue;
                                    if (seen[i].isLateral && !mirror && latTrust[i] <= 1e-4) continue;
                                    if (mirror && (!allowMirror[i] || ownIndex >= 0)) continue;
                                    double mirrorWeight = 1.0;
                                    if (mirror) {
                                        if (seen[i].isLateral) {
                                            const double sgnLatX = seen[i].toward.x > 0.0 ? 1.0 : -1.0;
                                            mirrorWeight = 0.95 * smoothstep01(0.06 * mBodyH, 0.16 * mBodyH, -(at.x - mXSym) * sgnLatX);
                                        } else {
                                            mirrorWeight = 0.85 * fallbackMirrorGate;
                                        }
                                        if (mirrorWeight <= 1e-4) continue;
                                    }
                                    Vec3 q = at, n = normal;
                                    if (mirror) q = mirrored(q), n.x = -n.x;
                                    const double facing = dot(n, seen[i].toward);
                                    const double minFac = (mirror && seen[i].isLateral) ? 0.14 : 0.08;
                                    if (facing < minFac) continue;
                                    const ReviewCamera& camera = views[i].camera;
                                    const double fx = camera.originX + dot(q, seen[i].right) * camera.pixelsPerMeter - .5;
                                    const double fy = camera.originY - dot(q, camera.up) * camera.pixelsPerMeter - .5;
                                    const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
                                    if (ix < 1 || iy < 1 || ix >= camera.width - 2 || iy >= camera.height - 2) continue;
                                    const size_t W = size_t(camera.width);
                                    const size_t k = size_t(iy) * W + size_t(ix);
                                    if (!seen[i].figure[k] || !seen[i].figure[k + 1] || !seen[i].figure[k + W] || !seen[i].figure[k + W + 1]) continue;
                                    if (!seen[i].raster.covered(ix, iy) || !seen[i].raster.covered(ix + 1, iy) ||
                                        !seen[i].raster.covered(ix, iy + 1) || !seen[i].raster.covered(ix + 1, iy + 1)) continue;
                                    if (seen[i].isLateral && !seen[i].farPropMask.empty() && seen[i].farPropMask[k]) {
                                        if (!mirror && (at.x - mXSym) * seen[i].toward.x > 0.02) continue;
                                        if (mirror && seen[i].farPropMinX <= seen[i].farPropMaxX &&
                                            (at.x < seen[i].farPropMinX - 0.012 || at.x > seen[i].farPropMaxX + 0.012))
                                            continue;
                                    }
                                    const double tx = fx - ix, ty = fy - iy;
                                    const double zAt = dot(q, seen[i].toward);
                                    const double dBilerp = bilerpF(seen[i].raster.depth, k, W, tx, ty);
                                    const double maxCornerD = double(std::max({seen[i].raster.depth[k], seen[i].raster.depth[k + 1],
                                                                               seen[i].raster.depth[k + W], seen[i].raster.depth[k + W + 1]}));
                                    const double depthSlack = mirror ? 0.014 : 0.010;
                                    const double wDepth = smoothstep01(-depthSlack, -0.001, zAt - dBilerp) *
                                                          smoothstep01(-depthSlack - 0.002, -0.002, zAt - maxCornerD);
                                    if (wDepth <= 1e-4) continue;
                                    const double slopeTan = std::min(2.2, std::sqrt(std::max(0.0, 1.0 - facing * facing)) / std::max(facing, 0.14));
                                    // Tight 4-px nearby radius + 22 mm base blocks overhanging hood/rim dark shadows while
                                    // never falsely occluding smooth recessed eye sockets beside the nose bridge!
                                    const double nbMargin = 0.022 + (4.0 * seen[i].pxScale / camera.pixelsPerMeter) * slopeTan;
                                    const double nbBilerp = bilerpF(seen[i].nearby, k, W, tx, ty);
                                    const double wNearby = smoothstep01(-nbMargin, -nbMargin + 0.014, zAt - nbBilerp);
                                    if (wNearby <= 1e-4) continue;
                                    if (owners[i][k] >= 0 && owners[i][k] != ownIndex) continue;
                                    const double feather = bilerpF(seen[i].edgeFeather, k, W, tx, ty);
                                    const double of = bilerpF(seen[i].occlFeather, k, W, tx, ty);
                                    if (feather <= 1e-4 || of <= 1e-4) continue;
                                    const double wFace = smoothstep01(minFac, minFac + 0.28, facing) * std::pow(facing, mirror ? 3.0 : 3.4);
                                    double viewW = seen[i].isCardinal ? 2.0 : (0.45 * obGate);
                                    if (seen[i].isLateral && !mirror) viewW *= latCoreFade * latTrust[i];
                                    if (viewW <= 1e-5) continue;
                                    const double cleanGate = feather * of * wDepth * wNearby;
                                    double w = mirrorWeight * viewW * wFace * cleanGate;
                                    if (w <= 1e-5) continue;
                                    double fyCol = fy;
                                    if (mirror && seen[i].isLateral) {
                                        const double dyM = evalMirrorDy(i, at.y);
                                        if (std::abs(dyM) > 1e-5) {
                                            const double candY = fy + dyM * camera.pixelsPerMeter;
                                            const int ciy = int(std::floor(candY));
                                            if (ciy < 1 || ciy >= camera.height - 2) continue;
                                            const size_t ck = size_t(ciy) * W + size_t(ix);
                                            if (!seen[i].figure[ck] || !seen[i].figure[ck + 1] || !seen[i].figure[ck + W] || !seen[i].figure[ck + W + 1])
                                                continue;
                                            const double cty = candY - double(ciy);
                                            // Guard shifted mirrored lookup on outer silhouette edgeFeather (not occlFeather, which
                                            // guards recessed background surfaces behind foreground limbs rather than the limb itself!).
                                            const double cEf = bilerpF(seen[i].edgeFeather, ck, W, tx, cty);
                                            const double shiftGate = smoothstep01(0.05, 0.45, cEf);
                                            if (shiftGate <= 1e-4) continue;
                                            w *= shiftGate;
                                            if (w <= 1e-5) continue;
                                            fyCol = candY;
                                        }
                                    }
                                    const double ufx = (fx + 0.5) * double(seen[i].hrScale) - 0.5;
                                    const double ufy = (fyCol + 0.5) * double(seen[i].hrScale) - 0.5;
                                    Sample sm{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, w, {0, 0, 0}};
                                    bilerp3(seen[i].hrLow, seen[i].hrW, seen[i].hrH, ufx, ufy, sm.low);
                                    double obMatGate = 1.0;
                                    if (isAntPost && !mirror) {
                                        apLowSum[0] += w * sm.low[0];
                                        apLowSum[1] += w * sm.low[1];
                                        apLowSum[2] += w * sm.low[2];
                                        apLowW += w;
                                    } else if (seen[i].isLateral && !mirror &&
                                               (latDemoted[i] || (apLowW > 1e-4 && maxAntPostVis > 0.10 &&
                                                                  (facing < 0.80 || (at.y - mYMin) / mBodyH >= 0.72)))) {
                                        // Cross-view lateral consistency guard:
                                        // - For a demoted (semi-mirrored) lateral view, ALWAYS check against BOTH front/rear
                                        //   AND the pure uncontaminated harmonic base material (`baseChr`/`baseLum`): accepts
                                        //   crisp matching regions (right hair, right shoulder, right stocking) while 100%
                                        //   blocking contradictory mirrored overlays (purple dress on tucked forearm, fake thigh slit)!
                                        // - For normal lateral views, guards overlapping cheeks/transitions against conflicting front/rear!
                                        const double jSum = sm.low[0] + sm.low[1] + sm.low[2] + 0.08;
                                        const double jLum = 0.2126 * sm.low[0] + 0.7152 * sm.low[1] + 0.0722 * sm.low[2];
                                        double latConflict = 0.0;
                                        if (apLowW > 1e-4 && (latDemoted[i] || maxAntPostVis > 0.10)) {
                                            const double ar[3] = {apLowSum[0] / apLowW, apLowSum[1] / apLowW, apLowSum[2] / apLowW};
                                            const double aSum = ar[0] + ar[1] + ar[2] + 0.08;
                                            const double cd = std::abs(sm.low[0] / jSum - ar[0] / aSum) +
                                                              std::abs(sm.low[1] / jSum - ar[1] / aSum) +
                                                              std::abs(sm.low[2] / jSum - ar[2] / aSum);
                                            const double aLum = 0.2126 * ar[0] + 0.7152 * ar[1] + 0.0722 * ar[2];
                                            latConflict = std::max(latConflict, std::max(cd * 1.45, std::abs(jLum - aLum) * 0.90));
                                        }
                                        if (latDemoted[i]) {
                                            // Only check against harmonic baseChr where front/rear also sees the surface
                                            // (pure lateral blind spots like right ponytail/ear/cheek should paint directly
                                            // from the side drawing instead of inheriting harmonic skin/shadow bleed!).
                                            const double apBaseW = smoothstep01(0.06, 0.22, maxAntPostVis);
                                            if (apBaseW > 1e-4) {
                                                const double bCd = std::abs(sm.low[0] / jSum - baseChr[0]) +
                                                                   std::abs(sm.low[1] / jSum - baseChr[1]) +
                                                                   std::abs(sm.low[2] / jSum - baseChr[2]);
                                                latConflict = std::max(latConflict, apBaseW * std::max(bCd * 1.55, std::abs(jLum - baseLum) * 0.95));
                                            }
                                        }
                                        const bool strictGate = latDemoted[i] || ((at.y - mYMin) / mBodyH >= 0.72);
                                        obMatGate = 1.0 - (latDemoted[i] ? 1.0 : 0.98) *
                                                              smoothstep01(strictGate ? 0.095 : 0.13, strictGate ? 0.175 : 0.25, latConflict);
                                        w *= obMatGate;
                                        sm.w = w;
                                        if (w <= 1e-5) continue;
                                    } else if (!seen[i].isCardinal && hasCardinalTex) {
                                        // Guard non-cardinal oblique views (e.g. 3/4 drawings with slightly shifted limbs)
                                        // against splattering a different foreground material (like a green hand) onto a
                                        // recessed cardinal blind spot (like a dark cloth skirt)!
                                        const double jSum = sm.low[0] + sm.low[1] + sm.low[2] + 0.08;
                                        const double chromaDiff = std::abs(sm.low[0] / jSum - baseChr[0]) +
                                                                  std::abs(sm.low[1] / jSum - baseChr[1]) +
                                                                  std::abs(sm.low[2] / jSum - baseChr[2]);
                                        const double jLum = 0.2126 * sm.low[0] + 0.7152 * sm.low[1] + 0.0722 * sm.low[2];
                                        const double obConflict = std::max(chromaDiff * 1.55, std::abs(jLum - baseLum) * 0.90);
                                        obMatGate = 1.0 - smoothstep01(0.075, 0.155, obConflict);
                                        w *= obMatGate;
                                        sm.w = w;
                                        if (w <= 1e-5) continue;
                                    }
                                    const double cVis = mirrorWeight * facing * cleanGate * obMatGate;
                                    if (seen[i].isCardinal) maxCardVis = std::max(maxCardVis, cVis);
                                    if (isAntPost && !mirror) {
                                        maxAntPostVis = std::max(maxAntPostVis, cVis);
                                        if (seen[i].toward.z >= 0.90) maxFrontVis = std::max(maxFrontVis, cVis);
                                    }
                                    maxEffVis = std::max(maxEffVis, cVis);
                                    if (mirror) hasMirrorSample = true;
                                    maxClean = std::max(maxClean, cleanGate);
                                    if (!seen[i].relief.empty() && (!mirror || seen[i].isLateral) && seen[i].edgeFeather[k] >= 0.90f && seen[i].occlFeather[k] >= 0.85f) {
                                        const int uix = std::clamp(int(std::floor(ufx)), 1, seen[i].hrW - 3);
                                        const int uiy = std::clamp(int(std::floor(ufy)), 1, seen[i].hrH - 3);
                                        const double utx = std::clamp(ufx - double(uix), 0.0, 1.0);
                                        const double uty = std::clamp(ufy - double(uiy), 0.0, 1.0);
                                        const size_t HW = size_t(seen[i].hrW);
                                        const size_t uk = size_t(uiy) * HW + size_t(uix);
                                        const std::vector<float>& h = seen[i].relief;
                                        const double gx = .5 * ((h[uk + 1] - h[uk - 1]) * (1.0 - uty) + (h[uk + HW + 1] - h[uk + HW - 1]) * uty);
                                        const double gy = .5 * ((h[uk + HW] - h[uk - HW]) * (1.0 - utx) + (h[uk + HW + 1] - h[uk - HW + 1]) * utx);
                                        Vec3 tl = (seen[i].right * gx - camera.up * gy) * (-options.shadingBump * double(seen[i].hrScale));
                                        if (mirror) tl.x = -tl.x;
                                        tl = tl - normal * dot(tl, normal);
                                        sm.tilt = tl;
                                    }
                                    sampleCatmullRom3(seen[i].hrRgb, seen[i].hrW, seen[i].hrH, ufx, ufy, sm.c);
                                    for (int c = 0; c < 3; ++c) {
                                        sm.hf[c] = sm.c[c] - sm.low[c];
                                        lowSum[c] += w * sm.low[c];
                                    }
                                    total += w;
                                    if (!mirror) directTotal += w;
                                    if (nSamples < 32) samples[nSamples++] = sm;
                                }
                            }
                        }
                        double finalLin[3] = {0, 0, 0};
                        if (nSamples > 0 && total > 0) {
                            double srgbFinal[3] = {0, 0, 0};
                            if (nSamples == 1) {
                                for (int c = 0; c < 3; ++c) srgbFinal[c] = samples[0].c[c];
                                tiltSum = samples[0].tilt * samples[0].w, tiltWeight = samples[0].w;
                            } else {
                                // Chromaticity-consensus C1 geometric multiband blending: silky cross-fade when
                                // views agree on material (e.g. cylindrical forearm wraps), while attenuating
                                // conflicting-material secondary views (e.g. hood shadow vs cheek, hand vs skirt)
                                // so multi-view overlap never produces double-exposed ghosting!
                                double meanLow[3] = {lowSum[0] / total, lowSum[1] / total, lowSum[2] / total}, mx = 0;
                                int bestJ = 0;
                                for (int j = 0; j < nSamples; ++j)
                                    if (samples[j].w > mx) mx = samples[j].w, bestJ = j;
                                const double bSum = samples[bestJ].low[0] + samples[bestJ].low[1] + samples[bestJ].low[2] + 0.08;
                                const double bChr[3] = {samples[bestJ].low[0] / bSum, samples[bestJ].low[1] / bSum, samples[bestJ].low[2] / bSum};
                                const double bLum = 0.2126 * samples[bestJ].low[0] + 0.7152 * samples[bestJ].low[1] + 0.0722 * samples[bestJ].low[2];
                                const double lowPow = options.sharpen > 0 ? std::min(options.sharpen, hasMirrorSample ? 1.5 : 2.0) : 0.0;
                                const double hfPow = options.sharpen > 0 ? std::max(options.sharpen, hasMirrorSample ? 5.2 : 6.4) : 0.0;
                                double accLow[3] = {0, 0, 0}, wLowSum = 0;
                                double accHf[3] = {0, 0, 0}, wHfSum = 0;
                                for (int j = 0; j < nSamples; ++j) {
                                    double conflictGate = 1.0;
                                    if (j != bestJ) {
                                        const double jSum = samples[j].low[0] + samples[j].low[1] + samples[j].low[2] + 0.08;
                                        const double chromaDiff = std::abs(samples[j].low[0] / jSum - bChr[0]) +
                                                                  std::abs(samples[j].low[1] / jSum - bChr[1]) +
                                                                  std::abs(samples[j].low[2] / jSum - bChr[2]);
                                        const double jLum = 0.2126 * samples[j].low[0] + 0.7152 * samples[j].low[1] + 0.0722 * samples[j].low[2];
                                        const double conflict = std::max(chromaDiff * 1.45, std::abs(jLum - bLum) * 0.85);
                                        conflictGate = 1.0 - 0.98 * smoothstep01(0.11, 0.24, conflict);
                                    }
                                    const double rel = samples[j].w / std::max(mx, 1e-12);
                                    const double wwLow = samples[j].w * conflictGate * (lowPow > 0 ? std::pow(rel, lowPow) : 1.0);
                                    const double wwHf = samples[j].w * conflictGate * (hfPow > 0 ? std::pow(rel, hfPow) : 1.0);
                                    for (int c = 0; c < 3; ++c) {
                                        accLow[c] += samples[j].low[c] * wwLow;
                                        accHf[c] += samples[j].hf[c] * wwHf;
                                    }
                                    tiltSum = tiltSum + samples[j].tilt * wwHf, tiltWeight += wwHf;
                                    wLowSum += wwLow, wHfSum += wwHf;
                                }
                                for (int c = 0; c < 3; ++c) {
                                    const double lb = wLowSum > 0 ? accLow[c] / wLowSum : meanLow[c];
                                    const double hb = wHfSum > 0 ? accHf[c] / wHfSum : 0.0;
                                    srgbFinal[c] = std::clamp(lb + hb, 0.0, 1.0);
                                }
                            }
                            for (int c = 0; c < 3; ++c) finalLin[c] = srgbToLinear(srgbFinal[c]);
                        }
                        if (tiltWeight <= 0)
                            for (int j = 0; j < nSamples; ++j) tiltSum = tiltSum + samples[j].tilt * samples[j].w, tiltWeight += samples[j].w;
                        // Require clear non-grazing visibility (`maxEffVis >= 0.14..0.36`) before trusting direct drawing pixels,
                        // and smoothly cross-fade grazing/occluded inner-limb & finger flanks into the clean harmonic base color
                        // instead of smearing silhouette ink lines sideways!
                        const double conf = (total > 1e-6) ? (smoothstep01(0.14, 0.36, maxEffVis) * smoothstep01(0.15, 0.65, maxClean)) : 0.0;
                        const bool hitDrawing = conf >= 0.50;
                        const uint8_t newState = inside ? (hitDrawing ? 4 : 3) : (hitDrawing ? 2 : 1);
                        if (newState < done[texel] || (newState == done[texel] && float(conf) <= visConf[texel])) continue;
                        const bool wasInside = done[texel] >= 3;
                        float* out = &paint[texel * 3];
                        float* bOut = &basePaint[texel * 3];
                        for (int c = 0; c < 3; ++c)
                            bOut[c] = float(std::clamp(double(f0[size_t(c)] * cwa + f1[size_t(c)] * cwb + f2[size_t(c)] * cwc), 0.0072, 0.94));
                        if (total > 1e-6) {
                            const double drawMix = smoothstep01(0.08, 0.58, conf);
                            for (int c = 0; c < 3; ++c)
                                out[c] = float(std::clamp(double(bOut[c]) * (1.0 - drawMix) + finalLin[c] * drawMix, 0.0072, 0.945));
                            if (inside && !wasInside && hitDrawing) ++fromDrawings;
                        } else {
                            for (int c = 0; c < 3; ++c) out[c] = bOut[c];
                        }
                        visConf[texel] = float(conf);
                        texelPos[texel * 3] = float(at.x);
                        texelPos[texel * 3 + 1] = float(at.y);
                        texelPos[texel * 3 + 2] = float(at.z);
                        texelNorm[texel * 3] = int8_t(std::lround(std::clamp(normal.x, -1.0, 1.0) * 127.0));
                        texelNorm[texel * 3 + 1] = int8_t(std::lround(std::clamp(normal.y, -1.0, 1.0) * 127.0));
                        texelNorm[texel * 3 + 2] = int8_t(std::lround(std::clamp(normal.z, -1.0, 1.0) * 127.0));
                        const float aoInterp = float(flatAO[i0] * cwa + flatAO[i1] * cwb + flatAO[i2] * cwc);
                        texelAO[texel] = uint8_t(std::lround(std::clamp(0.35f + 0.65f * aoInterp, 0.32f, 1.0f) * 255.0f));
                        const uint32_t domV = (cwa >= cwb && cwa >= cwc) ? i0 : ((cwb >= cwc) ? i1 : i2);
                        texelSrcVert[texel] = flatSrcVert[domV];
                        if (inside && conf >= 0.85) {
                            const uint32_t wv = flatWeld[domV];
                            if (wv < cleanVertUv.size() && cleanVertUv[wv][0] < 0) cleanVertUv[wv] = {int16_t(x), int16_t(y)};
                        }
                        if (bake) {
                            Vec3 fullNormal = normal;
                            const bool fromDetail = hasDetail && fullDetail->second.directionAt(at, normal, fullNormal);
                            Vec3 tilt = tiltWeight > 0 ? tiltSum * (1.0 / tiltWeight) : Vec3{0, 0, 0};
                            const double lean = std::sqrt(dot(tilt, tilt));
                            if (lean > .6) tilt = tilt * (.6 / lean);
                            if (lean > 1e-6) fullNormal = normalized(fullNormal + tilt);
                            if (fromDetail || lean > 1e-6) {
                                Vec3 along{0, 0, 0};
                                double hand = 0;
                                const uint32_t corner[3] = {i0, i1, i2};
                                const double weight3[3] = {cwa, cwb, cwc};
                                for (int k = 0; k < 3; ++k) {
                                    along = along + Vec3{flat.tangents[corner[k]][0], flat.tangents[corner[k]][1], flat.tangents[corner[k]][2]} * weight3[k];
                                    hand += weight3[k] * flat.tangents[corner[k]][3];
                                }
                                along = along - normal * dot(along, normal);
                                if (dot(along, along) > 1e-12) {
                                    along = normalized(along);
                                    const Vec3 across = cross(normal, along) * (hand < 0 ? -1.0 : 1.0);
                                    Vec3 local{dot(fullNormal, along), dot(fullNormal, across), std::max(.5, dot(fullNormal, normal))};
                                    local = normalized(local);
                                    uint8_t* mapped = &shadingMap[texel * 3];
                                    mapped[0] = uint8_t(std::lround((local.x * .5 + .5) * 255)), mapped[1] = uint8_t(std::lround((local.y * .5 + .5) * 255)),
                                    mapped[2] = uint8_t(std::lround((local.z * .5 + .5) * 255));
                                    if (inside && !wasInside) ++baked;
                                }
                            }
                        }
                        if (guide.bvh) {
                            uint32_t gt = UINT32_MAX;
                            guide.bvh->nearest(at, &gt);
                            if (gt != UINT32_MAX) {
                                double gr = 0.76, gm = 0.0;
                                guide.sample(gt, at, gr, gm);
                                texelGuideRough[texel] = float(gr);
                                texelGuideMetal[texel] = float(gm);
                            }
                        }
                        if (inside && !wasInside) ++painted;
                        done[texel] = newState;
                    }
            }
            // High-frequency exemplar texture synthesis for occluded & transition zones (arm shadows, behind hanging props,
            // under pouches, armpits): transfers real log-space fabric/leather/skin grain from adjacent clean visible texels
            // via C0-continuous mirrored patch offsets (and 3D-BFS cross-island fallback), then blends smoothly by visConf!
            if (size >= 256) {
                const int blurR = std::max(4, size / 280); // ~14 px at 4096
                std::vector<float> logC(nTex * 3, 0.f), rowSum(nTex * 3, 0.f), lowLog(nTex * 3, 0.f);
                std::vector<float> cleanM(nTex, 0.f), rowM(nTex, 0.f);
                parallelFor(nTex, [&](size_t i) {
                    if (done[i] >= 1 && visConf[i] >= 0.72f) {
                        cleanM[i] = 1.f;
                        for (int c = 0; c < 3; ++c) logC[i * 3 + size_t(c)] = std::log(std::max(paint[i * 3 + size_t(c)], 0.004f));
                    }
                });
                // Fast separable O(N) masked box blur (horizontal -> vertical)
                parallelFor(size_t(size), [&](size_t Y) {
                    const size_t row = Y * size_t(size);
                    double s0 = 0, s1 = 0, s2 = 0, sw = 0;
                    for (int x = 0; x <= std::min(blurR, size - 1); ++x) {
                        const size_t i = row + size_t(x);
                        s0 += logC[i * 3], s1 += logC[i * 3 + 1], s2 += logC[i * 3 + 2], sw += cleanM[i];
                    }
                    for (int x = 0; x < size; ++x) {
                        const size_t i = row + size_t(x);
                        if (sw > 1e-4) {
                            const double inv = 1.0 / sw;
                            rowSum[i * 3] = float(s0 * inv), rowSum[i * 3 + 1] = float(s1 * inv), rowSum[i * 3 + 2] = float(s2 * inv);
                            rowM[i] = 1.f;
                        }
                        const int addX = x + blurR + 1, subX = x - blurR;
                        if (addX < size) {
                            const size_t j = row + size_t(addX);
                            s0 += logC[j * 3], s1 += logC[j * 3 + 1], s2 += logC[j * 3 + 2], sw += cleanM[j];
                        }
                        if (subX >= 0) {
                            const size_t j = row + size_t(subX);
                            s0 -= logC[j * 3], s1 -= logC[j * 3 + 1], s2 -= logC[j * 3 + 2], sw -= cleanM[j];
                        }
                    }
                });
                parallelFor(size_t(size), [&](size_t X) {
                    double s0 = 0, s1 = 0, s2 = 0, sw = 0;
                    for (int y = 0; y <= std::min(blurR, size - 1); ++y) {
                        const size_t i = size_t(y) * size_t(size) + X;
                        s0 += rowSum[i * 3], s1 += rowSum[i * 3 + 1], s2 += rowSum[i * 3 + 2], sw += rowM[i];
                    }
                    for (int y = 0; y < size; ++y) {
                        const size_t i = size_t(y) * size_t(size) + X;
                        if (sw > 1e-4) {
                            const double inv = 1.0 / sw;
                            lowLog[i * 3] = float(s0 * inv), lowLog[i * 3 + 1] = float(s1 * inv), lowLog[i * 3 + 2] = float(s2 * inv);
                        } else {
                            lowLog[i * 3] = logC[i * 3], lowLog[i * 3 + 1] = logC[i * 3 + 1], lowLog[i * 3 + 2] = logC[i * 3 + 2];
                        }
                        const int addY = y + blurR + 1, subY = y - blurR;
                        if (addY < size) {
                            const size_t j = size_t(addY) * size_t(size) + X;
                            s0 += rowSum[j * 3], s1 += rowSum[j * 3 + 1], s2 += rowSum[j * 3 + 2], sw += rowM[j];
                        }
                        if (subY >= 0) {
                            const size_t j = size_t(subY) * size_t(size) + X;
                            s0 -= rowSum[j * 3], s1 -= rowSum[j * 3 + 1], s2 -= rowSum[j * 3 + 2], sw -= rowM[j];
                        }
                    }
                });
                rowSum = {}, rowM = {};

                // Quantized high-frequency texture residual hf in [-0.55, +0.55] (only 50 MB at 4096x4096)
                constexpr float kHfMax = 0.55f;
                std::vector<int8_t> hf(nTex * 3, 0);
                parallelFor(nTex, [&](size_t i) {
                    if (cleanM[i] > 0.5f) {
                        for (int c = 0; c < 3; ++c) {
                            const float d = std::clamp(logC[i * 3 + size_t(c)] - lowLog[i * 3 + size_t(c)], -kHfMax, kHfMax);
                            hf[i * 3 + size_t(c)] = int8_t(std::lround(d * (127.0f / kHfMax)));
                        }
                    }
                });
                logC = {};

                // Multi-source BFS inside UV charts to find nearest clean exemplar boundary (srcX, srcY)
                std::vector<int16_t> srcX(nTex, int16_t(-1)), srcY(nTex, int16_t(-1));
                std::vector<uint32_t> qCur;
                qCur.reserve(nTex / 8);
                for (int y = 0; y < size; ++y)
                    for (int x = 0; x < size; ++x) {
                        const size_t i = size_t(y) * size_t(size) + size_t(x);
                        if (done[i] >= 1 && visConf[i] >= 0.85f) {
                            srcX[i] = int16_t(x);
                            srcY[i] = int16_t(y);
                            if ((x > 0 && done[i - 1] >= 1 && visConf[i - 1] < 0.85f) ||
                                (x + 1 < size && done[i + 1] >= 1 && visConf[i + 1] < 0.85f) ||
                                (y > 0 && done[i - size_t(size)] >= 1 && visConf[i - size_t(size)] < 0.85f) ||
                                (y + 1 < size && done[i + size_t(size)] >= 1 && visConf[i + size_t(size)] < 0.85f))
                                qCur.push_back(uint32_t(i));
                        }
                    }
                const int maxSteps = std::min(220, size / 16);
                for (int step = 0; step < maxSteps && !qCur.empty(); ++step) {
                    std::vector<uint32_t> qNxt;
                    for (uint32_t idx : qCur) {
                        const int x = int(idx % uint32_t(size)), y = int(idx / uint32_t(size));
                        const int16_t sx = srcX[idx], sy = srcY[idx];
                        auto visit = [&](int nx, int ny) {
                            if (nx < 0 || ny < 0 || nx >= size || ny >= size) return;
                            const size_t ni = size_t(ny) * size_t(size) + size_t(nx);
                            if (done[ni] < 1 || srcX[ni] >= 0) return;
                            srcX[ni] = sx;
                            srcY[ni] = sy;
                            qNxt.push_back(uint32_t(ni));
                        };
                        visit(x - 1, y);
                        visit(x + 1, y);
                        visit(x, y - 1);
                        visit(x, y + 1);
                    }
                    qCur = std::move(qNxt);
                }

                // Seamless 3D world-space unit-RMS 4-octave organic texture grain (zero UV seams, zero zebra stripes!)
                // scaled to exact local log-contrast RMS of the clean neighborhood, smoothly blended with near-boundary UV mirroring.
                std::vector<float> texAmp(nTex, 0.f), rowA(nTex, 0.f);
                parallelFor(nTex, [&](size_t i) {
                    if (cleanM[i] > 0.5f) {
                        const float d0 = float(hf[i * 3]) * (kHfMax / 127.0f);
                        const float d1 = float(hf[i * 3 + 1]) * (kHfMax / 127.0f);
                        const float d2 = float(hf[i * 3 + 2]) * (kHfMax / 127.0f);
                        texAmp[i] = std::sqrt((d0 * d0 + d1 * d1 + d2 * d2) * (1.f / 3.f));
                    }
                });
                parallelFor(size_t(size), [&](size_t Y) {
                    const size_t row = Y * size_t(size);
                    double sa = 0, sw = 0;
                    for (int x = 0; x <= std::min(blurR, size - 1); ++x) sa += texAmp[row + size_t(x)], sw += cleanM[row + size_t(x)];
                    for (int x = 0; x < size; ++x) {
                        rowA[row + size_t(x)] = sw > 1e-4 ? float(sa / sw) : 0.f;
                        const int addX = x + blurR + 1, subX = x - blurR;
                        if (addX < size) sa += texAmp[row + size_t(addX)], sw += cleanM[row + size_t(addX)];
                        if (subX >= 0) sa -= texAmp[row + size_t(subX)], sw -= cleanM[row + size_t(subX)];
                    }
                });
                parallelFor(size_t(size), [&](size_t X) {
                    double sa = 0, sw = 0;
                    for (int y = 0; y <= std::min(blurR, size - 1); ++y) sa += rowA[size_t(y) * size_t(size) + X], sw += rowA[size_t(y) * size_t(size) + X] > 0.f ? 1.0 : 0.0;
                    for (int y = 0; y < size; ++y) {
                        const size_t i = size_t(y) * size_t(size) + X;
                        texAmp[i] = sw > 1e-4 ? std::clamp(float(sa / sw), 0.06f, 0.42f) : 0.18f;
                        const int addY = y + blurR + 1, subY = y - blurR;
                        if (addY < size) { const float v = rowA[size_t(addY) * size_t(size) + X]; sa += v, sw += v > 0.f ? 1.0 : 0.0; }
                        if (subY >= 0) { const float v = rowA[size_t(subY) * size_t(size) + X]; sa -= v, sw -= v > 0.f ? 1.0 : 0.0; }
                    }
                });
                rowA = {};

                // Harvest real seamless 64x64 material swatches (BOTH albedo high-frequency grain AND
                // tangent-space micro-normals) per perceptual material cluster directly from the cleanest
                // drawing-projected patches, then triplanar-paint every oblique/hidden surface in 3D world
                // space so armpits, inner thighs, under-chin, hood crown, and inner hands carry authentic
                // material texture + micro-relief instead of generic Perlin noise!
                auto logToFeat = [](float lr, float lg, float lb) -> std::array<float, 3> {
                    return {(lr + lg + lb) * (0.45f / 3.f),
                            (lr - lg) * 1.35f,
                            (0.5f * (lr + lg) - lb) * 1.15f};
                };
                constexpr int kMatClusters = 8;
                constexpr int kSw = 64;
                std::vector<std::array<float, 3>> kmSamples;
                kmSamples.reserve(32768);
                const size_t kmStride = std::max<size_t>(1, nTex / 32768);
                for (size_t i = 0; i < nTex; i += kmStride) {
                    if (done[i] >= 3 && visConf[i] >= 0.88f && cleanM[i] > 0.5f) {
                        kmSamples.push_back(logToFeat(lowLog[i * 3], lowLog[i * 3 + 1], lowLog[i * 3 + 2]));
                    }
                }
                std::array<std::array<float, 3>, kMatClusters> centroids{};
                int nClusters = 0;
                if (kmSamples.size() >= 32) {
                    nClusters = std::min<int>(kMatClusters, int(kmSamples.size() / 16));
                    centroids[0] = kmSamples[kmSamples.size() / 2];
                    std::vector<float> minD2(kmSamples.size(), 1e30f);
                    for (int c = 1; c < nClusters; ++c) {
                        size_t farIdx = 0;
                        float farD2 = -1.f;
                        for (size_t s = 0; s < kmSamples.size(); ++s) {
                            const float d0 = kmSamples[s][0] - centroids[size_t(c - 1)][0];
                            const float d1 = kmSamples[s][1] - centroids[size_t(c - 1)][1];
                            const float d2 = kmSamples[s][2] - centroids[size_t(c - 1)][2];
                            const float dd = d0 * d0 + d1 * d1 + d2 * d2;
                            if (dd < minD2[s]) minD2[s] = dd;
                            if (minD2[s] > farD2) farD2 = minD2[s], farIdx = s;
                        }
                        centroids[size_t(c)] = kmSamples[farIdx];
                    }
                    for (int it = 0; it < 12; ++it) {
                        std::array<std::array<double, 3>, kMatClusters> acc{};
                        std::array<size_t, kMatClusters> cnt{};
                        for (const auto& f : kmSamples) {
                            int bestC = 0;
                            float bestD = 1e30f;
                            for (int c = 0; c < nClusters; ++c) {
                                const float d0 = f[0] - centroids[size_t(c)][0];
                                const float d1 = f[1] - centroids[size_t(c)][1];
                                const float d2 = f[2] - centroids[size_t(c)][2];
                                const float dd = d0 * d0 + d1 * d1 + d2 * d2;
                                if (dd < bestD) bestD = dd, bestC = c;
                            }
                            acc[size_t(bestC)][0] += f[0], acc[size_t(bestC)][1] += f[1], acc[size_t(bestC)][2] += f[2];
                            ++cnt[size_t(bestC)];
                        }
                        for (int c = 0; c < nClusters; ++c) {
                            if (cnt[size_t(c)] > 0) {
                                const double inv = 1.0 / double(cnt[size_t(c)]);
                                centroids[size_t(c)] = {float(acc[size_t(c)][0] * inv),
                                                        float(acc[size_t(c)][1] * inv),
                                                        float(acc[size_t(c)][2] * inv)};
                            }
                        }
                    }
                }
                struct MaterialSwatch {
                    bool valid = false;
                    float rms = 0.16f;
                    std::array<float, 3> feat{0, 0, 0};
                    std::vector<float> hf;  // kSw * kSw * 3 seamless periodic log-residual
                    std::vector<float> nrm; // kSw * kSw * 2 seamless periodic tangent micro-tilt
                };
                std::vector<MaterialSwatch> swatches(size_t(std::max(0, nClusters)));
                if (nClusters > 0) {
                    auto harvestWindows = [&](int winSz, int stepPx) {
                        if (winSz > size - 2) return;
                        std::vector<double> bestScore(size_t(nClusters), -1.0);
                        std::vector<std::array<int, 2>> bestXY(size_t(nClusters), {-1, -1});
                        const int probeStep = std::max(2, winSz / 16);
                        // First compute each cluster's representative mean texture energy so smooth materials (skin, satin)
                        // harvest genuinely smooth patches instead of outlier shadow creases or hair-overlap stripes!
                        std::vector<double> cRmsSum(size_t(nClusters), 0.0);
                        std::vector<size_t> cRmsCnt(size_t(nClusters), 0);
                        for (int wy = 1; wy + winSz < size - 1; wy += stepPx * 2) {
                            for (int wx = 1; wx + winSz < size - 1; wx += stepPx * 2) {
                                bool ok = true;
                                double fSum[3] = {0, 0, 0}, hfE = 0;
                                int nProbe = 0;
                                for (int dy = 0; dy < winSz && ok; dy += probeStep) {
                                    const size_t row = size_t(wy + dy) * size_t(size) + size_t(wx);
                                    for (int dx = 0; dx < winSz; dx += probeStep) {
                                        const size_t p = row + size_t(dx);
                                        if (done[p] < 3 || visConf[p] < 0.86f || cleanM[p] < 0.5f) { ok = false; break; }
                                        const auto ft = logToFeat(lowLog[p * 3], lowLog[p * 3 + 1], lowLog[p * 3 + 2]);
                                        fSum[0] += ft[0], fSum[1] += ft[1], fSum[2] += ft[2];
                                        const float h0 = float(hf[p * 3]) * (kHfMax / 127.0f);
                                        const float h1 = float(hf[p * 3 + 1]) * (kHfMax / 127.0f);
                                        const float h2 = float(hf[p * 3 + 2]) * (kHfMax / 127.0f);
                                        hfE += double(h0 * h0 + h1 * h1 + h2 * h2) * (1.0 / 3.0);
                                        ++nProbe;
                                    }
                                }
                                if (!ok || nProbe < 16) continue;
                                const double invN = 1.0 / double(nProbe);
                                const float mu[3] = {float(fSum[0] * invN), float(fSum[1] * invN), float(fSum[2] * invN)};
                                int bestC = 0;
                                float bestD = 1e30f;
                                for (int c = 0; c < nClusters; ++c) {
                                    const float d0 = mu[0] - centroids[size_t(c)][0];
                                    const float d1 = mu[1] - centroids[size_t(c)][1];
                                    const float d2 = mu[2] - centroids[size_t(c)][2];
                                    const float dd = d0 * d0 + d1 * d1 + d2 * d2;
                                    if (dd < bestD) bestD = dd, bestC = c;
                                }
                                if (bestD <= 0.40f) cRmsSum[size_t(bestC)] += std::sqrt(hfE * invN), ++cRmsCnt[size_t(bestC)];
                            }
                        }
                        std::vector<double> cTargetRms(size_t(nClusters), 0.03);
                        for (int c = 0; c < nClusters; ++c)
                            if (cRmsCnt[size_t(c)] > 0) cTargetRms[size_t(c)] = cRmsSum[size_t(c)] / double(cRmsCnt[size_t(c)]);

                        for (int wy = 1; wy + winSz < size - 1; wy += stepPx) {
                            for (int wx = 1; wx + winSz < size - 1; wx += stepPx) {
                                bool ok = true;
                                double fSum[3] = {0, 0, 0}, fSq = 0, hfE = 0;
                                int nProbe = 0;
                                for (int dy = 0; dy < winSz && ok; dy += probeStep) {
                                    const size_t row = size_t(wy + dy) * size_t(size) + size_t(wx);
                                    for (int dx = 0; dx < winSz; dx += probeStep) {
                                        const size_t p = row + size_t(dx);
                                        if (done[p] < 3 || visConf[p] < 0.86f || cleanM[p] < 0.5f) {
                                            ok = false;
                                            break;
                                        }
                                        const auto ft = logToFeat(lowLog[p * 3], lowLog[p * 3 + 1], lowLog[p * 3 + 2]);
                                        fSum[0] += ft[0], fSum[1] += ft[1], fSum[2] += ft[2];
                                        fSq += double(ft[0] * ft[0] + ft[1] * ft[1] + ft[2] * ft[2]);
                                        const float h0 = float(hf[p * 3]) * (kHfMax / 127.0f);
                                        const float h1 = float(hf[p * 3 + 1]) * (kHfMax / 127.0f);
                                        const float h2 = float(hf[p * 3 + 2]) * (kHfMax / 127.0f);
                                        hfE += double(h0 * h0 + h1 * h1 + h2 * h2) * (1.0 / 3.0);
                                        ++nProbe;
                                    }
                                }
                                if (!ok || nProbe < 16) continue;
                                const double invN = 1.0 / double(nProbe);
                                const float mu[3] = {float(fSum[0] * invN), float(fSum[1] * invN), float(fSum[2] * invN)};
                                const double colorVar = std::max(0.0, fSq * invN - double(mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]));
                                const double rmsE = std::sqrt(hfE * invN);
                                int bestC = 0;
                                float bestD = 1e30f;
                                for (int c = 0; c < nClusters; ++c) {
                                    const float d0 = mu[0] - centroids[size_t(c)][0];
                                    const float d1 = mu[1] - centroids[size_t(c)][1];
                                    const float d2 = mu[2] - centroids[size_t(c)][2];
                                    const float dd = d0 * d0 + d1 * d1 + d2 * d2;
                                    if (dd < bestD) bestD = dd, bestC = c;
                                }
                                if (swatches[size_t(bestC)].valid || bestD > 0.40f) continue;
                                const double targetR = cTargetRms[size_t(bestC)];
                                if (rmsE > std::max(0.055, targetR * 1.65)) continue;
                                const double score = 1.0 / (0.012 + 6.0 * colorVar + 4.5 * std::abs(rmsE - targetR));
                                if (score > bestScore[size_t(bestC)]) {
                                    // Verify full interior cleanliness before crowning this window.
                                    bool fullClean = true;
                                    for (int dy = 0; dy < winSz && fullClean; ++dy) {
                                        const size_t row = size_t(wy + dy) * size_t(size) + size_t(wx);
                                        for (int dx = 0; dx < winSz; ++dx) {
                                            if (done[row + size_t(dx)] < 3 || visConf[row + size_t(dx)] < 0.80f) {
                                                fullClean = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (fullClean) {
                                        bestScore[size_t(bestC)] = score;
                                        bestXY[size_t(bestC)] = {wx, wy};
                                    }
                                }
                            }
                        }
                        for (int c = 0; c < nClusters; ++c) {
                            if (swatches[size_t(c)].valid || bestXY[size_t(c)][0] < 0) continue;
                            const int wx = bestXY[size_t(c)][0], wy = bestXY[size_t(c)][1];
                            std::vector<float> rawHf(size_t(kSw * kSw * 3), 0.f);
                            std::vector<float> rawNrm(size_t(kSw * kSw * 2), 0.f);
                            double mHf[3] = {0, 0, 0}, mNrm[2] = {0, 0};
                            for (int y = 0; y < kSw; ++y) {
                                const int sy = wy + (y * winSz) / kSw;
                                for (int x = 0; x < kSw; ++x) {
                                    const int sx = wx + (x * winSz) / kSw;
                                    const size_t p = size_t(sy) * size_t(size) + size_t(sx);
                                    const size_t q = size_t(y) * size_t(kSw) + size_t(x);
                                    for (int ch = 0; ch < 3; ++ch) {
                                        const float v = float(hf[p * 3 + size_t(ch)]) * (kHfMax / 127.0f);
                                        rawHf[q * 3 + size_t(ch)] = v;
                                        mHf[ch] += v;
                                    }
                                    const float nx = (float(shadingMap[p * 3]) * (2.f / 255.f)) - 1.f;
                                    const float ny = (float(shadingMap[p * 3 + 1]) * (2.f / 255.f)) - 1.f;
                                    rawNrm[q * 2] = nx, rawNrm[q * 2 + 1] = ny;
                                    mNrm[0] += nx, mNrm[1] += ny;
                                }
                            }
                            const double invP = 1.0 / double(kSw * kSw);
                            for (int q = 0; q < kSw * kSw; ++q) {
                                for (int ch = 0; ch < 3; ++ch) rawHf[size_t(q) * 3 + size_t(ch)] -= float(mHf[ch] * invP);
                                rawNrm[size_t(q) * 2] -= float(mNrm[0] * invP);
                                rawNrm[size_t(q) * 2 + 1] -= float(mNrm[1] * invP);
                            }
                            // Variance-preserving 4-offset C1 diamond blend makes every harvested patch 100% seamless & tileable!
                            MaterialSwatch& sw = swatches[size_t(c)];
                            sw.hf.assign(size_t(kSw * kSw * 3), 0.f);
                            sw.nrm.assign(size_t(kSw * kSw * 2), 0.f);
                            double rmsAcc = 0.0;
                            for (int y = 0; y < kSw; ++y) {
                                const float v = (float(y) + 0.5f) / float(kSw);
                                const float sv = std::sin(3.14159265f * v), cv = std::cos(3.14159265f * v);
                                const float sv2 = sv * sv, cv2 = cv * cv;
                                const int yHalf = (y + kSw / 2) % kSw;
                                for (int x = 0; x < kSw; ++x) {
                                    const float u = (float(x) + 0.5f) / float(kSw);
                                    const float su = std::sin(3.14159265f * u), cu = std::cos(3.14159265f * u);
                                    const float su2 = su * su, cu2 = cu * cu;
                                    const int xHalf = (x + kSw / 2) % kSw;
                                    const float wA = su2 * sv2, wB = cu2 * cv2, wC = cu2 * sv2, wD = su2 * cv2;
                                    const float invV = std::min(1.85f, 1.0f / std::sqrt(std::max(1e-4f, wA * wA + wB * wB + wC * wC + wD * wD)));
                                    const size_t qA = size_t(y) * size_t(kSw) + size_t(x);
                                    const size_t qB = size_t(yHalf) * size_t(kSw) + size_t(xHalf);
                                    const size_t qC = size_t(y) * size_t(kSw) + size_t(xHalf);
                                    const size_t qD = size_t(yHalf) * size_t(kSw) + size_t(x);
                                    for (int ch = 0; ch < 3; ++ch) {
                                        const float val = (wA * rawHf[qA * 3 + size_t(ch)] + wB * rawHf[qB * 3 + size_t(ch)] +
                                                           wC * rawHf[qC * 3 + size_t(ch)] + wD * rawHf[qD * 3 + size_t(ch)]) * invV;
                                        const float cl = std::clamp(val, -kHfMax, kHfMax);
                                        sw.hf[qA * 3 + size_t(ch)] = cl;
                                        rmsAcc += double(cl * cl) * (1.0 / 3.0);
                                    }
                                    for (int ch = 0; ch < 2; ++ch) {
                                        const float nv = (wA * rawNrm[qA * 2 + size_t(ch)] + wB * rawNrm[qB * 2 + size_t(ch)] +
                                                          wC * rawNrm[qC * 2 + size_t(ch)] + wD * rawNrm[qD * 2 + size_t(ch)]) * invV;
                                        sw.nrm[qA * 2 + size_t(ch)] = std::clamp(nv, -0.55f, 0.55f);
                                    }
                                }
                            }
                            sw.rms = std::clamp(float(std::sqrt(rmsAcc * invP)), 0.05f, 0.40f);
                            sw.feat = centroids[size_t(c)];
                            sw.valid = true;
                        }
                    };
                    if (size >= 512) harvestWindows(64, std::max(8, size / 256));
                    harvestWindows(32, std::max(6, size / 256));
                    harvestWindows(16, std::max(4, size / 128));
                }
                std::vector<int> validSwatches;
                for (int c = 0; c < nClusters; ++c)
                    if (swatches[size_t(c)].valid) validSwatches.push_back(c);

                auto sampleSwatch2D = [](const MaterialSwatch& sw, float u, float v, float outHf[3], float outNrm[2]) {
                    const float fx = (u - std::floor(u)) * float(kSw);
                    const float fy = (v - std::floor(v)) * float(kSw);
                    const int x0 = int(std::floor(fx)) & (kSw - 1), y0 = int(std::floor(fy)) & (kSw - 1);
                    const int x1 = (x0 + 1) & (kSw - 1), y1 = (y0 + 1) & (kSw - 1);
                    const float tx = fx - std::floor(fx), ty = fy - std::floor(fy);
                    const float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty), w01 = (1.f - tx) * ty, w11 = tx * ty;
                    const size_t i00 = size_t(y0) * size_t(kSw) + size_t(x0);
                    const size_t i10 = size_t(y0) * size_t(kSw) + size_t(x1);
                    const size_t i01 = size_t(y1) * size_t(kSw) + size_t(x0);
                    const size_t i11 = size_t(y1) * size_t(kSw) + size_t(x1);
                    for (int c = 0; c < 3; ++c)
                        outHf[c] = w00 * sw.hf[i00 * 3 + size_t(c)] + w10 * sw.hf[i10 * 3 + size_t(c)] +
                                   w01 * sw.hf[i01 * 3 + size_t(c)] + w11 * sw.hf[i11 * 3 + size_t(c)];
                    for (int c = 0; c < 2; ++c)
                        outNrm[c] = w00 * sw.nrm[i00 * 2 + size_t(c)] + w10 * sw.nrm[i10 * 2 + size_t(c)] +
                                    w01 * sw.nrm[i01 * 2 + size_t(c)] + w11 * sw.nrm[i11 * 2 + size_t(c)];
                };

                auto hash3D = [](int xi, int yi, int zi) -> float {
                    uint32_t h = uint32_t(xi) * 374761393u ^ uint32_t(yi) * 668265263u ^ uint32_t(zi) * 2147483647u;
                    h = (h ^ (h >> 13)) * 1274126177u;
                    h ^= (h >> 16);
                    return float(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
                };
                auto vnoise3D = [&](float x, float y, float z) -> float {
                    const int xi = int(std::floor(x)), yi = int(std::floor(y)), zi = int(std::floor(z));
                    const float fx = x - float(xi), fy = y - float(yi), fz = z - float(zi);
                    const float ux = fx * fx * (3.f - 2.f * fx), uy = fy * fy * (3.f - 2.f * fy), uz = fz * fz * (3.f - 2.f * fz);
                    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
                    const float c000 = hash3D(xi, yi, zi), c100 = hash3D(xi + 1, yi, zi);
                    const float c010 = hash3D(xi, yi + 1, zi), c110 = hash3D(xi + 1, yi + 1, zi);
                    const float c001 = hash3D(xi, yi, zi + 1), c101 = hash3D(xi + 1, yi, zi + 1);
                    const float c011 = hash3D(xi, yi + 1, zi + 1), c111 = hash3D(xi + 1, yi + 1, zi + 1);
                    return lerp(lerp(lerp(c000, c100, ux), lerp(c010, c110, ux), uy),
                                lerp(lerp(c001, c101, ux), lerp(c011, c111, ux), uy), uz);
                };
                auto organicGrain3D = [&](float px, float py, float pz) -> float {
                    const float o1 = vnoise3D(px * 72.f,  py * 54.f,  pz * 72.f);
                    const float o2 = vnoise3D(px * 155.f, py * 125.f, pz * 155.f);
                    const float o3 = vnoise3D(px * 330.f, py * 295.f, pz * 330.f);
                    const float o4 = vnoise3D(px * 690.f, py * 660.f, pz * 690.f);
                    return 4.0f * (0.40f * o1 + 0.30f * o2 + 0.20f * o3 + 0.10f * o4);
                };
                const float invTile = 1.0f / std::max(0.032f, 0.052f * float(mBodyH));

                parallelFor(size_t(size), [&](size_t Y) {
                    const int y = int(Y);
                    for (int x = 0; x < size; ++x) {
                        const size_t i = Y * size_t(size) + size_t(x);
                        if (done[i] < 1 || visConf[i] >= 0.999f) continue;
                        const float vc = visConf[i];
                        const float bLog[3] = {std::log(std::max(basePaint[i * 3], 0.0072f)),
                                               std::log(std::max(basePaint[i * 3 + 1], 0.0072f)),
                                               std::log(std::max(basePaint[i * 3 + 2], 0.0072f))};
                        float amp = 0.18f;
                        if (srcX[i] >= 0) {
                            const size_t bi = size_t(srcY[i]) * size_t(size) + size_t(srcX[i]);
                            amp = texAmp[bi];
                        } else {
                            const uint32_t sv = texelSrcVert[i];
                            if (sv < cleanVertUv.size() && cleanVertUv[sv][0] >= 0)
                                amp = texAmp[size_t(cleanVertUv[sv][1]) * size_t(size) + size_t(cleanVertUv[sv][0])];
                        }
                        const float px = texelPos[i * 3], py = texelPos[i * 3 + 1], pz = texelPos[i * 3 + 2];
                        float det[3] = {0.f, 0.f, 0.f};
                        float synNrm[2] = {0.f, 0.f};
                        if (!validSwatches.empty()) {
                            const auto ft = logToFeat(bLog[0], bLog[1], bLog[2]);
                            int m0 = validSwatches[0], m1 = -1;
                            float d0 = 1e30f, d1 = 1e30f;
                            for (int idx : validSwatches) {
                                const auto& sf = swatches[size_t(idx)].feat;
                                const float dd = (ft[0] - sf[0]) * (ft[0] - sf[0]) +
                                                 (ft[1] - sf[1]) * (ft[1] - sf[1]) +
                                                 (ft[2] - sf[2]) * (ft[2] - sf[2]);
                                if (dd < d0) d1 = d0, m1 = m0, d0 = dd, m0 = idx;
                                else if (dd < d1) d1 = dd, m1 = idx;
                            }
                            const float nx = float(texelNorm[i * 3]) * (1.f / 127.f);
                            const float ny = float(texelNorm[i * 3 + 1]) * (1.f / 127.f);
                            const float nz = float(texelNorm[i * 3 + 2]) * (1.f / 127.f);
                            float wx = nx * nx * nx * nx, wy = ny * ny * ny * ny, wz = nz * nz * nz * nz;
                            const float wSum = wx + wy + wz;
                            if (wSum > 1e-6f) wx /= wSum, wy /= wSum, wz /= wSum;
                            else wx = wy = wz = 1.f / 3.f;
                            const float triBoost = std::min(1.38f, 1.0f / std::sqrt(std::max(0.33f, wx * wx + wy * wy + wz * wz)));
                            auto triSample = [&](int mIdx, float outH[3], float outN[2], float& outRoughGate) {
                                const MaterialSwatch& sw = swatches[size_t(mIdx)];
                                float hx[3], hy[3], hz[3], nx2[2], ny2[2], nz2[2];
                                sampleSwatch2D(sw, pz * invTile + 0.13f, py * invTile + 0.37f, hx, nx2);
                                sampleSwatch2D(sw, px * invTile + 0.61f, pz * invTile + 0.23f, hy, ny2);
                                sampleSwatch2D(sw, px * invTile + 0.41f, py * invTile + 0.79f, hz, nz2);
                                // Gate micro-normal & weathering by each material's true drawing texture energy (`sw.rms`):
                                // weathered leather/cloth/scales (rms > 0.085) stay 100% crisp, while smooth skin/satin (rms < 0.04)
                                // stay porcelain-smooth with zero waxy orange-peel noise!
                                const float rt = std::clamp((sw.rms - 0.032f) / 0.056f, 0.f, 1.f);
                                outRoughGate = rt * rt * (3.f - 2.f * rt);
                                const float gain = std::clamp((0.25f * sw.rms + 0.75f * amp) / std::max(sw.rms, 0.025f), 0.0f, 1.35f);
                                for (int c = 0; c < 3; ++c)
                                    outH[c] = (wx * hx[c] + wy * hy[c] + wz * hz[c]) * triBoost * gain;
                                for (int c = 0; c < 2; ++c)
                                    outN[c] = (wx * nx2[c] + wy * ny2[c] + wz * nz2[c]) * triBoost * outRoughGate;
                            };
                            float matRoughGate = 1.f;
                            triSample(m0, det, synNrm, matRoughGate);
                            if (m1 >= 0 && d1 < d0 + 0.06f) {
                                const float w0 = std::exp(-d0 / 0.016f), w1 = std::exp(-d1 / 0.016f);
                                const float t1 = w1 / std::max(1e-6f, w0 + w1);
                                if (t1 > 0.02f) {
                                    float det1[3], nrm1[2], rg1 = 1.f;
                                    triSample(m1, det1, nrm1, rg1);
                                    for (int c = 0; c < 3; ++c) det[c] = (1.f - t1) * det[c] + t1 * det1[c];
                                    for (int c = 0; c < 2; ++c) synNrm[c] = (1.f - t1) * synNrm[c] + t1 * nrm1[c];
                                    matRoughGate = (1.f - t1) * matRoughGate + t1 * rg1;
                                }
                            }
                            // Subtle low-frequency 3D macro-weathering (~11 cm wavelength) breaks up sterile
                            // uniform flat expanses inside hidden pockets ONLY on textured/weathered materials (zero blotches on smooth skin!).
                            const float macroW = (0.060f * matRoughGate) * vnoise3D(px * 18.f + 3.1f, py * 18.f - 7.4f, pz * 18.f + 11.2f);
                            const float hide2 = (1.f - vc) * (1.f - vc);
                            for (int c = 0; c < 3; ++c) det[c] = std::clamp(det[c] + hide2 * macroW, -kHfMax, kHfMax);
                        } else {
                            const float gLum = organicGrain3D(px, py, pz);
                            const float gWarm = 2.6f * (0.65f * vnoise3D(px * 110.f + 13.7f, py * 90.f - 5.3f, pz * 110.f + 29.1f) +
                                                        0.35f * vnoise3D(px * 280.f - 7.1f,  py * 250.f + 19.4f, pz * 280.f - 11.8f));
                            det[0] = std::clamp(amp * (0.95f * gLum + 0.24f * gWarm), -kHfMax, kHfMax);
                            det[1] = std::clamp(amp * (0.95f * gLum + 0.08f * gWarm), -kHfMax, kHfMax);
                            det[2] = std::clamp(amp * (0.95f * gLum - 0.18f * gWarm), -kHfMax, kHfMax);
                        }
                        // Near a clean boundary inside the same UV chart (<= 12 px), smoothly cross-fade exact mirrored hf
                        // into the harvested 3D material swatch so the transition seam is 100% invisible!
                        if (srcX[i] >= 0) {
                            const int bx = int(srcX[i]), by = int(srcY[i]);
                            const int dx = x - bx, dy = y - by;
                            const float distPx = std::sqrt(float(dx * dx + dy * dy));
                            if (distPx <= 12.f) {
                                const int rx = std::clamp(bx - dx, 0, size - 1);
                                const int ry = std::clamp(by - dy, 0, size - 1);
                                const size_t ri = size_t(ry) * size_t(size) + size_t(rx);
                                if (cleanM[ri] > 0.5f) {
                                    const float cd = std::max({std::abs(lowLog[ri * 3] - bLog[0]),
                                                               std::abs(lowLog[ri * 3 + 1] - bLog[1]),
                                                               std::abs(lowLog[ri * 3 + 2] - bLog[2])});
                                    if (cd <= 0.45f) {
                                        const float tm = std::clamp(1.f - distPx / 12.f, 0.f, 1.f);
                                        const float wm = tm * tm * (3.f - 2.f * tm);
                                        for (int c = 0; c < 3; ++c) {
                                            const float mh = float(hf[ri * 3 + size_t(c)]) * (kHfMax / 127.0f);
                                            det[c] = wm * mh + (1.f - wm) * det[c];
                                        }
                                    }
                                }
                            }
                        }
                        for (int c = 0; c < 3; ++c) {
                            const float synth = std::clamp(basePaint[i * 3 + size_t(c)] * std::exp(det[c]), 0.0072f, 0.94f);
                            paint[i * 3 + size_t(c)] = vc * paint[i * 3 + size_t(c)] + (1.f - vc) * synth;
                        }
                        if (bake && vc < 0.95f && (std::abs(synNrm[0]) + std::abs(synNrm[1])) > 1e-4f) {
                            const float ox = float(shadingMap[i * 3]) * (2.f / 255.f) - 1.f;
                            const float oy = float(shadingMap[i * 3 + 1]) * (2.f / 255.f) - 1.f;
                            const float nw = (1.f - vc) * 0.85f;
                            float tx = std::clamp(ox + nw * synNrm[0], -0.68f, 0.68f);
                            float ty = std::clamp(oy + nw * synNrm[1], -0.68f, 0.68f);
                            const float r2 = tx * tx + ty * ty;
                            if (r2 > 0.49f) {
                                const float sc = 0.70f / std::sqrt(r2);
                                tx *= sc, ty *= sc;
                            }
                            const float tz = std::sqrt(std::max(0.25f, 1.f - tx * tx - ty * ty));
                            shadingMap[i * 3] = uint8_t(std::lround((tx * 0.5f + 0.5f) * 255.f));
                            shadingMap[i * 3 + 1] = uint8_t(std::lround((ty * 0.5f + 0.5f) * 255.f));
                            shadingMap[i * 3 + 2] = uint8_t(std::lround((tz * 0.5f + 0.5f) * 255.f));
                        }
                    }
                });
            }
            basePaint = {}, visConf = {}, texelPos = {}, texelNorm = {}, texelSrcVert = {}, cleanVertUv = {};
            // Spread colour a little way into the empty map, so nothing blank shows at a seam.
            // (32 texels: enough that smaller copies of the map, which engines make for distant views, stay clean.)
            for (int pass = 0; pass < 32; ++pass) {
                std::vector<uint8_t> grownDone = done;
                for (int y = 1; y + 1 < size; ++y)
                    for (int x = 1; x + 1 < size; ++x) {
                        const size_t i = size_t(y) * size_t(size) + size_t(x);
                        if (done[i]) continue;
                        for (size_t n : {i - 1, i + 1, i - size_t(size), i + size_t(size)})
                            if (done[n]) {
                                std::copy_n(&paint[n * 3], 3, &paint[i * 3]);
                                std::copy_n(&shadingMap[n * 3], 3, &shadingMap[i * 3]);
                                texelAO[i] = texelAO[n];
                                if (!texelGuideRough.empty()) {
                                    texelGuideRough[i] = texelGuideRough[n];
                                    texelGuideMetal[i] = texelGuideMetal[n];
                                }
                                grownDone[i] = 1;
                                break;
                            }
                    }
                done = std::move(grownDone);
            }
            std::vector<uint8_t> pixels(size_t(size) * size_t(size) * 4, 255);
            auto linToSrgb8 = [](double value) -> uint8_t {
                value = std::clamp(value, 0.0, 1.0);
                return uint8_t(std::lround(255.0 * (value <= .0031308 ? value * 12.92 : 1.055 * std::pow(value, 1.0 / 2.4) - .055)));
            };
            const uint8_t bgSrgb[3] = {linToSrgb8(meanFallback[0]), linToSrgb8(meanFallback[1]), linToSrgb8(meanFallback[2])};
            for (size_t i = 0; i < done.size(); ++i)
                for (int c = 0; c < 3; ++c)
                    pixels[i * 4 + size_t(c)] = done[i] ? linToSrgb8(double(paint[i * 3 + size_t(c)])) : bgSrgb[c];
            double partRough = -1, partMetal = 0;
            if (const auto known = options.material.find(name); known != options.material.end()) {
                const std::string& made = known->second;
                if (made == "metal") partRough = .4, partMetal = 1;
                else if (made == "wood") partRough = .58;
                else if (made == "leather") partRough = .54;
                else if (made == "cloth") partRough = .78;
                else if (made == "skin") partRough = .62;
                else if (made == "bone" || made == "shell" || made == "horn") partRough = .48;
                else throw std::invalid_argument("reference-paint: unknown material " + made + " for part " + name + ": use metal, wood, leather, cloth, skin, bone");
            }
            std::vector<uint8_t> surface(size_t(size) * size_t(size) * 4, 255); // occlusion (R=BVH AO), roughness (G), metal (B)
            double roughSum = 0, metalSum = 0, counted = 0;
            for (size_t i = 0; i < done.size(); ++i) {
                const double r = paint[i * 3], g = paint[i * 3 + 1], b = paint[i * 3 + 2];
                const double high = std::max({r, g, b}), low = std::min({r, g, b}), saturation = high > 1e-6 ? (high - low) / high : 0, light = .2126 * r + .7152 * g + .0722 * b;
                double rough, metal = 0;
                if (partRough >= 0) {
                    rough = std::clamp(partRough - .22 * std::max(0.0, light - .22), .2, 1.0);
                    metal = partMetal;
                } else if (!texelGuideRough.empty() && texelGuideRough[i] >= 0.f) {
                    const double gr = double(texelGuideRough[i]);
                    const double gm = double(texelGuideMetal[i]);
                    metal = gm >= .35 ? gm : 0.0;
                    if (metal > 0.0) {
                        rough = std::clamp(gr - .10 * std::max(0.0, light - .25), .30, .58);
                    } else {
                        rough = std::clamp(std::max(0.68, gr) - .08 * std::max(0.0, light - .25), .64, .90);
                    }
                } else {
                    rough = std::clamp(.82 - .12 * saturation - .14 * std::max(0.0, light - .20), .62, .90);
                }
                surface[i * 4 + 0] = done[i] ? texelAO[i] : 255;
                surface[i * 4 + 1] = uint8_t(std::lround(rough * 255)), surface[i * 4 + 2] = uint8_t(std::lround(metal * 255));
                if (done[i] >= 3) roughSum += rough, metalSum += metal, counted += 1;
            }
            texelAO = {};
            json["images"].push_back({{"name", name + " colour from the drawings"}, {"mimeType", "image/png"}});
            editor.replaceImage(json["images"].size() - 1, detail::png(size_t(size), size_t(size), 4, 8, pixels), "image/png");
            json["textures"].push_back({{"source", json["images"].size() - 1}});
            const size_t colourTexture = json["textures"].size() - 1;
            json["images"].push_back({{"name", name + " occlusion roughness and metal"}, {"mimeType", "image/png"}});
            editor.replaceImage(json["images"].size() - 1, detail::png(size_t(size), size_t(size), 4, 8, surface), "image/png");
            json["textures"].push_back({{"source", json["images"].size() - 1}});
            const size_t ormTexture = json["textures"].size() - 1;
            const double avgMetal = counted > 0 ? metalSum / counted : 0.0;
            const double specFactor = avgMetal > 0.5 ? 1.0 : 0.42;
            J material = {{"name", name},
                          {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", colourTexture}}},
                                                    {"metallicRoughnessTexture", {{"index", ormTexture}}},
                                                    {"metallicFactor", 1.0},
                                                    {"roughnessFactor", 1.0}}},
                          {"occlusionTexture", {{"index", ormTexture}, {"strength", 0.65}}},
                          {"extensions", {{"KHR_materials_specular", {{"specularFactor", specFactor}}}}}};
            {
                J& extUsed = json["extensionsUsed"];
                if (!extUsed.is_array()) extUsed = J::array();
                if (std::find(extUsed.begin(), extUsed.end(), "KHR_materials_specular") == extUsed.end())
                    extUsed.push_back("KHR_materials_specular");
            }
            if (bake) {
                std::vector<uint8_t> mapPixels(size_t(size) * size_t(size) * 4, 255);
                for (size_t i = 0; i < done.size(); ++i) std::copy_n(&shadingMap[i * 3], 3, &mapPixels[i * 4]);
                json["images"].push_back({{"name", name + " normal map from full detail"}, {"mimeType", "image/png"}});
                editor.replaceImage(json["images"].size() - 1, detail::png(size_t(size), size_t(size), 4, 8, mapPixels), "image/png");
                json["textures"].push_back({{"source", json["images"].size() - 1}});
                material["normalTexture"] = {{"index", json["textures"].size() - 1}};
            }
            json["materials"].push_back(material);
            std::vector<float> positions, normals, uvs;
            for (size_t v = 0; v < flat.positions.size(); ++v) {
                positions.insert(positions.end(), {float(flat.positions[v].x), float(flat.positions[v].y), float(flat.positions[v].z)});
                normals.insert(normals.end(), {float(flat.normals[v].x), float(flat.normals[v].y), float(flat.normals[v].z)});
                uvs.insert(uvs.end(), {flat.uvs[v][0], flat.uvs[v][1]});
            }
            primitive["attributes"] = {{"POSITION", editor.addFloats(positions, "VEC3", 34962, true)}, {"NORMAL", editor.addFloats(normals, "VEC3", 34962)},
                                       {"TEXCOORD_0", editor.addFloats(uvs, "VEC2", 34962)}};
            if (bake) {
                std::vector<float> tangents;
                for (size_t v = 0; v < flat.tangents.size(); ++v) {
                    // Squared up against the shading direction the part kept, as the bake used it.
                    const Vec3 n = normalized(flat.normals[v]);
                    Vec3 t{flat.tangents[v][0], flat.tangents[v][1], flat.tangents[v][2]};
                    t = t - n * dot(t, n);
                    t = dot(t, t) > 1e-12 ? normalized(t) : normalized(cross(n, std::fabs(n.y) < .9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}));
                    tangents.insert(tangents.end(), {float(t.x), float(t.y), float(t.z), flat.tangents[v][3] < 0 ? -1.f : 1.f});
                }
                primitive["attributes"]["TANGENT"] = editor.addFloats(tangents, "VEC4", 34962);
            }
            primitive["indices"] = editor.addIndices(flat.triangles, flat.positions.size());
            primitive["material"] = json["materials"].size() - 1;
            J item = {{"name", name}, {"map_px", size}, {"charts", flat.metrics.chartCount}, {"share_painted_from_drawings", round3(painted ? double(fromDrawings) / double(painted) : 0)},
                              {"roughness_average", round3(counted ? roughSum / counted : 0)}, {"metal_share", round3(counted ? metalSum / counted : 0)}};
            if (bake) item["normal_map_share_baked"] = round3(painted ? double(baked) / double(painted) : 0);
            parts.push_back(item);
        }
    if (parts.empty()) throw std::invalid_argument("reference-paint found no part without a colour map");
    editor.write(outputPath);
    return {{"schema", "forge.reference-paint/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"parts", parts},
            {"reading", "Each texel took the drawing that faces it most squarely and can see it; the rest kept the part's point colours. Where two drawings "
                        "disagree about a spot the squarer one wins, which can leave a faint line where they meet."}};
}
nlohmann::json computeTorsoShelfDiagnostic(const std::string& glbPath, const std::string& bodyMeshName) {
    glbedit::Editor ed(glbPath);
    for (const auto& mesh : ed.json.value("meshes", J::array())) {
        if (mesh.value("name", std::string()) != bodyMeshName) continue;
        std::vector<Vec3> pts;
        std::vector<std::array<uint32_t, 3>> tris;
        for (const auto& prim : mesh.value("primitives", J::array())) {
            if (!prim["attributes"].contains("POSITION") || !prim.contains("indices")) continue;
            const auto pos = ed.read(prim["attributes"]["POSITION"]);
            const auto ind = ed.read(prim["indices"]);
            const uint32_t base = uint32_t(pts.size());
            for (size_t i = 0; i < pos.count; ++i) pts.push_back({pos.at(i, 0), pos.at(i, 1), pos.at(i, 2)});
            for (size_t f = 0; f + 2 < ind.count; f += 3)
                tris.push_back({base + uint32_t(ind.at(f, 0)), base + uint32_t(ind.at(f + 1, 0)), base + uint32_t(ind.at(f + 2, 0))});
        }
        if (pts.empty() || tris.empty()) break;
        double minY = 1e30, maxY = -1e30;
        for (const Vec3& q : pts) {
            minY = std::min(minY, q.y);
            maxY = std::max(maxY, q.y);
        }
        const double height = std::max(1e-6, maxY - minY);
        constexpr int nBins = 202; // [0.000, 1.010) in 0.005 increments matching asset_metrics.py
        std::vector<double> section(size_t(nBins), 0.0);
        double bandArea = 0.0, flatArea = 0.0;
        for (const auto& t : tris) {
            const Vec3& a = pts[t[0]];
            const Vec3& b = pts[t[1]];
            const Vec3& c = pts[t[2]];
            const Vec3 cr = cross(b - a, c - a);
            const double twoArea = std::sqrt(dot(cr, cr));
            const double area = 0.5 * twoArea;
            const double mx = (a.x + b.x + c.x) / 3.0;
            const double my = (a.y + b.y + c.y) / 3.0;
            const double frac = (my - minY) / height;
            if (frac <= 0.56 || frac >= 0.83 || std::abs(mx) >= 0.19 * height) continue;
            bandArea += area;
            const double upward = std::abs(cr.y) / std::max(twoArea, 1e-16);
            if (upward > 0.985) {
                flatArea += area;
                const int bi = std::clamp(int(std::floor(frac / 0.005)), 0, nBins - 1);
                section[size_t(bi)] += area;
            }
        }
        std::vector<size_t> order(nBins);
        for (size_t i = 0; i < size_t(nBins); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) { return section[lhs] > section[rhs]; });
        double top8M2 = 0.0;
        J topBins = J::array();
        for (size_t k = 0; k < std::min<size_t>(8, order.size()); ++k) {
            top8M2 += section[order[k]];
            topBins.push_back(round3(double(order[k]) * 0.005));
        }
        const auto round2f = [](double v) { return std::round(v * 100.0) / 100.0; };
        return {{"region", "Central trunk, |x| < 19% of standing height, height fraction .56-.83. Area uses geometric normals and both signs. Genuine hems can also contribute."},
                {"almost_horizontal_percent", bandArea > 1e-12 ? round2f(100.0 * flatArea / bandArea) : 0.0},
                {"eight_largest_shelf_bands_area_cm2", round2f(top8M2 * 10000.0)},
                {"height_fraction_of_largest_bands", topBins},
                {"region_area_cm2", round2f(bandArea * 10000.0)}};
    }
    return {{"almost_horizontal_percent", 0.0}, {"eight_largest_shelf_bands_area_cm2", 0.0}, {"region_area_cm2", 0.0}};
}

#include "ReferenceMaterialRegions.hpp"
} // namespace forge
