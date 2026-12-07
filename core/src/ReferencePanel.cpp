#include "forge/ReferencePanel.hpp"
#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "SupportSpan.hpp"
#include "forge/ReferenceReview.hpp"
#include <queue>

namespace forge {
namespace {
using J = nlohmann::json;
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalized(Vec3 a) {
    const double n = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return n > 1e-20 ? a * (1 / n) : Vec3{0, 0, 1};
}
} // namespace

nlohmann::json buildPanelFromReference(const std::string& inputPath, const nlohmann::json& document, const std::string& base,
                                       const std::string& outputPath, const PanelOptions& options) {
    if (options.seeds.empty() && options.outline.size() < 3) throw std::invalid_argument("reference-panel needs an --outline of the cloth, or a --seed on it and a --within box");
    const std::vector<ReviewView> views = loadReviewViews(document, base, true);
    const auto chosen = std::find_if(views.begin(), views.end(), [&](const ReviewView& v) { return v.camera.name == options.view; });
    if (chosen == views.end()) throw std::invalid_argument("reference-panel: the views file has no view named " + options.view);
    const ReviewView& view = *chosen;
    const ReviewCamera& camera = view.camera;
    const int W = camera.width, H = camera.height;
    std::array<double, 4> box = options.within;
    if (options.outline.size() >= 3) {
        box = {1e30, 1e30, -1e30, -1e30};
        for (const auto& p : options.outline) box = {std::min(box[0], p[0] - 10), std::min(box[1], p[1] - 10), std::max(box[2], p[0] + 10), std::max(box[3], p[1] + 10)};
    }
    const int x0 = std::clamp(int(box[0]) - view.cropX, 0, W - 1), y0 = std::clamp(int(box[1]) - view.cropY, 0, H - 1);
    const int x1 = std::clamp(int(box[2]) - view.cropX, x0 + 1, W), y1 = std::clamp(int(box[3]) - view.cropY, y0 + 1, H);
    const int w = x1 - x0, h = y1 - y0;
    if (w < 4 || h < 4) throw std::invalid_argument("reference-panel: --within must be a box inside the chosen view");
    auto pixel = [&](int x, int y) { return &view.rgba[(size_t(y0 + y) * size_t(W) + size_t(x0 + x)) * 4]; };

    std::vector<uint8_t> cloth(size_t(w) * size_t(h), 0);
    const double pixelMm = 1000.0 / camera.pixelsPerMeter;
    if (options.outline.size() >= 3) {
        // Brightness of the drawing, lightly smoothed, to find its edges.
        std::vector<float> light(size_t(w) * size_t(h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double sum = 0, count = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = std::clamp(x + dx, 0, w - 1), ny = std::clamp(y + dy, 0, h - 1);
                        const uint8_t* p = pixel(nx, ny);
                        sum += .2126 * p[0] + .7152 * p[1] + .0722 * p[2], count += 1;
                    }
                light[size_t(y) * size_t(w) + size_t(x)] = float(sum / count);
            }
        auto lightAt = [&](double x, double y) {
            const int ix = std::clamp(int(std::lround(x)), 0, w - 1), iy = std::clamp(int(std::lround(y)), 0, h - 1);
            return double(light[size_t(iy) * size_t(w) + size_t(ix)]);
        };
        // Walk round the traced outline in small steps; at each step slide along the outline's
        // normal to where the drawing changes most. That is where the cloth really ends.
        std::vector<std::array<double, 2>> traced;
        const size_t corners = options.outline.size();
        for (size_t i = 0; i < corners; ++i) {
            const double ax = options.outline[i][0] - view.cropX - x0, ay = options.outline[i][1] - view.cropY - y0;
            const double bx = options.outline[(i + 1) % corners][0] - view.cropX - x0, by = options.outline[(i + 1) % corners][1] - view.cropY - y0;
            const double span = std::hypot(bx - ax, by - ay);
            if (span < 1e-6) continue;
            const double nx = (by - ay) / span, ny = -(bx - ax) / span;
            for (double t = 0; t < span; t += 1.5) {
                const double px = ax + (bx - ax) * t / span, py = ay + (by - ay) * t / span;
                double best = 0, bestChange = -1;
                for (double shift = -options.snapPx; shift <= options.snapPx; shift += .5) {
                    const double change = std::fabs(lightAt(px + nx * (shift + 1.5), py + ny * (shift + 1.5)) - lightAt(px + nx * (shift - 1.5), py + ny * (shift - 1.5))) -
                                          .6 * std::fabs(shift); // prefer staying close to what was traced
                    if (change > bestChange) bestChange = change, best = shift;
                }
                traced.push_back({px + nx * best, py + ny * best});
            }
        }
        // Fill the traced outline.
        for (int y = 0; y < h; ++y) {
            std::vector<double> crossings;
            const double sy = y + .5;
            for (size_t i = 0; i < traced.size(); ++i) {
                const auto &a = traced[i], &b = traced[(i + 1) % traced.size()];
                if ((a[1] <= sy) == (b[1] <= sy)) continue;
                crossings.push_back(a[0] + (b[0] - a[0]) * (sy - a[1]) / (b[1] - a[1]));
            }
            std::sort(crossings.begin(), crossings.end());
            for (size_t c = 0; c + 1 < crossings.size(); c += 2)
                for (int x = std::max(0, int(std::ceil(crossings[c] - .5))); x <= std::min(w - 1, int(std::floor(crossings[c + 1] - .5))); ++x) cloth[size_t(y) * size_t(w) + size_t(x)] = 1;
        }
        // Holes: patches much darker than the cloth, where what is behind shows through.
        std::vector<float> inside;
        for (size_t i = 0; i < cloth.size(); ++i)
            if (cloth[i]) inside.push_back(light[i]);
        if (inside.size() > 30) {
            std::nth_element(inside.begin(), inside.begin() + std::ptrdiff_t(inside.size() / 2), inside.end());
            const float dark = inside[inside.size() / 2] * .42f;
            std::vector<uint8_t> seen(cloth.size(), 0);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const size_t start = size_t(y) * size_t(w) + size_t(x);
                    if (!cloth[start] || seen[start] || light[start] > dark) continue;
                    std::vector<size_t> members;
                    std::queue<std::pair<int, int>> queue;
                    queue.push({x, y});
                    seen[start] = 1;
                    while (!queue.empty()) {
                        const auto [cx, cy] = queue.front();
                        queue.pop();
                        members.push_back(size_t(cy) * size_t(w) + size_t(cx));
                        const int next[4][2] = {{cx + 1, cy}, {cx - 1, cy}, {cx, cy + 1}, {cx, cy - 1}};
                        for (const auto& n : next) {
                            if (n[0] < 0 || n[1] < 0 || n[0] >= w || n[1] >= h) continue;
                            const size_t i = size_t(n[1]) * size_t(w) + size_t(n[0]);
                            if (!cloth[i] || seen[i] || light[i] > dark) continue;
                            seen[i] = 1;
                            queue.push({n[0], n[1]});
                        }
                    }
                    if (double(members.size()) * pixelMm * pixelMm >= options.keepHolesAboveMm2 * .5 && members.size() < cloth.size() / 12)
                        for (size_t i : members) cloth[i] = 0;
                }
        }
    } else {
    // By colour: everything joined to the spots whose colour is close to theirs.
    double seedColour[3] = {0, 0, 0};
    std::vector<std::pair<int, int>> starts;
    for (const auto& seed : options.seeds) {
        const int sx = int(seed[0]) - view.cropX - x0, sy = int(seed[1]) - view.cropY - y0;
        if (sx < 1 || sy < 1 || sx >= w - 1 || sy >= h - 1) throw std::invalid_argument("reference-panel: a --seed lies outside the --within box");
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                for (int c = 0; c < 3; ++c) seedColour[c] += pixel(sx + dx, sy + dy)[c] / (9.0 * double(options.seeds.size()));
        starts.push_back({sx, sy});
    }
    {
        // Brightness varies along cloth (folds, dirt) more than its hue does, so it counts for less.
        auto close = [&](int x, int y) {
            const uint8_t* p = pixel(x, y);
            const double light = (p[0] + p[1] + p[2]) / 3.0, seedLight = (seedColour[0] + seedColour[1] + seedColour[2]) / 3.0;
            double hue = 0;
            for (int c = 0; c < 3; ++c) hue += std::pow((p[c] - light) - (seedColour[c] - seedLight), 2);
            return std::sqrt(hue) * 2.2 + std::fabs(light - seedLight) * .55 < options.tolerance;
        };
        std::queue<std::pair<int, int>> queue;
        for (const auto& start : starts) queue.push(start), cloth[size_t(start.second) * size_t(w) + size_t(start.first)] = 1;
        while (!queue.empty()) {
            const auto [x, y] = queue.front();
            queue.pop();
            const int next[4][2] = {{x + 1, y}, {x - 1, y}, {x, y + 1}, {x, y - 1}};
            for (const auto& n : next) {
                if (n[0] < 0 || n[1] < 0 || n[0] >= w || n[1] >= h) continue;
                uint8_t& at = cloth[size_t(n[1]) * size_t(w) + size_t(n[0])];
                if (at || !close(n[0], n[1])) continue;
                at = 1;
                queue.push({n[0], n[1]});
            }
        }
    }
    }
    // Small gaps inside the cloth are drawing noise; larger ones are real holes and stay.
    size_t holes = 0;
    {
        std::vector<int> label(cloth.size(), 0);
        int labels = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                if (cloth[size_t(y) * size_t(w) + size_t(x)] || label[size_t(y) * size_t(w) + size_t(x)]) continue;
                ++labels;
                std::vector<size_t> members;
                bool touchesRim = false;
                std::queue<std::pair<int, int>> queue;
                queue.push({x, y});
                label[size_t(y) * size_t(w) + size_t(x)] = labels;
                while (!queue.empty()) {
                    const auto [cx, cy] = queue.front();
                    queue.pop();
                    members.push_back(size_t(cy) * size_t(w) + size_t(cx));
                    if (cx == 0 || cy == 0 || cx == w - 1 || cy == h - 1) touchesRim = true;
                    const int next[4][2] = {{cx + 1, cy}, {cx - 1, cy}, {cx, cy + 1}, {cx, cy - 1}};
                    for (const auto& n : next) {
                        if (n[0] < 0 || n[1] < 0 || n[0] >= w || n[1] >= h) continue;
                        const size_t i = size_t(n[1]) * size_t(w) + size_t(n[0]);
                        if (cloth[i] || label[i]) continue;
                        label[i] = labels;
                        queue.push({n[0], n[1]});
                    }
                }
                if (touchesRim) continue;
                if (double(members.size()) * pixelMm * pixelMm < options.keepHolesAboveMm2)
                    for (size_t i : members) cloth[i] = 1;
                else
                    ++holes;
            }
    }
    // Mesh-ready mask: (1) cloth pixels that touch only at a corner (a 2x2 checkerboard) would make the panel's rim
    // walls meet four to an edge (non-manifold), so the gap beside them is filled; (2) islands of cloth smaller than
    // a square centimetre are torn-hem crumbs that become loose specks, so they are dropped.
    size_t diagonalFills = 0, crumbsDropped = 0;
    for (int pass = 0; pass < 8; ++pass) {
        size_t changed = 0;
        for (int y = 0; y + 1 < h; ++y)
            for (int x = 0; x + 1 < w; ++x) {
                uint8_t& a = cloth[size_t(y) * size_t(w) + size_t(x)];
                uint8_t& b = cloth[size_t(y) * size_t(w) + size_t(x + 1)];
                uint8_t& c = cloth[size_t(y + 1) * size_t(w) + size_t(x)];
                uint8_t& d = cloth[size_t(y + 1) * size_t(w) + size_t(x + 1)];
                if (a && d && !b && !c) b = 1, ++changed;
                else if (b && c && !a && !d) a = 1, ++changed;
            }
        diagonalFills += changed;
        if (!changed) break;
    }
    {
        std::vector<uint8_t> seen(cloth.size(), 0);
        const double minCells = 100.0 / std::max(1e-9, pixelMm * pixelMm); // 1 cm2
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t start = size_t(y) * size_t(w) + size_t(x);
                if (!cloth[start] || seen[start]) continue;
                std::vector<size_t> members;
                std::queue<std::pair<int, int>> queue;
                queue.push({x, y});
                seen[start] = 1;
                while (!queue.empty()) {
                    const auto [cx, cy] = queue.front();
                    queue.pop();
                    members.push_back(size_t(cy) * size_t(w) + size_t(cx));
                    const int next[4][2] = {{cx + 1, cy}, {cx - 1, cy}, {cx, cy + 1}, {cx, cy - 1}};
                    for (const auto& n : next) {
                        if (n[0] < 0 || n[1] < 0 || n[0] >= w || n[1] >= h) continue;
                        const size_t i = size_t(n[1]) * size_t(w) + size_t(n[0]);
                        if (!cloth[i] || seen[i]) continue;
                        seen[i] = 1;
                        queue.push({n[0], n[1]});
                    }
                }
                if (double(members.size()) < minCells) {
                    for (size_t i : members) cloth[i] = 0;
                    ++crumbsDropped;
                }
            }
    }
    size_t cells = 0;
    for (uint8_t c : cloth) cells += c;
    if (cells < 30) throw std::invalid_argument("reference-panel found almost no cloth from those spots: raise --tolerance or move the --seed");
    if (cells > cloth.size() * 97 / 100)
        throw std::invalid_argument("reference-panel took the whole box as cloth: lower --tolerance, or the box is not larger than the cloth");

    // How far away the surface behind the cloth is, smoothed so the panel drapes rather than
    // copying every bump, and carried outwards where the cloth hangs past the body's edge.
    glbedit::Editor editor(inputPath);
    ReviewScene scene = loadReviewScene(inputPath);
    J placement = J::object();
    if (document.is_object() && document.contains("panel_placements"))
        placement = document.at("panel_placements").value(options.name, J::object());
    const auto support = placement.value("support_mesh", std::string());
    const bool reflectX = placement.value("mirror_x", false);
    if (!support.empty()) {
        const auto wanted = std::find(scene.meshNames.begin(), scene.meshNames.end(), support);
        if (wanted == scene.meshNames.end()) throw std::invalid_argument("reference-panel: unknown support_mesh " + support);
        const size_t mesh = size_t(wanted - scene.meshNames.begin());
        std::vector<uint32_t> triangles;
        for (size_t t = 0; t < scene.triangleMesh.size(); ++t) {
            if (scene.triangleMesh[t] != mesh) continue;
            triangles.insert(triangles.end(), scene.triangles.begin() + std::ptrdiff_t(3 * t),
                             scene.triangles.begin() + std::ptrdiff_t(3 * t + 3));
        }
        scene.triangles = std::move(triangles);
    }
    // The far-side depth may be inferred from a matching near-side view. Project the
    // actual far-side body in that camera, then return its panel to original world space.
    if (reflectX)
        for (auto& point : scene.positions) point.x = -point.x;
    const ReviewRaster raster = rasterizeReview(scene, camera);
    std::vector<float> depth(size_t(w + 1) * size_t(h + 1), 0), weight(depth.size(), 0);
    for (int y = 0; y <= h; ++y)
        for (int x = 0; x <= w; ++x) {
            const int px = std::min(W - 1, x0 + x), py = std::min(H - 1, y0 + y);
            if (!raster.covered(px, py)) continue;
            depth[size_t(y) * size_t(w + 1) + size_t(x)] = raster.depth[size_t(py) * size_t(W) + size_t(px)];
            weight[size_t(y) * size_t(w + 1) + size_t(x)] = 1;
        }
    for (int pass = 0; pass < 40; ++pass) {
        std::vector<float> nextDepth = depth, nextWeight = weight;
        for (int y = 0; y <= h; ++y)
            for (int x = 0; x <= w; ++x) {
                double sum = 0, count = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx, ny = y + dy;
                        if (nx < 0 || ny < 0 || nx > w || ny > h) continue;
                        const size_t i = size_t(ny) * size_t(w + 1) + size_t(nx);
                        sum += depth[i] * weight[i], count += weight[i];
                    }
                const size_t i = size_t(y) * size_t(w + 1) + size_t(x);
                if (count > 0) nextDepth[i] = float(sum / count), nextWeight[i] = 1;
            }
        depth = std::move(nextDepth), weight = std::move(nextWeight);
    }
    // Cloth lies on top of what is behind it, but instead of projecting a protruding belt buckle
    // plumb into empty air all the way to the knees, allow a natural ~15-degree gravity drape
    // back toward the underlying thigh/body surface while strictly clearing the body behind it.
    std::vector<float> bodyFloor = depth;
    for (int y = 0; y <= h; ++y)
        for (int x = 0; x <= w; ++x) {
            const int px = std::min(W - 1, x0 + x), py = std::min(H - 1, y0 + y);
            if (raster.covered(px, py)) bodyFloor[size_t(y) * size_t(w + 1) + size_t(x)] = std::max(bodyFloor[size_t(y) * size_t(w + 1) + size_t(x)], raster.depth[size_t(py) * size_t(W) + size_t(px)]);
        }
    spanPanelSupport(bodyFloor,w+1,h+1,camera.pixelsPerMeter,placement);
    depth = bodyFloor;
    if (options.hangs) {
        const float maxInwardSlopePerPx = float((1.0 / std::max(camera.pixelsPerMeter, 1.0)) * .27); // ~15 deg natural gravity taper
        for (int x = 0; x <= w; ++x)
            for (int y = 1; y <= h; ++y) {
                const size_t cur = size_t(y) * size_t(w + 1) + size_t(x);
                const size_t above = size_t(y - 1) * size_t(w + 1) + size_t(x);
                depth[cur] = std::max(bodyFloor[cur], depth[above] - maxInwardSlopePerPx);
            }
        // Smooth cloth across width and height while never sinking behind bodyFloor.
        for (int pass = 0; pass < 14; ++pass) {
            std::vector<float> even = depth;
            for (int y = 0; y <= h; ++y)
                for (int x = 0; x <= w; ++x) {
                    const size_t i = size_t(y) * size_t(w + 1) + size_t(x);
                    float sum = depth[i] * 2.f, wSum = 2.f;
                    if (x > 0) sum += depth[i - 1], wSum += 1.f;
                    if (x < w) sum += depth[i + 1], wSum += 1.f;
                    if (y > 0) sum += depth[i - size_t(w + 1)] * .5f, wSum += .5f;
                    if (y < h) sum += depth[i + size_t(w + 1)] * .5f, wSum += .5f;
                    even[i] = std::max(bodyFloor[i], sum / wSum);
                }
            depth = std::move(even);
        }
    }

    // Sub-pixel contour fairing for grid corners so diagonal and torn hems are smooth curves
    // rather than 90-degree voxel stair-steps, while preserving sharp notches and watertightness.
    auto inside = [&](int x, int y) { return x >= 0 && y >= 0 && x < w && y < h && cloth[size_t(y) * size_t(w) + size_t(x)]; };
    std::vector<std::array<double, 2>> gridXY(size_t(w + 1) * size_t(h + 1));
    for (int y = 0; y <= h; ++y)
        for (int x = 0; x <= w; ++x) gridXY[size_t(y) * size_t(w + 1) + size_t(x)] = {double(x), double(y)};
    {
        std::vector<std::vector<size_t>> rimAdj(gridXY.size());
        auto addRimEdge = [&](int ax, int ay, int bx, int by) {
            const size_t u = size_t(ay) * size_t(w + 1) + size_t(ax), v = size_t(by) * size_t(w + 1) + size_t(bx);
            rimAdj[u].push_back(v);
            rimAdj[v].push_back(u);
        };
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                if (!inside(x, y)) continue;
                if (!inside(x, y - 1)) addRimEdge(x, y, x + 1, y);
                if (!inside(x + 1, y)) addRimEdge(x + 1, y, x + 1, y + 1);
                if (!inside(x, y + 1)) addRimEdge(x + 1, y + 1, x, y + 1);
                if (!inside(x - 1, y)) addRimEdge(x, y + 1, x, y);
            }
        const double weights[6] = {.42, -.44, .42, -.44, .35, -.36};
        const auto origXY = gridXY;
        for (double lambda : weights) {
            auto nextXY = gridXY;
            for (size_t u = 0; u < gridXY.size(); ++u) {
                if (rimAdj[u].size() != 2) continue;
                const auto &a = gridXY[rimAdj[u][0]], &b = gridXY[rimAdj[u][1]], &p = gridXY[u];
                // Preserve true sharp points (e.g. ragged hem tips where edges double back, NOT 90-deg pixel stairs).
                const double ux = a[0] - p[0], uy = a[1] - p[1], vx = b[0] - p[0], vy = b[1] - p[1];
                const double ul = std::hypot(ux, uy), vl = std::hypot(vx, vy);
                if (ul > 1e-6 && vl > 1e-6 && (ux * vx + uy * vy) / (ul * vl) > .35) continue;
                const double mx = .5 * (a[0] + b[0]), my = .5 * (a[1] + b[1]);
                nextXY[u][0] = std::clamp(p[0] + lambda * (mx - p[0]), origXY[u][0] - .65, origXY[u][0] + .65);
                nextXY[u][1] = std::clamp(p[1] + lambda * (my - p[1]), origXY[u][1] - .65, origXY[u][1] + .65);
            }
            gridXY = std::move(nextXY);
        }
        // Gently relax interior grid nodes once so triangles bordering smoothed rims stay well-shaped.
        auto nextXY = gridXY;
        for (int y = 1; y < h; ++y)
            for (int x = 1; x < w; ++x) {
                const size_t u = size_t(y) * size_t(w + 1) + size_t(x);
                if (!rimAdj[u].empty()) continue;
                if (!(inside(x - 1, y - 1) || inside(x, y - 1) || inside(x - 1, y) || inside(x, y))) continue;
                nextXY[u][0] = .5 * gridXY[u][0] + .125 * (gridXY[u - 1][0] + gridXY[u + 1][0] + gridXY[u - size_t(w + 1)][0] + gridXY[u + size_t(w + 1)][0]);
                nextXY[u][1] = .5 * gridXY[u][1] + .125 * (gridXY[u - 1][1] + gridXY[u + 1][1] + gridXY[u - size_t(w + 1)][1] + gridXY[u + size_t(w + 1)][1]);
            }
        gridXY = std::move(nextXY);
    }

    // When cutting a free-hanging cloth panel off a dense character body, gently recess the
    // occluded fused skirt bulge directly behind the lower panel so the old solid skirt ledge
    // does not poke out behind or beside the new swinging panel.
    const Vec3 toward = normalized(camera.towardCamera), right = normalized(cross(camera.up, toward)), up = cross(toward, right);
    // An observed side arch has an underdetermined depth in that image. Two traced
    // rails in a second sheet view bound its lateral placement. An erroneous depth at
    // a silhouette or a neighbouring twig/pouch must not stretch a cape across the chest.
    if (placement.contains("depth_rails")) {
        const J& rails = placement.at("depth_rails");
        const auto other = std::find_if(views.begin(), views.end(), [&](const ReviewView& v) {
            return v.camera.name == rails.at("view").get<std::string>();
        });
        if (other == views.end()) throw std::invalid_argument("reference-panel: unknown rails view");
        const auto stations = rails.at("stations").get<std::vector<std::array<double, 3>>>();
        if (stations.size() < 2) throw std::invalid_argument("reference-panel: at least two rail stations required");
        for (size_t i = 0; i < stations.size(); ++i) {
            if (!std::isfinite(stations[i][0]) || !std::isfinite(stations[i][1]) || !std::isfinite(stations[i][2]) ||
                (i && stations[i][0] <= stations[i - 1][0]))
                throw std::invalid_argument("reference-panel: rail stations must be finite and increasing");
        }
        Vec3 otherRight = normalized(cross(other->camera.up, normalized(other->camera.towardCamera)));
        if (reflectX) otherRight.x = -otherRight.x;
        const auto dot3 = [](Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; };
        const double across = dot3(toward, otherRight);
        if (std::fabs(across) < .80) throw std::invalid_argument("reference-panel: rails need a near-orthogonal view");
        const double slack = std::clamp(rails.value("support_slack_mm", 5.0), 0.0, 30.0) / 1000.0;
        struct Limit { const ReviewView* view; Vec3 right; double across; std::vector<std::array<int,2>> row; };
        std::vector<Limit> limits;
        for (const auto& name : rails.value("silhouette_views", std::vector<std::string>{})) {
            const auto viewIt = std::find_if(views.begin(), views.end(), [&](const ReviewView& v) { return v.camera.name == name; });
            if (viewIt == views.end()) throw std::invalid_argument("reference-panel: unknown contour view " + name);
            const ReviewCamera& c = viewIt->camera;
            Vec3 axis = normalized(cross(c.up, normalized(c.towardCamera)));
            if (reflectX) axis.x = -axis.x;
            const double project = dot3(toward, axis);
            if (std::fabs(project) < .8) throw std::invalid_argument("reference-panel: silhouette bound must cross the primary view");
            const auto figure = reviewDrawnFigure(viewIt->rgba, c.width, c.height);
            Limit limit{&*viewIt, axis, project, std::vector<std::array<int,2>>(size_t(c.height), {c.width,-1})};
            for (int y=0; y<c.height; ++y)
                for (int x=0; x<c.width; ++x)
                    if (figure[size_t(y)*size_t(c.width)+size_t(x)]) {
                        limit.row[size_t(y)][0] = std::min(limit.row[size_t(y)][0], x);
                        limit.row[size_t(y)][1] = std::max(limit.row[size_t(y)][1], x);
                    }
            limits.push_back(std::move(limit));
        }
        for (int x = 0; x <= w; ++x) {
            int first = h, last = -1;
            for (int y = 0; y < h; ++y)
                if (inside(x, y) || inside(x-1, y)) first = std::min(first, y), last = y + 1;
            if (last < first) continue;
            const double px = x0 + x + view.cropX;
            const auto upper = std::upper_bound(stations.begin(), stations.end(), px,
                [](double q, const std::array<double, 3>& station) {return q < station[0];});
            const size_t j = std::clamp<size_t>(size_t(upper - stations.begin()), 1, stations.size()-1);
            const double frac = std::clamp((px-stations[j-1][0])/(stations[j][0]-stations[j-1][0]), 0.0, 1.0);
            const double top = stations[j-1][1] + frac * (stations[j][1]-stations[j-1][1]);
            const double bottom = stations[j-1][2] + frac * (stations[j][2]-stations[j-1][2]);
            for (int y = first; y <= last; ++y) {
                const double v = double(y-first)/std::max(1,last-first);
                const double secondaryU = (top + v*(bottom-top) - other->cropX - other->camera.originX) / other->camera.pixelsPerMeter;
                const Vec3 start = right*((x0+x-camera.originX)/camera.pixelsPerMeter) + up*((camera.originY-y0-y)/camera.pixelsPerMeter);
                const double measured = (secondaryU - dot3(start, otherRight)) / across;
                size_t idx = size_t(y)*size_t(w+1) + size_t(x);
                double seated = std::clamp(double(depth[idx]), measured-slack, measured+slack);
                // Interpolated rail anchors cannot push the finished fabric outside the
                // observed front or rear contour. Include the thickness of the outer face.
                for (const auto& gate : limits) {
                    const ReviewCamera& c = gate.view->camera;
                    const int row = int(std::floor(c.originY - dot3(start,c.up)*c.pixelsPerMeter));
                    if (row < 0 || row >= c.height) continue;
                    const auto& bound = gate.row[size_t(row)];
                    if (bound[1] <= bound[0]+2) continue;
                    const double baseU = c.originX + dot3(start,gate.right)*c.pixelsPerMeter;
                    const double lo = (bound[0]+1 - baseU)/(c.pixelsPerMeter*gate.across);
                    const double hi = (bound[1]-1 - baseU)/(c.pixelsPerMeter*gate.across);
                    const double stack = (options.offsetMm + options.thicknessMm)*.001;
                    seated = std::clamp(seated+stack, std::min(lo,hi), std::max(lo,hi))-stack;
                }
                if (rails.value("clear_support",false)) {
                    // The secondary-view target bounds a plausible rest position. The
                    // measured mesh remains a hard obstacle for both sides of the cloth.
                    for (int dy=-1; dy<=0; ++dy) for (int dx=-1; dx<=0; ++dx) {
                        const int u=x0+x+dx, v=y0+y+dy;
                        if (u>=0 && v>=0 && u<W && v<H && raster.covered(u,v))
                            seated=std::max(seated, double(raster.depth[size_t(v)*size_t(W)+size_t(u)]));
                    }
                }
                depth[idx] = float(seated);
            }
        }
    }
    if (options.hangs) {
        int topClothY = h, botClothY = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (inside(x, y)) topClothY = std::min(topClothY, y), botClothY = std::max(botClothY, y);
        const int spanY = std::max(1, botClothY - topClothY);
        const auto worldMats = editor.worldMatrices();
        J& allMeshes = editor.json["meshes"];
        const J& allNodes = editor.json.value("nodes", J::array());
        for (size_t m = 0; m < allMeshes.size(); ++m) {
            const int nodeIdx = glbedit::nodeOfMesh(editor.json, m);
            if (nodeIdx < 0) continue;
            const J& node = allNodes[size_t(nodeIdx)];
            if (node.contains("extras") && node["extras"].is_object() &&
                (node["extras"].value("forge_cloth", false) || node["extras"].contains("forge_kind")))
                continue;
            const glbedit::Matrix& toW = worldMats[size_t(nodeIdx)];
            // Only recess organic/dense character bodies (> 500 verts), leaving simple rigid walls/boxes untouched.
            for (auto& prim : allMeshes[m]["primitives"]) {
                if (prim.value("mode", 4) != 4 || !prim["attributes"].contains("POSITION")) continue;
                glbedit::Stream pos = editor.read(prim["attributes"]["POSITION"].get<size_t>());
                if (pos.count < 500) continue;
                // Check rotation/scale inverse for local offset application (identity on standard character bodies).
                const double det = toW[0] * (toW[5] * toW[10] - toW[9] * toW[6]) - toW[4] * (toW[1] * toW[10] - toW[9] * toW[2]) + toW[8] * (toW[1] * toW[6] - toW[5] * toW[2]);
                if (std::fabs(det) < 1e-12) continue;
                const double invDet = 1.0 / det;
                const Vec3 localToward{
                    ((toW[5] * toW[10] - toW[9] * toW[6]) * toward.x + (toW[8] * toW[6] - toW[4] * toW[10]) * toward.y + (toW[4] * toW[9] - toW[8] * toW[5]) * toward.z) * invDet,
                    ((toW[9] * toW[2] - toW[1] * toW[10]) * toward.x + (toW[0] * toW[10] - toW[8] * toW[2]) * toward.y + (toW[8] * toW[1] - toW[0] * toW[9]) * toward.z) * invDet,
                    ((toW[1] * toW[6] - toW[5] * toW[2]) * toward.x + (toW[4] * toW[2] - toW[0] * toW[6]) * toward.y + (toW[0] * toW[5] - toW[4] * toW[1]) * toward.z) * invDet};
                const double maxRecessM = std::min(.018, spanY / std::max(camera.pixelsPerMeter, 1.0) * .12);
                bool movedAny = false;
                for (size_t v = 0; v < pos.count; ++v) {
                    const double lx = pos.at(v, 0), ly = pos.at(v, 1), lz = pos.at(v, 2);
                    const Vec3 wp{toW[0] * lx + toW[4] * ly + toW[8] * lz + toW[12],
                                  toW[1] * lx + toW[5] * ly + toW[9] * lz + toW[13],
                                  toW[2] * lx + toW[6] * ly + toW[10] * lz + toW[14]};
                    const double px = camera.originX + (wp.x * right.x + wp.y * right.y + wp.z * right.z) * camera.pixelsPerMeter - x0;
                    const double py = camera.originY - (wp.x * up.x + wp.y * up.y + wp.z * up.z) * camera.pixelsPerMeter - y0;
                    const int ix = int(std::floor(px)), iy = int(std::floor(py));
                    if (!inside(ix, iy) || !inside(ix - 2, iy) || !inside(ix + 2, iy) || !inside(ix, iy + 2)) continue;
                    const int rx = std::clamp(x0 + ix, 0, W - 1), ry = std::clamp(y0 + iy, 0, H - 1);
                    const double dView = wp.x * toward.x + wp.y * toward.y + wp.z * toward.z;
                    if (!raster.covered(rx, ry) || dView < double(raster.depth[size_t(ry) * size_t(W) + size_t(rx)]) - .025) continue;
                    const double vFrac = std::clamp((py - (topClothY + .18 * spanY)) / (.55 * spanY), 0.0, 1.0);
                    if (vFrac <= 0.0) continue;
                    const double recess = maxRecessM * (vFrac * vFrac * (3.0 - 2.0 * vFrac));
                    pos.at(v, 0) -= localToward.x * recess;
                    pos.at(v, 1) -= localToward.y * recess;
                    pos.at(v, 2) -= localToward.z * recess;
                    movedAny = true;
                }
                if (movedAny) prim["attributes"]["POSITION"] = editor.add(pos, 34962, true);
            }
        }
    }

    // The sheet: a front face, a back face, and a wall round every edge and hole.
    std::vector<float> positions, normals, uvs;
    std::vector<uint32_t> triangles;
    std::vector<int> frontAt(size_t(w + 1) * size_t(h + 1), -1), backAt(frontAt.size(), -1);
    auto corner = [&](int x, int y, bool isFront) {
        const size_t node = size_t(y) * size_t(w + 1) + size_t(x);
        int& slot = (isFront ? frontAt : backAt)[node];
        if (slot >= 0) return uint32_t(slot);
        const double sx = gridXY[node][0], sy = gridXY[node][1];
        const double along = depth[node] + options.offsetMm / 1000 + (isFront ? options.thicknessMm / 1000 : 0);
        const Vec3 p = right * ((x0 + sx - camera.originX) / camera.pixelsPerMeter) + up * ((camera.originY - (y0 + sy)) / camera.pixelsPerMeter) + toward * along;
        slot = int(positions.size() / 3);
        positions.insert(positions.end(), {float(reflectX ? -p.x : p.x), float(p.y), float(p.z)});
        normals.insert(normals.end(), {0, 0, 0});
        uvs.insert(uvs.end(), {float(std::clamp(sx / double(w), 0.0, 1.0)), float(std::clamp(sy / double(h), 0.0, 1.0))});
        return uint32_t(slot);
    };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (!inside(x, y)) continue;
            const uint32_t a = corner(x, y, true), b = corner(x + 1, y, true), c = corner(x + 1, y + 1, true), d = corner(x, y + 1, true);
            triangles.insert(triangles.end(), {a, d, c, a, c, b}); // pixel y runs down, so this faces the camera
            const uint32_t e = corner(x, y, false), f = corner(x + 1, y, false), g = corner(x + 1, y + 1, false), k = corner(x, y + 1, false);
            triangles.insert(triangles.end(), {e, g, k, e, f, g});
            // Walls where the neighbouring cell is not cloth.
            if (!inside(x, y - 1)) triangles.insert(triangles.end(), {a, b, f, a, f, e});
            if (!inside(x + 1, y)) triangles.insert(triangles.end(), {b, c, g, b, g, f});
            if (!inside(x, y + 1)) triangles.insert(triangles.end(), {c, d, k, c, k, g});
            if (!inside(x - 1, y)) triangles.insert(triangles.end(), {d, a, e, d, e, k});
        }
    if (reflectX)
        for (size_t t = 0; t + 2 < triangles.size(); t += 3) std::swap(triangles[t + 1], triangles[t + 2]);
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
        auto at = [&](uint32_t v) { return Vec3{positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]}; };
        const Vec3 n = cross(at(triangles[t + 1]) - at(triangles[t]), at(triangles[t + 2]) - at(triangles[t]));
        for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c) normals[triangles[t + size_t(k)] * 3 + size_t(c)] += float((&n.x)[c]);
    }
    for (size_t v = 0; v < normals.size(); v += 3) {
        const Vec3 n = normalized({normals[v], normals[v + 1], normals[v + 2]});
        normals[v] = float(n.x), normals[v + 1] = float(n.y), normals[v + 2] = float(n.z);
    }

    // Its colour comes straight from the drawing.
    std::vector<uint8_t> picture(size_t(w) * size_t(h) * 4);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) std::copy_n(pixel(x, y), 4, &picture[(size_t(y) * size_t(w) + size_t(x)) * 4]);
    // Where a cell is not cloth, its texels take the nearest cloth colour so the rim does not pick up what is behind.
    for (int pass = 0; pass < 6; ++pass) {
        std::vector<uint8_t> grown = cloth;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                if (cloth[size_t(y) * size_t(w) + size_t(x)]) continue;
                const int next[4][2] = {{x + 1, y}, {x - 1, y}, {x, y + 1}, {x, y - 1}};
                for (const auto& n : next)
                    if (inside(n[0], n[1])) {
                        std::copy_n(&picture[(size_t(n[1]) * size_t(w) + size_t(n[0])) * 4], 4, &picture[(size_t(y) * size_t(w) + size_t(x)) * 4]);
                        grown[size_t(y) * size_t(w) + size_t(x)] = 1;
                        break;
                    }
            }
        cloth = std::move(grown);
    }
    J& json = editor.json;
    for (const char* key : {"images", "textures", "materials"})
        if (!json.contains(key)) json[key] = J::array();
    json["images"].push_back({{"name", options.name + " from the " + options.view + " drawing"}, {"mimeType", "image/png"}});
    editor.replaceImage(json["images"].size() - 1, detail::png(size_t(w), size_t(h), 4, 8, picture), "image/png");
    json["textures"].push_back({{"source", json["images"].size() - 1}});
    json["materials"].push_back({{"name", options.name}, {"doubleSided", true},
                                 {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", json["textures"].size() - 1}}}, {"metallicFactor", 0.0}, {"roughnessFactor", .9}}}});
    J attributes = {{"POSITION", editor.addFloats(positions, "VEC3", 34962, true)}, {"NORMAL", editor.addFloats(normals, "VEC3", 34962)},
                    {"TEXCOORD_0", editor.addFloats(uvs, "VEC2", 34962)}};
    json["meshes"].push_back({{"name", options.name},
                              {"primitives", J::array({{{"attributes", attributes}, {"indices", editor.addIndices(triangles, positions.size() / 3)}, {"material", json["materials"].size() - 1}}})}});
    json["nodes"].push_back({{"name", options.name}, {"mesh", json["meshes"].size() - 1},
                             {"extras", {{"forge_cloth", true}, {"forge_support_follow", std::clamp(placement.value("support_follow", 0.), 0., 1.)}, {"authored_from", "reference-panel, " + options.view + " drawing"}}}});
    json["scenes"][json.value("scene", size_t(0))]["nodes"].push_back(json["nodes"].size() - 1);
    editor.write(outputPath);
    return {{"schema", "forge.reference-panel/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"part", options.name},
            {"cloth_area_cm2", std::round(double(cells) * pixelMm * pixelMm / 100)}, {"holes_kept", holes}, {"diagonal_gaps_filled", diagonalFills}, {"crumbs_dropped", crumbsDropped}, {"triangles", triangles.size() / 3},
            {"share_of_box_taken_as_cloth", std::round(double(cells) / double(size_t(w) * size_t(h)) * 1000) / 1000},
            {"reading", "The panel's outline is the cloth's own outline in that one drawing, at one drawn pixel per cell. It hangs just in front of "
                        "the surface that was already there, which still carries its old painted cloth underneath. Other drawings of the same "
                        "cloth were not used. Look at it from the side before trusting its depth, and give it to layer-rig with --cloth to let it swing."}};
}
} // namespace forge
