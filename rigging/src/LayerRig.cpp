#include "forge/LayerRig.hpp"
#include "forge/RigReady.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/Rigging.hpp"
#include "forge/FBX.hpp"
#include "forge/Retarget.hpp"
#include "forge/Video.hpp"
#include <optional>
#include <queue>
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
double length(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 lerp(Vec3 a, Vec3 b, double t) { return a + (b - a) * t; }
double smoothstep(double a, double b, double x) {
    const double t = std::clamp((x - a) / std::max(b - a, 1e-12), 0.0, 1.0);
    return t * t * (3 - 2 * t);
}
double round2(double v) { return std::round(v * 100) / 100; }

enum Joint {
    Hips, Spine, Spine1, Neck, Head, LeftShoulder, LeftArm, LeftForeArm, LeftHand, RightShoulder, RightArm, RightForeArm, RightHand,
    LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase, RightUpLeg, RightLeg, RightFoot, RightToeBase, JointCount
};
const char* const kJointName[JointCount] = {"Hips", "Spine", "Spine1", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                                            "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot",
                                            "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"};
const int kJointParent[JointCount] = {-1, Hips, Spine, Spine1, Neck, Spine1, LeftShoulder, LeftArm, LeftForeArm, Spine1, RightShoulder,
                                      RightArm, RightForeArm, Hips, LeftUpLeg, LeftLeg, LeftFoot, Hips, RightUpLeg, RightLeg, RightFoot};

struct Part {
    size_t mesh{}, primitive{};
    int node{-1};
    std::string name;
    std::vector<Vec3> points; // world
    std::vector<uint32_t> triangles;
    bool rigid{false}, baked{false}, torsoStrap{false};
    double supportFollow{}; // fraction of final skin weights inherited from the nearest body triangle
    std::optional<Vec3> attach;
    std::vector<float> weights; // points * JointCount
    // The body surface beneath each point: triangle and where on it.
    std::vector<uint32_t> anchorTriangle;
    std::vector<std::array<float, 3>> anchorWeight;
    int rigidJoint{-1};
    std::vector<float> supported; // per point: 1 where the cloth lies on top of the body, 0 where it hangs clear
};

// Points that share a place are one point: texture seams split vertices, shape does not.
struct Welded {
    std::vector<uint32_t> pointOf; // vertex -> point
    std::vector<Vec3> points;
    std::vector<uint32_t> triangles; // by point, flat triangles dropped
};
Welded weld(const std::vector<Vec3>& positions, const std::vector<uint32_t>& triangles) {
    struct Key {
        int64_t x, y, z;
        bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct Hash {
        size_t operator()(const Key& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); }
    };
    Welded out;
    std::unordered_map<Key, uint32_t, Hash> seen;
    seen.reserve(positions.size());
    out.pointOf.resize(positions.size());
    for (size_t v = 0; v < positions.size(); ++v) {
        const Key key{std::llround(positions[v].x * 2e5), std::llround(positions[v].y * 2e5), std::llround(positions[v].z * 2e5)};
        auto [found, added] = seen.try_emplace(key, uint32_t(out.points.size()));
        if (added) out.points.push_back(positions[v]);
        out.pointOf[v] = found->second;
    }
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
        const uint32_t a = out.pointOf[triangles[t]], b = out.pointOf[triangles[t + 1]], c = out.pointOf[triangles[t + 2]];
        if (a != b && b != c && a != c) out.triangles.insert(out.triangles.end(), {a, b, c});
    }
    return out;
}

// Averages weights with their neighbours' along the surface.
void relaxWeights(std::vector<float>& weights, size_t count, const std::vector<uint32_t>& triangles, int rounds) {
    std::vector<std::vector<uint32_t>> next(count);
    for (size_t t = 0; t + 2 < triangles.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            next[triangles[t + size_t(k)]].push_back(triangles[t + size_t((k + 1) % 3)]);
            next[triangles[t + size_t(k)]].push_back(triangles[t + size_t((k + 2) % 3)]);
        }
    std::vector<float> scratch(weights.size());
    for (int round = 0; round < rounds; ++round) {
        for (size_t v = 0; v < count; ++v) {
            if (next[v].empty()) {
                std::copy_n(&weights[v * JointCount], JointCount, &scratch[v * JointCount]);
                continue;
            }
            for (size_t j = 0; j < JointCount; ++j) {
                float sum = 0;
                for (uint32_t n : next[v]) sum += weights[n * JointCount + j];
                scratch[v * JointCount + j] = .5f * weights[v * JointCount + j] + .5f * sum / float(next[v].size());
            }
        }
        weights.swap(scratch);
    }
}

Vec3 closestOnTriangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, std::array<float, 3>& weight) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    auto give = [&](double u, double v, double w) {
        weight = {float(u), float(v), float(w)};
        return a * u + b * v + c * w;
    };
    if (d1 <= 0 && d2 <= 0) return give(1, 0, 0);
    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return give(0, 1, 0);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const double v = d1 / (d1 - d3);
        return give(1 - v, v, 0);
    }
    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return give(0, 0, 1);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const double w = d2 / (d2 - d6);
        return give(1 - w, 0, w);
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return give(0, 1 - w, w);
    }
    const double sum = va + vb + vc;
    if (std::fabs(sum) < 1e-30) return give(1, 0, 0);
    return give(va / sum, vb / sum, vc / sum);
}

// Nearest point of a triangle surface, found through a grid of boxes.
class Surface {
  public:
    Surface(const std::vector<Vec3>& points, const std::vector<uint32_t>& triangles) : points(points), triangles(triangles) {
        low = {1e30, 1e30, 1e30};
        Vec3 high{-1e30, -1e30, -1e30};
        for (const Vec3& p : points) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        const double diagonal = length(high - low);
        cell = std::max(diagonal / 96, 1e-4);
        for (int k = 0; k < 3; ++k) size[k] = std::max(1, int(std::ceil(((&high.x)[k] - (&low.x)[k]) / cell)) + 1);
        boxes.resize(size_t(size[0]) * size_t(size[1]) * size_t(size[2]));
        for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
            int lo[3], hi[3];
            for (int k = 0; k < 3; ++k) {
                const double a = (&points[triangles[t]].x)[k], b = (&points[triangles[t + 1]].x)[k], c = (&points[triangles[t + 2]].x)[k];
                lo[k] = index(std::min({a, b, c}), k);
                hi[k] = index(std::max({a, b, c}), k);
            }
            for (int z = lo[2]; z <= hi[2]; ++z)
                for (int y = lo[1]; y <= hi[1]; ++y)
                    for (int x = lo[0]; x <= hi[0]; ++x) boxes[box(x, y, z)].push_back(uint32_t(t / 3));
        }
    }
    // Returns the distance; fills the triangle and the weights of its three corners.
    double nearest(Vec3 p, uint32_t& triangle, std::array<float, 3>& weight) const {
        const int centre[3] = {index(p.x, 0), index(p.y, 1), index(p.z, 2)};
        double best = 1e30;
        const int reach = std::max({size[0], size[1], size[2]});
        for (int ring = 0; ring <= reach; ++ring) {
            // Anything in a farther ring is at least (ring - 1) boxes away.
            if (best < (ring - 1) * cell) break;
            for (int z = centre[2] - ring; z <= centre[2] + ring; ++z) {
                if (z < 0 || z >= size[2]) continue;
                for (int y = centre[1] - ring; y <= centre[1] + ring; ++y) {
                    if (y < 0 || y >= size[1]) continue;
                    const bool shell = std::abs(z - centre[2]) == ring || std::abs(y - centre[1]) == ring;
                    for (int x = centre[0] - ring; x <= centre[0] + ring; x += shell ? 1 : std::max(1, 2 * ring)) {
                        if (x < 0 || x >= size[0]) continue;
                        for (uint32_t t : boxes[box(x, y, z)]) {
                            std::array<float, 3> w;
                            const Vec3 q = closestOnTriangle(p, points[triangles[t * 3]], points[triangles[t * 3 + 1]], points[triangles[t * 3 + 2]], w);
                            const double distance = length(p - q);
                            if (distance < best) {
                                best = distance;
                                triangle = t;
                                weight = w;
                            }
                        }
                    }
                }
            }
        }
        return best;
    }

  private:
    const std::vector<Vec3>& points;
    const std::vector<uint32_t>& triangles;
    Vec3 low;
    double cell{};
    int size[3]{};
    std::vector<std::vector<uint32_t>> boxes;
    int index(double value, int axis) const { return std::clamp(int(std::floor((value - (&low.x)[axis]) / cell)), 0, size[axis] - 1); }
    size_t box(int x, int y, int z) const { return (size_t(z) * size_t(size[1]) + size_t(y)) * size_t(size[0]) + size_t(x); }
};

// ---------------------------------------------------------------- joints from the outline

struct Run {
    double x0, x1;
    double middle() const { return (x0 + x1) / 2; }
    double width() const { return x1 - x0; }
};

struct Outline {
    ReviewCamera front, back;
    ReviewRaster frontRaster, backRaster;
    // Stretches of body along one height, left to right (-X to +X), in metres.
    std::vector<Run> runs(double y) const {
        std::vector<Run> out;
        const int row = int(std::floor(front.originY - y * front.pixelsPerMeter));
        if (row < 0 || row >= front.height) return out;
        int start = -1;
        for (int x = 0; x <= front.width; ++x) {
            const bool on = x < front.width && frontRaster.covered(x, row);
            if (on && start < 0) start = x;
            if (!on && start >= 0) {
                out.push_back({(start - front.originX) / front.pixelsPerMeter, (x - front.originX) / front.pixelsPerMeter});
                start = -1;
            }
        }
        // Close hairline gaps, then drop slivers.
        for (size_t i = 0; i + 1 < out.size();)
            if (out[i + 1].x0 - out[i].x1 < .004) {
                out[i].x1 = out[i + 1].x1;
                out.erase(out.begin() + std::ptrdiff_t(i + 1));
            } else
                ++i;
        out.erase(std::remove_if(out.begin(), out.end(), [](const Run& r) { return r.width() < .012; }), out.end());
        return out;
    }
    // The highest point of the body straight above or below a spot, as a height in metres.
    double topAt(double x) const {
        const int column = int(std::floor(front.originX + x * front.pixelsPerMeter));
        if (column < 0 || column >= front.width) return -1e30;
        for (int row = 0; row < front.height; ++row)
            if (frontRaster.covered(column, row)) return (front.originY - row) / front.pixelsPerMeter;
        return -1e30;
    }
    // How thick the body is, front to back, at a spot seen from the front (0 where it is not there).
    double thickness(double x, double y) const {
        const int fx = int(std::floor(front.originX + x * front.pixelsPerMeter)), fy = int(std::floor(front.originY - y * front.pixelsPerMeter));
        const int bx = int(std::floor(back.originX - x * back.pixelsPerMeter));
        if (fx < 0 || fy < 0 || fx >= front.width || fy >= front.height || bx < 0 || bx >= back.width) return 0;
        const size_t f = size_t(fy) * size_t(front.width) + size_t(fx), b = size_t(fy) * size_t(back.width) + size_t(bx);
        if (frontRaster.tri[f] == 0xffffffffu || backRaster.tri[b] == 0xffffffffu) return 0;
        return std::max(0.0, double(frontRaster.depth[f]) + double(backRaster.depth[b]));
    }
    // Halfway through the body, front to back, at a spot seen from the front.
    double middleDepth(double x, double y) const {
        const int fx = int(std::floor(front.originX + x * front.pixelsPerMeter)), fy = int(std::floor(front.originY - y * front.pixelsPerMeter));
        const int bx = int(std::floor(back.originX - x * back.pixelsPerMeter));
        if (fx < 0 || fy < 0 || fx >= front.width || fy >= front.height || bx < 0 || bx >= back.width) return 0;
        const size_t f = size_t(fy) * size_t(front.width) + size_t(fx), b = size_t(fy) * size_t(back.width) + size_t(bx);
        if (frontRaster.tri[f] == 0xffffffffu || backRaster.tri[b] == 0xffffffffu) return 0;
        return (double(frontRaster.depth[f]) - double(backRaster.depth[b])) / 2;
    }
};

struct Skeleton {
    std::array<Vec3, JointCount> joint;
    Vec3 leftTip, rightTip;
    std::array<double, 2> armpitY{{-1e30, -1e30}}; // left, right; where the arm joins the torso (hanging arms only)
    // For hanging arms: the stretch of outline each arm takes up at each height, and how deep it sits.
    struct ArmRow {
        double y, x0, x1, z;
        bool hasTracedInnerEdge{};
    };
    std::array<std::vector<ArmRow>, 2> armRows;
    // Whether a point below the armpit lies inside the arm itself, rather than beside it.
    bool insideArm(Vec3 p, int side, bool& hasTracedInnerEdge) const {
        const auto& rows = armRows[size_t(side)];
        if (rows.size() < 2 || p.y > rows.back().y) return false;
        const double step = (rows.back().y - rows.front().y) / double(rows.size() - 1);
        // Fingertips hang a little below the lowest row the outline gave.
        const ArmRow& row = rows[std::min(rows.size() - 1, size_t(std::lround(std::max(0.0, p.y - rows.front().y) / step)))];
        if (p.y < rows.front().y - .5 * (row.x1 - row.x0)) return false;
        hasTracedInnerEdge = row.hasTracedInnerEdge;
        const double width = row.x1 - row.x0;
        return p.x > row.x0 - .006 && p.x < row.x1 + .006 && std::fabs(p.z - row.z) < 1.1 * width + .02;
    }
    double floor{}, height{}, top{};
    J found; // what the outline showed, for the report
};

Skeleton placeJoints(const Part& body, double floor, double top, const std::vector<std::vector<std::array<double, 2>>>& partings) {
    Skeleton s;
    s.floor = floor, s.top = top;
    const double H = s.height = top - floor;
    Mesh mesh;
    mesh.positions = body.points;
    mesh.triangles = body.triangles;
    const ReviewScene scene = reviewSceneFromMesh(mesh, "body");
    Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
    for (const Vec3& p : body.points) {
        low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
        high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
    }
    Outline outline;
    const double scale = 600.0 / std::max(H, 1e-6);
    outline.front.pixelsPerMeter = outline.back.pixelsPerMeter = scale;
    outline.front.width = outline.back.width = int(std::ceil((high.x - low.x) * scale)) + 16;
    outline.front.height = outline.back.height = int(std::ceil((high.y - low.y) * scale)) + 16;
    outline.front.originX = 8 - low.x * scale;
    outline.front.originY = outline.back.originY = 8 + high.y * scale;
    outline.back.towardCamera = {0, 0, -1};
    outline.back.originX = 8 + high.x * scale;
    outline.frontRaster = rasterizeReview(scene, outline.front);
    outline.backRaster = rasterizeReview(scene, outline.back);
    const double cx = (low.x + high.x) / 2, step = 1.0 / scale;

    // Legs: going up from the feet, the height where the gap between them closes.
    double crotch = floor + .45 * H;
    bool legsPart = false;
    auto legRuns = [&](double y, Run& left, Run& right) {
        const auto runs = outline.runs(y);
        for (size_t i = 0; i + 1 < runs.size(); ++i)
            if (runs[i].x1 <= cx + .01 * H && runs[i + 1].x0 >= cx - .01 * H && runs[i + 1].x0 - runs[i].x1 > .004) {
                right = runs[i], left = runs[i + 1];
                return true;
            }
        return false;
    };
    {
        Run l{}, r{};
        int misses = 0;
        for (double y = floor + .05 * H; y < floor + .62 * H; y += step) {
            if (legRuns(y, l, r)) {
                crotch = y;
                legsPart = true;
                misses = 0;
            } else if (legsPart && ++misses > 3)
                break;
        }
    }
    // The hip joint sits above where the legs part, by more on a thick leg than a thin one: a leg
    // swings from inside the pelvis, not from the crotch.
    double legWidth = 0;
    {
        Run l{}, r{};
        if (legRuns(crotch - .03 * H, l, r)) legWidth = (l.width() + r.width()) / 2;
    }
    const double hipY = std::min(crotch + std::max(.07 * H, .7 * legWidth), floor + .62 * H), ankleY = floor + .07 * H, kneeY = ankleY + .5 * (hipY - ankleY);
    auto legCentre = [&](double y, bool left) {
        Run l{}, r{};
        if (legRuns(std::min(y, crotch - 2 * step), l, r)) return left ? l.middle() : r.middle();
        return cx + (left ? 1 : -1) * .09 * H;
    };
    for (bool left : {true, false}) {
        const double hipX = cx + (legCentre(crotch - .02 * H, left) - cx) * .9;
        const double kneeX = legCentre(kneeY, left), ankleX = legCentre(ankleY, left);
        const Vec3 hip{hipX, hipY, outline.middleDepth(hipX, hipY)};
        const Vec3 ankle{ankleX, ankleY, outline.middleDepth(ankleX, ankleY + .02 * H)};
        Vec3 knee{kneeX, kneeY, outline.middleDepth(kneeX, kneeY)};
        // A knee bends forward: it sits a little ahead of the line from hip to ankle, never behind it
        // (a rig built on a knee behind that line bends the leg backwards).
        knee.z = std::max(knee.z, hip.z + (ankle.z - hip.z) * (hipY - kneeY) / std::max(hipY - ankleY, 1e-9) + .012 * H);
        s.joint[left ? LeftUpLeg : RightUpLeg] = hip;
        s.joint[left ? LeftLeg : RightLeg] = knee;
        s.joint[left ? LeftFoot : RightFoot] = ankle;
        s.joint[left ? LeftToeBase : RightToeBase] = {ankleX, floor + .02 * H, ankle.z + .07 * H};
    }

    // Arms: the outermost stretch at each height, wherever something else lies between it and
    // the middle of the body.
    bool hanging = true;
    double shoulderHeight = floor + .80 * H;
    std::array<double, 2> armpit{}, tip{};
    for (int side = 0; side < 2; ++side) { // 0: left (+X), 1: right (-X)
        auto outlineArm = [&](double y) -> std::optional<Run> {
            const auto runs = outline.runs(y);
            if (runs.size() < 2) return std::nullopt;
            if (side == 0) {
                size_t inner = 0; // the first stretch that reaches past the middle
                while (inner < runs.size() && runs[inner].x1 <= cx) ++inner;
                return inner + 1 < runs.size() ? std::optional<Run>(runs.back()) : std::nullopt;
            }
            size_t inner = runs.size();
            while (inner > 0 && runs[inner - 1].x0 >= cx) --inner;
            return inner > 1 ? std::optional<Run>(runs.front()) : std::nullopt;
        };
        // A parting line traced in the plan says exactly where this arm ends and the body begins,
        // also higher up, where the outline shows no daylight between them.
        const std::vector<std::array<double, 2>>* parting = nullptr;
        for (const auto& line : partings) {
            double mean = 0;
            for (const auto& point : line) mean += point[0] / double(line.size());
            if ((mean > cx) == (side == 0)) parting = &line;
        }
        auto partingAt = [&](double y) -> std::optional<double> {
            if (!parting) return std::nullopt;
            for (size_t k = 0; k + 1 < parting->size(); ++k) {
                const auto &a = (*parting)[k], &b = (*parting)[k + 1];
                if ((a[1] - y) * (b[1] - y) > 0 || a[1] == b[1]) continue;
                return a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
            }
            return std::nullopt;
        };
        auto armRun = [&](double y) -> std::optional<Run> {
            auto found = outlineArm(y);
            const auto edge = partingAt(y);
            if (!edge) return found;
            const auto runs = outline.runs(y);
            if (runs.empty()) return found;
            Run run = found ? *found : (side == 0 ? runs.back() : runs.front());
            if (side == 0) run.x0 = std::max(run.x0, *edge), run.x1 = std::max(run.x1, runs.back().x1);
            else run.x1 = std::min(run.x1, *edge), run.x0 = std::min(run.x0, runs.front().x0);
            return run.x1 - run.x0 > .01 ? std::optional<Run>(run) : found;
        };
        // The longest span of heights with an arm, above the knees. A short break (a pouch or a
        // cuff that bridges the gap to the body for a few centimetres) does not end the span.
        double bestLow = 0, bestHigh = 0, runLow = 0, lastSeen = 0;
        bool inside = false;
        for (double y = kneeY; y <= floor + .93 * H + step; y += step) {
            const bool has = y <= floor + .93 * H && armRun(y).has_value();
            if (has) {
                if (!inside) runLow = y, inside = true;
                lastSeen = y;
            } else if (inside && (y - lastSeen > .04 * H || y > floor + .93 * H)) {
                inside = false;
                if (lastSeen - runLow > bestHigh - bestLow) bestLow = runLow, bestHigh = lastSeen;
            }
        }
        const Joint shoulder = side == 0 ? LeftArm : RightArm, elbow = side == 0 ? LeftForeArm : RightForeArm,
                    hand = side == 0 ? LeftHand : RightHand, collar = side == 0 ? LeftShoulder : RightShoulder;
        if (bestHigh - bestLow < .12 * H) {
            hanging = false;
            continue;
        }
        armpit[size_t(side)] = bestHigh, tip[size_t(side)] = bestLow;
        s.armpitY[size_t(side)] = bestHigh;
        for (double y = bestLow; y <= bestHigh; y += step)
            if (const auto run = armRun(y)) s.armRows[size_t(side)].push_back({y, run->x0, run->x1, outline.middleDepth(run->middle(), y), partingAt(y).has_value()});
            else if (!s.armRows[size_t(side)].empty()) s.armRows[size_t(side)].push_back({y, s.armRows[size_t(side)].back().x0, s.armRows[size_t(side)].back().x1, s.armRows[size_t(side)].back().z});
        const Run upperArm = *armRun(bestHigh - 2 * step);
        // The gap under the arm closes well below the shoulder. Follow the line of the arm on
        // upward until it comes within half an arm's thickness of the top of the outline: the
        // joint sits there, inside the shoulder.
        const auto lower = armRun(bestHigh - .25 * (bestHigh - bestLow));
        Vec3 along{upperArm.middle() - (lower ? lower->middle() : upperArm.middle()), .25 * (bestHigh - bestLow), 0};
        along = along * (1.0 / std::max(length(along), 1e-9));
        double shoulderX = upperArm.middle(), shoulderY = bestHigh;
        for (double t = 0; t < .35 * H; t += step) {
            const double x = upperArm.middle() + along.x * t, y = bestHigh + along.y * t;
            if (outline.topAt(x) - y <= .5 * upperArm.width()) break;
            shoulderX = x, shoulderY = y;
        }
        // When no explicit parting line was passed (for example rigging an already-built model whose
        // upper bicep or mantle closes the daylight gap below the armpit), extend armRows upward to
        // just below the shoulder joint along the inner-arm seam so the fused upper arm parts cleanly
        // instead of stretching an armpit web when raised.
        const double anatomicalArmpitY = shoulderY - .05 * H;
        if (!parting && bestHigh < anatomicalArmpitY && !s.armRows[size_t(side)].empty()) {
            const Skeleton::ArmRow topRow = s.armRows[size_t(side)].back();
            for (double y = bestHigh + step; y <= anatomicalArmpitY; y += step) {
                const auto runsAtY = outline.runs(y);
                double outerX = topRow.x1, innerX = topRow.x0;
                if (!runsAtY.empty()) {
                    if (side == 0) outerX = std::max(topRow.x1, runsAtY.back().x1);
                    else innerX = std::min(topRow.x0, runsAtY.front().x0);
                }
                s.armRows[size_t(side)].push_back({y, innerX, outerX, topRow.z});
            }
            s.armpitY[size_t(side)] = anatomicalArmpitY;
        }
        auto centre = [&](double y) {
            const auto run = armRun(std::clamp(y, bestLow + step, bestHigh - 2 * step));
            return run ? run->middle() : upperArm.middle();
        };
        auto at = [&](double y) {
            const double x = centre(y);
            return Vec3{x, y, outline.middleDepth(x, std::clamp(y, bestLow + step, bestHigh - 2 * step))};
        };
        s.joint[shoulder] = {shoulderX, shoulderY, outline.middleDepth(shoulderX, shoulderY)};
        // The wrist is where the arm narrows just above the palm, within anatomical hand length
        // (14%-27% of shoulder-to-fingertip span). Searching up to mid-forearm would mistake a
        // tapered bracer or elbow wrap for the wrist and bend the forearm in half.
        const double armSpan = shoulderY - bestLow;
        double wristY = bestLow + .20 * armSpan;
        {
            double palmWide = 0, forearmWide = 0;
            for (double y = bestLow + .06 * armSpan; y <= bestLow + .15 * armSpan; y += step)
                if (const auto run = armRun(y)) palmWide = std::max(palmWide, run->width());
            for (double y = bestLow + .26 * armSpan; y <= bestLow + .38 * armSpan; y += step)
                if (const auto run = armRun(y)) forearmWide = std::max(forearmWide, run->width());
            std::vector<std::pair<double, double>> widths; // height, width
            for (double y = bestLow + .14 * armSpan; y <= bestLow + .27 * armSpan; y += step)
                if (const auto run = armRun(y)) widths.push_back({y, run->width()});
            if (widths.size() >= 5) {
                std::vector<std::pair<double, double>> smooth = widths;
                for (size_t i = 1; i + 1 < widths.size(); ++i)
                    smooth[i].second = (widths[i - 1].second + widths[i].second + widths[i + 1].second) / 3;
                const auto narrowest = std::min_element(smooth.begin() + 1, smooth.end() - 1, [](const auto& a, const auto& b) { return a.second < b.second; });
                const double neighbourRef = palmWide > 0 && forearmWide > 0 ? std::min(palmWide, forearmWide) : std::max(palmWide, forearmWide);
                if (neighbourRef > 0 && narrowest->second < .94 * neighbourRef) wristY = narrowest->first;
            }
        }
        s.joint[hand] = at(wristY);
        s.joint[elbow] = at(shoulderY - .5 * (shoulderY - wristY));
        s.joint[collar] = {cx + (s.joint[shoulder].x - cx) * .3, shoulderY, s.joint[shoulder].z};
        (side == 0 ? s.leftTip : s.rightTip) = at(bestLow + step);
        shoulderHeight = side == 0 ? shoulderY : (shoulderHeight + shoulderY) / 2;
    }
    if (!hanging) {
        // Arms held out: the farthest point to each side is a hand.
        Vec3 leftTip{cx, floor + .78 * H, 0}, rightTip = leftTip;
        for (const Vec3& p : body.points)
            if (p.y > floor + .42 * H && p.y < floor + .92 * H) {
                if (p.x > leftTip.x) leftTip = p;
                if (p.x < rightTip.x) rightTip = p;
            }
        shoulderHeight = (leftTip.y + rightTip.y) / 2;
        const auto runs = outline.runs(shoulderHeight - .12 * H);
        double torsoHalf = .1 * H;
        for (const Run& run : runs)
            if (run.x0 < cx && run.x1 > cx) torsoHalf = std::min(run.width() / 2, .16 * H);
        for (int side = 0; side < 2; ++side) {
            const double sign = side == 0 ? 1 : -1;
            const Vec3 tipPoint = side == 0 ? leftTip : rightTip;
            const Vec3 shoulder{cx + sign * torsoHalf, tipPoint.y, outline.middleDepth(cx + sign * torsoHalf * .8, tipPoint.y)};
            s.joint[side == 0 ? LeftArm : RightArm] = shoulder;
            s.joint[side == 0 ? LeftForeArm : RightForeArm] = lerp(shoulder, tipPoint, .45);
            s.joint[side == 0 ? LeftHand : RightHand] = lerp(shoulder, tipPoint, .84);
            s.joint[side == 0 ? LeftShoulder : RightShoulder] = {cx + sign * torsoHalf * .35, tipPoint.y, shoulder.z};
        }
        s.leftTip = leftTip, s.rightTip = rightTip;
    }

    // Spine: straight up the middle from the hips to the neck.
    const double neckY = std::min(shoulderHeight + .035 * H, top - .12 * H);
    const Vec3 hips{cx, hipY + .03 * H, outline.middleDepth(cx, hipY + .03 * H)};
    const Vec3 neck{cx, neckY, outline.middleDepth(cx, std::min(neckY, high.y - .02 * H))};
    s.joint[Hips] = hips;
    s.joint[Spine] = lerp(hips, neck, .33);
    s.joint[Spine1] = lerp(hips, neck, .66);
    // A spine runs slightly nearer the back than the belly, capped so back shells or packs do not pull it out of the torso.
    for (Joint joint : {Spine, Spine1}) s.joint[joint].z -= std::min(.06 * outline.thickness(cx, s.joint[joint].y), .022 * H);
    s.joint[Neck] = neck;
    // Never straight above the neck: a bone that points exactly up has no forward, and rig builders refuse it.
    s.joint[Head] = {cx, std::min(neckY + .07 * H, top - .05 * H), neck.z + .005 * H};
    // One side is the mirror of the other. Where the two sides were measured nearly alike they are
    // made exactly alike; where they really differ (one arm raised) they are left as found.
    J mirrored = J::array(), different = J::array();
    const std::pair<Joint, Joint> pairs[] = {{LeftShoulder, RightShoulder}, {LeftArm, RightArm}, {LeftForeArm, RightForeArm}, {LeftHand, RightHand},
                                             {LeftUpLeg, RightUpLeg}, {LeftLeg, RightLeg}, {LeftFoot, RightFoot}, {LeftToeBase, RightToeBase}};
    for (const auto& [l, r] : pairs) {
        Vec3 &a = s.joint[l], &b = s.joint[r];
        const double apart = length(Vec3{(a.x - cx) + (b.x - cx), a.y - b.y, a.z - b.z});
        if (apart > .09 * H) {
            different.push_back({{"joints", {kJointName[l], kJointName[r]}}, {"apart_m", round2(apart)}});
            continue;
        }
        const double out = ((a.x - cx) - (b.x - cx)) / 2, y = (a.y + b.y) / 2, z = (a.z + b.z) / 2;
        a = {cx + out, y, z}, b = {cx - out, y, z};
        mirrored.push_back(kJointName[l]);
    }
    s.found = {{"legs_part_at_m", round2(crotch - floor)}, {"legs_were_found", legsPart},
               {"arms", hanging ? "hanging at the sides" : "held out"}};
    // Arms are the same length. Where one hanging arm was measured reaching lower than the other
    // it has taken in something beside the hand (a skirt's fringe, a pouch): it ends where its twin does.
    if (hanging && !s.armRows[0].empty() && !s.armRows[1].empty()) {
        const double lows[2] = {s.armRows[0].front().y, s.armRows[1].front().y};
        if (std::fabs(lows[0] - lows[1]) > .03 * H) {
            const int longer = lows[0] < lows[1] ? 0 : 1;
            auto& rows = s.armRows[size_t(longer)];
            rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Skeleton::ArmRow& row) { return row.y < lows[1 - longer]; }), rows.end());
            const Vec3 twin = longer == 0 ? s.rightTip : s.leftTip;
            (longer == 0 ? s.leftTip : s.rightTip) = {2 * cx - twin.x, twin.y, twin.z};
            tip[size_t(longer)] = tip[size_t(1 - longer)];
            s.found["arm_cut_to_its_twins_length"] = longer == 0 ? "left" : "right";
        }
    }
    s.found["left_and_right_made_alike"] = mirrored;
    if (!different.empty()) s.found["left_and_right_left_different"] = different;
    if (hanging)
        s.found["arms_leave_torso_at_m"] = {round2(armpit[0] - floor), round2(armpit[1] - floor)},
        s.found["hands_reach_down_to_m"] = {round2(tip[0] - floor), round2(tip[1] - floor)};
    return s;
}

// ---------------------------------------------------------------- bones, poses, motion

struct Quaternion {
    double x{0}, y{0}, z{0}, w{1};
};
Quaternion turn(Vec3 axis, double degrees) {
    const double half = degrees * 3.14159265358979323846 / 360, s = std::sin(half);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(half)};
}
Quaternion operator*(Quaternion a, Quaternion b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
Quaternion conjugate(Quaternion q) { return {-q.x, -q.y, -q.z, q.w}; }
Vec3 rotate(Quaternion q, Vec3 v) {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = Vec3{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x} * 2.0;
    return v + t * q.w + Vec3{u.y * t.z - u.z * t.y, u.z * t.x - u.x * t.z, u.x * t.y - u.y * t.x};
}
// The smallest turn that takes direction `from` to direction `to`.
Quaternion shortestArc(Vec3 from, Vec3 to) {
    const double a = length(from), b = length(to);
    if (a < 1e-12 || b < 1e-12) return {};
    from = from * (1 / a), to = to * (1 / b);
    const double d = dot(from, to);
    if (d < -1 + 1e-9) {
        Vec3 axis = std::fabs(from.x) < .9 ? Vec3{0, -from.z, from.y} : Vec3{-from.z, 0, from.x};
        axis = axis * (1 / length(axis));
        return {axis.x, axis.y, axis.z, 0};
    }
    const Vec3 c{from.y * to.z - from.z * to.y, from.z * to.x - from.x * to.z, from.x * to.y - from.y * to.x};
    Quaternion q{c.x, c.y, c.z, 1 + d};
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {q.x / n, q.y / n, q.z / n, q.w / n};
}
Matrix placed(Vec3 t, Quaternion q) {
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    return {1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0, 2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
            2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0, t.x, t.y, t.z, 1};
}
Vec3 apply(const Matrix& m, Vec3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13], m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}

// The whole skeleton: the 21 body joints first, then fingers, toes and cloth chains.
// A parent always comes before its children. Rest rotations are all zero.
struct Bones {
    std::vector<std::string> name;
    std::vector<int> parent;
    std::vector<Vec3> rest; // world, rest pose
    size_t size() const { return name.size(); }
    int add(std::string n, int p, Vec3 r) {
        name.push_back(std::move(n)), parent.push_back(p), rest.push_back(r);
        return int(name.size()) - 1;
    }
    int find(const std::string& n) const {
        const auto found = std::find(name.begin(), name.end(), n);
        return found == name.end() ? -1 : int(found - name.begin());
    }
};

// Up to four joints per point, as game engines expect.
struct Influence {
    std::array<uint16_t, 4> joint{{0, 0, 0, 0}};
    std::array<float, 4> weight{{0, 0, 0, 0}};
};
Influence strongestFour(std::vector<std::pair<int, float>> all) {
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    Influence out;
    float sum = 0;
    for (size_t k = 0; k < std::min<size_t>(4, all.size()); ++k) sum += std::max(0.f, all[k].second);
    if (sum < 1e-8f) {
        out.weight[0] = 1;
        return out;
    }
    for (size_t k = 0; k < std::min<size_t>(4, all.size()); ++k)
        if (all[k].second > 0) out.joint[k] = uint16_t(all[k].first), out.weight[k] = all[k].second / sum;
    return out;
}
// `share` of a point's weight goes to the given joints; the rest keeps its split.
Influence blended(const Influence& old, double share, std::initializer_list<std::pair<int, double>> fresh) {
    std::vector<std::pair<int, float>> all;
    for (int k = 0; k < 4; ++k)
        if (old.weight[size_t(k)] > 0) all.push_back({old.joint[size_t(k)], float(old.weight[size_t(k)] * (1 - share))});
    for (const auto& [joint, weight] : fresh) {
        const float value = float(share * weight);
        auto found = std::find_if(all.begin(), all.end(), [&](const auto& entry) { return entry.first == joint; });
        if (found != all.end()) found->second += value;
        else all.push_back({joint, value});
    }
    return strongestFour(std::move(all));
}

struct Frame {
    double time{};
    std::vector<Quaternion> rotation; // one per bone, local
    Vec3 hipsAt{};                    // where the root joint is
};
struct Clip {
    std::string name;
    std::vector<Frame> frames;
    bool loops{false};
};
Frame restFrame(const Bones& bones) {
    Frame frame;
    frame.rotation.assign(bones.size(), {});
    frame.hipsAt = bones.rest[0];
    return frame;
}

struct Posed {
    std::vector<Vec3> at;         // where each joint is
    std::vector<Quaternion> turn; // how each joint is turned, world
    Vec3 carry(size_t joint, Vec3 restPoint, const Bones& bones) const { return at[joint] + rotate(turn[joint], restPoint - bones.rest[joint]); }
};
Posed poseOf(const Bones& bones, const Frame& frame) {
    Posed posed;
    posed.at.resize(bones.size()), posed.turn.resize(bones.size());
    for (size_t j = 0; j < bones.size(); ++j) {
        if (bones.parent[j] < 0) {
            posed.at[j] = frame.hipsAt;
            posed.turn[j] = frame.rotation[j];
            continue;
        }
        const size_t parent = size_t(bones.parent[j]);
        posed.at[j] = posed.at[parent] + rotate(posed.turn[parent], bones.rest[j] - bones.rest[parent]);
        posed.turn[j] = posed.turn[parent] * frame.rotation[j];
    }
    return posed;
}
std::vector<Vec3> posedPoints(const std::vector<Vec3>& points, const std::vector<Influence>& skin, const Bones& bones, const Posed& posed) {
    std::vector<Vec3> out(points.size());
    for (size_t v = 0; v < points.size(); ++v) {
        Vec3 sum{0, 0, 0};
        for (int k = 0; k < 4; ++k)
            if (skin[v].weight[size_t(k)] > 0) sum = sum + posed.carry(skin[v].joint[size_t(k)], points[v], bones) * double(skin[v].weight[size_t(k)]);
        out[v] = sum;
    }
    return out;
}

// ---------------------------------------------------------------- fingers and toes

struct Digit {
    std::vector<uint32_t> points; // body points that belong to it
    std::vector<float> along;     // 0 at the knuckle, 1 at the tip
    Vec3 base, middle, tip;
    double length{};
};

// Fingers (or toes) are found by sweeping back from the tips along `axis`: each tip starts its
// own island of surface, and where two islands meet is the web between two digits. A hand
// modelled as a mitten has one island and gives no digits.
std::vector<Digit> findDigits(const Welded& surface, const std::vector<uint8_t>& candidate, Vec3 origin, Vec3 axis, double shortest) {
    const size_t count = surface.points.size();
    std::vector<std::vector<uint32_t>> next(count);
    for (size_t t = 0; t + 2 < surface.triangles.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = surface.triangles[t + size_t(k)], b = surface.triangles[t + size_t((k + 1) % 3)];
            if (candidate[a] && candidate[b]) next[a].push_back(b), next[b].push_back(a);
        }
    std::vector<uint32_t> order;
    std::vector<double> reach(count, 0);
    for (uint32_t v = 0; v < count; ++v)
        if (candidate[v]) {
            reach[v] = dot(surface.points[v] - origin, axis);
            if (reach[v] > 0) order.push_back(v);
        }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return reach[a] > reach[b]; });
    struct Island {
        double tip{};
        std::vector<uint32_t> members;
        size_t own{0};      // members before the first real meeting
        double knuckle{-1}; // height of that meeting
    };
    std::vector<int> islandOf(count, -1);
    std::vector<Island> islands;
    std::vector<int> alias; // island -> the island it was merged into
    auto resolve = [&](int i) {
        while (alias[size_t(i)] != i) i = alias[size_t(i)] = alias[size_t(alias[size_t(i)])];
        return i;
    };
    std::vector<Digit> digits;
    auto finish = [&](const Island& island, size_t members, double knuckle) {
        if (island.tip - knuckle < shortest || members < 4) return;
        Digit digit;
        digit.length = island.tip - knuckle;
        Vec3 sums[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        double counts[3] = {0, 0, 0};
        for (size_t m = 0; m < members; ++m) {
            const uint32_t v = island.members[m];
            const double s = std::clamp((reach[v] - knuckle) / digit.length, 0.0, 1.0);
            digit.points.push_back(v);
            digit.along.push_back(float(s));
            const int band = s < .25 ? 0 : s > .75 ? 2 : (s > .4 && s < .6 ? 1 : -1);
            if (band >= 0) sums[band] = sums[band] + surface.points[v], counts[band] += 1;
        }
        if (counts[0] == 0 || counts[2] == 0) return;
        digit.base = sums[0] * (1 / counts[0]), digit.tip = sums[2] * (1 / counts[2]);
        digit.middle = counts[1] > 0 ? sums[1] * (1 / counts[1]) : (digit.base + digit.tip) * .5;
        // Guard against lumpy mitten/palm chunks being mistaken for individual fingers: a real
        // digit must be slender across its shaft relative to its length.
        const Vec3 dir = digit.tip - digit.base;
        const double dirLen = length(dir);
        if (dirLen < shortest * .65) return;
        const Vec3 unitDir = dir * (1.0 / dirLen);
        double radSum = 0;
        for (size_t m = 0; m < members; ++m) {
            const Vec3 rel = surface.points[island.members[m]] - digit.base;
            const Vec3 perp = rel - unitDir * dot(rel, unitDir);
            radSum += length(perp);
        }
        const double meanRadius = radSum / double(members);
        if (meanRadius > std::max(digit.length * .62, shortest * 1.15)) return;
        digits.push_back(std::move(digit));
    };
    for (uint32_t v : order) {
        int mine = -1;
        for (uint32_t n : next[v]) {
            if (islandOf[n] < 0) continue;
            const int other = resolve(islandOf[n]);
            if (mine < 0) mine = other;
            else if (other != mine) {
                // Two islands meet here. The shorter one ends; the longer carries on.
                int keep = mine, end = other;
                if (islands[size_t(end)].tip > islands[size_t(keep)].tip) std::swap(keep, end);
                Island& longer = islands[size_t(keep)];
                Island& shorter = islands[size_t(end)];
                if (shorter.tip - reach[v] >= shortest) {
                    finish(shorter, shorter.knuckle < 0 ? shorter.members.size() : shorter.own, shorter.knuckle < 0 ? reach[v] : shorter.knuckle);
                    if (longer.knuckle < 0) longer.knuckle = reach[v], longer.own = longer.members.size();
                }
                longer.members.insert(longer.members.end(), shorter.members.begin(), shorter.members.end());
                alias[size_t(end)] = keep;
                mine = keep;
            }
        }
        if (mine < 0) {
            mine = int(islands.size());
            islands.push_back({reach[v], {}, 0, -1});
            alias.push_back(mine);
        }
        islands[size_t(mine)].members.push_back(v);
        islandOf[v] = mine;
    }
    // Whatever is still standing and once met another digit is the last digit.
    for (size_t i = 0; i < islands.size(); ++i)
        if (alias[i] == int(i) && islands[i].knuckle >= 0) finish(islands[i], islands[i].own, islands[i].knuckle);
    return digits;
}

// ---------------------------------------------------------------- hanging cloth

// A column of joints down a piece of hanging cloth. The top joint rides on a body joint; the
// rest swing. The last is an end marker and carries no weight.
struct ClothChain {
    std::vector<int> joints;
};
struct Capsule {
    int joint, toward; // from one joint to another
    double radius;
};

std::vector<ClothChain> clothChainsOf(const Bones& bones) {
    std::vector<ClothChain> chains;
    for (size_t j = 0; j < bones.size(); ++j) {
        if (bones.name[j].rfind("Cloth_", 0) != 0 || bones.name[size_t(bones.parent[j])].rfind("Cloth_", 0) == 0) continue;
        ClothChain chain;
        int at = int(j);
        while (at >= 0) {
            chain.joints.push_back(at);
            int child = -1;
            for (size_t c = size_t(at) + 1; c < bones.size(); ++c)
                if (bones.parent[c] == at) {
                    child = int(c);
                    break;
                }
            at = child;
        }
        if (chain.joints.size() >= 2) chains.push_back(std::move(chain));
    }
    return chains;
}

// Lets the cloth chains hang and swing through a motion and writes the result into its frames.
// Returns how far the hems end up from where rigid cloth would have been, at most, in metres.
double simulateCloth(const Bones& bones, const std::vector<ClothChain>& chains, const std::vector<Capsule>& capsules, Clip& clip) {
    if (chains.empty() || clip.frames.size() < 2) return 0;
    struct State {
        std::vector<Vec3> now, before;
    };
    std::vector<State> states(chains.size());
    double swing = 0;
    const int passes = clip.loops ? 3 : 1; // a looping motion is run in until it repeats
    bool started = false;
    for (int pass = 0; pass < passes; ++pass)
        for (size_t f = 0; f < clip.frames.size(); ++f) {
            Frame& frame = clip.frames[f];
            for (const ClothChain& chain : chains)
                for (int joint : chain.joints) frame.rotation[size_t(joint)] = {};
            const Posed posed = poseOf(bones, frame);
            for (size_t c = 0; c < chains.size(); ++c) {
                const ClothChain& chain = chains[c];
                State& state = states[c];
                const size_t n = chain.joints.size();
                // Where the chain would be if it were stiff, carried by the joint it hangs from.
                const size_t carrier = size_t(bones.parent[size_t(chain.joints[0])]);
                const Vec3 anchor = bones.rest[size_t(chain.joints[0])];
                Vec3 outside{anchor.x - bones.rest[Hips].x, 0, anchor.z - bones.rest[Hips].z};
                const double radial = length(outside);
                if (radial > 1e-6) outside = rotate(posed.turn[carrier], outside * (1.0 / radial));
                const bool nearHips = anchor.y <= bones.rest[Spine].y + .03 &&
                                      anchor.y >= bones.rest[LeftLeg].y;
                std::vector<Vec3> stiff(n);
                for (size_t i = 0; i < n; ++i) stiff[i] = posed.carry(carrier, bones.rest[size_t(chain.joints[i])], bones);
                if (!started) state.now = state.before = stiff;
                const int steps = 3;
                for (int step = 0; step < steps; ++step) {
                    for (size_t i = 1; i < n; ++i) {
                        const Vec3 velocity = (state.now[i] - state.before[i]) * .9;
                        state.before[i] = state.now[i];
                        state.now[i] = state.now[i] + velocity;
                        // The rest pose is how the cloth hangs under its own weight. Weight pulls it
                        // back to that hang wherever its top goes; its cut pulls it, more weakly,
                        // to follow the joint it is sewn to.
                        const Vec3 hang = stiff[0] + (bones.rest[size_t(chain.joints[i])] - bones.rest[size_t(chain.joints[0])]);
                        state.now[i] = state.now[i] + (hang - state.now[i]) * .10 + (stiff[i] - state.now[i]) * .02;
                    }
                    state.now[0] = state.before[0] = stiff[0];
                    for (int round = 0; round < 6; ++round) {
                        for (size_t i = 1; i < n; ++i) {
                            const double rest = length(bones.rest[size_t(chain.joints[i])] - bones.rest[size_t(chain.joints[i - 1])]);
                            const Vec3 d = state.now[i] - state.now[i - 1];
                            const double l = std::max(length(d), 1e-9);
                            state.now[i] = state.now[i - 1] + d * (rest / l);
                        }
                        for (size_t i = 1; i < n; ++i)
                            for (const Capsule& capsule : capsules) {
                                const Vec3 a = posed.at[size_t(capsule.joint)], b = posed.at[size_t(capsule.toward)], ab = b - a;
                                const double t = std::clamp(dot(state.now[i] - a, ab) / std::max(dot(ab, ab), 1e-12), 0.0, 1.0);
                                const Vec3 nearest = a + ab * t, away = state.now[i] - nearest;
                                const double distance = length(away), keep = capsule.radius + .012;
                                if (nearHips && radial > 1e-6 &&
                                    (capsule.joint == LeftUpLeg || capsule.joint == RightUpLeg || capsule.joint == Hips)) {
                                    // Keep the skirt on the same side of a moving thigh as at rest.
                                    // Pure radial projection can push cloth inward once a knee overtakes it.
                                    const double depth = dot(away, outside);
                                    const double lateral2 = std::max(0.0, dot(away, away) - depth * depth);
                                    if (lateral2 < keep * keep && depth > -keep) {
                                        const double clearance = std::sqrt(keep * keep - lateral2) - depth;
                                        if (clearance > 0) state.now[i] = state.now[i] + outside * clearance;
                                    }
                                } else if (distance < keep && distance > 1e-9) state.now[i] = nearest + away * (keep / distance);
                            }
                    }
                }
                if (pass + 1 < passes) continue;
                // Turn each joint so it points at the next one.
                Quaternion parentTurn = posed.turn[carrier];
                for (size_t i = 0; i + 1 < n; ++i) {
                    const Vec3 restDirection = bones.rest[size_t(chain.joints[i + 1])] - bones.rest[size_t(chain.joints[i])];
                    const Quaternion world = shortestArc(restDirection, state.now[i + 1] - state.now[i]);
                    frame.rotation[size_t(chain.joints[i])] = conjugate(parentTurn) * world;
                    parentTurn = world;
                }
                swing = std::max(swing, length(state.now[n - 1] - stiff[n - 1]));
            }
            started = true;
        }
    if (clip.loops) clip.frames.back().rotation = clip.frames.front().rotation; // the loop closes
    return swing;
}

// ---------------------------------------------------------------- writing and drawing motion

void writeClip(Editor& editor, const Bones& bones, const std::vector<size_t>& nodeOf, const Clip& clip) {
    J& json = editor.json;
    if (!json.contains("animations")) json["animations"] = J::array();
    Stream time;
    time.type = "SCALAR", time.components = 1, time.count = clip.frames.size();
    for (const Frame& frame : clip.frames) time.values.push_back(frame.time);
    const size_t input = editor.add(time, 0, true);
    J animation = {{"name", clip.name}, {"samplers", J::array()}, {"channels", J::array()}};
    for (size_t j = 0; j < bones.size(); ++j) {
        bool moves = false;
        std::vector<float> values;
        for (const Frame& frame : clip.frames) {
            const Quaternion& q = frame.rotation[j];
            moves = moves || std::fabs(q.w) < 1 - 1e-9;
            values.insert(values.end(), {float(q.x), float(q.y), float(q.z), float(q.w)});
        }
        if (!moves) continue;
        animation["channels"].push_back({{"sampler", animation["samplers"].size()}, {"target", {{"node", nodeOf[j]}, {"path", "rotation"}}}});
        animation["samplers"].push_back({{"input", input}, {"output", editor.addFloats(values, "VEC4")}, {"interpolation", "LINEAR"}});
    }
    std::vector<float> shifts;
    bool shifted = false;
    for (const Frame& frame : clip.frames) {
        shifted = shifted || length(frame.hipsAt - bones.rest[0]) > 1e-9;
        shifts.insert(shifts.end(), {float(frame.hipsAt.x), float(frame.hipsAt.y), float(frame.hipsAt.z)});
    }
    if (shifted) {
        animation["channels"].push_back({{"sampler", animation["samplers"].size()}, {"target", {{"node", nodeOf[0]}, {"path", "translation"}}}});
        animation["samplers"].push_back({{"input", input}, {"output", editor.addFloats(shifts, "VEC3")}, {"interpolation", "LINEAR"}});
    }
    json["animations"].push_back(animation);
}

// Reads a written file back the way a viewer would and draws one of its motions: a sheet of six
// moments (colour and clay, front-left above back-left) and a short video. The camera follows
// the character so a walk that travels stays in frame.
void drawMotion(const std::string& glbPath, int animation, const std::string& name, double duration, bool loops, const std::string& directory, J& pictures, J& report) {
    std::filesystem::create_directories(directory);
    const size_t shots = 6;
    std::vector<double> at;
    for (size_t i = 0; i < shots; ++i) at.push_back(duration * double(i) / double(loops ? shots : shots - 1));
    const int frames = std::max(2, int(std::lround(duration * 30)));
    std::vector<double> every;
    for (int f = 0; f < frames; ++f) every.push_back(f / 30.0);
    ReviewPoses motion = loadReviewPoses(glbPath, animation, every);
    // One frame size for the whole motion, from the largest the character gets.
    double wide = 0, lowY = 1e30, highY = -1e30;
    std::vector<Vec3> middles;
    for (const auto& positions : motion.positions) {
        Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
        for (const Vec3& p : positions) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        wide = std::max(wide, std::hypot(high.x - low.x, high.z - low.z));
        lowY = std::min(lowY, low.y), highY = std::max(highY, high.y);
        middles.push_back({(low.x + high.x) / 2, 0, (low.z + high.z) / 2});
    }
    ReviewPictureOptions picture;
    picture.width = 520, picture.height = 640;
    picture.widthM = 1.1 * std::max(wide, (highY - lowY) * double(picture.width) / picture.height);
    auto frameAt = [&](size_t f, double yaw, bool clay) {
        motion.scene.positions = motion.positions[f];
        motion.scene.normals = motion.normals[f];
        picture.centre = Vec3{middles[f].x, (lowY + highY) / 2, middles[f].z};
        picture.yawDeg = yaw;
        picture.clay = clay;
        return renderReviewPicture(motion.scene, picture);
    };
    for (bool clay : {false, true}) {
        std::vector<uint8_t> sheet(size_t(picture.width) * shots * size_t(picture.height) * 2 * 3, 255);
        for (size_t i = 0; i < shots; ++i) {
            const size_t f = std::min(size_t(frames - 1), size_t(std::lround(at[i] * 30)));
            for (int row = 0; row < 2; ++row) {
                const auto rgb = frameAt(f, row == 0 ? 28 : 152, clay);
                for (int y = 0; y < picture.height; ++y)
                    std::copy_n(&rgb[size_t(y) * size_t(picture.width) * 3], size_t(picture.width) * 3,
                                &sheet[((size_t(row) * size_t(picture.height) + size_t(y)) * size_t(picture.width) * shots + i * size_t(picture.width)) * 3]);
            }
        }
        const std::string file = name + (clay ? "-clay.png" : ".png");
        writeReviewPNG((std::filesystem::path(directory) / file).string(), picture.width * int(shots), picture.height * 2, 3, sheet);
        pictures.push_back(file);
    }
    VideoSpec spec;
    spec.path = (std::filesystem::path(directory) / (name + ".mp4")).string();
    spec.width = picture.width * 2, spec.height = picture.height, spec.fps = 30;
    std::filesystem::remove(spec.path);
    VideoRecorder recorder(spec);
    std::vector<std::vector<uint8_t>> rendered;
    for (int f = 0; f < frames; ++f) {
        std::vector<uint8_t> bgra(size_t(spec.width) * size_t(spec.height) * 4, 255);
        for (int half = 0; half < 2; ++half) {
            const auto rgb = frameAt(size_t(f), half == 0 ? 28 : 152, false);
            for (int y = 0; y < picture.height; ++y)
                for (int x = 0; x < picture.width; ++x) {
                    const uint8_t* from = &rgb[(size_t(y) * size_t(picture.width) + size_t(x)) * 3];
                    uint8_t* to = &bgra[(size_t(y) * size_t(spec.width) + size_t(half * picture.width + x)) * 4];
                    to[0] = from[2], to[1] = from[1], to[2] = from[0];
                }
        }
        rendered.push_back(std::move(bgra));
    }
    bool ok = true;
    const int repeats = loops && duration < 2.5 ? 3 : 1;
    for (int repeat = 0; repeat < repeats && ok; ++repeat)
        for (const auto& frame : rendered) ok = ok && recorder.pushBGRA(frame.data(), size_t(spec.width) * 4);
    if (ok && recorder.finish()) pictures.push_back(name + ".mp4");
    else report["video_problem"] = recorder.error();
    // The video writer can leave its working copies behind when it replaces a file.
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        if (entry.path().filename().string().rfind(name + ".mp4.sb-", 0) == 0) std::filesystem::remove(entry.path());
}

double percentile(std::vector<float>& values, double share) {
    if (values.empty()) return 0;
    const size_t at = std::min(values.size() - 1, size_t(double(values.size()) * share));
    std::nth_element(values.begin(), values.begin() + std::ptrdiff_t(at), values.end());
    return values[at];
}

// How thick the body is around each of its main bones, for cloth to rest against.
// `owner`, when given, says which body joint a helper bone's points count toward.
std::vector<Capsule> bodyCapsules(const Bones& bones, const std::vector<Vec3>& points, const std::vector<Influence>& skin, const std::vector<int>& owner = {}) {
    std::vector<Capsule> capsules;
    for (int j = 0; j < JointCount; ++j) {
        int child = -1;
        for (int c = 0; c < JointCount; ++c)
            if (bones.parent[size_t(c)] == j) {
                child = c;
                break;
            }
        if (child < 0 || j == LeftShoulder || j == RightShoulder) continue;
        const Vec3 a = bones.rest[size_t(j)], ab = bones.rest[size_t(child)] - a;
        std::vector<float> distances;
        for (size_t v = 0; v < points.size(); ++v) {
            // With helper bones a limb's hold on a point is split between the limb bone and its twist bones.
            float held = 0;
            for (int k = 0; k < 4; ++k)
                if ((owner.empty() ? int(skin[v].joint[size_t(k)]) : owner[skin[v].joint[size_t(k)]]) == j && (k == 0 || !owner.empty())) held += skin[v].weight[size_t(k)];
            if (held < .5f) continue;
            const double t = std::clamp(dot(points[v] - a, ab) / std::max(dot(ab, ab), 1e-12), 0.0, 1.0);
            distances.push_back(float(length(points[v] - (a + ab * t))));
        }
        if (distances.size() < 8) continue;
        const double fitted = j == LeftUpLeg || j == RightUpLeg ? .90 : .5;
        capsules.push_back({j, child, std::clamp(percentile(distances, fitted), .02, .3)});
    }
    return capsules;
}

// ---------------------------------------------------------------- helper bones

// Bones no clip drives. Each one is worked out from a joint a clip does drive, in every frame of
// every motion written to the file, so a game engine only has to play the clip.
//   kind 0: sits along an upper limb and undoes part of that limb's own twist (none of the twist
//           reaches the shoulder or hip end, all of it the elbow or knee end)
//   kind 1: sits along a lower limb and takes a share of the twist of the joint at its far end
//           (the hand turns over; the forearm follows a third, two thirds, all the way)
//   kind 2: sits at a joint and makes half its turn, so the skin at the bend keeps its thickness
struct Helper {
    int bone{}, driver{}, kind{};
    double share{};
    Vec3 axis{0, 1, 0};
};
const char* const kHelperKind[] = {"undoes part of its parent's twist", "takes a share of the driver's twist", "makes half the driver's turn"};
double twistDegrees(Quaternion q, Vec3 axis) {
    double along = q.x * axis.x + q.y * axis.y + q.z * axis.z, w = q.w;
    if (w < 0) along = -along, w = -w;
    return 2 * std::atan2(along, w) * 180 / 3.14159265358979323846;
}
void driveHelpers(const std::vector<Helper>& helpers, Frame& frame) {
    for (const Helper& helper : helpers) {
        Quaternion q = frame.rotation[size_t(helper.driver)];
        if (helper.kind == 2) {
            if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
            // Strip axial shaft twist before halving so half-way bend bones (especially HipHalf,
            // where UpLegTwist1 already cancels twist at the groin) bend purely in the joint plane.
            const double axLen = length(helper.axis);
            if (axLen > .5) {
                const Vec3 ax = helper.axis * (1.0 / axLen);
                const double proj = q.x * ax.x + q.y * ax.y + q.z * ax.z;
                Quaternion tw{ax.x * proj, ax.y * proj, ax.z * proj, q.w};
                const double tn = std::sqrt(tw.x * tw.x + tw.y * tw.y + tw.z * tw.z + tw.w * tw.w);
                if (tn > 1e-9) {
                    tw = {tw.x / tn, tw.y / tn, tw.z / tn, tw.w / tn};
                    q = q * conjugate(tw);
                    if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
                }
            }
            q.w += 1;
            const double size = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            frame.rotation[size_t(helper.bone)] = size > 1e-9 ? Quaternion{q.x / size, q.y / size, q.z / size, q.w / size} : Quaternion{};
        } else
            frame.rotation[size_t(helper.bone)] = turn(helper.axis, twistDegrees(q, helper.axis) * (helper.kind == 0 ? helper.share - 1 : helper.share));
    }
}
// Helpers are written into the file with the skeleton, so `layer-motion` and game adapters find them.
nlohmann::json helpersAsJSON(const Bones& bones, const std::vector<Helper>& helpers) {
    nlohmann::json out = nlohmann::json::array();
    for (const Helper& helper : helpers)
        out.push_back({{"name", bones.name[size_t(helper.bone)]}, {"driver", bones.name[size_t(helper.driver)]}, {"kind", helper.kind}, {"does", kHelperKind[helper.kind]},
                       {"share", helper.share}, {"axis", {helper.axis.x, helper.axis.y, helper.axis.z}}});
    return out;
}
std::vector<Helper> helpersFromJSON(const Bones& bones, const nlohmann::json& list) {
    std::vector<Helper> helpers;
    for (const auto& item : list) {
        Helper helper;
        helper.bone = bones.find(item.value("name", std::string())), helper.driver = bones.find(item.value("driver", std::string()));
        helper.kind = item.value("kind", 0), helper.share = item.value("share", 0.0);
        if (item.contains("axis") && item["axis"].size() == 3) helper.axis = {item["axis"][0], item["axis"][1], item["axis"][2]};
        if (helper.bone >= 0 && helper.driver >= 0 && helper.kind >= 0 && helper.kind <= 2) helpers.push_back(helper);
    }
    return helpers;
}
} // namespace

nlohmann::json rigLayeredModel(const std::string& inputPath, const std::string& outputPath, const LayerRigOptions& options) {
    // The checklist comes first. Two parts with one name cannot be told apart by the options that
    // name parts, so that is refused; the rest is reported for whoever takes the model on.
    const J ready = checkRigReady(inputPath);
    for (const auto& check : ready["checks"])
        if (check["check"] == "every part named once" && !check["ok"].get<bool>())
            throw std::invalid_argument("layer-rig: " + check["found"].dump() + ". " + check["fix"].get<std::string>());
    Editor editor(inputPath);
    J& json = editor.json;
    if (json.contains("skins") && !json["skins"].empty()) throw std::invalid_argument("layer-rig needs a static model; " + inputPath + " already has a skeleton");
    const auto world = editor.worldMatrices();
    const J& nodes = json.at("nodes");

    std::vector<Part> parts;
    J& meshes = json.at("meshes");
    for (size_t m = 0; m < meshes.size(); ++m)
        for (size_t p = 0; p < meshes[m]["primitives"].size(); ++p) {
            const J& primitive = meshes[m]["primitives"][p];
            if (primitive.value("mode", 4) != 4 || !primitive.contains("indices") || !primitive["attributes"].contains("POSITION")) continue;
            Part part;
            part.mesh = m, part.primitive = p;
            part.node = glbedit::nodeOfMesh(json, m);
            if (part.node < 0) continue; // a mesh nothing shows
            part.name = glbedit::meshNameOf(json, m);
            const Matrix& toWorld = world[size_t(part.node)];
            const Matrix none = glbedit::identity();
            for (size_t i = 0; i < 16; ++i) part.baked = part.baked || std::fabs(toWorld[i] - none[i]) > 1e-9;
            const Stream position = editor.read(primitive["attributes"]["POSITION"].get<size_t>());
            part.points.resize(position.count);
            for (size_t v = 0; v < position.count; ++v) part.points[v] = apply(toWorld, {position.at(v, 0), position.at(v, 1), position.at(v, 2)});
            const Stream index = editor.read(primitive["indices"].get<size_t>());
            part.triangles.resize(index.count);
            for (size_t i = 0; i < index.count; ++i) part.triangles[i] = uint32_t(index.values[i]);
            const J& node = nodes[size_t(part.node)];
            if (node.contains("extras") && node["extras"].is_object()) {
                part.supportFollow = std::clamp(node["extras"].value("forge_support_follow", 0.0), 0.0, 1.0);
                part.torsoStrap = node["extras"].value("forge_torso_strap", false);
            }
            const bool marked = node.contains("extras") && node["extras"].is_object() && node["extras"].contains("forge_kind");
            part.rigid = marked || std::find(options.rigid.begin(), options.rigid.end(), part.name) != options.rigid.end();
            if (marked && node["extras"].contains("attach_point_m") && node["extras"]["attach_point_m"].size() == 3)
                part.attach = Vec3{node["extras"]["attach_point_m"][0], node["extras"]["attach_point_m"][1], node["extras"]["attach_point_m"][2]};
            parts.push_back(std::move(part));
        }
    if (parts.empty()) throw std::invalid_argument(inputPath + " has no triangle parts to rig");
    for (const std::string& name : options.rigid)
        if (std::none_of(parts.begin(), parts.end(), [&](const Part& part) { return part.name == name; }))
            throw std::invalid_argument("layer-rig: no part is named " + name);

    // The body: named, or the part that takes up the most room.
    size_t bodyIndex = parts.size();
    double floor = 1e30, top = -1e30, largest = -1;
    for (size_t i = 0; i < parts.size(); ++i) {
        Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
        for (const Vec3& p : parts[i].points) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        floor = std::min(floor, low.y), top = std::max(top, high.y);
        const double room = (high.x - low.x) * (high.y - low.y) * (high.z - low.z);
        if (options.body.empty() ? (!parts[i].rigid && room > largest) : parts[i].name == options.body) {
            largest = room;
            bodyIndex = i;
        }
    }
    if (bodyIndex == parts.size()) throw std::invalid_argument("layer-rig: no part is named " + options.body);
    Part& body = parts[bodyIndex];
    body.rigid = false;
    // Parting lines as heights and sideways positions in the world (front and rear drawings only).
    std::vector<std::vector<std::array<double, 2>>> partingLines;
    for (const LayerRigOptions::Parting& parting : options.partings) {
        const Vec3 toward = parting.camera.towardCamera * (1 / length(parting.camera.towardCamera));
        const double rightX = parting.camera.up.y * toward.z - parting.camera.up.z * toward.y; // x of "screen right"
        if (std::fabs(rightX) < .9) continue;
        std::vector<std::array<double, 2>> line;
        for (const auto& point : parting.line)
            line.push_back({(point[0] - parting.camera.originX) / parting.camera.pixelsPerMeter * rightX, (parting.camera.originY - point[1]) / parting.camera.pixelsPerMeter});
        if (line.size() >= 2) partingLines.push_back(std::move(line));
    }
    const Skeleton skeleton = placeJoints(body, floor, top, partingLines);
    const double H = skeleton.height;

    // Bind the body alone, on its joined-up surface.
    Welded bodySurface = weld(body.points, body.triangles);
    size_t cutTriangles = 0;
    bool handCutRefused = false; // the hand-from-hip cut would have sliced body off the torso
    struct HardArea {
        std::string name;
        int joint;
        Vec3 low, high;
        size_t points;
    };
    std::vector<HardArea> hardAreas;
    std::vector<uint8_t> hardPoint; // per body point: inside a hard area
    std::vector<uint8_t> region, armSide; // per body point. region 1: hand or lower forearm, 2: hip cloth touching one
    std::array<size_t, 2> tracedUpperArmPoints{{0, 0}};
    std::vector<size_t> bridgeTriangles;   // body triangles that join the two
    std::vector<float> bodyWeights(bodySurface.points.size() * JointCount, 0);
    {
        RiggedModel model;
        model.mesh.positions = bodySurface.points;
        model.mesh.triangles = bodySurface.triangles;
        model.joints.resize(JointCount);
        std::vector<std::pair<Vec3, Vec3>> bones(JointCount);
        for (int j = 0; j < JointCount; ++j) {
            RigJoint& joint = model.joints[size_t(j)];
            joint.name = kJointName[j];
            joint.parent = kJointParent[j];
            joint.restWorldPos = skeleton.joint[size_t(j)];
            Vec3 end = skeleton.joint[size_t(j)];
            for (int c = 0; c < JointCount; ++c)
                if (kJointParent[c] == j) {
                    end = skeleton.joint[size_t(c)];
                    break;
                }
            if (j == Head) end = {end.x, top, end.z};
            if (j == LeftHand) end = skeleton.leftTip;
            if (j == RightHand) end = skeleton.rightTip;
            if (j == LeftToeBase || j == RightToeBase) end = end + Vec3{0, 0, .05 * H};
            bones[size_t(j)] = {skeleton.joint[size_t(j)], end};
        }
        bindGeodesicVoxelWeights(model, bones);
        for (size_t v = 0; v < bodySurface.points.size(); ++v)
            for (int k = 0; k < 4; ++k) bodyWeights[v * JointCount + model.skinJoints[v][size_t(k)]] += model.skinWeights[v][size_t(k)];
        // A hand hanging beside the hip is close to it in space but far from it along the skin.
        // Binding by closeness alone lets the forearm drag the hip pouches about, so the forearm
        // and hand only keep what can be reached from the fingertips along the surface.
        {
            const size_t count = bodySurface.points.size();
            std::vector<std::vector<std::pair<uint32_t, float>>> links(count);
            for (size_t t = 0; t + 2 < bodySurface.triangles.size(); t += 3)
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = bodySurface.triangles[t + size_t(k)], b = bodySurface.triangles[t + size_t((k + 1) % 3)];
                    const float d = float(length(bodySurface.points[a] - bodySurface.points[b]));
                    links[a].push_back({b, d});
                    links[b].push_back({a, d});
                }
            // Separate shells that touch (a bracer over a forearm) count as joined.
            {
                const double reach = .006;
                std::unordered_map<uint64_t, std::vector<uint32_t>> boxes;
                auto key = [&](Vec3 p, int dx, int dy, int dz) {
                    const int64_t x = int64_t(std::floor(p.x / reach)) + dx, y = int64_t(std::floor(p.y / reach)) + dy, z = int64_t(std::floor(p.z / reach)) + dz;
                    return uint64_t((x & 0x1fffff) | ((y & 0x1fffff) << 21) | ((z & 0x1fffff) << 42));
                };
                for (uint32_t v = 0; v < count; ++v) boxes[key(bodySurface.points[v], 0, 0, 0)].push_back(v);
                for (uint32_t v = 0; v < count; ++v)
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const auto found = boxes.find(key(bodySurface.points[v], dx, dy, dz));
                                if (found == boxes.end()) continue;
                                for (uint32_t other : found->second) {
                                    const double d = length(bodySurface.points[v] - bodySurface.points[other]);
                                    if (other > v && d <= reach) {
                                        links[v].push_back({other, float(d)});
                                        links[other].push_back({v, float(d)});
                                    }
                                }
                            }
            }
            using Entry = std::pair<float, uint32_t>;
            auto surfaceDistance = [&](const std::vector<uint8_t>& seeds) {
                std::vector<float> along(count, 1e30f);
                std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
                for (uint32_t v = 0; v < count; ++v)
                    if (seeds[v]) {
                        along[v] = 0;
                        queue.push({0.f, v});
                    }
                while (!queue.empty()) {
                    const auto [d, v] = queue.top();
                    queue.pop();
                    if (d > along[v]) continue;
                    for (const auto& [next, step] : links[v])
                        if (d + step < along[next]) {
                            along[next] = d + step;
                            queue.push({d + step, next});
                        }
                }
                return along;
            };
            // Cloth hanging at the hip is often fused to the hand resting against it. Such cloth
            // is nearer the waist than the fingertips along the surface, and stays with the waist.
            std::vector<uint8_t> waist(count, 0);
            const double waistHalf = 1.3 * std::max(std::fabs(skeleton.joint[LeftUpLeg].x - skeleton.joint[Hips].x), .05 * H);
            for (uint32_t v = 0; v < count; ++v) {
                const Vec3& p = bodySurface.points[v];
                waist[v] = p.y > skeleton.joint[LeftUpLeg].y - .03 * H && p.y < skeleton.joint[Spine].y && std::fabs(p.x - skeleton.joint[Hips].x) < waistHalf;
            }
            const std::vector<float> fromWaist = surfaceDistance(waist);
            region.assign(count, 0);
            armSide.assign(count, 0);
            std::vector<uint32_t> scraps;
            for (int side = 0; side < 2; ++side) {
                const Joint collar = side == 0 ? LeftShoulder : RightShoulder;
                const Joint arm = side == 0 ? LeftArm : RightArm, fore = side == 0 ? LeftForeArm : RightForeArm, hand = side == 0 ? LeftHand : RightHand;
                const Vec3 tip = side == 0 ? skeleton.leftTip : skeleton.rightTip;
                const double lower = length(skeleton.joint[hand] - skeleton.joint[fore]) + length(tip - skeleton.joint[hand]);
                const double whole = lower + length(skeleton.joint[fore] - skeleton.joint[arm]);
                std::vector<uint8_t> fingertips(count, 0);
                // On a coarse body the nearest point may be further off than a fingertip is wide.
                auto around = [&](Vec3 centre, double radius) {
                    double nearest = 1e30;
                    for (uint32_t v = 0; v < count; ++v) nearest = std::min(nearest, length(bodySurface.points[v] - centre));
                    return std::max(radius, nearest * 1.5);
                };
                const double tipReach = around(tip, .035 * H), shoulderReach = around(skeleton.joint[arm], .07 * H);
                for (uint32_t v = 0; v < count; ++v) fingertips[v] = length(bodySurface.points[v] - tip) < tipReach;
                const std::vector<float> along = surfaceDistance(fingertips);
                // The shoulder competes too, so the upper arm is never mistaken for hip cloth.
                std::vector<uint8_t> shoulderSeed(count, 0);
                for (uint32_t v = 0; v < count; ++v) shoulderSeed[v] = length(bodySurface.points[v] - skeleton.joint[arm]) < shoulderReach;
                const std::vector<float> fromShoulder = surfaceDistance(shoulderSeed);
                for (size_t v = 0; v < count; ++v) {
                    float* w = &bodyWeights[v * JointCount];
                    // Surface distance runs round the limb, so it is a little longer than the bone.
                    // Below the armpit an arm and the torso are separate things, told apart by where
                    // the outline put the arm. Cloth that hangs at the hip is often fused to the hand
                    // resting on it; going by surface distance alone would hand that cloth to the arm.
                    const Vec3& p = bodySurface.points[v];
                    const bool below = !skeleton.armRows[size_t(side)].empty() && p.y < skeleton.armpitY[size_t(side)] - .02 * H &&
                                       (side == 0 ? p.x > skeleton.joint[Hips].x : p.x < skeleton.joint[Hips].x);
                    // Something that bulges into the arm's outline from the body's side (a hip pouch) is close
                    // to the waist along the surface and a long way from the fingertips; it is not the arm.
                    bool traced = false;
                    const bool withinArm = below && skeleton.insideArm(p, side, traced);
                    // A fused upper arm is also a short surface path from the waist. Its
                    // reviewed inner edge takes precedence at the rows covered by the trace.
                    const bool tracedUpperArm = traced && p.y > skeleton.joint[fore].y - .015 * H;
                    const bool nearerWaist = fromWaist[v] < .5f * along[v] && along[v] > .14 * H;
                    const bool inArm = withinArm && (tracedUpperArm || !nearerWaist);
                    if (inArm && tracedUpperArm && nearerWaist) ++tracedUpperArmPoints[size_t(side)];
                    const bool hipCloth = below ? !inArm : fromWaist[v] < std::min(along[v], fromShoulder[v]) && along[v] < whole * 1.1 + .03 * H;
                    if (inArm) region[v] = 1, armSide[v] = uint8_t(1 + side);
                    else if (below) region[v] = 2;
                    else if (along[v] < lower * 1.25 + .06 * H && !hipCloth) armSide[v] = uint8_t(1 + side);
                    if (inArm) { // a point inside the arm follows the arm, blending smoothly into collar/ribcage at the deltoid
                        const float deltoid = float(smoothstep(skeleton.armpitY[size_t(side)] - .07 * H, skeleton.armpitY[size_t(side)] - .015 * H, p.y));
                        float kept = w[arm] + w[fore] + w[hand] + deltoid * (w[collar] + w[Spine1]);
                        if (kept < 1e-4f) w[fore] = 1, kept = 1;
                        w[collar] *= deltoid;
                        w[Spine1] *= deltoid * .5f;
                        for (int j = 0; j < JointCount; ++j)
                            if (j != arm && j != fore && j != hand && j != collar && j != Spine1) w[j] = 0;
                    }
                    if (!inArm && (along[v] > lower * 1.25 + .06 * H || hipCloth)) w[fore] = w[hand] = 0;
                    if (!inArm && (along[v] > whole * 1.1 + .03 * H || hipCloth)) w[arm] = 0;
                    // Prevent armpit bat-wing webbing when a mantle or bulky lat closes the silhouette
                    // gap below the shoulder: points well inside the torso trunk column below the
                    // shoulder joint belong to the chest/ribcage, not the hanging arm.
                    if (!inArm) {
                        const double shoulderSpan = std::max(std::fabs(skeleton.joint[arm].x - skeleton.joint[Hips].x), .08 * H);
                        const double signedSideX = (side == 0 ? 1.0 : -1.0) * (p.x - skeleton.joint[Hips].x);
                        const double inTrunkY = smoothstep(skeleton.joint[arm].y, skeleton.joint[arm].y - .045 * H, p.y);
                        const double inTrunkX = 1.0 - smoothstep(shoulderSpan * .74, shoulderSpan * .94, signedSideX);
                        const double trunkKeep = inTrunkY * inTrunkX;
                        if (trunkKeep > 0.0) {
                            const float shed = float(trunkKeep) * (w[arm] + w[fore] + w[hand]);
                            w[arm] *= float(1.0 - trunkKeep);
                            w[fore] *= float(1.0 - trunkKeep);
                            w[hand] *= float(1.0 - trunkKeep);
                            w[p.y > skeleton.joint[Spine].y ? Spine1 : Spine] += shed;
                        }
                    }
                    if (!below && along[v] < lower * .8 && !hipCloth)
                        for (int j = 0; j < JointCount; ++j)
                            if (j != arm && j != fore && j != hand) w[j] = 0;
                    float sum = 0;
                    for (int j = 0; j < JointCount; ++j) sum += w[j];
                    if (sum > 1e-6f)
                        for (int j = 0; j < JointCount; ++j) w[j] /= sum;
                    else {
                        // Nothing left: take the nearest bone that is not this arm.
                        int best = Hips;
                        double nearest = 1e30;
                        for (int j = 0; j < JointCount; ++j) {
                            if (j == arm || j == fore || j == hand) continue;
                            const Vec3 a = bones[size_t(j)].first, b = bones[size_t(j)].second, ab = b - a;
                            const double t = std::clamp(dot(bodySurface.points[v] - a, ab) / std::max(dot(ab, ab), 1e-12), 0.0, 1.0);
                            const double d = length(bodySurface.points[v] - (a + ab * t));
                            if (d < nearest) nearest = d, best = j;
                        }
                        w[best] = 1;
                    }
                }
            }
            // A scrap that is joined to nothing but the arm (a knuckle the outline test missed)
            // belongs to the arm. Everything off the arm is grouped by what it is joined to; the
            // largest group is the torso, and small groups that only touch arm points go over.
            if (!armSide.empty()) {
                std::vector<uint32_t> groupOf(count);
                for (uint32_t v = 0; v < count; ++v) groupOf[v] = v;
                auto find = [&](uint32_t x) {
                    while (groupOf[x] != x) x = groupOf[x] = groupOf[groupOf[x]];
                    return x;
                };
                for (uint32_t v = 0; v < count; ++v)
                    if (!armSide[v])
                        for (const auto& [next, step] : links[v])
                            if (!armSide[next]) groupOf[find(v)] = find(next);
                std::vector<uint32_t> size(count, 0);
                std::vector<uint8_t> touchesArm(count, 0);
                for (uint32_t v = 0; v < count; ++v) {
                    if (armSide[v]) continue;
                    ++size[find(v)];
                    for (const auto& [next, step] : links[v])
                        if (armSide[next]) touchesArm[find(v)] = armSide[next];
                }
                for (uint32_t v = 0; v < count; ++v) {
                    if (armSide[v]) continue;
                    const uint32_t g = find(v);
                    if (!touchesArm[g] || size[g] > count / 50) continue;
                    const int side = touchesArm[g] - 1;
                    const Joint arm = side == 0 ? LeftArm : RightArm, fore = side == 0 ? LeftForeArm : RightForeArm, hand = side == 0 ? LeftHand : RightHand;
                    float* w = &bodyWeights[v * JointCount];
                    std::fill_n(w, JointCount, 0.f);
                    double nearest = 1e30;
                    int best = hand;
                    for (int j : {int(arm), int(fore), int(hand)}) {
                        const Vec3 a = bones[size_t(j)].first, ab = bones[size_t(j)].second - a;
                        const double t = std::clamp(dot(bodySurface.points[v] - a, ab) / std::max(dot(ab, ab), 1e-12), 0.0, 1.0);
                        const double d = length(bodySurface.points[v] - (a + ab * t));
                        if (d < nearest) nearest = d, best = j;
                    }
                    w[best] = 1;
                    region[v] = bodySurface.points[v].y < skeleton.armpitY[size_t(side)] - .02 * H ? 1 : 0;
                    scraps.push_back(v);
                }
                for (uint32_t v : scraps) armSide[v] = touchesArm[find(v)];
            }
            // Where a hand was built fused to the cloth at the hip, the few triangles that join
            // them would stretch into a web as the arm lifts. They leave the surface used for
            // binding here, and are split into a hand copy and a hip copy when the file is written.
            auto bridges = [&](uint32_t a, uint32_t b, uint32_t c) {
                // Below the armpit, a triangle with one corner on the arm and another off it joins two things.
                // (Region 2 is "below the armpit and outside the arm"; a coarse triangle that runs from the
                // hand up past the armpit is the arm itself, not a join.)
                const bool arm = region[a] == 1 || region[b] == 1 || region[c] == 1, other = region[a] == 2 || region[b] == 2 || region[c] == 2;
                return arm && other;
            };
            std::vector<uint32_t> kept;
            for (size_t t = 0; t + 2 < bodySurface.triangles.size(); t += 3)
                if (!bridges(bodySurface.triangles[t], bodySurface.triangles[t + 1], bodySurface.triangles[t + 2]))
                    kept.insert(kept.end(), {bodySurface.triangles[t], bodySurface.triangles[t + 1], bodySurface.triangles[t + 2]});
            // The cut must only free the hand: if it would also slice a sizeable piece of body that is not arm off the
            // torso (a hand fused far into a thigh makes the "reachable from the fingertips" region ring the leg),
            // keep the hand fused instead. A slight web as the arm lifts is a smaller fault than a leg cut through.
            bool cutSafe = true;
            {
                std::vector<uint32_t> grp(count);
                for (uint32_t v = 0; v < count; ++v) grp[v] = v;
                auto fnd = [&](uint32_t x) {
                    while (grp[x] != x) x = grp[x] = grp[grp[x]];
                    return x;
                };
                for (size_t t = 0; t + 2 < kept.size(); t += 3) {
                    grp[fnd(kept[t])] = fnd(kept[t + 1]);
                    grp[fnd(kept[t + 1])] = fnd(kept[t + 2]);
                }
                std::unordered_map<uint32_t, std::array<size_t, 2>> sizes; // points, arm points
                for (uint32_t v = 0; v < count; ++v) {
                    auto& sz = sizes[fnd(v)];
                    ++sz[0];
                    if (region[v] == 1) ++sz[1];
                }
                size_t largest = 0;
                for (const auto& [g, sz] : sizes) largest = std::max(largest, sz[0]);
                for (const auto& [g, sz] : sizes)
                    if (sz[0] != largest && sz[0] > count / 100 && sz[1] * 2 < sz[0]) cutSafe = false;
            }
            if (cutSafe) {
                bodySurface.triangles = std::move(kept);
                for (size_t t = 0; t + 2 < body.triangles.size(); t += 3)
                    if (bridges(bodySurface.pointOf[body.triangles[t]], bodySurface.pointOf[body.triangles[t + 1]], bodySurface.pointOf[body.triangles[t + 2]]))
                        bridgeTriangles.push_back(t / 3);
            } else {
                handCutRefused = true;
            }
            cutTriangles = bridgeTriangles.size();
        }
        relaxWeights(bodyWeights, bodySurface.points.size(), bodySurface.triangles, 8);
        // Plain skin without guillotine pinches: prune tiny 4th-bone bleed, apply gentle 1.2-power
        // sharpening so limbs stay firm, and smooth 3 light passes across joint rings (bridge
        // triangles have already been removed from bodySurface, so weights never bleed across cuts).
        for (size_t v = 0; v < bodySurface.points.size(); ++v) {
            float* w = &bodyWeights[v * JointCount];
            float kept[3] = {0, 0, 0};
            for (int j = 0; j < JointCount; ++j) {
                float value = w[j];
                for (float& slot : kept)
                    if (value > slot) std::swap(value, slot);
            }
            float sum = 0;
            const float floorWeight = std::max(kept[2], .035f * kept[0]);
            for (int j = 0; j < JointCount; ++j) {
                w[j] = w[j] >= floorWeight && w[j] > 0 ? std::pow(w[j], 1.2f) : 0.f;
                sum += w[j];
            }
            if (sum > 0)
                for (int j = 0; j < JointCount; ++j) w[j] /= sum;
        }
        relaxWeights(bodyWeights, bodySurface.points.size(), bodySurface.triangles, 3);
        for (size_t v = 0; v < bodySurface.points.size(); ++v) {
            float* w = &bodyWeights[v * JointCount];
            float kept[4] = {0, 0, 0, 0};
            for (int j = 0; j < JointCount; ++j) {
                float value = w[j];
                for (float& slot : kept)
                    if (value > slot) std::swap(value, slot);
            }
            float sum = 0;
            const float floorWeight = std::max(kept[3], .02f * kept[0]);
            for (int j = 0; j < JointCount; ++j) {
                if (w[j] < floorWeight) w[j] = 0.f;
                sum += w[j];
            }
            if (sum > 0)
                for (int j = 0; j < JointCount; ++j) w[j] /= sum;
        }
        // The pelvis and two thighs share a continuous saddle of skin. A nearest-bone vote
        // can vary abruptly across adjacent garment folds or separate UV islands. Express the
        // existing pelvis/thigh mass in joint-relative coordinates across this transition;
        // keep the arms, spine, knee and distal weights, and fade back to the original binding.
        for (size_t v = 0; v < bodySurface.points.size(); ++v) {
            const Vec3& p = bodySurface.points[v];
            if (!region.empty() && region[v] == 1) continue;
            float* w = &bodyWeights[v * JointCount];
            const double span = .5 * (length(skeleton.joint[LeftUpLeg] - skeleton.joint[LeftLeg]) +
                                      length(skeleton.joint[RightUpLeg] - skeleton.joint[RightLeg]));
            if (span < .05 * H) continue;
            const double hipY = .5 * (skeleton.joint[LeftUpLeg].y + skeleton.joint[RightUpLeg].y);
            const double y = (p.y - hipY) / span;
            const double blend = smoothstep(-.88, -.56, y) * (1.0 - smoothstep(.90, 1.12, y));
            const double mass = w[Hips] + w[LeftUpLeg] + w[RightUpLeg];
            if (blend <= 0 || mass <= 0) continue;
            const double legShare = 1.0 - smoothstep(-.49, .46, y);
            const double half = std::max(.01 * H, .5 * (skeleton.joint[LeftUpLeg].x - skeleton.joint[RightUpLeg].x));
            // Skin or garment crossing the midline belongs partly to the pelvis.
            // Splitting its full mass between thighs creates a long triangle as one foot lifts.
            const double x = (p.x - skeleton.joint[Hips].x) / half;
            const double leftShare = legShare * smoothstep(-.25, 1.25, x);
            const double rightShare = legShare * smoothstep(-.25, 1.25, -x);
            w[Hips] = float(w[Hips] * (1 - blend) + blend * mass * (1 - leftShare - rightShare));
            w[LeftUpLeg] = float(w[LeftUpLeg] * (1 - blend) + blend * mass * leftShare);
            w[RightUpLeg] = float(w[RightUpLeg] * (1 - blend) + blend * mass * rightShare);
        }
        // Hard areas of the body itself: every point one drawing sees inside the traced outline
        // follows the one bone most of them already follow, and nothing else.
        for (const LayerRigOptions::HardRegion& region : options.hardRegions) {
            Mesh surfaceMesh;
            surfaceMesh.positions = bodySurface.points, surfaceMesh.triangles = bodySurface.triangles;
            const ReviewScene surfaceScene = reviewSceneFromMesh(surfaceMesh, "body");
            const ReviewRaster raster = rasterizeReview(surfaceScene, region.camera);
            const Vec3 toward = region.camera.towardCamera * (1 / length(region.camera.towardCamera));
            Vec3 right{region.camera.up.y * toward.z - region.camera.up.z * toward.y, region.camera.up.z * toward.x - region.camera.up.x * toward.z,
                       region.camera.up.x * toward.y - region.camera.up.y * toward.x};
            right = right * (1 / length(right));
            auto insideOutline = [&](double x, double y) {
                bool in = false;
                for (size_t i = 0, j = region.outline.size() - 1; i < region.outline.size(); j = i++) {
                    const auto &a = region.outline[i], &b = region.outline[j];
                    if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) in = !in;
                }
                return in;
            };
            std::vector<uint32_t> members;
            float votes[JointCount] = {};
            Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
            for (uint32_t v = 0; v < bodySurface.points.size(); ++v) {
                const Vec3& p = bodySurface.points[v];
                const double x = region.camera.originX + dot(p, right) * region.camera.pixelsPerMeter, y = region.camera.originY - p.y * region.camera.pixelsPerMeter;
                const int px = int(std::floor(x)), py = int(std::floor(y));
                if (px < 0 || py < 0 || px >= region.camera.width || py >= region.camera.height || !insideOutline(x, y)) continue;
                const size_t i = size_t(py) * size_t(region.camera.width) + size_t(px);
                if (raster.tri[i] == 0xffffffffu || dot(p, toward) < double(raster.depth[i]) - .03) continue;
                members.push_back(v);
                for (int j = 0; j < JointCount; ++j) votes[j] += bodyWeights[v * JointCount + size_t(j)];
                low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)}, high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
            }
            if (members.empty()) throw std::invalid_argument("layer-rig: the hard region " + region.name + " covers none of the body as its drawing sees it");
            votes[Spine1] += votes[LeftShoulder] + votes[RightShoulder];
            votes[LeftShoulder] = votes[RightShoulder] = 0;
            const int bone = int(std::max_element(votes, votes + JointCount) - votes);
            // A rear silhouette is an observation, not an ownership label for every
            // vertex in its depth tolerances. Preserve limbs that cross that silhouette.
            // The articulated host already has weights from the surface-distance solver.
            auto family = [](int j) {
                if (j == Hips || j == Spine || j == Spine1) return 0;
                if (j == Neck || j == Head) return 1;
                if (j >= LeftShoulder && j <= LeftHand) return 2;
                if (j >= RightShoulder && j <= RightHand) return 3;
                if (j >= LeftUpLeg && j <= LeftToeBase) return 4;
                return 5;
            };
            hardPoint.resize(bodySurface.points.size(), 0);
            size_t rigidCount = 0;
            for (uint32_t v : members) {
                float* w = &bodyWeights[v * JointCount];
                double host = 0;
                for (int j = 0; j < JointCount; ++j)
                    if (family(j) == family(bone)) host += w[j];
                if (host < .5) continue;
                const double lock = smoothstep(.50, .92, host);
                for (int j = 0; j < JointCount; ++j) w[j] *= float(1.0 - lock);
                w[bone] += float(lock);
                if (lock >= .9999) hardPoint[v] = 1, ++rigidCount;
            }
            if (rigidCount > 0) hardAreas.push_back({region.name, bone, low, high, rigidCount});
        }
    }
    const Surface surface(bodySurface.points, bodySurface.triangles);

    // Every other part takes its weights from the body surface beneath it.
    const double neckY = skeleton.joint[Neck].y, headY = skeleton.joint[Head].y;
    const double headReach = std::max(std::fabs(skeleton.joint[LeftArm].x - skeleton.joint[Neck].x), .08 * H) * .75;
    for (Part& part : parts) {
        const size_t count = part.points.size();
        part.weights.assign(count * JointCount, 0);
        part.anchorTriangle.resize(count);
        part.anchorWeight.resize(count);
        auto fromSurface = [&](Vec3 p, float* out, uint32_t& triangle, std::array<float, 3>& weight) {
            surface.nearest(p, triangle, weight);
            for (int k = 0; k < 3; ++k) {
                const uint32_t corner = bodySurface.triangles[triangle * 3 + size_t(k)];
                for (size_t j = 0; j < JointCount; ++j) out[j] += weight[size_t(k)] * bodyWeights[corner * JointCount + j];
            }
        };
        if (&part == &body) {
            for (size_t v = 0; v < count; ++v) {
                std::copy_n(&bodyWeights[bodySurface.pointOf[v] * JointCount], JointCount, &part.weights[v * JointCount]);
                float scratch[JointCount] = {};
                fromSurface(part.points[v], scratch, part.anchorTriangle[v], part.anchorWeight[v]);
            }
        } else if (part.rigid) {
            // A hard part follows the one bone most of the body beneath it follows.
            float total[JointCount] = {};
            uint32_t triangle;
            std::array<float, 3> weight;
            if (part.attach) fromSurface(*part.attach, total, triangle, weight);
            else
                for (size_t v = 0; v < count; v += std::max<size_t>(1, count / 4000)) fromSurface(part.points[v], total, triangle, weight);
            // Collar bones shrug; a hard part on the back belongs to the chest they hang from.
            total[Spine1] += total[LeftShoulder] + total[RightShoulder];
            total[LeftShoulder] = total[RightShoulder] = 0;
            part.rigidJoint = int(std::max_element(total, total + JointCount) - total);
            if (auto chosen = options.rigidJoint.find(part.name); chosen != options.rigidJoint.end()) {
                const auto named = std::find_if(kJointName, kJointName + JointCount, [&](const char* name) { return chosen->second == name; });
                if (named == kJointName + JointCount) throw std::invalid_argument("layer-rig: there is no joint named " + chosen->second);
                part.rigidJoint = int(named - kJointName);
            }
            for (size_t v = 0; v < count; ++v) {
                part.weights[v * JointCount + size_t(part.rigidJoint)] = 1;
                float scratch[JointCount] = {};
                fromSurface(part.points[v], scratch, part.anchorTriangle[v], part.anchorWeight[v]);
            }
        } else if (part.torsoStrap) {
            // A cross-torso strap/baldric bridges pelvis to upper chest along the spine chain
            // without picking up shoulder, arm, or leg twist bones.
            const double yHips = skeleton.joint[Hips].y;
            const double ySpine = skeleton.joint[Spine].y;
            const double ySpine1 = skeleton.joint[Spine1].y;
            for (size_t v = 0; v < count; ++v) {
                const double y = part.points[v].y;
                float* w = &part.weights[v * JointCount];
                if (y <= ySpine) {
                    const double t = std::clamp((y - yHips) / std::max(ySpine - yHips, 1e-6), 0.0, 1.0);
                    w[Hips] = float(1.0 - t);
                    w[Spine] = float(t);
                } else {
                    const double t = std::clamp((y - ySpine) / std::max(ySpine1 - ySpine, 1e-6), 0.0, 1.0);
                    w[Spine] = float(1.0 - t);
                    w[Spine1] = float(t);
                }
                float scratch[JointCount] = {};
                fromSurface(part.points[v], scratch, part.anchorTriangle[v], part.anchorWeight[v]);
            }
        } else {
            const Welded own = weld(part.points, part.triangles);
            std::vector<float> weights(own.points.size() * JointCount, 0);
            std::vector<uint32_t> triangle(own.points.size());
            std::vector<std::array<float, 3>> where(own.points.size());
            for (size_t v = 0; v < own.points.size(); ++v) fromSurface(own.points[v], &weights[v * JointCount], triangle[v], where[v]);
            // Compute part centroid to recognize lower-body garments/trousers vs true arm sleeves/bracers.
            Vec3 partMean{0, 0, 0};
            for (const Vec3& q : own.points) partMean = partMean + q;
            if (!own.points.empty()) partMean = partMean * (1.0 / double(own.points.size()));
            const bool isLowerBodyPart = partMean.y < skeleton.joint[Spine].y &&
                                         std::fabs(partMean.x - skeleton.joint[Hips].x) <
                                             .82 * std::max(std::fabs(skeleton.joint[LeftForeArm].x - skeleton.joint[Hips].x), .12 * H);
            const bool isExplicitTrouser = part.name.find("trouser_thigh") != std::string::npos;
            const bool isExplicitPelvis = part.name.find("pelvis_underbody") != std::string::npos;

            // Prevent resting chest/shoulder mantles AND lower-body trousers/skirts from latching
            // onto nearby arm/hand vertices and stretching out when the arms raise.
            auto stripArmFromTrunkCloth = [&](std::vector<float>& buf) {
                for (size_t v = 0; v < own.points.size(); ++v) {
                    const Vec3& p = own.points[v];
                    float* w = &buf[v * JointCount];
                    if (isExplicitPelvis) {
                        std::fill_n(w, JointCount, 0.f);
                        w[Hips] = 1.f;
                        continue;
                    }
                    if (isExplicitTrouser) {
                        const bool leftLeg = (part.name.find("left") != std::string::npos) ||
                                             (part.name.find("right") == std::string::npos && p.x >= skeleton.joint[Hips].x);
                        const Joint upLeg = leftLeg ? LeftUpLeg : RightUpLeg;
                        const Joint lowLeg = leftLeg ? LeftLeg : RightLeg;
                        const double hipTop = skeleton.joint[Hips].y + .02 * H;
                        const double kneeY = skeleton.joint[lowLeg].y;
                        const double hipShare = 1.0 - smoothstep(skeleton.joint[upLeg].y - .04 * H, hipTop, p.y);
                        const double kneeShare = 1.0 - smoothstep(kneeY - .03 * H, kneeY + .05 * H, p.y);
                        std::fill_n(w, JointCount, 0.f);
                        w[Hips] = float(1.0 - hipShare);
                        w[upLeg] = float(hipShare * (1.0 - kneeShare));
                        w[lowLeg] = float(hipShare * kneeShare);
                        continue;
                    }
                    for (int side = 0; side < 2; ++side) {
                        const Joint arm = side == 0 ? LeftArm : RightArm, fore = side == 0 ? LeftForeArm : RightForeArm, hand = side == 0 ? LeftHand : RightHand;
                        const double shoulderSpan = std::max(std::fabs(skeleton.joint[arm].x - skeleton.joint[Hips].x), .08 * H);
                        const double signedSideX = (side == 0 ? 1.0 : -1.0) * (p.x - skeleton.joint[Hips].x);
                        double keep = 0.0;
                        if (isLowerBodyPart) {
                            keep = 1.0; // lower-body skirts/pouches never ride on hands or forearms
                        } else {
                            const double inTrunkY = smoothstep(skeleton.joint[arm].y - .01 * H, skeleton.joint[arm].y - .06 * H, p.y);
                            const double inTrunkX = 1.0 - smoothstep(shoulderSpan * .76, shoulderSpan * .96, signedSideX);
                            keep = inTrunkY * inTrunkX;
                        }
                        if (keep <= 0.0) continue;
                        const float shed = float(keep) * (w[arm] + w[fore] + w[hand]);
                        w[arm] *= float(1.0 - keep);
                        w[fore] *= float(1.0 - keep);
                        w[hand] *= float(1.0 - keep);
                        if (p.y > skeleton.joint[Spine].y) w[Spine1] += shed;
                        else if (p.y > skeleton.joint[Hips].y - .02 * H) w[Hips] += shed;
                        else w[p.x >= skeleton.joint[Hips].x ? LeftUpLeg : RightUpLeg] += shed;
                    }
                }
            };
            stripArmFromTrunkCloth(weights);
            // Smooth along the cloth itself, so a fold hanging between arm and chest does not
            // split where its nearest body part changes.
            const std::vector<float> exact = weights;
            relaxWeights(weights, own.points.size(), own.triangles, 6);
            stripArmFromTrunkCloth(weights);
            // Cloth lying on top of the body (a mantle over the shoulders) must move exactly as
            // the body under it does, or the body shows through. Only cloth that hangs clear of
            // the body, or in front of an upright part of it, is free to differ.
            std::vector<float> supported(own.points.size(), 0);
            for (size_t v = 0; v < own.points.size(); ++v) {
                const uint32_t t = triangle[v];
                const Vec3 a = bodySurface.points[bodySurface.triangles[t * 3]], b = bodySurface.points[bodySurface.triangles[t * 3 + 1]], c = bodySurface.points[bodySurface.triangles[t * 3 + 2]];
                Vec3 normal{(b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y), (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z), (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)};
                const double size = length(normal);
                if (size < 1e-14) continue;
                normal = normal * (1 / size);
                const Vec3 anchor = a * double(where[v][0]) + b * double(where[v][1]) + c * double(where[v][2]);
                const double gap = length(own.points[v] - anchor);
                supported[v] = float(smoothstep(.15, .55, normal.y) * (1 - smoothstep(.025, .07, gap)));
                for (size_t j = 0; j < JointCount; ++j) weights[v * JointCount + j] = weights[v * JointCount + j] * (1 - supported[v]) + exact[v * JointCount + j] * supported[v];
            }
            part.supported.resize(count);
            for (size_t v = 0; v < count; ++v) {
                part.supported[v] = supported[own.pointOf[v]];
                std::copy_n(&weights[own.pointOf[v] * JointCount], JointCount, &part.weights[v * JointCount]);
                part.anchorTriangle[v] = triangle[own.pointOf[v]];
                part.anchorWeight[v] = where[own.pointOf[v]];
            }
        }
        if (!part.rigid) // what sits above the neck turns with the head
            for (size_t v = 0; v < count; ++v) {
                const Vec3& p = part.points[v];
                if (&part == &body && !hardPoint.empty() && hardPoint[bodySurface.pointOf[v]]) continue; // a hard area does not nod with the head
                const double share = smoothstep(neckY - .005 * H, neckY + .85 * (headY - neckY), p.y) * (1 - smoothstep(headReach, headReach * 1.6, std::fabs(p.x - skeleton.joint[Neck].x)));
                if (share <= 0) continue;
                for (size_t j = 0; j < JointCount; ++j) part.weights[v * JointCount + j] *= float(1 - share);
                part.weights[v * JointCount + Head] += float(share);
            }
        // Keep the four strongest joints per point, as game engines expect.
        for (size_t v = 0; v < count; ++v) {
            float* w = &part.weights[v * JointCount];
            std::array<int, JointCount> order;
            for (int j = 0; j < JointCount; ++j) order[size_t(j)] = j;
            std::partial_sort(order.begin(), order.begin() + 4, order.end(), [&](int a, int b) { return w[a] > w[b]; });
            float sum = 0;
            for (int k = 0; k < 4; ++k) sum += w[order[size_t(k)]];
            float kept[JointCount] = {};
            if (sum > 1e-8f)
                for (int k = 0; k < 4; ++k) kept[order[size_t(k)]] = w[order[size_t(k)]] / sum;
            else
                kept[Hips] = 1;
            std::copy_n(kept, JointCount, w);
        }
    }

    // A hard part hung on another hard part (a sword on a harness on a shell) moves with it.
    {
        std::vector<int> parent(nodes.size(), -1);
        for (size_t n = 0; n < nodes.size(); ++n)
            for (const auto& child : nodes[n].value("children", J::array())) parent[child.get<size_t>()] = int(n);
        for (Part& part : parts) {
            if (!part.rigid || options.rigidJoint.count(part.name)) continue;
            int carrier = -1;
            for (int at = parent[size_t(part.node)]; at >= 0; at = parent[size_t(at)])
                for (const Part& other : parts)
                    if (other.rigid && other.node == at) carrier = other.rigidJoint;
            if (carrier < 0 || carrier == part.rigidJoint) continue;
            part.rigidJoint = carrier;
            std::fill(part.weights.begin(), part.weights.end(), 0.f);
            for (size_t v = 0; v < part.points.size(); ++v) part.weights[v * JointCount + size_t(carrier)] = 1;
        }
    }

    // From here on the skeleton can grow: fingers, toes and cloth chains join the 21 body joints.
    Bones bones;
    for (int j = 0; j < JointCount; ++j) bones.add(kJointName[j], kJointParent[j], skeleton.joint[size_t(j)]);
    struct Skin {
        std::vector<Influence> of;
    };
    std::vector<Skin> skins(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        skins[i].of.resize(parts[i].points.size());
        for (size_t v = 0; v < parts[i].points.size(); ++v) {
            std::vector<std::pair<int, float>> all;
            for (int j = 0; j < JointCount; ++j)
                if (parts[i].weights[v * JointCount + size_t(j)] > 0) all.push_back({j, parts[i].weights[v * JointCount + size_t(j)]});
            skins[i].of[v] = strongestFour(std::move(all));
        }
        parts[i].weights.clear();
        parts[i].weights.shrink_to_fit();
    }
    std::vector<Influence>& bodySkin = skins[bodyIndex].of;

    // Fingers and toes, wherever the body really has separate ones.
    J digitReport = J::object();
    struct DigitJoints {
        std::vector<int> joints; // knuckle first
        Vec3 curl;               // turning about this closes the digit
    };
    std::vector<DigitJoints> fingerJoints, toeJoints;
    if (options.digits) {
        const size_t count = bodySurface.points.size();
        const double middleX = skeleton.joint[Hips].x;
        struct Limb {
            const char* label;
            int parent;
            bool hand, left;
        };
        for (const Limb& limb : {Limb{"LeftHandFinger", LeftHand, true, true}, Limb{"RightHandFinger", RightHand, true, false},
                                 Limb{"LeftToe", LeftToeBase, false, true}, Limb{"RightToe", RightToeBase, false, false}}) {
            std::vector<uint8_t> candidate(count, 0);
            Vec3 origin, axis;
            Vec3 palm{0, -1, 0}; // the side a digit closes toward; a toe's is the sole
            if (limb.hand) {
                const Vec3 tip = limb.left ? skeleton.leftTip : skeleton.rightTip;
                origin = skeleton.joint[size_t(limb.parent)];
                axis = tip - origin;
                const double reach = length(axis);
                if (reach < 1e-6) continue;
                axis = axis * (1 / reach);
                for (uint32_t v = 0; v < count; ++v)
                    candidate[v] = !armSide.empty() && armSide[v] == (limb.left ? 1 : 2) && length(bodySurface.points[v] - origin) < reach * 1.6;
                // A hand is flat: across the fingers it is thinnest from palm to back. Which of the
                // two faces is the palm is taken from how hands are drawn at rest: toward the body,
                // downward, or to the rear.
                Vec3 e1 = std::fabs(axis.y) < .9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                e1 = e1 - axis * dot(e1, axis);
                e1 = e1 * (1 / length(e1));
                const Vec3 e2{axis.y * e1.z - axis.z * e1.y, axis.z * e1.x - axis.x * e1.z, axis.x * e1.y - axis.y * e1.x};
                double n = 0, m1 = 0, m2 = 0, c11 = 0, c12 = 0, c22 = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (uint32_t v = 0; v < count; ++v) {
                        const double along = dot(bodySurface.points[v] - origin, axis);
                        if (!candidate[v] || along < 0 || along > reach) continue;
                        const double a = dot(bodySurface.points[v] - origin, e1), b = dot(bodySurface.points[v] - origin, e2);
                        if (pass == 0) n += 1, m1 += a, m2 += b;
                        else c11 += (a - m1 / n) * (a - m1 / n), c12 += (a - m1 / n) * (b - m2 / n), c22 += (b - m2 / n) * (b - m2 / n);
                    }
                if (n >= 8) {
                    const double angle = .5 * std::atan2(2 * c12, c11 - c22); // direction the hand is widest in
                    Vec3 pcaPalm = e1 * -std::sin(angle) + e2 * std::cos(angle);
                    Vec3 usual{limb.left ? -1.0 : 1.0, -.45, -.4};
                    usual = usual - axis * dot(usual, axis);
                    const double uLen = length(usual);
                    usual = uLen > 1e-6 ? usual * (1.0 / uLen) : Vec3{limb.left ? -1.0 : 1.0, 0, 0};
                    if (dot(pcaPalm, usual) < 0) pcaPalm = pcaPalm * -1.0;
                    // Guard against nearly round/chunky hands or protruding thumbs flipping the minor axis:
                    // weight PCA by cross-sectional flatness (lambda_max / lambda_min).
                    const double trace = c11 + c22, disc = std::hypot(2 * c12, c11 - c22);
                    const double lMax = .5 * (trace + disc), lMin = std::max(1e-12, .5 * (trace - disc));
                    const double flatTrust = smoothstep(1.3, 2.2, lMax / lMin);
                    palm = pcaPalm * flatTrust + usual * (1.0 - flatTrust);
                    const double pLen = length(palm);
                    if (pLen > 1e-6) palm = palm * (1.0 / pLen);
                }
            } else {
                const Vec3 ankle = skeleton.joint[size_t(limb.left ? LeftFoot : RightFoot)];
                origin = {ankle.x, floor, ankle.z};
                axis = {0, 0, 1};
                for (uint32_t v = 0; v < count; ++v) {
                    const Vec3& p = bodySurface.points[v];
                    candidate[v] = (p.x > middleX) == limb.left && p.y < ankle.y + .01 * H && std::fabs(p.x - ankle.x) < .14 * H;
                }
            }
            std::vector<Digit> digits = findDigits(bodySurface, candidate, origin, axis, (limb.hand ? .02 : .015) * H);
            // Named from the inside of the body outwards.
            std::sort(digits.begin(), digits.end(), [&](const Digit& a, const Digit& b) { return std::fabs(a.base.x - middleX) < std::fabs(b.base.x - middleX); });
            // A finger bends in three places, a toe in two. The knuckle joints are not spaced
            // evenly: the first bone of a finger is the longest.
            const std::vector<double> bendsAt = limb.hand ? std::vector<double>{0, .42, .72} : std::vector<double>{0, .5};
            const char* const suffix[] = {"", "Mid", "Tip"};
            Vec3 curl{axis.y * palm.z - axis.z * palm.y, axis.z * palm.x - axis.x * palm.z, axis.x * palm.y - axis.y * palm.x};
            const double curlLen = length(curl);
            curl = curlLen > 1e-6 ? curl * (1.0 / curlLen) : Vec3{1, 0, 0};
            std::vector<int> pointDigit(count, -1);
            std::vector<float> pointAlong(count, 0);
            std::vector<DigitJoints> made;
            for (size_t d = 0; d < digits.size(); ++d) {
                const std::string name = std::string(limb.label) + std::to_string(d + 1);
                DigitJoints joints;
                joints.curl = curl;
                int parent = limb.parent;
                for (size_t b = 0; b < bendsAt.size(); ++b) {
                    // A joint sits where the digit bends: at the middle of its width, but toward the
                    // back of the finger (the top of a toe), a quarter of its thickness from the
                    // centre. Skin then folds on the palm side and keeps its shape over the knuckle.
                    Vec3 sum{0, 0, 0};
                    double members = 0, low = 1e30, high = -1e30;
                    for (size_t m = 0; m < digits[d].points.size(); ++m) {
                        if (std::fabs(double(digits[d].along[m]) - bendsAt[b]) > (b == 0 ? .2 : .12)) continue;
                        const Vec3& p = bodySurface.points[digits[d].points[m]];
                        sum = sum + p, members += 1;
                        low = std::min(low, dot(p, palm)), high = std::max(high, dot(p, palm));
                    }
                    Vec3 at = members > 0 ? sum * (1 / members) : lerp(digits[d].base, digits[d].tip, std::clamp((bendsAt[b] - .125) / .75, 0.0, 1.0));
                    if (members >= 3) at = at + palm * (-.25 * (high - low));
                    parent = bones.add(name + suffix[b], parent, at);
                    joints.joints.push_back(parent);
                }
                made.push_back(std::move(joints));
                for (size_t m = 0; m < digits[d].points.size(); ++m) pointDigit[digits[d].points[m]] = int(d), pointAlong[digits[d].points[m]] = digits[d].along[m];
            }
            for (size_t v = 0; v < body.points.size(); ++v) {
                const uint32_t point = bodySurface.pointOf[v];
                if (pointDigit[point] < 0) continue;
                const double s = pointAlong[point];
                const std::vector<int>& joints = made[size_t(pointDigit[point])].joints;
                if (joints.size() == 3) {
                    const double b1 = smoothstep(bendsAt[1] - .1, bendsAt[1] + .1, s), b2 = smoothstep(bendsAt[2] - .1, bendsAt[2] + .1, s);
                    bodySkin[v] = blended(bodySkin[v], smoothstep(0, .2, s), {{joints[0], 1 - b1}, {joints[1], b1 - b2}, {joints[2], b2}});
                } else {
                    const double bend = smoothstep(.38, .62, s);
                    bodySkin[v] = blended(bodySkin[v], smoothstep(0, .2, s), {{joints[0], 1 - bend}, {joints[1], bend}});
                }
            }
            (limb.hand ? fingerJoints : toeJoints).insert((limb.hand ? fingerJoints : toeJoints).end(), made.begin(), made.end());
            digitReport[limb.hand ? (limb.left ? "left_hand_fingers" : "right_hand_fingers") : (limb.left ? "left_foot_toes" : "right_foot_toes")] = digits.size();
            if (limb.hand && !digits.empty())
                digitReport[limb.left ? "left_palm_faces" : "right_palm_faces"] = {std::round(palm.x * 100) / 100, std::round(palm.y * 100) / 100, std::round(palm.z * 100) / 100};
        }
        if (!fingerJoints.empty()) digitReport["joints_in_each_finger"] = 3;
        if (!toeJoints.empty()) digitReport["joints_in_each_toe"] = 2;
    }

    // Hanging cloth: columns of joints down each piece, so it can swing instead of sticking.
    J clothReport = J::array();
    for (const std::string& name : options.cloth) {
        const auto found = std::find_if(parts.begin(), parts.end(), [&](const Part& part) { return part.name == name; });
        if (found == parts.end()) throw std::invalid_argument("layer-rig: no part is named " + name);
        Part& part = *found;
        if (&part == &body || part.rigid) throw std::invalid_argument("layer-rig: " + name + " is the body or a hard part and cannot hang as cloth");
        std::vector<Influence>& skin = skins[size_t(found - parts.begin())].of;
        double topY = -1e30, bottomY = 1e30;
        for (const Vec3& p : part.points) topY = std::max(topY, p.y), bottomY = std::min(bottomY, p.y);
        const double drop = topY - bottomY;
        if (drop < .04 * H) throw std::invalid_argument("layer-rig: " + name + " is too short to hang");
        // Columns go round the spine. A piece that goes all the way round is a ring; one that
        // does not is a panel with two ends.
        const Vec3 axis = skeleton.joint[Hips];
        std::vector<double> angle(part.points.size());
        std::vector<uint8_t> seen(72, 0);
        for (size_t v = 0; v < part.points.size(); ++v) {
            angle[v] = std::atan2(part.points[v].x - axis.x, part.points[v].z - axis.z);
            seen[size_t(std::clamp(int((angle[v] + 3.14159265358979323846) / 6.283185307179586 * 72), 0, 71))] = 1;
        }
        // The widest empty stretch of angles is where a panel's ends are.
        int emptyStart = 0, emptyLength = 0;
        for (int start = 0; start < 72; ++start) {
            int run = 0;
            while (run < 72 && !seen[size_t((start + run) % 72)]) ++run;
            if (run > emptyLength) emptyLength = run, emptyStart = start;
        }
        const bool ring = emptyLength < 8; // gaps under 40 degrees: it goes all the way round
        const double from = ring ? -3.14159265358979323846 : -3.14159265358979323846 + (emptyStart + emptyLength) * 6.283185307179586 / 72;
        const double span = ring ? 6.283185307179586 : (72 - emptyLength) * 6.283185307179586 / 72;
        double radius = 0;
        for (const Vec3& p : part.points) radius += std::hypot(p.x - axis.x, p.z - axis.z) / double(part.points.size());
        // Sample a loose panel across its width so separate thighs and shoulders can
        // press different places. One centre chain misses an off-centre knee.
        const int columns = std::clamp(int(std::ceil(span * radius / (.045 * H))), ring ? 4 : 1, 20);
        const int segments = std::clamp(int(std::ceil(drop / (.06 * H))), 1, 6);
        auto columnOf = [&](size_t v) {
            double a = angle[v] - from;
            while (a < 0) a += 6.283185307179586;
            return a / span * columns - .5; // 0 at the middle of the first column
        };
        // Joint places: the middle of the cloth in each column at each level.
        std::vector<std::vector<Vec3>> place(size_t(columns), std::vector<Vec3>(size_t(segments + 1), Vec3{0, 0, 0}));
        std::vector<std::vector<double>> placeCount(size_t(columns), std::vector<double>(size_t(segments + 1), 0));
        std::vector<std::vector<float>> carrierVotes(size_t(columns), std::vector<float>(JointCount, 0));
        const double pinned = .12; // the top of the cloth stays with the body
        for (size_t v = 0; v < part.points.size(); ++v) {
            const int column = std::clamp(int(std::lround(columnOf(v))), 0, columns - 1);
            const double level = (topY - part.points[v].y) / drop * segments;
            const int nearest = std::clamp(int(std::lround(level)), 0, segments);
            if (std::fabs(level - nearest) < .3) place[size_t(column)][size_t(nearest)] = place[size_t(column)][size_t(nearest)] + part.points[v], placeCount[size_t(column)][size_t(nearest)] += 1;
            if (level < 1)
                for (int k = 0; k < 4; ++k)
                    if (skin[v].joint[size_t(k)] < JointCount) carrierVotes[size_t(column)][skin[v].joint[size_t(k)]] += skin[v].weight[size_t(k)];
        }
        std::vector<std::vector<int>> joint(size_t(columns), std::vector<int>(size_t(segments + 1), -1));
        for (int c = 0; c < columns; ++c) {
            const double middle = from + (c + .5) / columns * span;
            int carrier = int(std::max_element(carrierVotes[size_t(c)].begin(), carrierVotes[size_t(c)].end()) - carrierVotes[size_t(c)].begin());
            if (carrierVotes[size_t(c)][size_t(carrier)] <= 0) carrier = Hips;
            int parent = carrier;
            for (int level = 0; level <= segments; ++level) {
                Vec3 at;
                if (placeCount[size_t(c)][size_t(level)] > 0) at = place[size_t(c)][size_t(level)] * (1 / placeCount[size_t(c)][size_t(level)]);
                else at = {axis.x + std::sin(middle) * radius, topY - drop * level / segments, axis.z + std::cos(middle) * radius};
                at.y = topY - drop * level / segments;
                const std::string label = "Cloth_" + name + "_" + std::to_string(c + 1) + "_" + (level == segments ? "End" : std::to_string(level + 1));
                parent = joint[size_t(c)][size_t(level)] = bones.add(label, parent, at);
            }
        }
        auto ramp = [](double x) { return smoothstep(-.25, .25, x); };
        for (size_t v = 0; v < part.points.size(); ++v) {
            const double level = (topY - part.points[v].y) / drop * segments;
            // A part explicitly named in --cloth is free-hanging cloth that swings against bodyCapsules;
            // never pin random mid-panel vertices to underlying leg bones via part.supported!
            const double free = smoothstep(pinned * segments, pinned * segments + .35, level);
            if (free <= 0) continue;
            double column = columnOf(v);
            int c0 = int(std::floor(column));
            double mix = column - c0;
            int c1 = c0 + 1;
            if (ring) c0 = ((c0 % columns) + columns) % columns, c1 = ((c1 % columns) + columns) % columns;
            else {
                if (c0 < 0) c0 = c1 = 0, mix = 0;
                if (c1 >= columns) c0 = c1 = columns - 1, mix = 0;
            }
            std::vector<std::pair<int, float>> all;
            for (int k = 0; k < 4; ++k)
                if (skin[v].weight[size_t(k)] > 0) all.push_back({skin[v].joint[size_t(k)], float(skin[v].weight[size_t(k)] * (1 - free))});
            for (int n = 0; n < segments; ++n) {
                const double share = (n == 0 ? 1 : ramp(level - n)) - (n + 1 < segments ? ramp(level - n - 1) : 0);
                if (share <= 1e-4) continue;
                all.push_back({joint[size_t(c0)][size_t(n)], float(free * share * (1 - mix))});
                if (c1 != c0) all.push_back({joint[size_t(c1)][size_t(n)], float(free * share * mix)});
            }
            skin[v] = strongestFour(std::move(all));
        }
        clothReport.push_back({{"name", name}, {"shape", ring ? "goes all the way round" : "a panel"}, {"columns", columns}, {"joints_down_each", segments}});
    }
    const std::vector<ClothChain> chains = clothChainsOf(bones);
    const std::vector<Capsule> capsules = bodyCapsules(bones, body.points, bodySkin);

    // Helper bones. A limb that twists pinches like a wrung cloth when one bone carries all of the
    // twist, so three bones along each limb share it out. A joint that bends far loses its
    // thickness when the skin there is only an average of the two sides, so a bone at the joint
    // makes half the turn and the skin at the bend follows that.
    std::vector<Helper> helpers;
    J helperReport;
    if (options.helperBones) {
        struct Twists {
            int bone;
            int node[4]; // the bones a point's weight is shared between, from the limb's near end to its far end
            Vec3 from, axis;
            double length;
        };
        std::vector<Twists> twists;
        std::map<int, std::vector<int>> groupOf; // a limb bone -> itself and its twist bones
        for (int j = 0; j < JointCount; ++j) groupOf[j] = {j};
        struct Limb {
            int bone, end;
            bool upper;
        };
        J twistNames = J::array(), halfNames = J::array();
        for (const Limb& limb : {Limb{LeftArm, LeftForeArm, true}, Limb{LeftForeArm, LeftHand, false}, Limb{RightArm, RightForeArm, true}, Limb{RightForeArm, RightHand, false},
                                 Limb{LeftUpLeg, LeftLeg, true}, Limb{LeftLeg, LeftFoot, false}, Limb{RightUpLeg, RightLeg, true}, Limb{RightLeg, RightFoot, false}}) {
            const Vec3 from = bones.rest[size_t(limb.bone)];
            Vec3 axis = bones.rest[size_t(limb.end)] - from;
            const double span = length(axis);
            if (span < .03 * H) continue;
            axis = axis * (1 / span);
            Twists set{limb.bone, {}, from, axis, span};
            for (int k = 0; k < 3; ++k) {
                const double share = (limb.upper ? k : k + 1) / 3.0;
                const int bone = bones.add(std::string(kJointName[limb.bone]) + "Twist" + std::to_string(k + 1), limb.bone, from + axis * (span * share));
                helpers.push_back({bone, limb.upper ? limb.bone : limb.end, limb.upper ? 0 : 1, share, axis});
                set.node[limb.upper ? k : k + 1] = bone;
                groupOf[limb.bone].push_back(bone);
                twistNames.push_back(bones.name[size_t(bone)]);
            }
            set.node[limb.upper ? 3 : 0] = limb.bone;
            twists.push_back(set);
        }
        struct Bend {
            const char* name;
            int parent, child, distal, half;
        };
        std::vector<Bend> bends = {{"LeftElbowHalf", LeftArm, LeftForeArm, LeftHand, -1},
                                   {"RightElbowHalf", RightArm, RightForeArm, RightHand, -1},
                                   {"LeftKneeHalf", LeftUpLeg, LeftLeg, LeftFoot, -1},
                                   {"RightKneeHalf", RightUpLeg, RightLeg, RightFoot, -1},
                                   {"LeftHipHalf", Hips, LeftUpLeg, LeftLeg, -1},
                                   {"RightHipHalf", Hips, RightUpLeg, RightLeg, -1}};
        for (Bend& bend : bends) {
            bend.half = bones.add(bend.name, bend.parent, bones.rest[size_t(bend.child)]);
            Vec3 shaft = bones.rest[size_t(bend.distal)] - bones.rest[size_t(bend.child)];
            const double sLen = length(shaft);
            shaft = sLen > 1e-6 ? shaft * (1.0 / sLen) : Vec3{0, -1, 0};
            helpers.push_back({bend.half, bend.child, 2, .5, shaft});
            halfNames.push_back(bend.name);
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            if (parts[i].rigid || parts[i].torsoStrap) continue; // a hard part or spine-bridging strap stays on its spine/rigid bones
            for (size_t v = 0; v < parts[i].points.size(); ++v) {
                if (i == bodyIndex && !hardPoint.empty() && v < bodySurface.pointOf.size() && hardPoint[bodySurface.pointOf[v]]) continue;
                Influence& influence = skins[i].of[v];
                std::map<int, double> w;
                for (int k = 0; k < 4; ++k)
                    if (influence.weight[size_t(k)] > 0) w[influence.joint[size_t(k)]] += influence.weight[size_t(k)];
                bool changed = false;
                // Along a limb: the point's share of the limb bone goes to the two twist bones it lies between.
                for (const Twists& set : twists) {
                    const auto found = w.find(set.bone);
                    if (found == w.end()) continue;
                    const double mass = found->second, at = std::clamp(dot(parts[i].points[v] - set.from, set.axis) / set.length, 0.0, 1.0) * 3;
                    const int below = std::min(int(at), 2);
                    w.erase(found);
                    w[set.node[below]] += mass * (1 - (at - below));
                    w[set.node[below + 1]] += mass * (at - below);
                    changed = true;
                }
                // At a bend: a point that was shared between the two sides goes through the half-way
                // bone instead. Evenly shared, it follows the half-way bone alone.
                auto through = [&](const std::vector<int>& near, double nearShare, const std::vector<int>& far, int half) {
                    double a = 0, b = 0;
                    for (int j : near)
                        if (const auto f = w.find(j); f != w.end()) a += f->second * nearShare;
                    for (int j : far)
                        if (const auto f = w.find(j); f != w.end()) b += f->second;
                    if (a < 1e-5 || b < 1e-5) return;
                    const double u = b / (a + b), nearNow = std::max(0.0, 1 - 2 * u) * (a + b), farNow = std::max(0.0, 2 * u - 1) * (a + b);
                    for (int j : near)
                        if (const auto f = w.find(j); f != w.end()) f->second = f->second * (1 - nearShare) + f->second * nearShare * nearNow / a;
                    for (int j : far)
                        if (const auto f = w.find(j); f != w.end()) f->second *= farNow / b;
                    w[half] += a + b - nearNow - farNow;
                    changed = true;
                };
                auto massOf = [&](const std::vector<int>& group) {
                    double sum = 0;
                    for (int j : group)
                        if (const auto f = w.find(j); f != w.end()) sum += f->second;
                    return sum;
                };
                // The hips are shared by both legs: each side takes the part of the hips' weight its own leg earns.
                const double hipsAtFirst = massOf({Hips}), leftLeg = massOf(groupOf[LeftUpLeg]), rightLeg = massOf(groupOf[RightUpLeg]);
                for (const Bend& bend : bends) {
                    if (bend.parent != Hips) {
                        through(groupOf[bend.parent], 1, groupOf[bend.child], bend.half);
                        continue;
                    }
                    const double mine = bend.child == LeftUpLeg ? leftLeg : rightLeg, hipsNow = massOf({Hips});
                    if (mine > 1e-5 && hipsNow > 1e-5) through({Hips}, std::min(1.0, hipsAtFirst * mine / (leftLeg + rightLeg) / hipsNow), groupOf[bend.child], bend.half);
                }
                if (!changed) continue;
                std::vector<std::pair<int, float>> all;
                for (const auto& [joint, weight] : w)
                    if (weight > 1e-5) all.push_back({joint, float(weight)});
                influence = strongestFour(std::move(all));
            }
        }
        helperReport = {{"twist_bones", twistNames}, {"half_way_bones", halfNames},
                        {"how_they_move", "Each is worked out from the joint it helps, in every frame of every motion written to the file. The skeleton's extras "
                                          "(forge_helper_bones) say how, for an engine that wants to drive them itself."}};
    }

    // Fitted panels move with the actual posed support, including twist and bend helpers.
    // Use a separate flat-to-welded lookup because texture seams duplicate skin vertices.
    std::vector<size_t> sourceVertex(bodySurface.points.size());
    for (size_t v = 0; v < body.points.size(); ++v) sourceVertex[bodySurface.pointOf[v]] = v;
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& part = parts[i];
        if (part.supportFollow <= 0 || part.anchorTriangle.empty()) continue;
        const Welded cloth = weld(part.points, part.triangles);
        double minX = cloth.points.front().x, maxX = minX, maxY = cloth.points.front().y;
        for (const Vec3& p : cloth.points) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            maxY = std::max(maxY, p.y);
        }
        const double hipCentre = skeleton.joint[Hips].x;
        const bool spansThighs = maxY < skeleton.joint[Spine].y && minX < hipCentre - .02 * H && maxX > hipCentre + .02 * H;
        // A tabard crossing both legs should not spend four binding slots on four
        // twist subdivisions of a single leg at the expense of the other leg.
        std::vector<int> surfaceJoint(bones.name.size());
        for (size_t j = 0; j < surfaceJoint.size(); ++j) surfaceJoint[j] = int(j);
        if (spansThighs) {
            const int hipHalf[2] = {bones.find("LeftHipHalf"), bones.find("RightHipHalf")};
            for (const Helper& helper : helpers) {
                const int parent = bones.parent[size_t(helper.bone)];
                if (helper.kind != 2) surfaceJoint[size_t(helper.bone)] = parent;
            }
            // The centre of a panel can touch both legs. Collapse an upper-leg twist
            // to its half hip on that side to retain an influence for the opposite leg.
            for (size_t j = 0; j < surfaceJoint.size(); ++j) {
                if (surfaceJoint[j] == LeftUpLeg && hipHalf[0] >= 0) surfaceJoint[j] = hipHalf[0];
                if (surfaceJoint[j] == RightUpLeg && hipHalf[1] >= 0) surfaceJoint[j] = hipHalf[1];
            }
        }
        std::vector<std::map<int, float>> fitted(cloth.points.size());
        std::vector<double> restClearance(cloth.points.size());
        std::vector<size_t> byHeight;
        for (size_t v = 0; v < part.points.size(); ++v) {
            const size_t point = cloth.pointOf[v];
            if (!fitted[point].empty()) continue;
            byHeight.push_back(point);
            Vec3 anchor{};
            for (size_t corner = 0; corner < 3; ++corner) {
                const size_t bodyPoint = bodySurface.triangles[3 * part.anchorTriangle[v] + corner];
                const Influence& support = bodySkin[sourceVertex[bodyPoint]];
                const double share = part.anchorWeight[v][corner];
                anchor = anchor + bodySurface.points[bodyPoint] * share;
                for (int k = 0; k < 4; ++k)
                    if (support.weight[k] > 0) fitted[point][surfaceJoint[support.joint[k]]] += float(support.weight[k] * share);
            }
            restClearance[point] = length(cloth.points[point] - anchor);
        }
        std::sort(byHeight.begin(), byHeight.end(), [&](size_t a, size_t b) {return cloth.points[a].y < cloth.points[b].y;});
        // In gaps the closest triangle can jump from one leg to the other across one cloth
        // edge. Spread contact through the fabric over a fixed physical width in that region.
        const double maxRadius = (spansThighs ? .12 : .025) * H;
        std::vector<std::map<int, float>> shared(cloth.points.size());
        size_t start = 0;
        for (size_t id : byHeight) {
            const Vec3& target = cloth.points[id];
            const double sideDistance = std::fabs(target.x - skeleton.joint[Hips].x);
            const double radius = spansThighs ? H * (.022 + .098 * (1 - smoothstep(.015 * H, .07 * H, sideDistance))) : maxRadius;
            while (start < byHeight.size() && cloth.points[byHeight[start]].y < target.y - maxRadius) ++start;
            auto& weights = shared[id];
            double total = 0;
            for (size_t j = start; j < byHeight.size(); ++j) {
                const size_t other = byHeight[j];
                if (cloth.points[other].y > target.y + radius) break;
                const Vec3 d = target - cloth.points[other];
                const double f = 1 - dot(d,d) / (radius * radius);
                if (f <= 0) continue;
                total += f * f;
                for (const auto& [joint, weight] : fitted[other]) weights[joint] += float(f * f * weight);
            }
            const float direct = float(.65 * (1 - smoothstep(.003 * H, .016 * H, restClearance[id])));
            for (auto& entry : weights) entry.second *= (1 - direct) / float(total);
            for (const auto& [joint, value] : fitted[id]) weights[joint] += direct * value;
        }
        for (size_t v = 0; v < part.points.size(); ++v) {
            Influence& skin = skins[i].of[v];
            std::map<int, float> weights;
            for (const auto& [joint, share] : shared[cloth.pointOf[v]])
                weights[joint] = float(part.supportFollow * share);
            for (int k = 0; k < 4; ++k)
                weights[skin.joint[k]] += float(skin.weight[k] * (1 - part.supportFollow));
            skin = strongestFour({weights.begin(), weights.end()});
        }
    }

    // A hard plate across the back (a shell, a cuirass) cannot bend, so the spine under it does
    // not either. Otherwise every twist of the chest in a walk slides the plate against the waist.
    std::vector<int> stiff;
    std::string stiffenedBy;
    for (const Part& part : parts) {
        if (!part.rigid || part.rigidJoint < Spine || part.rigidJoint > Spine1) continue;
        Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
        auto take = [&](const Part& piece) {
            for (const Vec3& p : piece.points) low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)}, high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        };
        take(part);
        if (high.x - low.x < .22 * H || high.y - low.y < .14 * H) continue; // a strap or a sword, not a plate
        // What hangs on the plate reaches as far as the plate holds things still.
        std::vector<int> parent(nodes.size(), -1);
        for (size_t n = 0; n < nodes.size(); ++n)
            for (const auto& child : nodes[n].value("children", J::array())) parent[child.get<size_t>()] = int(n);
        for (const Part& other : parts) {
            if (!other.rigid || &other == &part) continue;
            for (int at = parent[size_t(other.node)]; at >= 0; at = parent[size_t(at)])
                if (at == part.node) take(other);
        }
        for (int joint : {int(Spine), int(Spine1)}) {
            const double from = skeleton.joint[size_t(joint)].y, to = skeleton.joint[size_t(joint == Spine ? Spine1 : Neck)].y;
            if (high.y > from && low.y < to && std::find(stiff.begin(), stiff.end(), joint) == stiff.end()) stiff.push_back(joint);
        }
        if (!stiff.empty() && stiffenedBy.empty()) stiffenedBy = part.name;
    }

    for (const HardArea& area : hardAreas) {
        if (area.joint < Spine || area.joint > Spine1 || area.high.x - area.low.x < .16 * H || area.high.y - area.low.y < .12 * H) continue;
        for (int joint : {int(Spine), int(Spine1)}) {
            const double from = skeleton.joint[size_t(joint)].y, to = skeleton.joint[size_t(joint == Spine ? Spine1 : Neck)].y;
            if (area.high.y > from && area.low.y < to && std::find(stiff.begin(), stiff.end(), joint) == stiff.end()) stiff.push_back(joint);
        }
        if (!stiff.empty() && stiffenedBy.empty()) stiffenedBy = area.name;
    }

    // The trial motions. In the first part of the stretch only the legs, then only the arms and
    // fingers move, so anything else that moves then is a fault.
    std::vector<Clip> clips(3);
    struct AloneAt {
        int joint;
        size_t at; // the frame of the third clip where only this joint is turned, fully
        bool twist;
    };
    std::vector<AloneAt> aloneAt;
    {
        const Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
        clips[0].name = "trial_walk_on_the_spot";
        clips[0].loops = true;
        const int walkFrames = 36;
        for (int f = 0; f <= walkFrames; ++f) {
            const double phase = 6.283185307179586 * f / walkFrames;
            Frame frame = restFrame(bones);
            frame.time = 1.2 * f / walkFrames;
            for (int side = 0; side < 2; ++side) {
                const double p = phase + side * 3.14159265358979323846;
                frame.rotation[size_t(side == 0 ? LeftUpLeg : RightUpLeg)] = turn(X, -24 * std::sin(p));
                frame.rotation[size_t(side == 0 ? LeftLeg : RightLeg)] = turn(X, 42 * std::max(0.0, std::cos(p)));
                frame.rotation[size_t(side == 0 ? LeftFoot : RightFoot)] = turn(X, -8 * std::max(0.0, std::cos(p)));
                frame.rotation[size_t(side == 0 ? LeftArm : RightArm)] = turn(X, 16 * std::sin(p));
                frame.rotation[size_t(side == 0 ? LeftForeArm : RightForeArm)] = turn(X, -12 - 8 * std::max(0.0, -std::sin(p)));
            }
            frame.hipsAt = bones.rest[0] + Vec3{0, -.012 * H * std::fabs(std::sin(phase)), 0};
            clips[0].frames.push_back(frame);
        }
        clips[1].name = "trial_stretch";
        const int stretchFrames = 84;
        for (int f = 0; f <= stretchFrames; ++f) {
            const double u = double(f) / stretchFrames;
            auto pulse = [&](double from, double to) { return smoothstep(from, from + (to - from) * .35, u) * (1 - smoothstep(to - (to - from) * .35, to, u)); };
            const double knee = pulse(.0, .26), arms = pulse(.24, .52), twist = pulse(.50, .76), bow = pulse(.74, 1.0);
            Frame frame = restFrame(bones);
            frame.time = 3.4 * u;
            frame.rotation[LeftUpLeg] = turn(X, -70 * knee);
            frame.rotation[LeftLeg] = turn(X, 80 * knee);
            frame.rotation[LeftArm] = turn(Z, 55 * arms);
            frame.rotation[RightArm] = turn(Z, -55 * arms);
            frame.rotation[LeftForeArm] = turn(X, -35 * arms);
            frame.rotation[RightForeArm] = turn(X, -35 * arms);
            for (const DigitJoints& finger : fingerJoints) // a fist: every finger closes toward the palm
                for (size_t b = 0; b < finger.joints.size(); ++b) frame.rotation[size_t(finger.joints[b])] = turn(finger.curl, (b == 0 ? 45 : b == 1 ? 55 : 35) * arms);
            for (const DigitJoints& toe : toeJoints)
                for (size_t b = 0; b < toe.joints.size(); ++b) frame.rotation[size_t(toe.joints[b])] = turn(X, (b == 0 ? -25 : -15) * knee);
            frame.rotation[Spine] = turn(Y, 22 * twist) * turn(X, 14 * bow);
            frame.rotation[Spine1] = turn(X, 12 * bow);
            frame.rotation[Neck] = turn(X, 10 * bow);
            frame.rotation[Head] = turn(Y, -25 * twist);
            clips[1].frames.push_back(frame);
        }
        // One joint at a time, each on its own for ten frames with rest between, so a bad bend
        // points at the one joint that made it.
        clips[2].name = "trial_each_joint";
        struct Alone {
            int joint;
            Vec3 axis;
            double degrees;
            bool twist{false};
        };
        auto along = [&](int from, int to) {
            const Vec3 d = bones.rest[size_t(to)] - bones.rest[size_t(from)];
            return length(d) > 1e-9 ? d * (1 / length(d)) : Vec3{0, -1, 0};
        };
        // Bends first, then each limb turned about its own length: the upper arm and thigh
        // themselves, and the hand and foot, whose turn the forearm and calf must follow.
        const Alone order[] = {{LeftUpLeg, X, -50}, {LeftLeg, X, 70}, {LeftFoot, X, 25}, {RightUpLeg, X, -50}, {RightLeg, X, 70}, {RightFoot, X, 25},
                               {LeftArm, Z, 55}, {LeftForeArm, X, -70}, {LeftHand, X, 35}, {RightArm, Z, -55}, {RightForeArm, X, -70}, {RightHand, X, 35},
                               {Spine, X, 22}, {Spine1, Y, 28}, {Neck, X, 20}, {Head, Y, 35},
                               {LeftArm, along(LeftArm, LeftForeArm), 60, true}, {LeftHand, along(LeftForeArm, LeftHand), 80, true},
                               {RightArm, along(RightArm, RightForeArm), 60, true}, {RightHand, along(RightForeArm, RightHand), 80, true},
                               {LeftUpLeg, along(LeftUpLeg, LeftLeg), 40, true}, {LeftFoot, along(LeftLeg, LeftFoot), 30, true},
                               {RightUpLeg, along(RightUpLeg, RightLeg), 40, true}, {RightFoot, along(RightLeg, RightFoot), 30, true}};
        const int each = 10;
        size_t slot = 0;
        for (const Alone& one : order) {
            for (int f = 0; f < each; ++f) {
                Frame frame = restFrame(bones);
                frame.time = double(slot * each + f) / 24;
                const double amount = std::sin(3.14159265358979323846 * f / each);
                frame.rotation[size_t(one.joint)] = turn(one.axis, one.degrees * amount * amount);
                clips[2].frames.push_back(frame);
            }
            aloneAt.push_back({one.joint, slot * each + each / 2, one.twist});
            ++slot;
        }
        Frame last = restFrame(bones);
        last.time = double(slot * each) / 24;
        clips[2].frames.push_back(last);
    }
    for (Clip& clip : clips)
        for (Frame& frame : clip.frames)
            for (int joint : stiff) frame.rotation[size_t(joint)] = {};
    for (Clip& clip : clips)
        for (Frame& frame : clip.frames) driveHelpers(helpers, frame);
    std::vector<double> clothSwing;
    for (Clip& clip : clips) clothSwing.push_back(simulateCloth(bones, chains, capsules, clip));

    // Holes: a count of open edges before anything is changed, to compare with what is written.
    std::vector<size_t> openBefore(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) openBefore[i] = glbedit::countOpenEdges(parts[i].points, parts[i].triangles);

    // Where an arm or hand was fused to the torso or hip cloth, split the bridge strip locally
    // using Stokes-exact half-edge boundary cycles and shortest-3D-chord zipper triangulation
    // BEFORE measuring stretch, so trial metrics inspect the exact mesh written to disk.
    struct CapCornerUV { std::array<uint32_t,3> donor; std::array<float,3> weights; };
    std::map<uint32_t,CapCornerUV> capUV;
    std::vector<uint32_t> copiedFrom; // for each added body vertex, the vertex it copies
    J jointClosuresMeta = nullptr;
    if (!bridgeTriangles.empty()) {
        std::vector<uint32_t> triangles;
        std::vector<uint8_t> isBridge(body.triangles.size() / 3, 0);
        for (size_t t : bridgeTriangles) isBridge[t] = 1;
        auto copy = [&](uint32_t source, const Influence& skin) {
            body.points.push_back(body.points[source]);
            bodySkin.push_back(skin);
            copiedFrom.push_back(source);
            return uint32_t(body.points.size() - 1);
        };
        const size_t original = body.triangles.size();
        std::map<std::pair<uint32_t, uint32_t>, int> netDirected;
        std::unordered_map<uint32_t, uint32_t> repCorner;
        for (size_t t = 0; t + 2 < original; t += 3) {
            const uint32_t corner[3] = {body.triangles[t], body.triangles[t + 1], body.triangles[t + 2]};
            if (!isBridge[t / 3]) {
                triangles.insert(triangles.end(), corner, corner + 3);
                continue;
            }
            const uint32_t w[3] = {bodySurface.pointOf[corner[0]], bodySurface.pointOf[corner[1]], bodySurface.pointOf[corner[2]]};
            for (int k = 0; k < 3; ++k) repCorner.try_emplace(w[k], corner[k]);
            if (w[0] == w[1] || w[1] == w[2] || w[0] == w[2]) continue;
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = w[k], v = w[(k + 1) % 3];
                auto rev = netDirected.find({v, u});
                if (rev != netDirected.end() && rev->second > 0) {
                    if (--rev->second == 0) netDirected.erase(rev);
                } else {
                    ++netDirected[{u, v}];
                }
            }
        }
        const size_t firstCapIndex=triangles.size();
        const size_t originalPointCount=body.points.size();
        std::vector<int> capFaceSide;
        std::vector<std::string> capFaceRole;
        J recordedLoops = J::array();
        std::unordered_map<uint32_t, std::vector<uint32_t>> outAdj;
        for (const auto& [edge, mult] : netDirected)
            for (int m = 0; m < mult; ++m) outAdj[edge.first].push_back(edge.second);

        std::map<std::pair<uint32_t, bool>, uint32_t> capVertexCache;
        auto capVertex = [&](uint32_t weldedPt, bool handSide, uint32_t skinDonorWelded) {
            auto key = std::make_pair(weldedPt, handSide);
            if (auto it = capVertexCache.find(key); it != capVertexCache.end()) return it->second;
            const uint32_t src = repCorner.at(weldedPt);
            const uint32_t donor = repCorner.at(skinDonorWelded);
            const uint32_t made = copy(src, bodySkin[donor]);
            capVertexCache[key] = made;
            return made;
        };

        auto zipClosedLoop = [&](std::vector<uint32_t> loopWelded, const std::vector<uint32_t>& loopOut, int sideSign, const std::string& role) {
            std::vector<uint32_t> polyW = std::move(loopWelded);
            std::vector<uint32_t> polyV = loopOut;
            auto clean = [&]() {
                bool changed = true;
                while (changed && polyW.size() >= 3) {
                    changed = false;
                    for (size_t i = 0; i < polyW.size(); ++i) {
                        const size_t nxt = (i + 1) % polyW.size();
                        if (polyW[i] == polyW[nxt]) {
                            polyW.erase(polyW.begin() + std::ptrdiff_t(nxt));
                            polyV.erase(polyV.begin() + std::ptrdiff_t(nxt));
                            changed = true;
                            break;
                        }
                    }
                    for (size_t i = 0; !changed && polyW.size() >= 3 && i < polyW.size(); ++i) {
                        const size_t prv = (i + polyW.size() - 1) % polyW.size(), nxt = (i + 1) % polyW.size();
                        if (polyW[prv] == polyW[nxt] && prv != nxt) {
                            if (nxt > i) {
                                polyW.erase(polyW.begin() + std::ptrdiff_t(nxt));
                                polyV.erase(polyV.begin() + std::ptrdiff_t(nxt));
                                polyW.erase(polyW.begin() + std::ptrdiff_t(i));
                                polyV.erase(polyV.begin() + std::ptrdiff_t(i));
                            } else {
                                polyW.erase(polyW.begin() + std::ptrdiff_t(i));
                                polyV.erase(polyV.begin() + std::ptrdiff_t(i));
                                polyW.erase(polyW.begin() + std::ptrdiff_t(nxt));
                                polyV.erase(polyV.begin() + std::ptrdiff_t(nxt));
                            }
                            changed = true;
                            break;
                        }
                    }
                }
            };
            clean();
            while (polyW.size() >= 3) {
                if (polyW.size() == 3) {
                    if (polyW[0] != polyW[1] && polyW[1] != polyW[2] && polyW[0] != polyW[2]) {
                        triangles.insert(triangles.end(), {polyV[0], polyV[1], polyV[2]});
                        capFaceSide.push_back(sideSign);
                        capFaceRole.push_back(role);
                    }
                    break;
                }
                const size_t m = polyW.size();
                size_t bestEar = m;
                double bestSpan = 1e30;
                for (size_t i = 0; i < m; ++i) {
                    const size_t prv = (i + m - 1) % m, nxt = (i + 1) % m;
                    if (polyW[prv] == polyW[nxt]) continue;
                    const Vec3& a = bodySurface.points[polyW[prv]];
                    const Vec3& b = bodySurface.points[polyW[nxt]];
                    const double dy = a.y - b.y;
                    const double score = length(a - b) + 1.5 * std::fabs(dy);
                    if (score < bestSpan) bestSpan = score, bestEar = i;
                }
                if (bestEar == m) break;
                const size_t prv = (bestEar + m - 1) % m, nxt = (bestEar + 1) % m;
                triangles.insert(triangles.end(), {polyV[prv], polyV[bestEar], polyV[nxt]});
                capFaceSide.push_back(sideSign);
                capFaceRole.push_back(role);
                polyW.erase(polyW.begin() + std::ptrdiff_t(bestEar));
                polyV.erase(polyV.begin() + std::ptrdiff_t(bestEar));
                clean();
            }
        };

        while (!outAdj.empty()) {
            auto startIt = outAdj.begin();
            while (startIt != outAdj.end() && startIt->second.empty()) startIt = outAdj.erase(startIt);
            if (startIt == outAdj.end()) break;
            const uint32_t start = startIt->first;
            std::vector<uint32_t> stack = {start}, cycle;
            while (!stack.empty()) {
                const uint32_t cur = stack.back();
                auto it = outAdj.find(cur);
                if (it != outAdj.end() && !it->second.empty()) {
                    const bool curHand = armSide[cur] != 0;
                    auto pick = std::find_if(it->second.begin(), it->second.end(), [&](uint32_t nxt) { return (armSide[nxt] != 0) == curHand; });
                    if (pick == it->second.end()) pick = it->second.end() - 1;
                    const uint32_t nxt = *pick;
                    it->second.erase(pick);
                    stack.push_back(nxt);
                } else {
                    cycle.push_back(cur);
                    stack.pop_back();
                }
            }
            if (cycle.size() < 4) continue;
            cycle.pop_back();
            std::reverse(cycle.begin(), cycle.end());

            double meanX = 0.0, minX = 1e30, maxX = -1e30, minY = 1e30, maxY = -1e30, minZ = 1e30, maxZ = -1e30;
            int sideVotes = 0;
            std::vector<uint32_t> adjOriginalSkinVerts;
            for (uint32_t w : cycle) {
                const Vec3& p = bodySurface.points[w];
                meanX += p.x;
                minX = std::min(minX, p.x), maxX = std::max(maxX, p.x);
                minY = std::min(minY, p.y), maxY = std::max(maxY, p.y);
                minZ = std::min(minZ, p.z), maxZ = std::max(maxZ, p.z);
                if (armSide[w] != 0) sideVotes += int(armSide[w]);
                if (auto rc = repCorner.find(w); rc != repCorner.end()) adjOriginalSkinVerts.push_back(rc->second);
            }
            meanX /= double(cycle.size());
            const int cycleSide = sideVotes > 0 ? 1 : (sideVotes < 0 ? -1 : (meanX >= 0.0 ? 1 : -1));
            const size_t loopFaceStart = triangles.size() / 3;

            bool anyHand = false, anyBody = false;
            for (uint32_t w : cycle) (armSide[w] != 0 ? anyHand : anyBody) = true;
            if (!anyHand || !anyBody) {
                const bool side = anyHand;
                std::vector<uint32_t> verts;
                verts.reserve(cycle.size());
                for (uint32_t w : cycle) verts.push_back(capVertex(w, side, w));
                zipClosedLoop(cycle, verts, cycleSide, side ? "arm_side" : "torso_side");
            } else {
                size_t rot = 0;
                for (size_t i = 0; i < cycle.size(); ++i) {
                    const size_t prv = (i + cycle.size() - 1) % cycle.size();
                    if ((armSide[cycle[i]] != 0) != (armSide[cycle[prv]] != 0)) {
                        rot = i;
                        break;
                    }
                }
                std::rotate(cycle.begin(), cycle.begin() + std::ptrdiff_t(rot), cycle.end());
                std::vector<uint32_t> junctionW, junctionV;
                size_t i = 0;
                while (i < cycle.size()) {
                    const bool runHand = armSide[cycle[i]] != 0;
                    size_t j = i;
                    while (j < cycle.size() && (armSide[cycle[j]] != 0) == runHand) ++j;
                    std::vector<uint32_t> runW(cycle.begin() + std::ptrdiff_t(i), cycle.begin() + std::ptrdiff_t(j));
                    std::vector<uint32_t> runV;
                    runV.reserve(runW.size());
                    for (size_t k = 0; k < runW.size(); ++k) runV.push_back(capVertex(runW[k], runHand, runW[k]));
                    if (runW.size() >= 3) zipClosedLoop(runW, runV, cycleSide, runHand ? "arm_side" : "torso_side");
                    junctionW.push_back(runW.front());
                    junctionV.push_back(runV.front());
                    if (runW.size() >= 2) {
                        junctionW.push_back(runW.back());
                        junctionV.push_back(runV.back());
                    }
                    i = j;
                }
                if (junctionW.size() >= 3) zipClosedLoop(junctionW, junctionV, cycleSide, "junction");
            }
            const size_t loopFaceEnd = triangles.size() / 3;
            if (loopFaceEnd > loopFaceStart) {
                recordedLoops.push_back({{"side", cycleSide},
                                         {"side_name", cycleSide > 0 ? "left" : "right"},
                                         {"cut_loop_vertices", cycle.size()},
                                         {"adjacent_skin_vertex_count", adjOriginalSkinVerts.size()},
                                         {"face_range", {loopFaceStart, loopFaceEnd}},
                                         {"bounds_m", {{"x", {round2(minX * 10) / 10.0, round2(maxX * 10) / 10.0}},
                                                       {"y", {round2(minY * 10) / 10.0, round2(maxY * 10) / 10.0}},
                                                       {"z", {round2(minZ * 10) / 10.0, round2(maxZ * 10) / 10.0}}}}});
            }
        }
        // Any boundary loop the cut opened that the zipper left open (an ear walk that stalled, a loop too small to
        // zip) is closed here by a fan around its centre, so the delivered body is watertight. Only loops that are new
        // since the cut are touched: openings the body had before stay as they were.
        size_t gapLoopsClosed = 0;
        {
            std::map<std::array<double, 3>, uint32_t> weldId;
            auto wid = [&](uint32_t v) {
                const Vec3& p = body.points[v];
                return weldId.try_emplace({p.x, p.y, p.z}, uint32_t(weldId.size())).first->second;
            };
            auto boundaryOf = [&](const std::vector<uint32_t>& tris) {
                std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>> directed; // welded edge -> actual
                std::map<std::pair<uint32_t, uint32_t>, int> count;
                for (size_t t = 0; t + 2 < tris.size(); t += 3)
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t a = tris[t + size_t(k)], b = tris[t + size_t((k + 1) % 3)];
                        const uint32_t wa = wid(a), wb = wid(b);
                        if (wa == wb) continue;
                        directed[{wa, wb}] = {a, b};
                        ++count[{std::min(wa, wb), std::max(wa, wb)}];
                    }
                std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>> open;
                for (const auto& [e, actual] : directed)
                    if (count[{std::min(e.first, e.second), std::max(e.first, e.second)}] == 1) open[e] = actual;
                return open;
            };
            std::vector<uint32_t> before(body.triangles.begin(), body.triangles.begin() + std::ptrdiff_t(original));
            const auto openBeforeCut = boundaryOf(before);
            std::set<std::pair<uint32_t, uint32_t>> wasOpen;
            for (const auto& [e, actual] : openBeforeCut) wasOpen.insert({std::min(e.first, e.second), std::max(e.first, e.second)});
            auto openNow = boundaryOf(triangles);
            std::map<uint32_t, std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>>> next; // welded from -> (to, actual)
            for (const auto& [e, actual] : openNow)
                if (!wasOpen.count({std::min(e.first, e.second), std::max(e.first, e.second)})) next[e.first].push_back({e.second, actual});
            while (!next.empty()) {
                auto it = next.begin();
                if (it->second.empty()) {
                    next.erase(it);
                    continue;
                }
                const uint32_t start = it->first;
                std::vector<std::pair<uint32_t, uint32_t>> loop; // actual directed edges, in order
                uint32_t cur = start;
                bool closed = false;
                for (size_t guard = 0; guard < 4096; ++guard) {
                    auto nx = next.find(cur);
                    if (nx == next.end() || nx->second.empty()) break;
                    const auto step = nx->second.back();
                    nx->second.pop_back();
                    loop.push_back(step.second);
                    cur = step.first;
                    if (cur == start) {
                        closed = true;
                        break;
                    }
                }
                if (!closed || loop.size() < 3) continue;
                double perimeter = 0;
                Vec3 centre{0, 0, 0};
                for (const auto& [a, b] : loop) {
                    perimeter += length(body.points[b] - body.points[a]);
                    centre = centre + body.points[a];
                }
                if (perimeter > 0.30) continue; // a real opening, not a seam left by the cut
                centre = centre * (1.0 / double(loop.size()));
                const uint32_t c = copy(loop.front().first, bodySkin[loop.front().first]);
                body.points[c] = centre;
                for (const auto& [a, b] : loop) { // the open edge runs a -> b in its face; the cap runs b -> a
                    triangles.insert(triangles.end(), {b, a, c});
                    capFaceSide.push_back(centre.x >= 0 ? 1 : -1);
                    capFaceRole.push_back("gap_fill");
                }
                ++gapLoopsClosed;
            }
        }
        // Welded-position topology crosses UV seams. A new face can interpolate
        // across unrelated islands, exposing unpainted atlas padding. Project the
        // entire new face into a single neighbouring donor face's painted triangle.
        // Split attribute corners at donor changes, exactly as an ordinary UV seam.
        bool textured=false;
        const auto& attributes=meshes[body.mesh]["primitives"][body.primitive]["attributes"];
        for (auto it=attributes.begin();it!=attributes.end();++it)
            if (it.key().rfind("TEXCOORD_",0)==0) textured=true;
        if (textured) {
            std::map<std::pair<uint32_t,size_t>,uint32_t> byDonor;
            for (size_t t=firstCapIndex;t<triangles.size();t+=3) {
                const std::array<uint32_t,3> corners={triangles[t],triangles[t+1],triangles[t+2]};
                double best=std::numeric_limits<double>::infinity();
                size_t selected=0;
                std::array<std::array<float,3>,3> weights{};
                for (size_t source:bridgeTriangles) {
                    const Vec3 a=body.points[body.triangles[source*3]],b=body.points[body.triangles[source*3+1]],c=body.points[body.triangles[source*3+2]];
                    std::array<std::array<float,3>,3> trial{};
                    double score=0;
                    for (size_t k=0;k<3;++k) {
                        const Vec3 p=body.points[corners[k]];
                        const Vec3 diff=p-closestOnTriangle(p,a,b,c,trial[k]);
                        score+=dot(diff,diff);
                    }
                    if (score<best) {best=score;selected=source;weights=trial;}
                }
                if (!std::isfinite(best)) throw std::invalid_argument("layer-rig: closure has no source texture triangle");
                const std::array<uint32_t,3> donor={body.triangles[selected*3],body.triangles[selected*3+1],body.triangles[selected*3+2]};
                for (size_t k=0;k<3;++k) {
                    const uint32_t id=corners[k];
                    auto [found,inserted]=byDonor.emplace(std::make_pair(id,selected),id);
                    if (inserted) {
                        if (capUV.count(id)) found->second=copy(copiedFrom.at(id-originalPointCount),bodySkin[id]);
                        // Stay very slightly inside the source triangle, protecting
                        // bilinear filtering at a boundary with neighbouring charts.
                        for (float& w:weights[k]) w=w*.97f+.01f;
                        capUV.emplace(found->second,CapCornerUV{donor,weights[k]});
                    }
                    triangles[t+k]=found->second;
                }
            }
        }
        if (triangles.size() > firstCapIndex) {
            jointClosuresMeta = {{"schema", "forge.joint-closures/1"},
                                 {"original_skin_face_count", firstCapIndex / 3},
                                 {"closed_surface_faces", {firstCapIndex / 3, triangles.size() / 3}},
                                 {"closure_vertex_range", {originalPointCount, body.points.size()}},
                                 {"face_sides", capFaceSide},
                                 {"face_roles", capFaceRole},
                                 {"loops", recordedLoops},
                                 {"gap_loops_closed", gapLoopsClosed}};
        }
        body.triangles = std::move(triangles);
    }

    // Each joint alone: how far the body's surface is pulled when only that joint turns.
    J eachJoint = J::array();
    std::string worstJoint;
    double worstJointStretch = 0, thinnest = 1;
    std::string thinnestJoint;
    for (const auto& [joint, at, twist] : aloneAt) {
        if (std::find(stiff.begin(), stiff.end(), joint) != stiff.end()) continue;
        const Posed pose = poseOf(bones, clips[2].frames[at]);
        const std::vector<Vec3> now = posedPoints(body.points, bodySkin, bones, pose);
        std::vector<float> ratios;
        const size_t every = std::max<size_t>(1, body.triangles.size() / 3 / 20000);
        for (size_t t = 0; t + 2 < body.triangles.size(); t += 3 * every)
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = body.triangles[t + size_t(k)], b = body.triangles[t + size_t((k + 1) % 3)];
                const double rest = length(body.points[a] - body.points[b]);
                if (rest > 1e-5) ratios.push_back(float(length(now[a] - now[b]) / rest));
            }
        if (ratios.empty()) continue;
        std::nth_element(ratios.begin(), ratios.begin() + ptrdiff_t(ratios.size() * 99 / 100), ratios.end());
        const double stretch = ratios[ratios.size() * 99 / 100];
        J entry = {{"joint", kJointName[joint]}, {"turned", twist ? "about its own length" : "bent"}, {"edge_stretch_99th", std::round(stretch * 1000) / 1000},
                   {"at_seconds", std::round(clips[2].frames[at].time * 100) / 100}};
        // Thickness at the joint: skin that is only an average of two bones is drawn in toward the
        // joint as it turns (a pinched elbow, a wrung wrist). 1 means none was lost.
        {
            const Vec3 centre = bones.rest[size_t(joint)], centreNow = pose.at[size_t(joint)];
            std::vector<float> kept;
            for (size_t v = 0; v < body.points.size(); ++v) {
                const double rest = length(body.points[v] - centre);
                if (rest > .02 * H && rest < .09 * H) kept.push_back(float(length(now[v] - centreNow) / rest));
            }
            if (kept.size() >= 20) {
                const double thin = percentile(kept, .05);
                entry["thickness_kept_at_the_joint"] = std::round(thin * 1000) / 1000;
                if (thin < thinnest) thinnest = thin, thinnestJoint = std::string(kJointName[joint]) + (twist ? " (turned about its own length)" : "");
            }
        }
        eachJoint.push_back(entry);
        if (stretch > worstJointStretch) worstJointStretch = stretch, worstJoint = std::string(kJointName[joint]) + (twist ? " (turned about its own length)" : "");
    }

    // Measure: put the model through the trial motions and see what the layers do.
    struct Measure {
        std::vector<float> stretch, gap, sink;
        double worstStretch{1}, worstGap{0}, worstSink{0};
    };
    std::vector<Measure> measures(parts.size());
    for (const Clip& clip : clips)
        for (size_t f = 0; f < clip.frames.size(); f += std::max<size_t>(1, clip.frames.size() / 12)) {
            const Posed pose = poseOf(bones, clip.frames[f]);
            const std::vector<Vec3> bodyPosed = posedPoints(body.points, bodySkin, bones, pose);
            std::vector<Vec3> surfacePosed(bodySurface.points.size());
            for (size_t v = 0; v < bodySurface.pointOf.size(); ++v) surfacePosed[bodySurface.pointOf[v]] = bodyPosed[v];
            for (size_t i = 0; i < parts.size(); ++i) {
                const Part& part = parts[i];
                const std::vector<Vec3> now = &part == &body ? bodyPosed : posedPoints(part.points, skins[i].of, bones, pose);
                Measure& measure = measures[i];
                const size_t every = std::max<size_t>(1, part.triangles.size() / 3 / 20000);
                const double minRestEdge = std::max(1e-4, .0012 * H); // ignore sub-mm decimation slivers so worstStretch measures real faces
                for (size_t t = 0; t + 2 < part.triangles.size(); t += 3 * every)
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t a = part.triangles[t + size_t(k)], b = part.triangles[t + size_t((k + 1) % 3)];
                        const double rest = length(part.points[a] - part.points[b]);
                        if (rest < 1e-5) continue;
                        const double ratio = length(now[a] - now[b]) / rest;
                        measure.stretch.push_back(float(std::max(ratio, 1 / std::max(ratio, 1e-6))));
                        if (rest >= minRestEdge) measure.worstStretch = std::max(measure.worstStretch, double(measure.stretch.back()));
                    }
                if (&part == &body) continue;
                const size_t skip = std::max<size_t>(1, part.points.size() / 20000);
                for (size_t v = 0; v < part.points.size(); v += skip) {
                    const uint32_t t = part.anchorTriangle[v];
                    Vec3 restAnchor{0, 0, 0}, nowAnchor{0, 0, 0};
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t corner = bodySurface.triangles[t * 3 + size_t(k)];
                        restAnchor = restAnchor + bodySurface.points[corner] * double(part.anchorWeight[v][size_t(k)]);
                        nowAnchor = nowAnchor + surfacePosed[corner] * double(part.anchorWeight[v][size_t(k)]);
                    }
                    const double change = std::fabs(length(now[v] - nowAnchor) - length(part.points[v] - restAnchor));
                    measure.gap.push_back(float(change));
                    measure.worstGap = std::max(measure.worstGap, change);
                    // How far the point has gone in behind the body surface it lies on.
                    const uint32_t c0 = bodySurface.triangles[t * 3], c1 = bodySurface.triangles[t * 3 + 1], c2 = bodySurface.triangles[t * 3 + 2];
                    auto outward = [](Vec3 a, Vec3 b, Vec3 c) {
                        const Vec3 n{(b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y), (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z), (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)};
                        const double size = length(n);
                        return size > 1e-14 ? n * (1 / size) : Vec3{0, 0, 0};
                    };
                    const double restDepth = dot(part.points[v] - restAnchor, outward(bodySurface.points[c0], bodySurface.points[c1], bodySurface.points[c2]));
                    const double nowDepth = dot(now[v] - nowAnchor, outward(surfacePosed[c0], surfacePosed[c1], surfacePosed[c2]));
                    const double sunk = std::max(0.0, std::max(restDepth, 0.0) - nowDepth) - std::max(restDepth, 0.0);
                    if (restDepth > .001) {
                        measure.sink.push_back(float(std::max(0.0, sunk)));
                        measure.worstSink = std::max(measure.worstSink, sunk);
                    }
                }
            }
        }
    // Hard parts must not stir when only the arms move.
    double hardPartsStir = 0;
    {
        Frame frame = restFrame(bones);
        const Vec3 X{1, 0, 0}, Z{0, 0, 1};
        frame.rotation[LeftArm] = turn(Z, 55), frame.rotation[RightArm] = turn(Z, -55);
        frame.rotation[LeftForeArm] = frame.rotation[RightForeArm] = turn(X, -35);
        driveHelpers(helpers, frame);
        const Posed pose = poseOf(bones, frame);
        for (size_t i = 0; i < parts.size(); ++i) {
            if (!parts[i].rigid) continue;
            const auto now = posedPoints(parts[i].points, skins[i].of, bones, pose);
            for (size_t v = 0; v < now.size(); ++v) hardPartsStir = std::max(hardPartsStir, length(now[v] - parts[i].points[v]));
        }
    }

    // Write: joint nodes, one skin, weights on every part, the trial motions.
    J& outNodes = json["nodes"];
    std::vector<size_t> nodeOf(bones.size());
    for (size_t j = 0; j < bones.size(); ++j) {
        const Vec3 local = bones.parent[j] < 0 ? bones.rest[j] : bones.rest[j] - bones.rest[size_t(bones.parent[j])];
        nodeOf[j] = outNodes.size();
        outNodes.push_back({{"name", bones.name[j]}, {"translation", {local.x, local.y, local.z}}});
    }
    for (size_t j = 0; j < bones.size(); ++j)
        if (bones.parent[j] >= 0) outNodes[nodeOf[size_t(bones.parent[j])]]["children"].push_back(nodeOf[j]);
    const size_t sceneIndex = json.value("scene", size_t(0));
    json["scenes"][sceneIndex]["nodes"].push_back(nodeOf[0]);
    std::vector<float> binds(bones.size() * 16, 0);
    for (size_t j = 0; j < bones.size(); ++j) {
        const Matrix bind = placed(bones.rest[j] * -1.0, {});
        for (size_t e = 0; e < 16; ++e) binds[j * 16 + e] = float(bind[e]);
    }
    J skin = {{"name", "skeleton"}, {"skeleton", nodeOf[0]}, {"inverseBindMatrices", editor.addFloats(binds, "MAT4")}, {"joints", nodeOf}};
    if (!stiff.empty()) {
        J names = J::array();
        for (int joint : stiff) names.push_back(kJointName[joint]);
        skin["extras"] = {{"forge_joints_held_still", names}, {"held_still_by", stiffenedBy}};
    }
    if (!helpers.empty()) skin["extras"]["forge_helper_bones"] = helpersAsJSON(bones, helpers);
    json["skins"] = J::array({skin});
    std::vector<size_t> openAfter(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        Part& part = parts[i];
        J& primitive = meshes[part.mesh]["primitives"][part.primitive];
        const std::vector<Influence>& of = skins[i].of;
        Stream joints, weights;
        joints.type = weights.type = "VEC4";
        joints.components = weights.components = 4;
        joints.componentType = 5123;
        joints.count = weights.count = part.points.size();
        joints.values.assign(part.points.size() * 4, 0);
        weights.values.assign(part.points.size() * 4, 0);
        for (size_t v = 0; v < part.points.size(); ++v)
            for (int k = 0; k < 4; ++k) joints.values[v * 4 + size_t(k)] = of[v].weight[size_t(k)] > 0 ? of[v].joint[size_t(k)] : 0, weights.values[v * 4 + size_t(k)] = of[v].weight[size_t(k)];
        const bool grew = &part == &body && !copiedFrom.empty();
        // Every other vertex stream is carried across; added vertices copy the one they came from.
        const Matrix& toWorld = world[size_t(part.node)];
        std::vector<std::string> names;
        for (auto it = primitive["attributes"].begin(); it != primitive["attributes"].end(); ++it) names.push_back(it.key());
        for (const std::string& name : names) {
            const bool direction = name == "NORMAL" || name == "TANGENT";
            if (!grew && !(part.baked && (name == "POSITION" || direction))) continue;
            Stream stream = editor.read(primitive["attributes"][name].get<size_t>());
            if (part.baked && name == "POSITION")
                for (size_t v = 0; v < stream.count; ++v) stream.at(v, 0) = part.points[v].x, stream.at(v, 1) = part.points[v].y, stream.at(v, 2) = part.points[v].z;
            if (part.baked && direction)
                // A skinned part ignores its node's placement, so the placement goes into the data.
                for (size_t v = 0; v < stream.count; ++v) {
                    Vec3 d{stream.at(v, 0), stream.at(v, 1), stream.at(v, 2)};
                    d = apply(toWorld, d) - apply(toWorld, {0, 0, 0});
                    const double n = std::max(length(d), 1e-20);
                    stream.at(v, 0) = d.x / n, stream.at(v, 1) = d.y / n, stream.at(v, 2) = d.z / n;
                }
            if (grew)
                for (uint32_t source : copiedFrom) {
                    for (int c = 0; c < stream.components; ++c) stream.values.push_back(stream.at(source, c));
                    ++stream.count;
                }
            if (grew && name == "POSITION") // copies sit at the middle of their cap, not where their source is
                for (size_t v = stream.count - copiedFrom.size(); v < stream.count; ++v) stream.at(v, 0) = part.points[v].x, stream.at(v, 1) = part.points[v].y, stream.at(v, 2) = part.points[v].z;
            if (grew && name.rfind("TEXCOORD_",0)==0)
                for (const auto& [v,corner]:capUV)
                    for (int c=0;c<stream.components;++c)
                        stream.at(v,c)=corner.weights[0]*stream.at(corner.donor[0],c)+
                                       corner.weights[1]*stream.at(corner.donor[1],c)+
                                       corner.weights[2]*stream.at(corner.donor[2],c);
            primitive["attributes"][name] = editor.add(stream, 34962, name == "POSITION");
        }
        if (grew) {
            primitive["indices"] = editor.addIndices(part.triangles, part.points.size());
            if (!jointClosuresMeta.is_null()) {
                meshes[part.mesh]["extras"]["forge_joint_closures"] = jointClosuresMeta;
            }
        }
        primitive["attributes"]["JOINTS_0"] = editor.add(joints, 34962);
        primitive["attributes"]["WEIGHTS_0"] = editor.add(weights, 34962);
        outNodes[size_t(part.node)]["skin"] = 0;
        openAfter[i] = glbedit::countOpenEdges(part.points, part.triangles);
    }
    if (options.trialClips)
        for (const Clip& clip : clips) writeClip(editor, bones, nodeOf, clip);
    editor.write(outputPath);

    // Report.
    J report = {{"schema", "forge.layer-rig/2"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"body", body.name},
                {"height_m", round2(H)}, {"outline", skeleton.found}, {"fused_hand_to_hip_triangles_split", cutTriangles}, {"fused_hand_cut_refused", handCutRefused},
                {"joint_count", bones.size()}, {"fingers_and_toes", digitReport}, {"cloth", clothReport}, {"joints", J::array()}, {"parts", J::array()}};
    if (!jointClosuresMeta.is_null()) report["joint_closures"] = jointClosuresMeta;
    for (size_t j = 0; j < bones.size(); ++j)
        report["joints"].push_back({{"name", bones.name[j]},
                                    {"at_m", {std::round(bones.rest[j].x * 1000) / 1000, std::round(bones.rest[j].y * 1000) / 1000, std::round(bones.rest[j].z * 1000) / 1000}}});
    double worstLayerGap = 0, worstStretch = 1, worstSink = 0;
    size_t holesAdded = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const Part& part = parts[i];
        Measure& measure = measures[i];
        const bool swings = std::find(options.cloth.begin(), options.cloth.end(), part.name) != options.cloth.end();
        J item = {{"name", part.name}, {"points", part.points.size()}};
        item["follows"] = &part == &body ? "the skeleton, bound directly"
                          : part.rigid   ? std::string("one bone, as a rigid piece: ") + kJointName[part.rigidJoint]
                          : swings       ? "the body at its top, its own swinging joints below"
                                         : "the body surface beneath it";
        const double stretch = percentile(measure.stretch, .99);
        item["edge_stretch_99th"] = std::round(stretch * 1000) / 1000;
        item["edge_stretch_worst"] = std::round(measure.worstStretch * 1000) / 1000;
        worstStretch = std::max(worstStretch, stretch);
        if (&part != &body) {
            const double gap = percentile(measure.gap, .99);
            item["gap_to_body_changes_mm_99th"] = round2(gap * 1000);
            item["gap_to_body_changes_mm_worst"] = round2(measure.worstGap * 1000);
            const double sink = percentile(measure.sink, .99);
            item["body_shows_through_by_mm_99th"] = round2(sink * 1000);
            item["body_shows_through_by_mm_worst"] = round2(std::max(0.0, measure.worstSink) * 1000);
            if (!part.rigid) worstSink = std::max(worstSink, sink);
            if (!part.rigid && !swings) worstLayerGap = std::max(worstLayerGap, gap);
        }
        item["open_edges"] = {{"before", openBefore[i]}, {"after", openAfter[i]}};
        if (openAfter[i] > openBefore[i]) holesAdded += openAfter[i] - openBefore[i];
        report["parts"].push_back(item);
    }
    if (!stiff.empty()) {
        J names = J::array();
        for (int joint : stiff) names.push_back(kJointName[joint]);
        report["spine_held_still"] = {{"joints", names}, {"because_of", stiffenedBy}};
    }
    if (!hardAreas.empty()) {
        J areas = J::array();
        for (const HardArea& area : hardAreas) areas.push_back({{"name", area.name}, {"follows", kJointName[area.joint]}, {"body_points", area.points}});
        report["hard_areas_of_the_body"] = areas;
    }
    report["open_edges_added"] = holesAdded;
    report["upper_arm_points_kept_by_reviewed_edge"] = {{"left", tracedUpperArmPoints[0]}, {"right", tracedUpperArmPoints[1]}};
    report["hard_parts_move_when_only_the_arms_move_mm"] = round2(hardPartsStir * 1000);
    report["layers_gap_to_body_changes_mm_99th_worst_part"] = round2(worstLayerGap * 1000);
    report["body_shows_through_layers_by_mm_99th_worst_part"] = round2(worstSink * 1000);
    {
        J notReady = J::array();
        for (const auto& check : ready["checks"])
            if (!check["ok"].get<bool>()) notReady.push_back(check);
        report["rig_ready"] = {{"ok", ready["ok"]}, {"not_ok", notReady}};
    }
    report["edge_stretch_99th_worst_part"] = std::round(worstStretch * 1000) / 1000;
    if (!helpers.empty()) report["helper_bones"] = helperReport;
    if (!eachJoint.empty()) {
        report["each_joint_alone"] = eachJoint;
        report["joint_that_stretches_the_body_most"] = {{"joint", worstJoint}, {"edge_stretch_99th", std::round(worstJointStretch * 1000) / 1000}};
        if (!thinnestJoint.empty()) report["joint_that_pinches_the_body_most"] = {{"joint", thinnestJoint}, {"thickness_kept_at_the_joint", std::round(thinnest * 1000) / 1000}};
    }
    report["trial_motions"] = J::array();
    if (options.trialClips)
        for (size_t c = 0; c < clips.size(); ++c) {
            J item = {{"name", clips[c].name}};
            if (!chains.empty()) item["cloth_hem_swings_up_to_mm"] = round2(clothSwing[c] * 1000);
            report["trial_motions"].push_back(item);
        }

    // Read the written file back the way a viewer would, check it, and draw it.
    if (options.trialClips) {
        const ReviewPoses poses = loadReviewPoses(outputPath, 1, {0.0});
        Vec3 readLow{1e30, 1e30, 1e30}, readHigh{-1e30, -1e30, -1e30};
        for (const Vec3& p : poses.scene.positions) {
            readLow = {std::min(readLow.x, p.x), std::min(readLow.y, p.y), std::min(readLow.z, p.z)};
            readHigh = {std::max(readHigh.x, p.x), std::max(readHigh.y, p.y), std::max(readHigh.z, p.z)};
        }
        report["read_back"] = {{"animations", poses.animations}, {"rest_height_m", round2(readHigh.y - readLow.y)}};
        if (!options.picturesDirectory.empty()) {
            J pictures = J::array();
            for (int animation = 0; animation < 2; ++animation)
                drawMotion(outputPath, animation, clips[size_t(animation)].name, clips[size_t(animation)].frames.back().time, clips[size_t(animation)].loops,
                           options.picturesDirectory, pictures, report);
            // Also write a fast 6-pose clay sheet of the strongest single-joint bends from trial_each_joint.
            if (clips.size() >= 3 && !aloneAt.empty()) {
                std::vector<std::pair<double, size_t>> ranked;
                size_t idx = 0;
                for (const auto& [joint, at, twist] : aloneAt) {
                    if (std::find(stiff.begin(), stiff.end(), joint) != stiff.end()) continue;
                    double st = 1.0;
                    if (idx < eachJoint.size()) st = eachJoint[idx].value("edge_stretch_99th", 1.0);
                    ++idx;
                    if (!twist) ranked.push_back({st, at});
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                const size_t shots = std::min<size_t>(6, ranked.size());
                if (shots > 0) {
                    std::vector<double> times;
                    for (size_t i = 0; i < shots; ++i) times.push_back(clips[2].frames[ranked[i].second].time);
                    ReviewPoses solo = loadReviewPoses(outputPath, 2, times);
                    double wide = 0, lowY = 1e30, highY = -1e30;
                    std::vector<Vec3> middles;
                    for (const auto& pos : solo.positions) {
                        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
                        for (const Vec3& p : pos) {
                            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                        }
                        wide = std::max(wide, std::hypot(hi.x - lo.x, hi.z - lo.z));
                        lowY = std::min(lowY, lo.y), highY = std::max(highY, hi.y);
                        middles.push_back({(lo.x + hi.x) / 2, 0, (lo.z + hi.z) / 2});
                    }
                    ReviewPictureOptions pic;
                    pic.width = 520, pic.height = 640, pic.clay = true;
                    pic.widthM = 1.1 * std::max(wide, (highY - lowY) * double(pic.width) / pic.height);
                    std::vector<uint8_t> sheet(size_t(pic.width) * shots * size_t(pic.height) * 2 * 3, 255);
                    for (size_t i = 0; i < shots; ++i) {
                        solo.scene.positions = solo.positions[i];
                        solo.scene.normals = solo.normals[i];
                        pic.centre = Vec3{middles[i].x, (lowY + highY) / 2, middles[i].z};
                        for (int row = 0; row < 2; ++row) {
                            pic.yawDeg = row == 0 ? 28 : 152;
                            const auto rgb = renderReviewPicture(solo.scene, pic);
                            for (int y = 0; y < pic.height; ++y)
                                std::copy_n(&rgb[size_t(y) * size_t(pic.width) * 3], size_t(pic.width) * 3,
                                            &sheet[((size_t(row) * size_t(pic.height) + size_t(y)) * size_t(pic.width) * shots + i * size_t(pic.width)) * 3]);
                        }
                    }
                    const std::string file = "trial_each_joint-clay.png";
                    writeReviewPNG((std::filesystem::path(options.picturesDirectory) / file).string(), pic.width * int(shots), pic.height * 2, 3, sheet);
                    pictures.push_back(file);
                }
            }
            report["pictures"] = pictures;
        }
    }
    const bool attached = worstLayerGap < .012;
    report["layers_stay_on_the_body"] = attached;
    report["hint"] = holesAdded ? "The written file has more open edges than the source: a hole was made. This is a fault in layer-rig; report it."
                     : attached ? "Layers kept their distance from the body through both trial motions. Look at the pose sheets before trusting the "
                                  "joints: placement comes from the outline and is a starting point."
                                : "Some layer moved more than 12 mm against the body beneath it. Look at the pose sheets; a hard part may need "
                                  "--rigid NAME, a hanging piece --cloth NAME, or the joints may sit in the wrong place for this body.";
    return report;
}

// ---------------------------------------------------------------- motion from a clip library

nlohmann::json addMotionToLayerRig(const std::string& inputPath, const std::string& outputPath, const LayerMotionOptions& options) {
    if (options.sources.empty()) throw std::invalid_argument("layer-motion needs at least one --clip");
    Editor editor(inputPath);
    J& json = editor.json;
    if (!json.contains("skins") || json["skins"].empty()) throw std::invalid_argument("layer-motion needs a model rigged by layer-rig; " + inputPath + " has no skeleton");
    const J& jointNodes = json["skins"][0].at("joints");
    const J& nodes = json.at("nodes");
    std::map<size_t, int> jointOfNode;
    for (size_t j = 0; j < jointNodes.size(); ++j) jointOfNode[jointNodes[j].get<size_t>()] = int(j);
    std::vector<int> parentNode(nodes.size(), -1);
    for (size_t n = 0; n < nodes.size(); ++n)
        for (const auto& child : nodes[n].value("children", J::array())) parentNode[child.get<size_t>()] = int(n);
    Bones bones;
    std::vector<size_t> nodeOf;
    for (size_t j = 0; j < jointNodes.size(); ++j) {
        const size_t n = jointNodes[j].get<size_t>();
        const J& node = nodes[n];
        if (node.contains("rotation") || node.contains("scale") || node.contains("matrix"))
            throw std::invalid_argument("layer-motion works on skeletons made by layer-rig, whose joints are not turned at rest; joint " + node.value("name", "?") + " is");
        const int parent = parentNode[n] >= 0 && jointOfNode.count(size_t(parentNode[n])) ? jointOfNode[size_t(parentNode[n])] : -1;
        if (parent >= int(j)) throw std::invalid_argument("layer-motion needs each joint listed after its parent");
        Vec3 local{0, 0, 0};
        if (node.contains("translation")) local = {node["translation"][0], node["translation"][1], node["translation"][2]};
        bones.add(node.value("name", "joint " + std::to_string(j)), parent, parent < 0 ? local : bones.rest[size_t(parent)] + local);
        nodeOf.push_back(n);
    }
    if (bones.size() < JointCount || bones.name[0] != kJointName[0]) throw std::invalid_argument("layer-motion did not find layer-rig's skeleton in " + inputPath);

    // The body: the skinned part that takes up the most room.
    RiggedModel model;
    std::vector<Influence> bodySkin;
    {
        double largest = -1;
        for (const auto& mesh : json.at("meshes"))
            for (const auto& primitive : mesh["primitives"]) {
                if (!primitive["attributes"].contains("JOINTS_0") || !primitive.contains("indices")) continue;
                const Stream position = editor.read(primitive["attributes"]["POSITION"].get<size_t>());
                Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
                for (size_t v = 0; v < position.count; ++v) {
                    low = {std::min(low.x, position.at(v, 0)), std::min(low.y, position.at(v, 1)), std::min(low.z, position.at(v, 2))};
                    high = {std::max(high.x, position.at(v, 0)), std::max(high.y, position.at(v, 1)), std::max(high.z, position.at(v, 2))};
                }
                const double room = (high.x - low.x) * (high.y - low.y) * (high.z - low.z);
                if (room <= largest) continue;
                largest = room;
                const Stream index = editor.read(primitive["indices"].get<size_t>());
                const Stream joints = editor.read(primitive["attributes"]["JOINTS_0"].get<size_t>()), weights = editor.read(primitive["attributes"]["WEIGHTS_0"].get<size_t>());
                model.mesh = Mesh{};
                model.skinJoints.clear(), model.skinWeights.clear(), bodySkin.clear();
                for (size_t v = 0; v < position.count; ++v) {
                    model.mesh.positions.push_back({position.at(v, 0), position.at(v, 1), position.at(v, 2)});
                    Influence influence;
                    std::array<uint16_t, 4> j4{};
                    std::array<float, 4> w4{};
                    for (int k = 0; k < 4; ++k) {
                        j4[size_t(k)] = influence.joint[size_t(k)] = uint16_t(joints.at(v, k));
                        w4[size_t(k)] = influence.weight[size_t(k)] = float(weights.at(v, k));
                    }
                    model.skinJoints.push_back(j4), model.skinWeights.push_back(w4), bodySkin.push_back(influence);
                }
                for (size_t i = 0; i < index.count; ++i) model.mesh.triangles.push_back(uint32_t(index.values[i]));
            }
        if (largest < 0) throw std::invalid_argument("layer-motion found no skinned part in " + inputPath);
    }
    model.joints.resize(bones.size());
    for (size_t j = 0; j < bones.size(); ++j) {
        RigJoint& joint = model.joints[j];
        joint.name = bones.name[j];
        joint.parent = bones.parent[j];
        joint.restWorldPos = bones.rest[j];
        joint.localTranslation = bones.parent[j] < 0 ? bones.rest[j] : bones.rest[j] - bones.rest[size_t(bones.parent[j])];
        joint.inverseBindMatrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, float(-bones.rest[j].x), float(-bones.rest[j].y), float(-bones.rest[j].z), 1};
    }
    const std::vector<ClothChain> chains = clothChainsOf(bones);
    // Helper bones are not in any clip: they are worked out afresh from the joints the clip moves.
    std::vector<Helper> helpers;
    if (json["skins"][0].contains("extras")) helpers = helpersFromJSON(bones, json["skins"][0]["extras"].value("forge_helper_bones", J::array()));
    std::vector<int> owner(bones.size());
    for (size_t j = 0; j < bones.size(); ++j) owner[j] = int(j);
    for (const Helper& helper : helpers)
        if (helper.kind != 2) owner[size_t(helper.bone)] = bones.parent[size_t(helper.bone)];
    const std::vector<Capsule> capsules = bodyCapsules(bones, model.mesh.positions, bodySkin, owner);
    // Joints that layer-rig found a hard plate lying across are kept still in every clip.
    std::vector<int> stiff;
    if (json["skins"][0].contains("extras"))
        for (const auto& name : json["skins"][0]["extras"].value("forge_joints_held_still", J::array()))
            if (const int joint = bones.find(name.get<std::string>()); joint >= 0) stiff.push_back(joint);

    J report = {{"schema", "forge.layer-motion/1"}, {"ok", true}, {"source", inputPath}, {"output", outputPath}, {"motions", J::array()}};
    const size_t already = json.value("animations", J::array()).size();
    std::vector<Clip> added;
    for (size_t s = 0; s < options.sources.size(); ++s) {
        RetargetOptions retarget;
        retarget.lockFeet = options.lockFeet;
        const std::string sourceGLB = motionSourceAsGLB(options.sources[s]);
        // A clip is stored as changes from its own rest pose. If its arms rest half raised and
        // this character's hang at its sides, the same changes would drive the arms through the
        // body. So the retarget is given this skeleton with its limbs laid along the clip's rest
        // directions, and the result is carried back to the true rest pose afterwards.
        std::vector<Quaternion> laid(bones.size()); // how each joint's children were turned for the retarget
        Bones aligned = bones;
        bool restMatched = false;
        try {
            // The clip file's nodes, as they stand before any motion is applied, are its rest pose.
            const Editor clipFile(sourceGLB);
            const auto clipWorld = clipFile.worldMatrices();
            const J& clipNodes = clipFile.json.at("nodes");
            auto clipJoint = [&](std::initializer_list<const char*> names) -> std::optional<Vec3> {
                for (const char* wanted : names)
                    for (size_t n = 0; n < clipNodes.size(); ++n) {
                        std::string lower = clipNodes[n].value("name", std::string());
                        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                        const size_t colon = lower.rfind(':');
                        if (colon != std::string::npos) lower = lower.substr(colon + 1);
                        if (lower == wanted) return Vec3{clipWorld[n][12], clipWorld[n][13], clipWorld[n][14]};
                    }
                return std::nullopt;
            };
            const auto hips = clipJoint({"hips", "pelvis"}), head = clipJoint({"head"}), thighL = clipJoint({"leftupleg", "thigh_l", "leftupperleg"}),
                       thighR = clipJoint({"rightupleg", "thigh_r", "rightupperleg"});
            if (hips && head && thighL && thighR) {
                // The clip's own up, left and front, to read its directions in this character's terms.
                // Keep gravity vertical when the clip skeleton already stands upright along +Y.
                Vec3 upRaw = *head - *hips, left = *thighL - *thighR;
                upRaw = upRaw * (1 / std::max(length(upRaw), 1e-9));
                Vec3 up = upRaw.y > .85 ? Vec3{0, 1, 0} : upRaw;
                left = left - up * dot(left, up);
                left = left * (1 / std::max(length(left), 1e-9));
                const Vec3 front{left.y * up.z - left.z * up.y, left.z * up.x - left.x * up.z, left.x * up.y - left.y * up.x};
                auto inOurTerms = [&](Vec3 d) { return Vec3{dot(d, left), dot(d, up), dot(d, front)}; };
                auto unitOr = [](Vec3 v, Vec3 fallback) {
                    const double n = length(v);
                    return n > 1e-9 ? v * (1 / n) : fallback;
                };
                auto perpUnit = [&](Vec3 v, Vec3 axis, Vec3 fallback) {
                    Vec3 p = v - axis * dot(v, axis);
                    if (length(p) < 1e-6) p = fallback - axis * dot(fallback, axis);
                    return unitOr(p, {0, 0, 1});
                };
                auto cross3 = [](Vec3 u, Vec3 v) { return Vec3{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x}; };
                struct Limb {
                    int upper, lower, end;
                    std::initializer_list<const char*> upperNames, lowerNames, endNames;
                };
                // Arms only: rest poses differ most there (held out, half raised, hanging). Align both
                // bone direction AND elbow-flexion plane so T-pose vs hanging bind poses do not inject
                // spurious axial roll into the humerus or forearm.
                const Limb limbs[2] = {
                    {LeftArm, LeftForeArm, LeftHand, {"leftarm", "upperarm_l", "leftupperarm"}, {"leftforearm", "lowerarm_l", "leftlowerarm"}, {"lefthand", "hand_l"}},
                    {RightArm, RightForeArm, RightHand, {"rightarm", "upperarm_r", "rightupperarm"}, {"rightforearm", "lowerarm_r", "rightlowerarm"}, {"righthand", "hand_r"}}};
                for (const Limb& limb : limbs) {
                    const auto a = clipJoint(limb.upperNames), b = clipJoint(limb.lowerNames), c = clipJoint(limb.endNames);
                    if (!a || !b || !c) continue;
                    const Vec3 defaultFlex = unitOr({limb.upper == LeftArm ? -.18 : .18, .20, .96}, {0, 0, 1});
                    const Vec3 tgtUpper = unitOr(bones.rest[size_t(limb.lower)] - bones.rest[size_t(limb.upper)], {0, -1, 0});
                    const Vec3 tgtFore = unitOr(bones.rest[size_t(limb.end)] - bones.rest[size_t(limb.lower)], tgtUpper);
                    const Vec3 srcUpper = unitOr(inOurTerms(*b - *a), {0, -1, 0});
                    const Vec3 srcFore = unitOr(inOurTerms(*c - *b), srcUpper);

                    const Vec3 tgtBend = tgtFore - tgtUpper * dot(tgtFore, tgtUpper);
                    const Vec3 srcBend = srcFore - srcUpper * dot(srcFore, srcUpper);
                    const Vec3 tgtFlex = length(tgtBend) > .12 ? unitOr(tgtBend, defaultFlex) : perpUnit(defaultFlex, tgtUpper, {0, 0, 1});
                    const Vec3 srcFlex = length(srcBend) > .12 ? unitOr(srcBend, defaultFlex) : perpUnit(defaultFlex, srcUpper, {0, 0, 1});

                    const Quaternion swingUpper = shortestArc(tgtUpper, srcUpper);
                    const Vec3 movedFlex = perpUnit(rotate(swingUpper, tgtFlex), srcUpper, defaultFlex);
                    Quaternion rollUpper = shortestArc(movedFlex, srcFlex);
                    // Clamp rest roll correction to <= 60 deg so degenerate straight arms never flip 180 deg.
                    {
                        if (rollUpper.w < 0) rollUpper = {-rollUpper.x, -rollUpper.y, -rollUpper.z, -rollUpper.w};
                        const double sinHalf = std::sqrt(rollUpper.x * rollUpper.x + rollUpper.y * rollUpper.y + rollUpper.z * rollUpper.z);
                        const double halfAngle = std::atan2(sinHalf, rollUpper.w);
                        const double maxHalf = 30.0 * 3.14159265358979323846 / 180.0;
                        if (halfAngle > maxHalf && sinHalf > 1e-9) {
                            const double s = std::sin(maxHalf) / sinHalf;
                            rollUpper = {rollUpper.x * s, rollUpper.y * s, rollUpper.z * s, std::cos(maxHalf)};
                        }
                    }
                    laid[size_t(limb.upper)] = rollUpper * swingUpper;

                    const Vec3 tgtHinge = perpUnit(cross3(tgtUpper, tgtFlex), tgtFore, {1, 0, 0});
                    const Vec3 srcHinge = perpUnit(rotate(laid[size_t(limb.upper)], cross3(tgtUpper, tgtFlex)), srcFore, {1, 0, 0});
                    const Quaternion swingFore = shortestArc(tgtFore, srcFore);
                    const Vec3 movedHinge = perpUnit(rotate(swingFore, tgtHinge), srcFore, {1, 0, 0});
                    laid[size_t(limb.lower)] = shortestArc(movedHinge, srcHinge) * swingFore;
                    restMatched = true;
                }
                // Everything further down a limb (hand, fingers, foot, toes) turns with the joint above it.
                for (size_t j = 0; j < bones.size(); ++j) {
                    const int parent = bones.parent[j];
                    if (parent < 0) continue;
                    const bool own = std::any_of(std::begin(limbs), std::end(limbs), [&](const Limb& limb) { return int(j) == limb.upper || int(j) == limb.lower; });
                    const bool below = std::any_of(std::begin(limbs), std::end(limbs), [&](const Limb& limb) { return parent == limb.upper || parent == limb.lower || parent == limb.end; }) ||
                                       std::fabs(laid[size_t(parent)].w) < 1 - 1e-12;
                    if (!own && below) laid[j] = laid[size_t(parent)];
                    aligned.rest[j] = aligned.rest[size_t(parent)] + rotate(laid[size_t(parent)], bones.rest[j] - bones.rest[size_t(parent)]);
                }
            }
        } catch (const std::exception&) {
            restMatched = false; // the clip's skeleton could not be read on its own: retarget as it is
        }
        if (!restMatched) aligned = bones, laid.assign(bones.size(), {});
        RiggedModel fitted = model;
        for (size_t j = 0; j < bones.size(); ++j) {
            RigJoint& joint = fitted.joints[j];
            joint.restWorldPos = aligned.rest[j];
            joint.localTranslation = bones.parent[j] < 0 ? aligned.rest[j] : aligned.rest[j] - aligned.rest[size_t(bones.parent[j])];
            joint.inverseBindMatrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, float(-aligned.rest[j].x), float(-aligned.rest[j].y), float(-aligned.rest[j].z), 1};
        }
        const RetargetResult result = retargetAnimation(fitted, sourceGLB, retarget);
        std::vector<uint8_t> isStiff(bones.size(), 0);
        for (int joint : stiff)
            if (joint >= 0 && size_t(joint) < bones.size()) isStiff[size_t(joint)] = 1;
        // Local bone shaft axes for Swing-Twist axial conditioning on single-bone-per-segment arms
        // (prevents UE5 twist-bone / T-pose roll deltas from wringing shoulders or wrists while
        // keeping 100% exact elbow, wrist, and hand trajectories).
        const double helperGain = helpers.empty() ? 1.0 : 1.3;
        auto armTwistAxisAndLimit = [&](size_t j, Vec3& axisOut, double& maxDegOut) -> bool {
            int child = -1;
            if (j == LeftArm) child = LeftForeArm, maxDegOut = 22.0 * helperGain;
            else if (j == RightArm) child = RightForeArm, maxDegOut = 22.0 * helperGain;
            else if (j == LeftForeArm) child = LeftHand, maxDegOut = 28.0 * helperGain;
            else if (j == RightForeArm) child = RightHand, maxDegOut = 28.0 * helperGain;
            else if (j == LeftHand) {
                axisOut = bones.rest[LeftHand] - bones.rest[LeftForeArm];
                maxDegOut = 20.0 * helperGain;
                const double n = length(axisOut);
                if (n < 1e-6) return false;
                axisOut = axisOut * (1 / n);
                return true;
            } else if (j == RightHand) {
                axisOut = bones.rest[RightHand] - bones.rest[RightForeArm];
                maxDegOut = 20.0 * helperGain;
                const double n = length(axisOut);
                if (n < 1e-6) return false;
                axisOut = axisOut * (1 / n);
                return true;
            } else {
                return false;
            }
            axisOut = bones.rest[size_t(child)] - bones.rest[j];
            const double n = length(axisOut);
            if (n < 1e-6) return false;
            axisOut = axisOut * (1 / n);
            return true;
        };
        auto conditionSwingTwist = [](Quaternion q, Vec3 axis, double maxDeg) {
            if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
            const double proj = q.x * axis.x + q.y * axis.y + q.z * axis.z;
            Quaternion twist{axis.x * proj, axis.y * proj, axis.z * proj, q.w};
            const double tn = std::sqrt(twist.x * twist.x + twist.y * twist.y + twist.z * twist.z + twist.w * twist.w);
            if (tn < 1e-9) return q;
            twist = {twist.x / tn, twist.y / tn, twist.z / tn, twist.w / tn};
            const Quaternion swing = q * conjugate(twist);
            const double signedSin = twist.x * axis.x + twist.y * axis.y + twist.z * axis.z;
            const double theta = 2.0 * std::atan2(signedSin, twist.w);
            const double limitRad = maxDeg * 3.14159265358979323846 / 180.0;
            const double damped = limitRad * std::tanh(.55 * theta / std::max(limitRad, 1e-6));
            const Quaternion cleanTwist = {axis.x * std::sin(.5 * damped), axis.y * std::sin(.5 * damped), axis.z * std::sin(.5 * damped), std::cos(.5 * damped)};
            Quaternion out = swing * cleanTwist;
            const double on = std::sqrt(out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w);
            return on > 1e-9 ? Quaternion{out.x / on, out.y / on, out.z / on, out.w / on} : Quaternion{};
        };

        Clip clip;
        clip.name = s < options.names.size() && !options.names[s].empty() ? options.names[s] : std::filesystem::path(options.sources[s]).stem().string();
        for (const RigAnimationFrame& from : result.clip.frames) {
            Frame frame = restFrame(bones);
            frame.time = from.timeSeconds;
            frame.hipsAt = from.rootTranslation;
            for (size_t j = 0; j < std::min(bones.size(), from.localRotations.size()); ++j)
                frame.rotation[j] = {from.localRotations[j][0], from.localRotations[j][1], from.localRotations[j][2], from.localRotations[j][3]};
            // Reconstruct desired world orientations in the character's true rest pose, then solve
            // local rotations top-down so locking stiff spine bones never tips the head backward or
            // twists the shoulders out of alignment with the shell.
            const Posed pose = poseOf(aligned, frame);
            std::vector<Quaternion> desiredWorld(bones.size()), actualWorld(bones.size());
            for (size_t j = 0; j < bones.size(); ++j) desiredWorld[j] = restMatched ? (pose.turn[j] * laid[j]) : pose.turn[j];
            for (size_t j = 0; j < bones.size(); ++j) {
                const int p = bones.parent[j];
                const Quaternion parentWorld = p < 0 ? Quaternion{} : actualWorld[size_t(p)];
                if (isStiff[j]) {
                    frame.rotation[j] = {};
                    actualWorld[j] = parentWorld;
                    continue;
                }
                if ((j == LeftShoulder || j == RightShoulder) && p >= 0 && isStiff[size_t(p)]) {
                    // Keep clavicle seated in the rigid shell opening (only its own small shrug relative to Spine1);
                    // LeftArm / RightArm below still reach their full desiredWorld swing.
                    Quaternion clav = conjugate(desiredWorld[size_t(p)]) * desiredWorld[j];
                    if (clav.w < 0) clav = {-clav.x, -clav.y, -clav.z, -clav.w};
                    const double sHalf = std::sqrt(clav.x * clav.x + clav.y * clav.y + clav.z * clav.z);
                    const double halfAng = std::atan2(sHalf, clav.w);
                    const double maxHalf = 6.0 * 3.14159265358979323846 / 180.0;
                    if (halfAng > maxHalf && sHalf > 1e-9) {
                        const double sc = std::sin(maxHalf) / sHalf;
                        clav = {clav.x * sc, clav.y * sc, clav.z * sc, std::cos(maxHalf)};
                    }
                    frame.rotation[j] = clav;
                    actualWorld[j] = parentWorld * clav;
                    continue;
                }
                Quaternion local = conjugate(parentWorld) * desiredWorld[j];
                Vec3 twistAxis{0, -1, 0};
                double maxTwistDeg = 180.0;
                if (armTwistAxisAndLimit(j, twistAxis, maxTwistDeg)) local = conditionSwingTwist(local, twistAxis, maxTwistDeg);
                frame.rotation[j] = local;
                actualWorld[j] = parentWorld * local;
            }
            clip.frames.push_back(std::move(frame));
        }
        if (clip.frames.size() < 2) throw std::invalid_argument("layer-motion: " + options.sources[s] + " gave no motion");
        for (Frame& frame : clip.frames) driveHelpers(helpers, frame);
        // A clip that ends where it starts and does not travel is treated as a loop.
        clip.loops = length(clip.frames.front().hipsAt - clip.frames.back().hipsAt) < .03;
        const double swing = simulateCloth(bones, chains, capsules, clip);
        writeClip(editor, bones, nodeOf, clip);
        J item = {{"name", clip.name}, {"seconds", round2(clip.frames.back().time)}, {"frames", clip.frames.size()},
                  {"source_joints_matched", result.quality.mappedHumanoidBones}, {"feet_slide_up_to_mm", round2(result.quality.maxFootSkateM * 1000)},
                  {"feet_sink_up_to_mm", round2(result.quality.maxFloorPenetrationM * 1000)}, {"largest_jump_between_frames_deg", round2(result.quality.maxAngularJumpDeg)},
                  {"passed_forge_motion_check", result.quality.valid}, {"rest_pose_matched_to_clip", restMatched}};
        if (!result.quality.hint.empty()) item["note"] = result.quality.hint;
        if (!chains.empty()) item["cloth_hem_swings_up_to_mm"] = round2(swing * 1000);
        report["motions"].push_back(item);
        added.push_back(std::move(clip));
    }
    editor.write(outputPath);
    if (!options.picturesDirectory.empty()) {
        J pictures = J::array();
        for (size_t s = 0; s < added.size(); ++s)
            drawMotion(outputPath, int(already + s), added[s].name, added[s].frames.back().time, added[s].loops, options.picturesDirectory, pictures, report);
        report["pictures"] = pictures;
    }
    if (!stiff.empty()) {
        J names = J::array();
        for (int joint : stiff) names.push_back(bones.name[size_t(joint)]);
        report["joints_held_still"] = names;
    }
    report["reading"] = "The clip's joint turns were carried onto this skeleton by Forge's retarget and written as one more motion in the file. "
                        "Fingers and toes stay as they are unless the clip moves them; cloth joints are swung afresh for each clip, and "
                        "helper bones (twist and half-way bones) are worked out afresh from the joints the clip moves. "
                        "The numbers are checks, not approval: watch the video for twisted limbs, hands through the body and sliding feet.";
    return report;
}
} // namespace forge
