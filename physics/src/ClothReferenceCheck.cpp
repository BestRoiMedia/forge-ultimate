#include "forge/ClothReference.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace forge::cloth_detail {
namespace {
using Pixel = std::array<double, 2>;
struct Projected {
    double x, y, depth;
};
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double side(Projected a, Projected b, double x, double y) {
    return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
}

struct Visibility {
    struct Sample {
        float depth = -std::numeric_limits<float>::infinity();
        bool garment = false;
    };
    int firstColumn, columns, rows;
    double top;
    static constexpr int verticalRate = 4;
    std::vector<Sample> samples;

    void draw(const Mesh& mesh, Vec3 right, Vec3 down, Vec3 depth, Pixel origin, double ppm,
              bool isGarment) {
        // Project each vertex once. Rasterization stays inside the overlap of
        // the triangle bounds and the traced region; the full sheet isn't allocated.
        std::vector<Projected> vertices;
        vertices.reserve(mesh.positions.size());
        for (auto p : mesh.positions)
            vertices.push_back(
                {origin[0] + ppm * dot(p, right), origin[1] + ppm * dot(p, down), dot(p, depth)});
        for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
            auto a = vertices[mesh.triangles[i]], b = vertices[mesh.triangles[i + 1]],
                 c = vertices[mesh.triangles[i + 2]];
            double area = side(a, b, c.x, c.y);
            if (std::abs(area) < 1e-12)
                continue;
            const auto x0 = std::max(double(firstColumn), std::ceil(std::min({a.x, b.x, c.x})));
            const auto x1 =
                std::min(double(firstColumn + columns - 1), std::floor(std::max({a.x, b.x, c.x})));
            const auto row0 =
                std::max(0., std::ceil((std::min({a.y, b.y, c.y}) - top) * verticalRate - .5));
            const auto row1 =
                std::min(double(rows - 1),
                         std::floor((std::max({a.y, b.y, c.y}) - top) * verticalRate - .5));
            if (x1 < x0 || row1 < row0)
                continue;
            for (int x = int(x0); x <= int(x1); x++) {
                for (int row = int(row0); row <= int(row1); row++) {
                    const double y = top + (row + .5) / verticalRate;
                    const double u = side(b, c, x, y) / area, v = side(c, a, x, y) / area,
                                 w = 1. - u - v;
                    if (std::min({u, v, w}) < -1e-9)
                        continue;
                    float z = float(u * a.depth + v * b.depth + w * c.depth);
                    auto& sample = samples[size_t(x - firstColumn) * rows + row];
                    // At coincident surfaces the other garment/body occludes the selected edge.
                    if (z > sample.depth || (z == sample.depth && !isGarment))
                        sample = {z, isGarment};
                }
            }
        }
    }

    double bottom(int column) const {
        const auto start = size_t(column - firstColumn) * rows;
        if (samples[start + rows - 1].garment)
            return std::numeric_limits<double>::quiet_NaN();
        for (int row = rows - 2; row >= 0; --row)
            if (samples[start + row].garment)
                return top + (row + 1.) / verticalRate;
        return std::numeric_limits<double>::quiet_NaN();
    }
};

double percentile90(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const double index = .9 * (values.size() - 1);
    const auto lo = size_t(index);
    return std::lerp(values[lo], values[std::min(lo + 1, values.size() - 1)], index - lo);
}
} // namespace

nlohmann::json measureVisibleEdge(const Mesh& garment, const Mesh& occluders, Vec3 right, Vec3 down,
                                  Vec3 depth, Pixel origin, double ppm,
                                  const std::vector<Pixel>& edge, Pixel interval, double sign,
                                  const std::vector<Pixel>& ranges) {
    const auto bounds =
        std::minmax_element(edge.begin(), edge.end(), [](Pixel a, Pixel b) { return a[0] < b[0]; });
    const double left = std::ceil((*bounds.first)[0]), rightmost = std::floor((*bounds.second)[0]);
    const double height = std::ceil((interval[1] - interval[0]) * Visibility::verticalRate);
    // Guard numeric conversions and memory before allocating a user-defined ROI.
    const double width = rightmost - left + 1.;
    if (height < 2 || width < 1 || width > 65536 || height > 262144 || width * height > 16000000 ||
        std::max(std::abs(left), std::abs(rightmost)) > 1000000000.)
        throw std::invalid_argument("cloth_reference: check region must cover 1–65536 source "
                                    "columns and at most 16M depth samples");
    Visibility image{int(left), int(width), int(height), interval[0], {}};
    image.samples.resize(size_t(image.columns) * image.rows);
    image.draw(garment, right, down, depth, origin, ppm, true);
    image.draw(occluders, right, down, depth, origin, ppm, false);
    std::vector<double> signedError, absoluteError;
    size_t expected = 0;
    size_t range = 0;
    for (int x = image.firstColumn; x < image.firstColumn + image.columns; x++) {
        while (range < ranges.size() && ranges[range][1] < x)
            ++range;
        if (!ranges.empty() && (range == ranges.size() || x < ranges[range][0]))
            continue;
        double target = -std::numeric_limits<double>::infinity();
        for (size_t j = 1; j < edge.size(); j++) {
            auto a = edge[j - 1], b = edge[j];
            if (x < std::min(a[0], b[0]) || x > std::max(a[0], b[0]))
                continue;
            const double y = a[0] == b[0] ? std::max(a[1], b[1])
                                          : std::lerp(a[1], b[1], (x - a[0]) / (b[0] - a[0]));
            target = std::max(target, y);
        }
        if (!std::isfinite(target))
            continue;
        expected++;
        double found = image.bottom(x);
        if (!std::isfinite(found))
            continue;
        signedError.push_back(sign * (found - target));
        absoluteError.push_back(std::abs(found - target));
    }
    const auto size = signedError.size();
    nlohmann::json out = {
        {"expected_samples", expected},       {"measured_samples", size},
        {"missing_samples", expected - size}, {"ok", expected > 0 && size == expected},
        {"mean_abs_error_px", nullptr},       {"p90_abs_error_px", nullptr},
        {"mean_signed_error_px", nullptr},    {"p90_signed_error_px", nullptr}};
    if (size) {
        out["mean_abs_error_px"] =
            std::accumulate(absoluteError.begin(), absoluteError.end(), 0.) / size;
        out["p90_abs_error_px"] = percentile90(absoluteError);
        out["mean_signed_error_px"] =
            std::accumulate(signedError.begin(), signedError.end(), 0.) / size;
        out["p90_signed_error_px"] = percentile90(signedError);
    }
    return out;
}
} // namespace forge::cloth_detail
