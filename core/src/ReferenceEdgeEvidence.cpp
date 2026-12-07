#include "forge/ReferenceEdgeEvidence.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>

namespace forge {
using J = nlohmann::json;

J measureReferenceEdgePass(const ReferenceDataPass& data, const J& spec, const J& guidePoints) {
    const bool normals = data.components == 3;
    const size_t pixels = size_t(data.width) * data.height;
    if (data.width < 1 || data.height < 1 || (!normals && data.components != 1) ||
        (data.bits != 8 && data.bits != 16) || data.values.size() != pixels * data.components ||
        (!data.valid.empty() && data.valid.size() != pixels))
        throw std::invalid_argument("Invalid reference data raster");
    const unsigned full = data.bits == 8 ? 255 : 65535;
    int noData = -1;
    if (!normals && spec.contains("no_data")) {
        if (!spec.at("no_data").is_number_integer() || spec.at("no_data") < 0 ||
            spec.at("no_data") > full)
            throw std::invalid_argument(
                "Depth no_data must be a raw code in this PNG's sample range");
        noData = spec.at("no_data").get<int>();
    }
    const bool metric = !normals && spec.at("encoding") == "linear_meters";
    double scale = 1. / full;
    if (metric) {
        if (spec.at("provenance") != "rendered" && spec.at("provenance") != "captured")
            throw std::invalid_argument("Metric depth needs rendered or captured evidence");
        scale = spec.at("meters_per_unit").get<double>();
        if (!(scale > 0) || !std::isfinite(scale * full))
            throw std::invalid_argument("Depth scale cannot be represented in meters");
    } else if (!normals && spec.at("encoding") != "relative") {
        throw std::invalid_argument("Unknown depth encoding");
    }
    std::vector<std::array<double, 2>> points;
    std::vector<double> distance;
    double arc = 0.;
    for (const auto& v : guidePoints) {
        const std::array p = v.get<std::array<double, 2>>();
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || p[0] < 0 || p[0] > data.width ||
            p[1] < 0 || p[1] > data.height)
            throw std::invalid_argument("Edge sample outside reference image");
        if (!points.empty()) {
            double d = std::hypot(p[0] - points.back()[0], p[1] - points.back()[1]);
            if (d <= 1.e-8)
                continue;
            arc += d;
        }
        points.push_back(p);
        distance.push_back(arc);
    }
    if (points.size() < 2)
        throw std::invalid_argument("Edge evidence needs a polyline");
    constexpr double flank = 2.5;
    int count = std::clamp(int(std::ceil(std::min(16384., arc) / 4.)), 1, 4096);
    auto sample = [&](double x, double y) -> const uint16_t* {
        if (x < 0 || y < 0 || x >= data.width || y >= data.height)
            return nullptr;
        size_t i = size_t(int(y)) * data.width + int(x);
        if (!data.valid.empty() && !data.valid[i])
            return nullptr;
        const auto* codes = &data.values[i * data.components];
        if (!normals && codes[0] == noData)
            return nullptr;
        return codes;
    };
    std::vector<double> differences;
    size_t end = 1;
    for (int i = 0; i < count; ++i) {
        double t = arc * (i + .5) / count;
        while (end + 1 < distance.size() && t > distance[end])
            ++end;
        const auto& a = points[end - 1];
        const auto& b = points[end];
        double fraction = (t - distance[end - 1]) / (distance[end] - distance[end - 1]);
        double x = std::lerp(a[0], b[0], fraction), y = std::lerp(a[1], b[1], fraction);
        double nx = -(b[1] - a[1]) / (distance[end] - distance[end - 1]);
        double ny = (b[0] - a[0]) / (distance[end] - distance[end - 1]);
        auto l = sample(x - nx * flank, y - ny * flank), r = sample(x + nx * flank, y + ny * flank);
        if (!l || !r)
            continue;
        if (normals) {
            double l2 = 0, r2 = 0, dot = 0;
            for (int c = 0; c < 3; ++c) {
                double u = 2. * l[c] / full - 1., v = 2. * r[c] / full - 1.;
                l2 += u * u;
                r2 += v * v;
                dot += u * v;
            }
            if (l2 < .0009 || r2 < .0009)
                continue;
            differences.push_back(std::acos(std::clamp(dot / std::sqrt(l2 * r2), -1., 1.)) * 180. /
                                  std::numbers::pi);
        } else {
            double raw = std::abs(double(l[0]) - double(r[0]));
            differences.push_back(raw * scale);
        }
    }
    const char* key = normals  ? "median_normal_angle_deg"
                      : metric ? "median_abs_depth_delta_m"
                               : "median_abs_depth_delta_fraction";
    J result = {{"image", spec.at("image")},
                {"provenance", spec.at("provenance")},
                {"registration", "dimensions_only"},
                {"coordinates", "board_edge"},
                {"flank_offset_px", flank},
                {"sample_count", count},
                {"valid_count", differences.size()},
                {"coverage", double(differences.size()) / count},
                {"bits", data.bits},
                {key, nullptr}};
    if (!normals)
        result["encoding"] = spec.at("encoding");
    if (!differences.empty()) {
        std::sort(differences.begin(), differences.end());
        size_t m = differences.size() / 2;
        result[key] =
            differences.size() % 2 ? differences[m] : .5 * (differences[m - 1] + differences[m]);
    }
    return result;
}
} // namespace forge
