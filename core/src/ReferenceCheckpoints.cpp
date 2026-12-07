#include "forge/ReferenceCheckpoints.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>

namespace forge {
namespace {
using J = nlohmann::json;
using Point = std::array<double, 2>;
double distanceToPath(Point p, const std::vector<Point>& line, bool closed) {
    double best = std::numeric_limits<double>::infinity();
    size_t count = closed ? line.size() : line.size() - 1;
    for (size_t i = 0; i < count; ++i) {
        const auto a = line[i], b = line[(i + 1) % line.size()];
        double dx = b[0] - a[0], dy = b[1] - a[1], n = dx * dx + dy * dy;
        double t = n ? std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n, 0., 1.) : 0.;
        best = std::min(best, std::hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy));
    }
    return best;
}
} // namespace
void checkReferenceLine(J& trace, const J& mark, const J& features, int width, int height) {
    if (!features.is_array())
        throw std::invalid_argument("line_checkpoints must be an array");
    bool rejected = false, outsideBand = false;
    for (const auto& feature : features) {
        if (feature.at("mark_id") != mark.at("id"))
            continue;
        if (feature.at("view") != mark.at("view"))
            throw std::invalid_argument("Checkpoint view disagrees with its mark");
        const auto& samples = feature.at("points");
        const double tolerance = feature.value("tolerance_px", 3.);
        if (!samples.is_array() || samples.empty() || !std::isfinite(tolerance) || tolerance <= 0)
            throw std::invalid_argument("Checkpoints need source pixels and a positive tolerance");
        auto before = mark.at("points").get<std::vector<Point>>(),
             after = trace.at("points").get<std::vector<Point>>();
        bool closed = mark.at("kind") == "region";
        double beforeSum = 0., afterSum = 0., beforeMax = 0., afterMax = 0.;
        for (const auto& sample : samples) {
            if (!sample.is_array() || sample.size() != 2)
                throw std::invalid_argument("Expected a source pixel pair");
            auto p = sample.get<Point>();
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || p[0] < 0 || p[0] > width ||
                p[1] < 0 || p[1] > height)
                throw std::invalid_argument("Checkpoint outside source image");
            double a = distanceToPath(p, before, closed), b = distanceToPath(p, after, closed);
            beforeSum += a;
            afterSum += b;
            beforeMax = std::max(beforeMax, a);
            afterMax = std::max(afterMax, b);
        }
        const bool match = afterMax <= tolerance;
        trace["checkpoint_checks"].push_back({{"sample_count", samples.size()},
                                              {"tolerance_px", tolerance},
                                              {"original_mean_px", beforeSum / samples.size()},
                                              {"original_max_px", beforeMax},
                                              {"candidate_mean_px", afterSum / samples.size()},
                                              {"candidate_max_px", afterMax},
                                              {"within_tolerance", match}});
        rejected |= !match;
        outsideBand |= beforeMax > trace.at("radius_px").get<double>() + tolerance;
    }
    if (rejected) {
        trace["image_reason"] = trace.at("reason");
        trace["reason"] = outsideBand ? "needs_semantic_retrace" : "checkpoint_mismatch";
        trace["status"] = "uncertain";
        trace["points"] = mark.at("points");
        trace["mean_shift_px"] = 0.;
        trace["max_shift_px"] = 0.;
    }
}
} // namespace forge
