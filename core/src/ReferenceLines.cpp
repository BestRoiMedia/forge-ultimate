#include "forge/ReferenceLines.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>

namespace forge {
namespace {
using J = nlohmann::json;
using Color = std::array<double, 3>;
struct Point {
    double x, y;
    Point operator+(Point b) const { return {x + b.x, y + b.y}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y}; }
    Point operator*(double k) const { return {x * k, y * k}; }
};
double length(Point d) { return std::hypot(d.x, d.y); }
double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }

struct Raster {
    const std::vector<uint8_t>& rgb;
    int width, height;
    bool inside(Point p) const {
        return p.x >= .5 && p.y >= .5 && p.x <= width - .5 && p.y <= height - .5;
    }
    Color sample(Point p) const {
        // SVG and camera coordinates refer to the corners of the outer pixels.
        double x = std::clamp(p.x - .5, 0., double(width - 1)),
               y = std::clamp(p.y - .5, 0., double(height - 1));
        int i = int(x), j = int(y), ii = std::min(i + 1, width - 1),
            jj = std::min(j + 1, height - 1);
        auto pixel = [&](int col, int row) { return &rgb[3 * (size_t(row) * width + col)]; };
        auto a = pixel(i, j), b = pixel(ii, j), c = pixel(i, jj), d = pixel(ii, jj);
        Color value;
        for (int k = 0; k < 3; ++k)
            value[k] = std::lerp(std::lerp(double(a[k]), double(b[k]), x - i),
                                 std::lerp(double(c[k]), double(d[k]), x - i), y - j);
        return value;
    }
    Color difference(Point center, Point offset) const {
        auto l = sample(center - offset), r = sample(center + offset);
        return {r[0] - l[0], r[1] - l[1], r[2] - l[2]};
    }
};

// A fine oriented derivative registers the boundary. Agreement of larger flanking
// color patches suppresses linework and grain that interrupt a single material.
double evidence(const Raster& image, Point p, Point n) {
    Point tangent = {-n.y, n.x};
    if (!image.inside(p + n * 2.5) || !image.inside(p - n * 2.5))
        return 0.;
    auto fine = image.difference(p, n * .8);
    Color broad{};
    for (double t : {-1.5, 0., 1.5}) {
        auto side = image.difference(p + tangent * t, n * 2.5);
        for (int c = 0; c < 3; ++c)
            broad[c] += side[c] / 3.;
    }
    // RGB distance retains same-brightness color boundaries. Positive directional
    // agreement across scales removes narrow ridges returning to the same color.
    double f = 0., b = 0., alignment = 0.;
    for (int c = 0; c < 3; ++c) {
        f += fine[c] * fine[c] / 3.;
        b += broad[c] * broad[c] / 3.;
        alignment += fine[c] * broad[c] / 3.;
    }
    if (alignment <= 0.)
        return 0.;
    return std::min(std::sqrt(f), std::sqrt(b)) * std::clamp(alignment / std::sqrt(f * b), 0., 1.);
}

struct Arc {
    std::vector<Point> vertices;
    std::vector<double> distance{0.};
    bool closed;
    double total() const { return distance.back(); }
    Point at(double s) const {
        if (closed) {
            s = std::fmod(s, total());
            if (s < 0.)
                s += total();
        } else
            s = std::clamp(s, 0., total());
        auto stop = std::upper_bound(distance.begin(), distance.end(), s);
        size_t i = std::min<size_t>(stop - distance.begin() - 1, distance.size() - 2);
        double t = (s - distance[i]) / (distance[i + 1] - distance[i]);
        Point a = vertices[i], b = vertices[(i + 1) % vertices.size()];
        return a + (b - a) * t;
    }
};

Arc makeArc(const J& points, bool closed, int width, int height) {
    if (!points.is_array() || points.size() < (closed ? 3u : 2u) || points.size() > 8192)
        throw std::invalid_argument("reference trace expects up to 8192 image points");
    Arc arc{{}, {0.}, closed};
    for (const auto& pair : points) {
        if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number() || !pair[1].is_number())
            throw std::invalid_argument("invalid reference trace point");
        Point p{pair[0].get<double>(), pair[1].get<double>()};
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > width ||
            p.y > height)
            throw std::invalid_argument("reference trace point outside its image");
        if (arc.vertices.empty() || length(p - arc.vertices.back()) > 1e-6)
            arc.vertices.push_back(p);
    }
    if (closed && arc.vertices.size() > 1 &&
        length(arc.vertices.front() - arc.vertices.back()) < 1e-6)
        arc.vertices.pop_back();
    if (arc.vertices.size() < (closed ? 3u : 2u))
        return arc;
    size_t segments = arc.vertices.size() - (closed ? 0 : 1);
    for (size_t i = 0; i < segments; ++i)
        arc.distance.push_back(
            arc.total() + length(arc.vertices[(i + 1) % arc.vertices.size()] - arc.vertices[i]));
    return arc;
}

struct Sample {
    Point guide, normal;
    double arc, weight;
    std::vector<double> edges, optical, ink;
    int selected = 0;
};

std::vector<Sample> sampleGuide(const Arc& arc) {
    // Uniform arc lengths make differing input vertex density immaterial. Include
    // sharp original corners so resampling cannot cut straight across a tear tip.
    int steps = std::max(arc.closed ? 3 : 1, int(std::min(4095., std::ceil(arc.total() / 1.8))));
    std::vector<double> distances;
    for (int i = 0; i <= steps - (arc.closed ? 1 : 0); ++i)
        distances.push_back(i * arc.total() / steps);
    for (size_t i = arc.closed ? 0 : 1; i < arc.vertices.size() - (arc.closed ? 0 : 1); ++i) {
        auto p = arc.vertices[i],
             prev = arc.vertices[(i + arc.vertices.size() - 1) % arc.vertices.size()],
             next = arc.vertices[(i + 1) % arc.vertices.size()];
        auto a = p - prev, b = next - p;
        if (dot(a, b) < .94 * length(a) * length(b))
            distances.push_back(arc.distance[i]);
    }
    std::sort(distances.begin(), distances.end());
    distances.erase(std::unique(distances.begin(), distances.end(),
                                [](double a, double b) { return std::abs(a - b) < 1e-6; }),
                    distances.end());
    if (distances.size() > 8192)
        return {};
    std::vector<Sample> samples;
    samples.reserve(distances.size());
    double reach = std::min(1.4, arc.total() * .12);
    for (size_t i = 0; i < distances.size(); ++i) {
        double s = distances[i];
        auto tangent = arc.at(s + reach) - arc.at(s - reach);
        double magnitude = length(tangent);
        Point normal =
            magnitude > 1e-6 ? Point{-tangent.y / magnitude, tangent.x / magnitude} : Point{0, 0};
        double before = i ? distances[i - 1] : arc.closed ? distances.back() - arc.total() : 0.;
        double after = i + 1 < distances.size() ? distances[i + 1] : arc.total();
        samples.push_back({arc.at(s), normal, s, (after - before) / 2., {}});
    }
    return samples;
}

int strongest(const std::vector<double>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}
// Count other local peaks only if a real valley separates them; a soft single
// boundary may have a broad response or a two-pixel plateau.
double rival(const std::vector<double>& row, int index, double step) {
    double result = 0.;
    for (int direction : {-1, 1}) {
        double valley = row[index];
        for (int j = index + direction; j >= 0 && j < int(row.size()); j += direction) {
            valley = std::min(valley, row[j]);
            if (std::abs(j - index) * step >= 3.2 && valley < .65 * row[j])
                result = std::max(result, row[j]);
        }
    }
    return result;
}

void choosePath(std::vector<Sample>& samples, bool closed, int half, double step) {
    int width = 2 * half + 1;
    size_t start = 0;
    if (closed) {
        // Cut the cycle on its strongest isolated edge and require it at both
        // ends of the dynamic program so the closing seam cannot jump.
        double best = -1.;
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& edges = samples[i].edges;
            int top = strongest(edges);
            double margin = edges[top] - rival(edges, top, step);
            if (margin > best) {
                start = i;
                best = margin;
            }
        }
    }
    auto at = [&](size_t i) -> Sample& { return samples[(i + start) % samples.size()]; };
    auto score = [&](const Sample& row, int j) {
        // The zero-offset prior is small against a supported line but returns
        // a flat or unobserved part of the path to the guide.
        return std::log1p(row.edges[j] / 9.) - .032 * std::abs(j - half) * step;
    };
    std::vector<double> previous(width), next(width);
    std::vector<int> origin(width);
    std::vector<uint8_t> parents(samples.size() * width);
    int anchor = strongest(at(0).edges);
    for (int j = 0; j < width; ++j)
        previous[j] = closed && j != anchor ? -1e10 : score(at(0), j);
    constexpr double stiffness = .25;
    for (size_t i = 1; i < samples.size(); ++i) {
        // L1 distance transform computes the best predecessor in two linear passes.
        std::iota(origin.begin(), origin.end(), 0);
        for (int j = 1; j < width; ++j)
            if (previous[j - 1] - stiffness * step > previous[j]) {
                previous[j] = previous[j - 1] - stiffness * step;
                origin[j] = origin[j - 1];
            }
        for (int j = width - 2; j >= 0; --j)
            if (previous[j + 1] - stiffness * step > previous[j]) {
                previous[j] = previous[j + 1] - stiffness * step;
                origin[j] = origin[j + 1];
            }
        for (int j = 0; j < width; ++j) {
            next[j] = previous[j] + score(at(i), j);
            parents[i * width + j] = static_cast<uint8_t>(origin[j]);
        }
        previous.swap(next);
    }
    if (closed)
        for (int j = 0; j < width; ++j)
            previous[j] -= stiffness * step * std::abs(j - anchor);
    int j = strongest(previous);
    for (size_t i = samples.size(); i-- > 0;) {
        at(i).selected = j;
        j = parents[i * width + j];
    }
}

bool crosses(Point a, Point b, Point c, Point d) {
    if (std::max(a.y, b.y) + 1e-7 < std::min(c.y, d.y) ||
        std::max(c.y, d.y) + 1e-7 < std::min(a.y, b.y))
        return false;
    double s1 = cross(b - a, c - a), s2 = cross(b - a, d - a), s3 = cross(d - c, a - c),
           s4 = cross(d - c, b - c);
    auto sign = [](double x) { return (x > 1e-7) - (x < -1e-7); };
    return sign(s1) * sign(s2) <= 0 && sign(s3) * sign(s4) <= 0;
}
bool selfIntersects(const std::vector<Point>& path, bool closed) {
    size_t n = path.size() - (closed ? 0 : 1);
    struct Segment {
        size_t i;
        double lo, hi;
    };
    std::vector<Segment> edges;
    for (size_t i = 0; i < n; ++i) {
        auto a = path[i], b = path[(i + 1) % path.size()];
        edges.push_back({i, std::min(a.x, b.x), std::max(a.x, b.x)});
    }
    std::sort(edges.begin(), edges.end(), [](auto& a, auto& b) { return a.lo < b.lo; });
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n && edges[j].lo <= edges[i].hi + 1e-7; ++j) {
            size_t a = edges[i].i, b = edges[j].i;
            if (a + 1 == b || b + 1 == a ||
                (closed && std::min(a, b) == 0 && std::max(a, b) == n - 1))
                continue;
            if (crosses(path[a], path[(a + 1) % path.size()], path[b], path[(b + 1) % path.size()]))
                return true;
        }
    return false;
}
} // namespace

J traceReferenceLine(const std::vector<uint8_t>& rgb, int width, int height, const J& points,
                     bool closed, double radiusPx, const std::vector<uint8_t>& lineInk) {
    if (width < 1 || height < 1 ||
        uint64_t(width) * height > std::numeric_limits<size_t>::max() / 3 ||
        rgb.size() != size_t(width) * height * 3)
        throw std::invalid_argument("expected tightly packed reference RGB8 pixels");
    if (!std::isfinite(radiusPx) || radiusPx < 1 || radiusPx > 32)
        throw std::invalid_argument("reference search radius must be 1–32 pixels");
    if (!lineInk.empty() && lineInk.size() != size_t(width) * height)
        throw std::invalid_argument("line plate dimensions disagree with the source");
    Raster image{rgb, width, height};
    Arc arc = makeArc(points, closed, width, height);
    J result = {{"status", "uncertain"},    {"reason", "trace_too_short"},
                {"points", points},         {"sample_count", 0},
                {"radius_px", radiusPx},    {"supported_fraction", 0.},
                {"ambiguous_fraction", 0.}, {"unresolved_spans", J::array()},
                {"mean_shift_px", 0.},      {"max_shift_px", 0.}};
    if (arc.total() < 3.)
        return result;
    auto rows = sampleGuide(arc);
    // A valid dense input can exceed the board precision budget when sampled.
    // Leave it intact rather than dropping sharp corners to fit a new line.
    if (rows.empty() || arc.total() > 4. * rows.size()) {
        result["reason"] = "trace_too_complex";
        return result;
    }
    int half = int(std::ceil(radiusPx)), count = 2 * half + 1;
    double step = radiusPx / half;
    auto inkAt = [&](Point p) {
        if (!image.inside(p))
            return 0.;
        const double x = p.x - .5, y = p.y - .5;
        const int i = int(x), k = int(y), ii = std::min(i + 1, width - 1),
                  kk = std::min(k + 1, height - 1);
        auto ink = [&](int col, int row) { return lineInk[size_t(row) * width + col] / 255.; };
        return std::lerp(std::lerp(ink(i, k), ink(ii, k), x - i),
                         std::lerp(ink(i, kk), ink(ii, kk), x - i), y - k);
    };
    for (auto& row : rows) {
        row.edges.resize(count);
        if (!lineInk.empty()) {
            row.optical.resize(count);
            row.ink.resize(count);
        }
        for (int j = 0; j < count; ++j) {
            Point p = row.guide + row.normal * ((j - half) * step);
            double colorEdge = evidence(image, p, row.normal);
            double ink = lineInk.empty() ? 0. : inkAt(p);
            if (ink > .04 && image.inside(p - row.normal * 2) && image.inside(p + row.normal * 2)) {
                // A visible crease can be a narrow ridge instead of a color step. The
                // center must differ from both flanks in the same direction in the art.
                const auto center = image.sample(p), a = image.sample(p - row.normal * 2),
                           b = image.sample(p + row.normal * 2);
                double similarity = 0.;
                for (int c = 0; c < 3; ++c)
                    similarity += (center[c] - a[c]) * (center[c] - b[c]) / 3.;
                colorEdge = std::max(colorEdge, std::sqrt(std::max(0., similarity)) * ink);
            }
            if (!lineInk.empty()) {
                row.ink[j] = ink;
                row.optical[j] = colorEdge;
            }
            row.edges[j] = colorEdge * (1. + 2. * ink);
        }
    }
    choosePath(rows, closed, half, step);
    double supported = 0., ambiguous = 0., paired = 0.;
    J spans = J::array();
    std::vector<Point> path;
    double weightedShift = 0., maxShift = 0.;
    auto unresolved = [&](const char* reason, double a, double b) {
        if (!spans.empty() && spans.back().at("reason") == reason && spans.back().at("end_px") == a)
            spans.back()["end_px"] = b;
        else
            spans.push_back({{"reason", reason}, {"start_px", a}, {"end_px", b}});
    };
    const char* firstIssue = nullptr;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        int j = row.selected;
        const auto& edges = row.edges;
        double peak = edges[j], shift = (j - half) * step;
        if (j > 0 && j < count - 1 && peak >= edges[j - 1] && peak >= edges[j + 1]) {
            double curvature = 2. * peak - edges[j - 1] - edges[j + 1];
            if (curvature > 1e-5)
                shift += .5 * step * (edges[j + 1] - edges[j - 1]) / curvature;
        }
        bool hasEdge = (row.optical.empty() ? peak : row.optical[j]) >= 12. &&
                       peak >= .62 * edges[strongest(edges)];
        bool competing = hasEdge && rival(edges, j, step) >= .78 * peak;
        if (hasEdge)
            supported += row.weight;
        if (hasEdge && !row.ink.empty() && row.ink[j] > .13)
            paired += row.weight;
        if (competing)
            ambiguous += row.weight;
        if (!hasEdge || competing) {
            const char* why = competing ? "competing_edges" : "weak_edge";
            if (i == 0)
                firstIssue = why;
            double start = i == 0 ? 0. : .5 * (rows[i - 1].arc + row.arc);
            double end = i + 1 < rows.size() ? .5 * (row.arc + rows[i + 1].arc)
                         : closed            ? .5 * (row.arc + arc.total())
                                             : arc.total();
            unresolved(why, start, end);
            shift = 0.;
        }
        path.push_back(row.guide + row.normal * shift);
        weightedShift += row.weight * std::abs(shift);
        maxShift = std::max(maxShift, std::abs(shift));
    }
    if (closed && firstIssue)
        unresolved(firstIssue, .5 * (rows.back().arc + arc.total()), arc.total());
    double supportFraction = supported / arc.total(), ambiguousFraction = ambiguous / arc.total();
    std::string reason = "edge_supported";
    if (supportFraction < .72)
        reason = "weak_edge";
    else if (ambiguousFraction > .21)
        reason = "competing_edges";
    else if (selfIntersects(path, closed))
        reason = "path_crosses_itself";
    bool proposed = reason == "edge_supported";
    if (!lineInk.empty())
        result["paired_support_fraction"] = std::clamp(paired / arc.total(), 0., 1.);
    result["reason"] = reason;
    result["sample_count"] = rows.size();
    result["supported_fraction"] = std::clamp(supportFraction, 0., 1.);
    result["ambiguous_fraction"] = std::clamp(ambiguousFraction, 0., 1.);
    result["unresolved_spans"] = std::move(spans);
    if (proposed) {
        result["status"] = "proposed";
        result["mean_shift_px"] = weightedShift / arc.total();
        result["max_shift_px"] = maxShift;
        result["points"] = J::array();
        for (auto p : path)
            result["points"].push_back({p.x, p.y});
    }
    return result;
}
} // namespace forge
