#include "forge/ClothLayer.hpp"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace forge {
namespace {
using Json = nlohmann::json;

[[noreturn]] void invalid(const std::string& message) {
    throw std::invalid_argument("cloth_layer: " + message);
}

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 p, double s) { return {p.x * s, p.y * s, p.z * s}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double length(Vec3 p) { return std::hypot(p.x, p.y, p.z); }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

size_t steps(const Json& guide, const char* key) {
    if (!guide.contains(key))
        return 4;
    const auto& n = guide.at(key);
    if (!n.is_number_integer() || n < 1 || n > 64)
        invalid(std::string(key) + " must be an integer from 1 to 64");
    return n.get<size_t>();
}

// Cubic Hermite interpolation through the authored points. Limit each shared
// tangent to its shorter adjacent chord so uneven control spacing stays local.
std::vector<Vec3> sampleRail(const std::vector<Vec3>& rail, size_t subdivisions, bool loop) {
    const size_t n = rail.size();
    std::vector<Vec3> tangents(n);
    for (size_t i = 0; i < n; ++i) {
        if (!loop && i == 0)
            tangents[i] = rail[1] - rail[0];
        else if (!loop && i == n - 1)
            tangents[i] = rail[i] - rail[i - 1];
        else {
            auto a = rail[i] - rail[(i + n - 1) % n], b = rail[(i + 1) % n] - rail[i];
            const double la = length(a), lb = length(b);
            if (la > 0 && lb > 0)
                tangents[i] = (a * (1 / la) + b * (1 / lb)) * (0.5 * std::min(la, lb));
        }
    }
    const size_t segments = loop ? n : n - 1;
    std::vector<Vec3> points;
    points.reserve(segments * subdivisions + (loop ? 0 : 1));
    for (size_t i = 0; i < segments; ++i) {
        const size_t j = (i + 1) % n;
        for (size_t s = 0; s < subdivisions; ++s) {
            double t = double(s) / subdivisions, u = 1 - t;
            points.push_back(rail[i] * (u * u * (1 + 2 * t)) + tangents[i] * (t * u * u) +
                             rail[j] * (t * t * (3 - 2 * t)) - tangents[j] * (t * t * u));
        }
    }
    if (!loop)
        points.push_back(rail.back());
    return points;
}

Vec3 guidePoint(const Json& p, size_t row, size_t col) {
    if (!p.is_array() || p.size() != 3 || !std::all_of(p.begin(), p.end(), [](const Json& v) {
            return v.is_number() && std::isfinite(v.get<double>());
        })) {
        invalid("rows[" + std::to_string(row) + "][" + std::to_string(col) +
                "] must be three finite coordinates in metres");
    }
    return {p[0].get<double>(), p[1].get<double>(), p[2].get<double>()};
}
struct DrapeSpan {
    size_t start, end;
    double lowAt, topSag, hemSag;
};

std::vector<DrapeSpan> readSpans(const Json& list, size_t cols, size_t subdivisions, bool loop) {
    if (!list.is_array())
        invalid("drape_spans must be an array");
    std::vector<DrapeSpan> spans;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& item = list[i];
        const std::string path = "drape_spans[" + std::to_string(i) + "]";
        if (!item.is_object())
            invalid(path + " must be an object");
        for (const auto& [key, _] : item.items())
            if (key != "from_col" && key != "to_col" && key != "top_sag_m" && key != "hem_sag_m" &&
                key != "low_at")
                invalid(path + " has unknown field '" + key + "'");
        auto support = [&](const char* key) {
            if (!item.contains(key) || !item[key].is_number_integer() || item[key] < 0 ||
                item[key] >= cols)
                invalid(path + "." + key + " must index a guide column");
            return item[key].get<size_t>() * subdivisions;
        };
        auto sag = [&](const char* key) {
            if (!item.contains(key) || !item[key].is_number() ||
                !std::isfinite(item[key].get<double>()) || item[key].get<double>() < 0.)
                invalid(path + "." + key + " must be a finite nonnegative distance in metres");
            return item[key].get<double>();
        };
        if (item.contains("low_at") && !item["low_at"].is_number())
            invalid(path + ".low_at must be a number between 0 and 1");
        const double lowAt = item.value("low_at", .5);
        if (!(lowAt > 0. && lowAt < 1.))
            invalid(path + ".low_at must be strictly between 0 and 1");
        DrapeSpan span{support("from_col"), support("to_col"), lowAt, sag("top_sag_m"),
                       sag("hem_sag_m")};
        if (span.start == span.end || (!loop && span.start > span.end))
            invalid(path + " needs distinct support columns in positive across order");
        spans.push_back(span);
    }
    return spans;
}

void hangSpans(std::vector<Vec3>& surface, size_t width, size_t height, bool loop,
               const std::vector<DrapeSpan>& spans) {
    if (spans.empty())
        return;
    std::vector<double> arc(width + 1), drop(width);
    for (size_t row = 0; row < height; ++row) {
        auto* rail = surface.data() + row * width;
        for (size_t j = 1; j < width; ++j)
            arc[j] = arc[j - 1] + length(rail[j] - rail[j - 1]);
        if (loop)
            arc[width] = arc[width - 1] + length(rail[0] - rail[width - 1]);
        std::fill(drop.begin(), drop.end(), 0.);
        for (const auto& span : spans) {
            const bool wraps = span.end < span.start;
            const size_t end = wraps ? span.end + width : span.end;
            const double total = arc[span.end] - arc[span.start] + (wraps ? arc[width] : 0.);
            if (!(total > 0.) || !std::isfinite(total))
                invalid("drape span has zero or nonfinite arc length in row " +
                        std::to_string(row));
            const double sag = std::lerp(span.topSag, span.hemSag, double(row) / (height - 1));
            for (size_t j = span.start + 1; j < end; ++j) {
                size_t k = j % width;
                const double distance = arc[k] - arc[span.start] + (j >= width ? arc[width] : 0.);
                const double t = distance / total;
                const double q = (t - span.lowAt) / (t < span.lowAt ? span.lowAt : 1. - span.lowAt);
                drop[k] += sag * (1. - q * q);
            }
        }
        // Every span reads the same undraped arc so overlapping spans add consistently.
        for (size_t j = 0; j < width; ++j)
            rail[j].y -= drop[j];
    }
}
} // namespace

Mesh makeClothLayer(const Json& guide) {
    if (!guide.is_object() || !guide.contains("version") || !guide["version"].is_number_integer() ||
        guide["version"] != 1)
        invalid("expected a version 1 guide object");
    for (const auto& [key, _] : guide.items())
        if (key != "version" && key != "name" && key != "rows" && key != "closed_across" &&
            key != "thickness_m" && key != "along_steps" && key != "across_steps" &&
            key != "drape_spans")
            invalid("unknown guide field '" + key + "'");
    if (guide.contains("name") && !guide.at("name").is_string())
        invalid("name must be a string");
    if (guide.contains("closed_across") && !guide.at("closed_across").is_boolean())
        invalid("closed_across must be a boolean");
    const bool loop = guide.value("closed_across", false);
    if (!guide.contains("thickness_m") || !guide["thickness_m"].is_number())
        invalid("thickness_m must be a positive finite number");
    const double thickness = guide["thickness_m"].get<double>();
    if (!std::isfinite(thickness) || thickness <= 0)
        invalid("thickness_m must be a positive finite number");
    if (!guide.contains("rows") || !guide["rows"].is_array() || guide["rows"].size() < 2)
        invalid("rows must contain at least two cross sections");
    const auto& rows = guide["rows"];
    const size_t cols = rows[0].size();
    if (!rows[0].is_array() || cols < (loop ? 3u : 2u))
        invalid(loop ? "closed rows require at least three points"
                     : "rows require at least two points");
    const auto nv = steps(guide, "across_steps"), nu = steps(guide, "along_steps");
    const size_t width = loop ? cols * nv : (cols - 1) * nv + 1;
    const size_t height = (rows.size() - 1) * nu + 1;
    if (height > 1000000 / width)
        invalid("subdivided guide exceeds one million mid-surface vertices");
    std::vector<DrapeSpan> spans;
    if (guide.contains("drape_spans"))
        spans = readSpans(guide.at("drape_spans"), cols, nv, loop);
    std::vector<std::vector<Vec3>> rails;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].is_array() || rows[i].size() != cols)
            invalid("row " + std::to_string(i) + " has inconsistent point count");
        std::vector<Vec3> rail;
        for (size_t j = 0; j < cols; ++j)
            rail.push_back(guidePoint(rows[i][j], i, j));
        if (loop && length(rail.back() - rail.front()) == 0)
            invalid("closed row " + std::to_string(i) +
                    " repeats the seam endpoint; omit the duplicate");
        rails.push_back(sampleRail(rail, nv, loop));
    }
    const uint32_t count = uint32_t(width * height);
    std::vector<Vec3> mid(count);
    for (size_t j = 0; j < width; ++j) {
        std::vector<Vec3> column;
        for (const auto& rail : rails)
            column.push_back(rail[j]);
        auto samples = sampleRail(column, nu, false);
        for (size_t i = 0; i < height; ++i)
            mid[i * width + j] = samples[i];
    }
    hangSpans(mid, width, height, loop, spans);
    Mesh mesh;
    mesh.positions.resize(2 * count);
    auto index = [width](size_t i, size_t j) { return uint32_t(i * width + j); };
    for (size_t i = 0; i < height; ++i) {
        for (size_t j = 0; j < width; ++j) {
            const auto k = index(i, j);
            const auto left = loop ? (j + width - 1) % width : (j ? j - 1 : 0);
            const auto right = loop ? (j + 1) % width : std::min(j + 1, width - 1);
            Vec3 du = mid[index(std::min(i + 1, height - 1), j)] - mid[index(i ? i - 1 : 0, j)];
            Vec3 dv = mid[index(i, right)] - mid[index(i, left)];
            Vec3 normal = cross(du, dv);
            double magnitude = length(normal);
            if (!std::isfinite(magnitude) || magnitude <= 1e-9 * length(du) * length(dv))
                invalid("collapsed or collinear guides near sample (" + std::to_string(i) + ", " +
                        std::to_string(j) + ")");
            Vec3 offset = normal * (0.5 * thickness / magnitude);
            mesh.positions[k] = mid[k] + offset;
            mesh.positions[k + count] = mid[k] - offset;
        }
    }
    const size_t strips = loop ? width : width - 1;
    mesh.triangles.reserve(12 * ((height - 1) * strips + strips + (loop ? 0 : height - 1)));
    auto quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        mesh.triangles.insert(mesh.triangles.end(), {a, b, c, a, c, d});
    };
    auto hem = [&](uint32_t a, uint32_t b) { quad(b, a, a + count, b + count); };
    auto surfaceTriangle = [&](uint32_t a, uint32_t b, uint32_t c) {
        const auto normal = cross(mid[b] - mid[a], mid[c] - mid[a]);
        for (uint32_t side : {0u, count}) {
            const auto& v = mesh.positions;
            auto face = cross(v[b + side] - v[a + side], v[c + side] - v[a + side]);
            double alignment = dot(normal, face);
            if (!std::isfinite(alignment) || alignment <= 0)
                invalid("sheet collapsed or thickness inverted a fold near sample (" +
                        std::to_string(a / width) + ", " + std::to_string(a % width) +
                        "); reduce thickness or spread the guides");
        }
        mesh.triangles.insert(mesh.triangles.end(), {a, b, c, c + count, b + count, a + count});
    };
    for (size_t i = 0; i + 1 < height; ++i) {
        for (size_t j = 0; j < strips; ++j) {
            size_t next = (j + 1) % width;
            auto a = index(i, j), b = index(i + 1, j), c = index(i + 1, next), d = index(i, next);
            surfaceTriangle(a, b, c);
            surfaceTriangle(a, c, d);
            if (i == 0)
                hem(d, a);
            if (i + 2 == height)
                hem(b, c);
            if (!loop && j == 0)
                hem(a, b);
            if (!loop && j + 1 == strips)
                hem(c, d);
        }
    }
    return mesh;
}
} // namespace forge
