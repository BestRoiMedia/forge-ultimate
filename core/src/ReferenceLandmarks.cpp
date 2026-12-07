#include "forge/ReferenceLandmarks.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

namespace forge {
namespace {
using J = nlohmann::json;
using V2 = std::array<double, 2>;
using V3 = std::array<double, 3>;
using Matrix = std::array<V3, 3>;

[[noreturn]] void bad(const std::string& why) {
    throw std::invalid_argument("reference landmarks: " + why);
}
std::string label(const J& object, const char* key) {
    const auto& v = object.at(key);
    if (!v.is_string() || v.get_ref<const std::string&>().empty())
        bad(std::string("expected ") + key);
    return v.get<std::string>();
}
double finite(const J& v) {
    if (!v.is_number() || !std::isfinite(v.get<double>()))
        bad("expected a finite number");
    return v.get<double>();
}
template <size_t N> std::array<double, N> vector(const J& arr) {
    if (!arr.is_array() || arr.size() != N)
        bad("wrong number of coordinates");
    std::array<double, N> v;
    for (size_t i = 0; i < N; ++i)
        v[i] = finite(arr[i]);
    return v;
}
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
V3 unit(V3 v) {
    auto mag = std::hypot(v[0], v[1], v[2]);
    if (!std::isfinite(mag) || mag < 1e-12)
        bad("degenerate camera axes");
    for (double& x : v)
        x /= mag;
    return v;
}
double dot(const V3& a, const V3& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
struct Camera {
    V2 origin;
    double density;
    V3 right, up;
    explicit Camera(const J& j)
        : origin(vector<2>(j.at("origin_px"))), density(finite(j.at("pixels_per_meter"))) {
        if (density <= 0.)
            bad("camera pixels_per_meter must be positive");
        auto n = unit(vector<3>(j.at("toward_camera")));
        right = unit(cross(unit(vector<3>(j.at("up"))), n));
        up = cross(n, right);
    }
    V2 project(const V3& p) const {
        return {origin[0] + density * dot(right, p), origin[1] - density * dot(up, p)};
    }
};
struct Observation {
    std::string view;
    V2 pixel;
    const Camera* camera;
};

// A view supplies two independent rows in pixels, one along each image axis.
// Absolute scales can vary by view. Scale the combined system uniformly to
// keep its units well conditioned; relative pixel weights are unchanged.
std::optional<V3> triangulate(const std::vector<Observation>& obs, size_t held, double& rcond) {
    double scale = 0.;
    size_t count = 0;
    for (size_t i = 0; i < obs.size(); ++i)
        if (i != held && obs[i].camera) {
            scale = std::max(scale, obs[i].camera->density);
            ++count;
        }
    if (count < 2)
        return {};
    Matrix a{};
    V3 b{};
    for (size_t i = 0; i < obs.size(); ++i)
        if (i != held && obs[i].camera) {
            const auto& c = *obs[i].camera;
            double weight = c.density / scale;
            auto add = [&](const V3& direction, double pixels) {
                for (size_t j = 0; j < 3; ++j) {
                    b[j] += weight * direction[j] * (pixels / scale);
                    for (size_t k = 0; k < 3; ++k)
                        a[j][k] += weight * weight * direction[j] * direction[k];
                }
            };
            add(c.right, obs[i].pixel[0] - c.origin[0]);
            add(c.up, c.origin[1] - obs[i].pixel[1]);
        }
    // Cross products form the adjugate columns. A reciprocal infinity-norm
    // condition test rejects duplicate, opposite, and near-parallel sightlines.
    Matrix cof = {cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])};
    double det = dot(a[0], cof[0]);
    auto norm = [](const Matrix& m) {
        double maximum = 0.;
        for (const auto& row : m)
            maximum = std::max(maximum, std::abs(row[0]) + std::abs(row[1]) + std::abs(row[2]));
        return maximum;
    };
    double divisor = norm(a) * norm(cof);
    rcond = divisor ? std::abs(det) / divisor : 0.;
    if (!std::isfinite(rcond) || rcond < 1e-4)
        return {};
    V3 world{};
    for (size_t j = 0; j < 3; ++j)
        world[j] = (cof[0][j] * b[0] + cof[1][j] * b[1] + cof[2][j] * b[2]) / det;
    if (!std::all_of(world.begin(), world.end(), [](double v) { return std::isfinite(v); }))
        return {};
    return world;
}

J audit(const J& views, const J& landmarks) {
    if (!views.is_array() || !landmarks.is_array())
        bad("expected views and landmarks arrays");
    std::map<std::string, std::optional<Camera>> cameras;
    std::map<std::string, V2> extents;
    for (const auto& v : views) {
        auto id = label(v, "id");
        std::optional<Camera> c;
        if (v.contains("camera"))
            c.emplace(v.at("camera"));
        if (!cameras.emplace(id, c).second)
            bad("duplicate view " + id);
        if (v.contains("width") || v.contains("height")) {
            V2 dims = {finite(v.at("width")), finite(v.at("height"))};
            if (dims[0] <= 0 || dims[1] <= 0)
                bad("invalid view dimensions");
            extents[id] = dims;
        }
    }
    std::set<std::string> ids;
    J results = J::array();
    for (const auto& landmark : landmarks) {
        auto id = label(landmark, "id");
        if (!ids.insert(id).second)
            bad("duplicate landmark " + id);
        double tolerance = finite(landmark.at("tolerance_px"));
        if (tolerance < 0.)
            bad("negative landmark tolerance");
        const auto& input = landmark.at("observations");
        if (!input.is_array())
            bad("expected observations array");
        std::set<std::string> visited;
        std::vector<Observation> obs;
        for (const auto& row : input) {
            auto view = label(row, "view");
            if (!visited.insert(view).second)
                bad("duplicate observation of " + id + " in " + view);
            auto c = cameras.find(view);
            if (c == cameras.end())
                bad("unknown landmark view " + view);
            auto point = vector<2>(row.at("point_px"));
            if (extents.contains(view) &&
                (point[0] < 0 || point[1] < 0 || point[0] > extents.at(view)[0] ||
                 point[1] > extents.at(view)[1]))
                bad("landmark outside view " + view);
            obs.push_back({view, point, c->second ? &*c->second : nullptr});
        }
        bool off = false;
        size_t measured = 0;
        double largest = 0.;
        J folds = J::array();
        for (size_t i = 0; i < obs.size(); ++i) {
            const auto& item = obs[i];
            J fold = {{"view", item.view}, {"observed_px", item.pixel}, {"status", "unobservable"}};
            double rcond = 0.;
            auto p = triangulate(obs, i, rcond);
            if (!item.camera)
                fold["reason"] = "uncalibrated_view";
            else if (!p)
                fold["reason"] = "insufficient_independent_views";
            else {
                auto prediction = item.camera->project(*p);
                double error =
                    std::hypot(prediction[0] - item.pixel[0], prediction[1] - item.pixel[1]);
                if (std::isfinite(error)) {
                    bool pass = error <= tolerance + 1.e-9;
                    off |= !pass;
                    ++measured;
                    largest = std::max(largest, error);
                    fold.update(J{{"status", pass ? "consistent" : "inconsistent"},
                                  {"predicted_px", prediction},
                                  {"error_px", error}});
                } else
                    fold["reason"] = "nonfinite_projection";
            }
            fold["training_rcond"] = rcond;
            folds.push_back(std::move(fold));
        }
        auto status = off                                       ? "inconsistent"
                      : (measured < 3 || measured < obs.size()) ? "unobservable"
                                                                : "consistent";
        results.push_back({{"id", id},
                           {"label", label(landmark, "label")},
                           {"tolerance_px", tolerance},
                           {"status", status},
                           {"max_error_px", measured ? J(largest) : J(nullptr)},
                           {"held_out", folds}});
    }
    return results;
}
} // namespace
J measureReferenceLayerSeparation(const J& primaryCamera, const J& witnessCamera,
                                  const J& evidence) {
    for (const J* camera : {&primaryCamera, &witnessCamera}) {
        if (camera->value("projection", "orthographic") != "orthographic" ||
            camera->value("type", "orthographic") != "orthographic")
            bad("spacing requires two orthographic cameras");
    }
    const Camera primary(primaryCamera), witness(witnessCamera);
    const V3 axis = cross(primary.right, primary.up);
    const V3 witnessAxis = cross(witness.right, witness.up);
    if (std::abs(dot(axis, witnessAxis)) > 0.02)
        bad("spacing witness camera must be perpendicular to the primary view (absolute dot <= "
            "0.02)");
    const double x = dot(axis, witness.right), y = -dot(axis, witness.up);
    const auto owner = vector<2>(evidence.at("owner_point_px"));
    const auto behind = vector<2>(evidence.at("behind_point_px"));
    const double mmPerPx = 1000. / witness.density;
    const double separation =
        ((owner[0] - behind[0]) * x + (owner[1] - behind[1]) * y) / std::hypot(x, y) * mmPerPx;
    const double radius = finite(evidence.at("uncertainty_px"));
    if (radius < 0)
        bad("spacing landmark uncertainty must be nonnegative");
    const double error = 2. * radius * mmPerPx;
    if (!std::isfinite(separation - error) || !std::isfinite(separation + error))
        bad("spacing outside finite measurement range");
    const char* order = separation > error    ? "supports_order"
                        : separation < -error ? "order_conflict"
                                              : "indeterminate";
    return {{"kind", "calibrated_view"},
            {"witness_view", evidence.at("view")},
            {"signed_projected_separation_mm", separation},
            {"uncertainty_mm", error},
            {"order", order}};
}
J auditReferenceLandmarks(const J& views, const J& landmarks) {
    try {
        return audit(views, landmarks);
    } catch (const J::exception& e) {
        bad(e.what());
    }
}
} // namespace forge
