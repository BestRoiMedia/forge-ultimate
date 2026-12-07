#include "forge/SurfaceAudit.hpp"
#include "GLBScene.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <algorithm>
#include <array>
#include <cgltf.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <span>

namespace forge {
namespace {
using J = nlohmann::json;
using XY = std::array<double, 2>;
using Size = std::array<unsigned, 2>;
using Bytes = std::span<const unsigned char>;
constexpr int resolution = 384;
struct Limits {
    double ratio = 12, patch = .006;
    std::vector<double> pitches{4.};
};
struct Face {
    double ratio = 0;
    int node = 0, primitive = 0, triangle = 0;
    const char* texture = nullptr;
};

Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm(Vec3 a) { return std::sqrt(dot(a, a)); }

unsigned big32(const unsigned char* p) {
    return unsigned(p[0]) << 24 | unsigned(p[1]) << 16 | unsigned(p[2]) << 8 | p[3];
}
Size imageHeader(Bytes b) {
    Size s{};
    if (b.size() >= 33 && !std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) &&
        big32(b.data() + 8) == 13 && !std::memcmp(b.data() + 12, "IHDR", 4)) {
        s = {big32(b.data() + 16), big32(b.data() + 20)};
    } else if (b.size() >= 4 && b[0] == 0xff && b[1] == 0xd8) {
        size_t i = 2;
        while (i + 3 < b.size() && b[i++] == 0xff) {
            while (i < b.size() && b[i] == 0xff)
                ++i;
            if (i + 2 >= b.size())
                break;
            unsigned tag = b[i++], n = (unsigned(b[i]) << 8) | b[i + 1];
            if (n < 2 || n > b.size() - i || tag == 0xda || tag == 0xd9)
                break;
            if ((tag >= 0xc0 && tag <= 0xcf) && tag != 0xc4 && tag != 0xc8 && tag != 0xcc &&
                n >= 8) {
                s = {(unsigned(b[i + 5]) << 8) | b[i + 6], (unsigned(b[i + 3]) << 8) | b[i + 4]};
                break;
            }
            i += n;
        }
    }
    if (!s[0] || !s[1])
        throw std::runtime_error("invalid or unsupported texture image; expected PNG or JPEG");
    return s;
}
Size imageSize(const cgltf_image& image, const std::filesystem::path& model) {
    if (auto* view = image.buffer_view) {
        auto* p = cgltf_buffer_view_data(view);
        if (!p)
            throw std::runtime_error("texture buffer has no data");
        return imageHeader({p, view->size});
    }
    if (!image.uri)
        throw std::runtime_error("material texture has no image data");
    std::string uri = image.uri;
    if (uri.starts_with("data:")) {
        auto comma = uri.find(',');
        if (comma == std::string::npos || !uri.substr(0, comma).ends_with(";base64"))
            throw std::runtime_error("invalid image data URI");
        std::string_view body(uri.data() + comma + 1, uri.size() - comma - 1);
        if (body.empty() || body.size() % 4)
            throw std::runtime_error("invalid base64 image length");
        size_t bytes =
            body.size() / 4 * 3 - (body.ends_with("=") ? 1 : 0) - (body.ends_with("==") ? 1 : 0);
        void* decoded = nullptr;
        cgltf_options options{};
        if (cgltf_load_buffer_base64(&options, bytes, body.data(), &decoded) !=
            cgltf_result_success)
            throw std::runtime_error("invalid base64 image");
        std::unique_ptr<void, decltype(&std::free)> keep(decoded, std::free);
        return imageHeader({static_cast<const unsigned char*>(decoded), bytes});
    }
    if (uri.find("://") != std::string::npos)
        throw std::runtime_error("remote texture images are not loaded");
    uri.resize(cgltf_decode_uri(uri.data()));
    std::ifstream in(model.parent_path() / uri, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open material image: " + uri);
    std::vector<unsigned char> bytes(std::istreambuf_iterator<char>(in), {});
    return imageHeader(bytes);
}

// Ratio of the singular values of the surface-meters -> atlas-texels Jacobian.
// lambda_max / |det(J)| avoids cancellation when the smaller singular value is near zero.
double stretch(const std::array<Vec3, 3>& p, const std::array<XY, 3>& u) {
    Vec3 a = sub(p[1], p[0]), b = sub(p[2], p[0]);
    double length = norm(a), area = norm(cross(a, b));
    if (length == 0 || area == 0)
        return 0; // A zero-area spatial triangle covers no pixels.
    double along = dot(a, b) / length, height = area / length;
    double ax = (u[1][0] - u[0][0]) / length, ay = (u[1][1] - u[0][1]) / length;
    double bx = (u[2][0] - u[0][0] - ax * along) / height,
           by = (u[2][1] - u[0][1] - ay * along) / height;
    double a2 = ax * ax + ay * ay, b2 = bx * bx + by * by, ab = ax * bx + ay * by;
    double lambda = .5 * (a2 + b2 + std::hypot(a2 - b2, 2 * ab)), det = std::abs(ax * by - ay * bx);
    if (!det || !std::isfinite(lambda / det))
        return std::numeric_limits<double>::infinity();
    return std::max(1., lambda / det);
}
using Slots = std::vector<std::pair<const char*, const cgltf_texture_view*>>;
Slots slots(const cgltf_material* m) {
    if (!m)
        return {};
    return {{"base_color", &m->pbr_metallic_roughness.base_color_texture},
            {"metallic_roughness", &m->pbr_metallic_roughness.metallic_roughness_texture},
            {"diffuse", &m->pbr_specular_glossiness.diffuse_texture},
            {"specular_glossiness", &m->pbr_specular_glossiness.specular_glossiness_texture},
            {"normal", &m->normal_texture},
            {"occlusion", &m->occlusion_texture},
            {"emissive", &m->emissive_texture}};
}
std::vector<Face> measure(const cgltf_data& data, const detail::SceneNodes& nodes, const Mesh& mesh,
                          const std::string& path, size_t& textured) {
    std::vector<Face> result;
    std::map<const cgltf_image*, Size> sizes;
    size_t vertexOffset = 0;
    for (const auto* node : nodes) {
        if (!node->mesh)
            continue;
        if (node->has_mesh_gpu_instancing)
            throw std::runtime_error("instanced glTF nodes require expansion before surface-audit");
        for (size_t k = 0; k < node->mesh->primitives_count; ++k) {
            const auto& prim = node->mesh->primitives[k];
            auto* pos = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
            size_t count = (prim.indices ? prim.indices->count : pos->count) / 3,
                   start = result.size();
            result.resize(start + count);
            for (size_t j = 0; j < count; ++j) {
                auto& f = result[start + j];
                f.node = int(node - data.nodes);
                f.primitive = int(k);
                f.triangle = int(j);
            }
            bool any = false;
            for (auto [name, slot] : slots(prim.material)) {
                if (!slot->texture)
                    continue;
                any = true;
                auto* image = slot->texture->image;
                if (!image)
                    throw std::runtime_error("texture has no supported PNG or JPEG image");
                if (!sizes.contains(image))
                    sizes[image] = imageSize(*image, path);
                auto dim = sizes.at(image);
                const auto& t = slot->transform;
                int set = slot->has_transform && t.has_texcoord ? t.texcoord : slot->texcoord;
                auto* uv = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, set);
                if (!uv || uv->type != cgltf_type_vec2 || uv->count != pos->count)
                    throw std::runtime_error("material references missing or invalid TEXCOORD_" +
                                             std::to_string(set));
                std::vector<float> raw(uv->count * 2);
                if (cgltf_accessor_unpack_floats(uv, raw.data(), raw.size()) != raw.size())
                    throw std::runtime_error("unable to read material texcoords");
                std::vector<XY> tex(uv->count);
                double ca = std::cos(t.rotation), sa = std::sin(t.rotation);
                for (size_t i = 0; i < tex.size(); ++i) {
                    double x = raw[2 * i], y = raw[2 * i + 1];
                    if (slot->has_transform) {
                        x *= t.scale[0];
                        y *= t.scale[1];
                        double rotated = ca * x - sa * y;
                        y = sa * x + ca * y + t.offset[1];
                        x = rotated + t.offset[0];
                    }
                    tex[i] = {x * dim[0], y * dim[1]};
                    if (!std::isfinite(tex[i][0]) || !std::isfinite(tex[i][1]))
                        throw std::runtime_error("non-finite material texcoords");
                }
                for (size_t j = 0; j < count; ++j) {
                    std::array<Vec3, 3> p;
                    std::array<XY, 3> u;
                    for (size_t n = 0; n < 3; ++n) {
                        auto id = mesh.triangles.at(3 * (start + j) + n);
                        p[n] = mesh.positions.at(id);
                        u[n] = tex.at(id - vertexOffset);
                    }
                    auto ratio = stretch(p, u);
                    auto& f = result[start + j];
                    if (!f.texture || ratio > f.ratio) {
                        f.ratio = ratio;
                        f.texture = name;
                    }
                }
            }
            if (any)
                textured += count;
            vertexOffset += pos->count;
        }
    }
    return result;
}

struct Screen {
    double x, y, z;
};
struct Patch {
    size_t pixels{};
    int left = resolution, top = resolution, right = 0, bottom = 0, first = -1;
};
double edge(Screen a, Screen b, double x, double y) {
    return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
}
void raster(const Mesh& mesh, const std::vector<Screen>& points, std::vector<int>& id) {
    std::vector<double> depth(id.size(), -std::numeric_limits<double>::infinity());
    for (size_t t = 0; t < mesh.triangles.size() / 3; t++) {
        Screen a = points[mesh.triangles[t * 3]], b = points[mesh.triangles[t * 3 + 1]],
               c = points[mesh.triangles[t * 3 + 2]];
        double area = edge(a, b, c.x, c.y);
        if (std::abs(area) < 1e-12)
            continue;
        int left = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
        int right = std::min(resolution - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
        int top = std::max(0, int(std::floor(std::min({a.y, b.y, c.y}))));
        int bottom = std::min(resolution - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
        for (int y = top; y <= bottom; ++y)
            for (int x = left; x <= right; ++x) {
                double u = edge(b, c, x + .5, y + .5) / area, v = edge(c, a, x + .5, y + .5) / area,
                       w = 1 - u - v;
                if (std::min({u, v, w}) < 0)
                    continue;
                size_t i = y * resolution + x;
                double z = u * a.z + v * b.z + w * c.z;
                if (z > depth[i]) {
                    depth[i] = z;
                    id[i] = int(t);
                }
            }
    }
}
std::vector<Patch> largestPatches(std::vector<uint8_t>& bad) {
    std::vector<int> stack;
    std::vector<Patch> largest;
    for (size_t i = 0; i < bad.size(); ++i) {
        if (!bad[i])
            continue;
        Patch p;
        p.first = int(i);
        stack.push_back(int(i));
        bad[i] = 0;
        while (!stack.empty()) {
            int cell = stack.back();
            stack.pop_back();
            int x = cell % resolution, y = cell / resolution;
            p.pixels++;
            p.left = std::min(p.left, x);
            p.right = std::max(p.right, x);
            p.top = std::min(p.top, y);
            p.bottom = std::max(p.bottom, y);
            for (int yy = std::max(0, y - 1); yy <= std::min(resolution - 1, y + 1); ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(resolution - 1, x + 1); ++xx) {
                    int neighbor = yy * resolution + xx;
                    if (bad[neighbor]) {
                        bad[neighbor] = 0;
                        stack.push_back(neighbor);
                    }
                }
        }
        largest.push_back(p);
        std::stable_sort(largest.begin(), largest.end(),
                         [](const Patch& a, const Patch& b) { return a.pixels > b.pixels; });
        if (largest.size() > 4)
            largest.pop_back();
    }
    return largest;
}
J view(const Mesh& mesh, const std::vector<Face>& faces, Limits limits, double yaw, double pitch) {
    double rad = std::numbers::pi / 180., sy = std::sin(yaw * rad), cy = std::cos(yaw * rad);
    Vec3 right{cy, 0, -sy},
        eye{sy * std::cos(pitch * rad), std::sin(pitch * rad), cy * std::cos(pitch * rad)};
    Vec3 up = cross(eye, right);
    std::vector<Screen> points;
    points.reserve(mesh.positions.size());
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
    for (auto p : mesh.positions) {
        double x = dot(right, p), y = dot(up, p);
        x0 = std::min(x0, x);
        x1 = std::max(x1, x);
        y0 = std::min(y0, y);
        y1 = std::max(y1, y);
        points.push_back({x, y, dot(eye, p)});
    }
    double scale = (resolution - 4) / std::max({x1 - x0, y1 - y0, 1e-20});
    for (auto& s : points) {
        s.x = (s.x - (x0 + x1) * .5) * scale + resolution * .5;
        s.y = ((y0 + y1) * .5 - s.y) * scale + resolution * .5;
    }
    std::vector<int> id(resolution * resolution, -1);
    raster(mesh, points, id);
    std::vector<uint8_t> bad(id.size());
    int visible = 0, badCount = 0;
    for (size_t i = 0; i < id.size(); ++i) {
        if (id[i] < 0 || !faces[id[i]].texture)
            continue;
        ++visible;
        if (faces[id[i]].ratio >= limits.ratio) {
            bad[i] = 1;
            ++badCount;
        }
    }
    auto patches = largestPatches(bad);
    Patch worst = patches.empty() ? Patch{} : patches.front();
    double fraction = visible ? double(worst.pixels) / visible : 0;
    J result = {{"yaw_deg", yaw},
                {"pitch_deg", pitch},
                {"visible_textured_pixels", visible},
                {"high_stretch_pixels", badCount},
                {"largest_patch_pixels", worst.pixels},
                {"largest_patch_fraction", fraction}};
    result["hotspots"] = J::array();
    for (const auto& patch : patches) {
        int pos = patch.first, t = id[pos], x = pos % resolution, y = pos / resolution;
        auto ia = mesh.triangles[t * 3], ib = mesh.triangles[t * 3 + 1],
             ic = mesh.triangles[t * 3 + 2];
        auto a = points[ia], b = points[ib], c = points[ic];
        double total = edge(a, b, c.x, c.y), u = edge(b, c, x + .5, y + .5) / total,
               v = edge(c, a, x + .5, y + .5) / total, w = 1 - u - v;
        auto A = mesh.positions[ia], B = mesh.positions[ib], C = mesh.positions[ic];
        const auto& f = faces[t];
        result["hotspots"].push_back(
            {{"pixels", patch.pixels},
             {"fraction", double(patch.pixels) / visible},
             {"screen_bounds_px", {patch.left, patch.top, patch.right, patch.bottom}},
             {"sample_px", {x, y}},
             {"world_m",
              {u * A.x + v * B.x + w * C.x, u * A.y + v * B.y + w * C.y,
               u * A.z + v * B.z + w * C.z}},
             {"node", f.node},
             {"primitive", f.primitive},
             {"triangle", f.triangle},
             {"texture", f.texture}});
    }
    return result;
}

J auditUV(const std::string& path, Limits limits) {
    auto doc = detail::readSceneDocument(path);
    auto nodes = detail::activeSceneNodes(*doc);
    Mesh mesh = detail::restSceneMesh(nodes);
    for (auto p : mesh.positions)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::runtime_error("non-finite scene geometry");
    size_t textured = 0;
    auto faces = measure(*doc, nodes, mesh, path, textured);
    J result = {{"triangles", faces.size()},          {"textured_triangles", textured},
                {"raster_size", resolution},          {"stretch_ratio", limits.ratio},
                {"max_patch_fraction", limits.patch}, {"views", J::array()}};
    if (textured == 0) {
        result.update(J{{"ok", false}, {"verdict", "no_textured_surface"}});
        return result;
    }
    std::vector<std::pair<int, double>> cameras;
    for (double pitch : limits.pitches)
        for (int yaw :
             {0, 25, 50, 75, 90, 115, 140, 155, 180, -155, -140, -115, -90, -75, -50, -25})
            cameras.emplace_back(yaw, pitch);
    size_t covered = 0;
    double worst = -1;
    for (auto [yaw, pitch] : cameras) {
        J report = view(mesh, faces, limits, yaw, pitch);
        covered += report["visible_textured_pixels"].get<int>();
        double fraction = report["largest_patch_fraction"].get<double>();
        if (fraction > worst) {
            worst = fraction;
            result["worst_view"] = report;
        }
        result["views"].push_back(std::move(report));
    }
    bool pass = covered > 0 && worst <= limits.patch;
    result["ok"] = pass;
    result["verdict"] =
        covered == 0 ? "no_visible_textured_surface" : (pass ? "pass" : "visible_uv_stretch");
    return result;
}
} // namespace

J auditSurface(const std::string& assetPath, const std::string& contractPath) {
    Limits limits;
    if (!contractPath.empty()) {
        std::ifstream file(contractPath);
        if (!file)
            throw std::runtime_error("cannot read surface contract: " + contractPath);
        J spec = J::parse(file);
        if (!spec.is_object() || spec.value("version", 0) != 1 ||
            (!spec.contains("uv") && !spec.contains("geometry")))
            throw std::invalid_argument(
                "surface contract requires version 1 and a uv or geometry object");
        if (spec.contains("uv")) {
            const auto& uv = spec.at("uv");
            if (!uv.is_object())
                throw std::invalid_argument("surface contract uv must be an object");
            for (const auto& [key, value] : uv.items())
                if (key != "stretch_ratio" && key != "max_patch_fraction" && key != "pitches_deg")
                    throw std::invalid_argument("unknown UV limit: " + key);
            limits.pitches = uv.value("pitches_deg", limits.pitches);
            if (limits.pitches.empty() || limits.pitches.size() > 12 ||
                std::any_of(limits.pitches.begin(), limits.pitches.end(), [](double pitch) {
                    return !std::isfinite(pitch) || pitch < -90 || pitch > 90;
                }))
                throw std::invalid_argument(
                    "pitches_deg requires 1 to 12 finite elevations in [-90,90]");
            limits.ratio = uv.value("stretch_ratio", limits.ratio);
            limits.patch = uv.value("max_patch_fraction", limits.patch);
            if (!(limits.ratio > 1 && std::isfinite(limits.ratio) && limits.patch >= 0 &&
                  limits.patch <= 1))
                throw std::invalid_argument(
                    "UV limits require finite stretch_ratio > 1 and max_patch_fraction in [0,1]");
        }
    }
    auto uv = auditUV(assetPath, limits);
    bool ok = uv.at("ok").get<bool>();
    J report = {{"schema", "forge.surface-audit/1"}, {"uv", std::move(uv)}};
    if (!contractPath.empty()) {
        auto geometry = auditSurfaceGeometry(assetPath, contractPath);
        ok = ok && geometry.at("ok").get<bool>();
        report["geometry"] = std::move(geometry);
    }
    report["ok"] = ok;
    report["verdict"] = ok ? "pass" : "fail";
    return report;
}
} // namespace forge
