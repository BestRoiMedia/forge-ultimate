#include "forge/ReferenceReview.hpp"
#include "PngWrite.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

namespace forge {
namespace {
using J = nlohmann::json;
constexpr uint32_t kNone = 0xffffffffu;
constexpr double kPi = 3.14159265358979323846;

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 normalized(Vec3 a) {
    const double n = length(a);
    return n > 1e-20 ? a * (1.0 / n) : Vec3{0, 0, 1};
}
double srgbToLinear(double v) { return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4); }
double linearToSrgb(double v) {
    v = std::clamp(v, 0.0, 1.0);
    return v <= .0031308 ? v * 12.92 : 1.055 * std::pow(v, 1 / 2.4) - .055;
}
double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

struct Basis {
    Vec3 right, up, toward;
};
Basis basisOf(const ReviewCamera& camera) {
    Basis b;
    b.toward = normalized(camera.towardCamera);
    b.right = normalized(cross(camera.up, b.toward));
    b.up = cross(b.toward, b.right);
    return b;
}

void writePNG(const std::string& path, int width, int height, int channels, const std::vector<uint8_t>& samples) {
    const auto bytes = detail::png(size_t(width), size_t(height), channels, 8, samples);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + path);
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

// ---------------------------------------------------------------- images

std::vector<float> blurred(const std::vector<float>& in, int w, int h, double sigma) {
    if (sigma <= 0) return in;
    const int radius = std::max(1, int(std::ceil(sigma * 2.5)));
    std::vector<float> kernel(size_t(radius * 2 + 1));
    float sum = 0;
    for (int i = -radius; i <= radius; ++i) sum += kernel[size_t(i + radius)] = float(std::exp(-.5 * i * i / (sigma * sigma)));
    for (float& k : kernel) k /= sum;
    std::vector<float> mid(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * in[size_t(y) * w + std::clamp(x + i, 0, w - 1)];
            mid[size_t(y) * w + x] = v;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0;
            for (int i = -radius; i <= radius; ++i) v += kernel[size_t(i + radius)] * mid[size_t(std::clamp(y + i, 0, h - 1)) * w + x];
            out[size_t(y) * w + x] = v;
        }
    return out;
}

struct Gradient {
    std::vector<float> gx, gy, magnitude;
};
Gradient gradientOf(const std::vector<float>& image, int w, int h) {
    Gradient g;
    g.gx.assign(image.size(), 0);
    g.gy.assign(image.size(), 0);
    g.magnitude.assign(image.size(), 0);
    for (int y = 1; y + 1 < h; ++y)
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = size_t(y) * w + x;
            g.gx[i] = .5f * (image[i + 1] - image[i - 1]);
            g.gy[i] = .5f * (image[i + size_t(w)] - image[i - size_t(w)]);
            g.magnitude[i] = std::hypot(g.gx[i], g.gy[i]);
        }
    return g;
}

// Edges are judged by contrast relative to how bright the spot is, so a fold in dark cloth
// counts the same as a fold in pale cloth.
Gradient contrastOf(const std::vector<float>& lightness, int w, int h, double sigma) {
    const auto smooth = blurred(lightness, w, h, sigma);
    Gradient g = gradientOf(smooth, w, h);
    for (size_t i = 0; i < smooth.size(); ++i) {
        const float scale = 1.f / (smooth[i] + .1f);
        g.gx[i] *= scale, g.gy[i] *= scale, g.magnitude[i] *= scale;
    }
    return g;
}

// Thin edges: a pixel is on when its gradient is above the threshold and is the largest along
// its own direction. `angle` is the gradient direction folded into 0..pi.
struct Edges {
    std::vector<uint8_t> on;
    std::vector<float> angle;
};
Edges thinEdges(const Gradient& g, int w, int h, double threshold) {
    Edges e;
    e.on.assign(g.magnitude.size(), 0);
    e.angle.assign(g.magnitude.size(), 0);
    for (int y = 1; y + 1 < h; ++y)
        for (int x = 1; x + 1 < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const float m = g.magnitude[i];
            if (m < threshold) continue;
            const double nx = g.gx[i] / m, ny = g.gy[i] / m;
            const int dx = int(std::lround(nx)), dy = int(std::lround(ny));
            if (!dx && !dy) continue;
            const size_t a = size_t(y + dy) * w + (x + dx), b = size_t(y - dy) * w + (x - dx);
            if (m < g.magnitude[a] || m <= g.magnitude[b]) continue;
            double angle = std::atan2(double(g.gy[i]), double(g.gx[i]));
            if (angle < 0) angle += kPi;
            if (angle >= kPi) angle -= kPi;
            e.on[i] = 1;
            e.angle[i] = float(angle);
        }
    return e;
}

std::vector<float> lightnessOf(const uint8_t* pixels, int stride, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* p = pixels + i * size_t(stride);
        // a one-channel (grey) image is its own lightness; reading three bytes there would mix in the next pixels
        out[i] = stride < 3 ? float(p[0] / 255.0) : float((.2126 * p[0] + .7152 * p[1] + .0722 * p[2]) / 255.0);
    }
    return out;
}

// Distance in pixels to the nearest pixel where `inside` is zero (two-pass chamfer).
std::vector<float> distanceToOutside(const std::vector<uint8_t>& inside, int w, int h) {
    const float big = 1e9f, d1 = 1.f, d2 = 1.41421356f;
    std::vector<float> d(inside.size());
    for (size_t i = 0; i < inside.size(); ++i) d[i] = inside[i] ? big : 0;
    auto at = [&](int x, int y) -> float { return x < 0 || y < 0 || x >= w || y >= h ? 0.f : d[size_t(y) * w + x]; };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float& v = d[size_t(y) * w + x];
            v = std::min({v, at(x - 1, y) + d1, at(x, y - 1) + d1, at(x - 1, y - 1) + d2, at(x + 1, y - 1) + d2});
        }
    for (int y = h - 1; y >= 0; --y)
        for (int x = w - 1; x >= 0; --x) {
            float& v = d[size_t(y) * w + x];
            v = std::min({v, at(x + 1, y) + d1, at(x, y + 1) + d1, at(x + 1, y + 1) + d2, at(x - 1, y + 1) + d2});
        }
    return d;
}

bool nearEdge(const Edges& edges, int w, int h, int x, int y, float angle, int tolerance) {
    const double limit = kPi / 6;
    for (int dy = -tolerance; dy <= tolerance; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (int dx = -tolerance; dx <= tolerance; ++dx) {
            const int xx = x + dx;
            if (xx < 0 || xx >= w || dx * dx + dy * dy > tolerance * tolerance) continue;
            const size_t i = size_t(yy) * w + xx;
            if (!edges.on[i]) continue;
            double diff = std::fabs(double(edges.angle[i]) - angle);
            if (diff > kPi / 2) diff = kPi - diff;
            if (diff <= limit) return true;
        }
    }
    return false;
}

double share(size_t part, size_t whole) { return whole ? round3(double(part) / double(whole)) : 0.0; }
double lift(double observed, double chance) {
    return chance >= .999 ? 0.0 : round3(std::clamp((observed - chance) / (1.0 - chance), 0.0, 1.0));
}
} // namespace

nlohmann::json EdgeTally::json() const {
    const double s = drawn ? double(sculpted) / double(drawn) : 0, c = drawn ? chanceSculpted / double(drawn) : 0;
    const double p = drawn ? double(sculpted + paintedOnly) / double(drawn) : 0;
    const double cp = drawn ? chancePainted / double(drawn) : 0;
    return {{"drawn_edge_px", drawn},
            {"sculpted", share(sculpted, drawn)},
            {"painted_only", share(paintedOnly, drawn)},
            {"missing", share(missing, drawn)},
            {"chance_sculpted", round3(c)},
            {"sculpted_score", lift(s, c)},
            {"present_score", lift(p, cp)},
            {"shading_edges", {{"drawn_edge_px", drawnForm}, {"sculpted", share(formSculpted, drawnForm)},
                               {"painted_only", share(formPaintedOnly, drawnForm)}}}};
}

// ---------------------------------------------------------------- scene

ReviewScene reviewSceneFromMesh(const Mesh& mesh, const std::string& name) {
    ReviewScene scene;
    scene.positions = mesh.positions;
    scene.triangles = mesh.triangles;
    scene.normals.assign(mesh.positions.size(), Vec3{});
    for (size_t t = 0; t + 2 < mesh.triangles.size(); t += 3) {
        const uint32_t a = mesh.triangles[t], b = mesh.triangles[t + 1], c = mesh.triangles[t + 2];
        const Vec3 n = cross(mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[a]);
        for (uint32_t v : {a, b, c}) scene.normals[v] = scene.normals[v] + n;
    }
    for (Vec3& n : scene.normals) n = normalized(n);
    scene.uv0.assign(mesh.positions.size(), {0, 0});
    scene.triangleMesh.assign(mesh.triangles.size() / 3, 0);
    scene.triangleMaterial.assign(mesh.triangles.size() / 3, -1);
    scene.meshNames = {name};
    return scene;
}

namespace {
struct NormalGap {
    size_t firstIndex, endIndex, firstVertex, endVertex;
};

// Sets the nodes an animation moves to where they are at `time`.
void applyAnimation(const cgltf_animation& clip, double time) {
    for (cgltf_size c = 0; c < clip.channels_count; ++c) {
        const cgltf_animation_channel& channel = clip.channels[c];
        cgltf_node* node = channel.target_node;
        const cgltf_animation_sampler* sampler = channel.sampler;
        if (!node || !sampler || !sampler->input->count) continue;
        const size_t count = sampler->input->count;
        size_t after = 0;
        cgltf_float t0 = 0, t1 = 0;
        while (after < count) {
            cgltf_accessor_read_float(sampler->input, after, &t1, 1);
            if (double(t1) >= time) break;
            t0 = t1;
            ++after;
        }
        const size_t before = after == 0 ? 0 : after - 1;
        if (after >= count) after = count - 1;
        const double blend = after == before || sampler->interpolation == cgltf_interpolation_type_step || t1 <= t0
                                 ? 0.0
                                 : std::clamp((time - double(t0)) / (double(t1) - double(t0)), 0.0, 1.0);
        // Cubic samplers store in-tangent, value, out-tangent; the value is read and blended straight.
        const size_t step = sampler->interpolation == cgltf_interpolation_type_cubic_spline ? 3 : 1, offset = step == 3 ? 1 : 0;
        cgltf_float a[4] = {0, 0, 0, 1}, b[4] = {0, 0, 0, 1};
        const int width = channel.target_path == cgltf_animation_path_type_rotation ? 4 : 3;
        if (channel.target_path != cgltf_animation_path_type_rotation && channel.target_path != cgltf_animation_path_type_translation &&
            channel.target_path != cgltf_animation_path_type_scale)
            continue;
        cgltf_accessor_read_float(sampler->output, before * step + offset, a, size_t(width));
        cgltf_accessor_read_float(sampler->output, after * step + offset, b, size_t(width));
        cgltf_float out[4];
        if (width == 4) {
            double na = 0, nb = 0;
            for (int k = 0; k < 4; ++k) na += double(a[k]) * a[k], nb += double(b[k]) * b[k];
            na = std::sqrt(std::max(na, 1e-20)), nb = std::sqrt(std::max(nb, 1e-20));
            double qa[4], qb[4];
            for (int k = 0; k < 4; ++k) qa[k] = a[k] / na, qb[k] = b[k] / nb;
            double along = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
            if (along < 0) {
                along = -along;
                for (int k = 0; k < 4; ++k) qb[k] = -qb[k];
            }
            double wa = 1 - blend, wb = blend;
            if (along < 0.9995) {
                const double theta = std::acos(std::clamp(along, -1.0, 1.0));
                const double invSin = 1.0 / std::sin(theta);
                wa = std::sin((1 - blend) * theta) * invSin;
                wb = std::sin(blend * theta) * invSin;
            }
            double norm = 0;
            for (int k = 0; k < 4; ++k) {
                out[k] = cgltf_float(qa[k] * wa + qb[k] * wb);
                norm += double(out[k]) * out[k];
            }
            norm = std::sqrt(std::max(norm, 1e-20));
            for (int k = 0; k < 4; ++k) out[k] = cgltf_float(out[k] / norm);
        } else
            for (int k = 0; k < 3; ++k) out[k] = cgltf_float(a[k] * (1 - blend) + b[k] * blend);
        if (node->has_matrix) continue; // a node placed by a matrix is not animated here
        if (channel.target_path == cgltf_animation_path_type_rotation) {
            std::copy_n(out, 4, node->rotation);
            node->has_rotation = 1;
        } else if (channel.target_path == cgltf_animation_path_type_translation) {
            std::copy_n(out, 3, node->translation);
            node->has_translation = 1;
        } else {
            std::copy_n(out, 3, node->scale);
            node->has_scale = 1;
        }
    }
}

// World positions and normals of every triangle-list primitive, in the loader's vertex order,
// with skinning applied for the nodes' current placement.
void collectShape(const cgltf_scene* root, const std::vector<uint32_t>& triangles, const std::vector<NormalGap>& gaps,
                  std::vector<Vec3>& positions, std::vector<Vec3>& normals) {
    positions.clear();
    normals.clear();
    auto visit = [&](auto&& self, const cgltf_node* node) -> void {
        if (node->mesh) {
            cgltf_float m[16];
            cgltf_node_transform_world(node, m);
            std::vector<std::array<cgltf_float, 16>> joints;
            if (node->skin && node->skin->inverse_bind_matrices) {
                joints.resize(node->skin->joints_count);
                for (cgltf_size j = 0; j < node->skin->joints_count; ++j) {
                    cgltf_float jointWorld[16], bind[16];
                    cgltf_node_transform_world(node->skin->joints[j], jointWorld);
                    cgltf_accessor_read_float(node->skin->inverse_bind_matrices, j, bind, 16);
                    for (int c = 0; c < 4; ++c)
                        for (int r = 0; r < 4; ++r) {
                            cgltf_float sum = 0;
                            for (int k = 0; k < 4; ++k) sum += jointWorld[k * 4 + r] * bind[c * 4 + k];
                            joints[j][size_t(c * 4 + r)] = sum;
                        }
                }
            }
            for (cgltf_size p = 0; p < node->mesh->primitives_count; ++p) {
                const cgltf_primitive& prim = node->mesh->primitives[p];
                if (prim.type != cgltf_primitive_type_triangles) continue;
                const cgltf_accessor *position = nullptr, *normal = nullptr, *jointIndex = nullptr, *jointWeight = nullptr;
                for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
                    const auto& attribute = prim.attributes[a];
                    if (attribute.type == cgltf_attribute_type_position) position = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_normal) normal = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_joints && attribute.index == 0) jointIndex = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_weights && attribute.index == 0) jointWeight = attribute.data;
                }
                if (!position) continue;
                const bool skinned = !joints.empty() && jointIndex && jointWeight;
                for (size_t v = 0; v < position->count; ++v) {
                    cgltf_float f[4] = {0, 0, 0, 1};
                    cgltf_accessor_read_float(position, v, f, 3);
                    cgltf_float blended[16];
                    const cgltf_float* use = m;
                    if (skinned) {
                        cgltf_uint index[4] = {0, 0, 0, 0};
                        cgltf_float weight[4] = {0, 0, 0, 0};
                        cgltf_accessor_read_uint(jointIndex, v, index, 4);
                        cgltf_accessor_read_float(jointWeight, v, weight, 4);
                        const cgltf_float total = weight[0] + weight[1] + weight[2] + weight[3];
                        if (total > 1e-6f) {
                            std::fill_n(blended, 16, cgltf_float(0));
                            for (int k = 0; k < 4; ++k)
                                if (weight[k] > 0 && index[k] < joints.size())
                                    for (size_t e = 0; e < 16; ++e) blended[e] += joints[index[k]][e] * weight[k] / total;
                            use = blended;
                        }
                    }
                    positions.push_back({use[0] * f[0] + use[4] * f[1] + use[8] * f[2] + use[12], use[1] * f[0] + use[5] * f[1] + use[9] * f[2] + use[13],
                                         use[2] * f[0] + use[6] * f[1] + use[10] * f[2] + use[14]});
                    Vec3 n{};
                    if (normal) {
                        cgltf_accessor_read_float(normal, v, f, 3);
                        const Vec3 c0{use[0], use[1], use[2]}, c1{use[4], use[5], use[6]}, c2{use[8], use[9], use[10]};
                        const Vec3 n0 = cross(c1, c2), n1 = cross(c2, c0), n2 = cross(c0, c1);
                        const double det = dot(c0, n0);
                        if (std::fabs(det) > 1e-18) {
                            const double s = det < 0 ? -1.0 : 1.0;
                            n = normalized((n0 * f[0] + n1 * f[1] + n2 * f[2]) * s);
                        } else {
                            n = normalized(c0 * f[0] + c1 * f[1] + c2 * f[2]);
                        }
                    }
                    normals.push_back(n);
                }
            }
        }
        for (cgltf_size c = 0; c < node->children_count; ++c) self(self, node->children[c]);
    };
    for (cgltf_size n = 0; n < root->nodes_count; ++n) visit(visit, root->nodes[n]);
    for (const NormalGap& gap : gaps) {
        for (size_t v = gap.firstVertex; v < gap.endVertex; ++v) normals[v] = {0, 0, 0};
        for (size_t t = gap.firstIndex; t + 2 < gap.endIndex; t += 3) {
            const uint32_t a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
            const Vec3 n = cross(positions[b] - positions[a], positions[c] - positions[a]);
            for (uint32_t v : {a, b, c}) normals[v] = normals[v] + n;
        }
        for (size_t v = gap.firstVertex; v < gap.endVertex; ++v) normals[v] = normalized(normals[v]);
    }
}
} // namespace

ReviewPoses loadReviewPoses(const std::string& path, int animation, const std::vector<double>& times, bool surfaceLighting) {
    cgltf_options options{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success)
        throw std::invalid_argument("Cannot read model " + path);
    struct Guard {
        cgltf_data* d;
        ~Guard() { cgltf_free(d); }
    } guard{data};
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success)
        throw std::invalid_argument("Cannot load the buffers of " + path);
    ReviewScene scene;
    std::map<const cgltf_image*, int> textureOf;
    std::map<const cgltf_material*, int> materialOf;
    const std::filesystem::path folder = std::filesystem::path(path).parent_path();
    auto textureIndex = [&](const cgltf_image* image) -> int {
        if (!image) return -1;
        if (auto found = textureOf.find(image); found != textureOf.end()) return found->second;
        ReviewImage decoded;
        bool ok = false;
        if (image->buffer_view && image->buffer_view->buffer->data) {
            const auto* bytes = static_cast<const uint8_t*>(image->buffer_view->buffer->data) + image->buffer_view->offset;
            ok = decodeReviewImage(bytes, image->buffer_view->size, decoded);
        } else if (image->uri && std::string(image->uri).rfind("data:", 0) != 0) {
            try {
                decoded = loadReviewImage((folder / image->uri).string());
                ok = true;
            } catch (const std::exception&) {
            }
        }
        int index = -1;
        if (ok) {
            index = int(scene.textures.size());
            scene.textures.push_back({decoded.width, decoded.height, std::move(decoded.rgba)});
        }
        return textureOf[image] = index;
    };
    auto materialIndex = [&](const cgltf_material* material) -> int {
        if (!material) return -1;
        if (auto found = materialOf.find(material); found != materialOf.end()) return found->second;
        ReviewMaterial out;
        out.name = material->name ? material->name : "";
        if (material->has_pbr_metallic_roughness) {
            const auto& pbr = material->pbr_metallic_roughness;
            for (int c = 0; c < 4; ++c) out.factor[size_t(c)] = pbr.base_color_factor[c];
            if (pbr.base_color_texture.texture) {
                out.texture = textureIndex(pbr.base_color_texture.texture->image);
                out.texcoord = pbr.base_color_texture.texcoord;
            }
        }
        if (material->normal_texture.texture) out.normalTexture = textureIndex(material->normal_texture.texture->image);
        if (surfaceLighting) {
            auto binding = [&](const cgltf_texture_view& view) {
                ReviewSurfaceMap map;
                if (!view.texture) return map;
                map.image = textureIndex(view.texture->image);
                if (map.image < 0) throw std::invalid_argument("Cannot decode a material lighting texture");
                map.uv = view.texcoord;
                if (view.has_transform) {
                    map.offset = {view.transform.offset[0], view.transform.offset[1]};
                    map.scale = {view.transform.scale[0], view.transform.scale[1]};
                    map.rotation = view.transform.rotation;
                    if (view.transform.has_texcoord) map.uv = view.transform.texcoord;
                }
                if (map.uv < 0 || map.uv > 1) throw std::invalid_argument("Material review supports TEXCOORD_0 and TEXCOORD_1");
                if (const auto* sampler = view.texture->sampler) {
                    map.wrapS = sampler->wrap_s;
                    map.wrapT = sampler->wrap_t;
                    map.nearest = sampler->mag_filter == cgltf_filter_type_nearest;
                }
                return map;
            };
            auto& physical = out.lighting;
            if (material->has_pbr_metallic_roughness) {
                const auto& pbr = material->pbr_metallic_roughness;
                physical.roughness = pbr.roughness_factor;
                physical.metalness = pbr.metallic_factor;
                physical.roughMetal = binding(pbr.metallic_roughness_texture);
            }
            if (material->has_ior) physical.ior = material->ior.ior;
            if (material->has_specular) {
                const auto& spec = material->specular;
                physical.specular = spec.specular_factor;
                std::copy_n(spec.specular_color_factor, 3, physical.specularColor.begin());
                physical.specularStrength = binding(spec.specular_texture);
                physical.specularTint = binding(spec.specular_color_texture);
            }
        }
        scene.materials.push_back(out);
        return materialOf[material] = int(scene.materials.size()) - 1;
    };
    bool anyColor = false;
    size_t vertexTotal = 0;
    std::vector<NormalGap> gaps;
    std::vector<std::array<float, 3>> colors;
    auto visit = [&](auto&& self, const cgltf_node* node) -> void {
        if (node->mesh) {
            const uint16_t meshIndex = uint16_t(scene.meshNames.size());
            scene.meshNames.push_back(node->name ? node->name : node->mesh->name ? node->mesh->name : "mesh");
            for (cgltf_size p = 0; p < node->mesh->primitives_count; ++p) {
                const cgltf_primitive& prim = node->mesh->primitives[p];
                if (prim.type != cgltf_primitive_type_triangles) continue;
                const cgltf_accessor *position = nullptr, *normal = nullptr, *uv0 = nullptr, *uv1 = nullptr, *color = nullptr, *tangent = nullptr;
                for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
                    const auto& attribute = prim.attributes[a];
                    if (attribute.type == cgltf_attribute_type_position) position = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_normal) normal = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_texcoord && attribute.index == 0) uv0 = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_texcoord && attribute.index == 1) uv1 = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_color && attribute.index == 0) color = attribute.data;
                    else if (attribute.type == cgltf_attribute_type_tangent) tangent = attribute.data;
                }
                if (!position) continue;
                const uint32_t base = uint32_t(vertexTotal);
                const size_t count = position->count;
                for (size_t v = 0; v < count; ++v) {
                    std::array<float, 2> t0{0, 0}, t1{0, 0};
                    if (uv0) cgltf_accessor_read_float(uv0, v, t0.data(), 2);
                    if (uv1) cgltf_accessor_read_float(uv1, v, t1.data(), 2);
                    scene.uv0.push_back(t0);
                    scene.uv1.push_back(t1);
                    std::array<float, 3> c{1, 1, 1};
                    if (color) {
                        cgltf_float rgba[4] = {1, 1, 1, 1};
                        cgltf_accessor_read_float(color, v, rgba, color->type == cgltf_type_vec4 ? 4 : 3);
                        c = {rgba[0], rgba[1], rgba[2]};
                        anyColor = true;
                    }
                    colors.push_back(c);
                    std::array<float, 4> tangentValue{0, 0, 0, 0};
                    if (tangent) cgltf_accessor_read_float(tangent, v, tangentValue.data(), 4);
                    scene.tangents.push_back(tangentValue);
                }
                const int material = materialIndex(prim.material);
                const size_t indexCount = prim.indices ? prim.indices->count : count;
                const size_t firstTriangle = scene.triangles.size();
                for (size_t i = 0; i + 2 < indexCount; i += 3) {
                    for (size_t k = 0; k < 3; ++k)
                        scene.triangles.push_back(base + uint32_t(prim.indices ? cgltf_accessor_read_index(prim.indices, i + k) : i + k));
                    scene.triangleMesh.push_back(meshIndex);
                    scene.triangleMaterial.push_back(material);
                }
                if (!normal) gaps.push_back({firstTriangle, scene.triangles.size(), size_t(base), size_t(base) + count});
                vertexTotal += count;
            }
        }
        for (cgltf_size c = 0; c < node->children_count; ++c) self(self, node->children[c]);
    };
    const cgltf_scene* root = data->scene ? data->scene : data->scenes_count ? &data->scenes[0] : nullptr;
    if (!root) throw std::invalid_argument(path + " has no scene");
    for (cgltf_size n = 0; n < root->nodes_count; ++n) visit(visit, root->nodes[n]);
    if (scene.triangles.empty()) throw std::invalid_argument(path + " has no triangles in its default scene");
    if (anyColor) scene.colors = std::move(colors);
    ReviewPoses poses;
    collectShape(root, scene.triangles, gaps, scene.positions, scene.normals);
    if (animation >= 0) {
        if (size_t(animation) >= data->animations_count) throw std::invalid_argument(path + " has no animation number " + std::to_string(animation));
        const cgltf_animation& clip = data->animations[animation];
        poses.name = clip.name ? clip.name : "";
        for (cgltf_size c = 0; c < clip.channels_count; ++c)
            if (clip.channels[c].sampler->input->count) {
                cgltf_float last = 0;
                cgltf_accessor_read_float(clip.channels[c].sampler->input, clip.channels[c].sampler->input->count - 1, &last, 1);
                poses.durationSeconds = std::max(poses.durationSeconds, double(last));
            }
        for (double time : times) {
            applyAnimation(clip, time);
            poses.positions.emplace_back();
            poses.normals.emplace_back();
            collectShape(root, scene.triangles, gaps, poses.positions.back(), poses.normals.back());
        }
    }
    for (cgltf_size a = 0; a < data->animations_count; ++a) poses.animations.push_back(data->animations[a].name ? data->animations[a].name : "");
    poses.scene = std::move(scene);
    return poses;
}

ReviewPoses loadReviewPoses(const std::string& path, int animation, const std::vector<double>& times) {
    return loadReviewPoses(path, animation, times, false);
}

ReviewScene loadReviewScene(const std::string& path) { return loadReviewScene(path, false); }
ReviewScene loadReviewScene(const std::string& path, bool surfaceLighting) {
    return std::move(loadReviewPoses(path, -1, {}, surfaceLighting).scene);
}

ReviewRaster rasterizeReview(const ReviewScene& scene, const ReviewCamera& camera) {
    if (camera.width <= 0 || camera.height <= 0) throw std::invalid_argument("A review camera needs a size");
    ReviewRaster raster;
    raster.width = camera.width;
    raster.height = camera.height;
    const size_t pixels = size_t(camera.width) * size_t(camera.height);
    raster.depth.assign(pixels, -1e30f);
    raster.tri.assign(pixels, kNone);
    raster.bary.assign(pixels * 2, 0);
    const Basis basis = basisOf(camera);
    std::vector<std::array<float, 3>> screen(scene.positions.size());
    for (size_t v = 0; v < scene.positions.size(); ++v) {
        const Vec3& p = scene.positions[v];
        screen[v] = {float(camera.originX + dot(p, basis.right) * camera.pixelsPerMeter),
                     float(camera.originY - dot(p, basis.up) * camera.pixelsPerMeter), float(dot(p, basis.toward))};
    }
    for (size_t t = 0; t + 2 < scene.triangles.size(); t += 3) {
        const auto& a = screen[scene.triangles[t]];
        const auto& b = screen[scene.triangles[t + 1]];
        const auto& c = screen[scene.triangles[t + 2]];
        const double area = double(b[0] - a[0]) * (c[1] - a[1]) - double(b[1] - a[1]) * (c[0] - a[0]);
        if (std::fabs(area) < 1e-12) continue;
        const int x0 = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}) - .5)));
        const int x1 = std::min(camera.width - 1, int(std::floor(std::max({a[0], b[0], c[0]}) - .5)));
        const int y0 = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}) - .5)));
        const int y1 = std::min(camera.height - 1, int(std::floor(std::max({a[1], b[1], c[1]}) - .5)));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const double px = x + .5, py = y + .5;
                const double wa = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area;
                const double wb = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
                const double wc = 1.0 - wa - wb;
                if (wa < 0 || wb < 0 || wc < 0) continue;
                const float depth = float(wa * a[2] + wb * b[2] + wc * c[2]);
                const size_t i = size_t(y) * size_t(camera.width) + size_t(x);
                if (depth <= raster.depth[i]) continue;
                raster.depth[i] = depth;
                raster.tri[i] = uint32_t(t / 3);
                raster.bary[i * 2] = float(wa);
                raster.bary[i * 2 + 1] = float(wb);
            }
    }
    return raster;
}

namespace {
Vec3 pixelNormal(const ReviewScene& scene, const ReviewRaster& raster, size_t i, const Basis& basis) {
    const uint32_t t = raster.tri[i];
    const double wa = raster.bary[i * 2], wb = raster.bary[i * 2 + 1], wc = 1.0 - wa - wb;
    const Vec3 world = normalized(scene.normals[scene.triangles[size_t(t) * 3]] * wa + scene.normals[scene.triangles[size_t(t) * 3 + 1]] * wb +
                                  scene.normals[scene.triangles[size_t(t) * 3 + 2]] * wc);
    Vec3 n{dot(world, basis.right), dot(world, basis.up), dot(world, basis.toward)};
    if (n.z < 0) n = n * -1.0; // the back of a sheet is lit like its front
    return n;
}

std::array<double, 3> pixelColorLinear(const ReviewScene& scene, const ReviewRaster& raster, size_t i) {
    const uint32_t t = raster.tri[i];
    const double w[3] = {raster.bary[i * 2], raster.bary[i * 2 + 1], 1.0 - raster.bary[i * 2] - raster.bary[i * 2 + 1]};
    const uint32_t v[3] = {scene.triangles[size_t(t) * 3], scene.triangles[size_t(t) * 3 + 1], scene.triangles[size_t(t) * 3 + 2]};
    std::array<double, 3> color{.6, .6, .6};
    const int materialIndex = scene.triangleMaterial[t];
    if (materialIndex >= 0) {
        const ReviewMaterial& material = scene.materials[size_t(materialIndex)];
        color = {material.factor[0], material.factor[1], material.factor[2]};
        if (material.texture >= 0) {
            const ReviewTexture& texture = scene.textures[size_t(material.texture)];
            const auto& uvs = material.texcoord == 1 && !scene.uv1.empty() ? scene.uv1 : scene.uv0;
            double u = 0, vv = 0;
            for (int k = 0; k < 3; ++k) {
                u += w[k] * uvs[v[k]][0];
                vv += w[k] * uvs[v[k]][1];
            }
            u -= std::floor(u);
            vv -= std::floor(vv);
            const double fx = u * texture.width - .5, fy = vv * texture.height - .5;
            const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
            const double tx = fx - x0, ty = fy - y0;
            double sample[3] = {0, 0, 0};
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int x = ((x0 + dx) % texture.width + texture.width) % texture.width;
                    const int y = ((y0 + dy) % texture.height + texture.height) % texture.height;
                    const double weight = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty);
                    const uint8_t* p = &texture.rgba[(size_t(y) * size_t(texture.width) + size_t(x)) * 4];
                    for (int c = 0; c < 3; ++c) sample[c] += weight * srgbToLinear(p[c] / 255.0);
                }
            for (int c = 0; c < 3; ++c) color[size_t(c)] *= sample[c];
        }
    }
    if (!scene.colors.empty())
        for (int c = 0; c < 3; ++c)
            color[size_t(c)] *= w[0] * scene.colors[v[0]][size_t(c)] + w[1] * scene.colors[v[1]][size_t(c)] + w[2] * scene.colors[v[2]][size_t(c)];
    return color;
}
} // namespace

std::vector<uint8_t> shadeReviewClay(const ReviewScene& scene, const ReviewCamera& camera, const ReviewRaster& raster,
                                     Vec3 light) {
    const Basis basis = basisOf(camera);
    light = normalized(light);
    std::vector<uint8_t> out(raster.tri.size(), 255);
    for (size_t i = 0; i < raster.tri.size(); ++i) {
        if (raster.tri[i] == kNone) continue;
        const Vec3 n = pixelNormal(scene, raster, i, basis);
        out[i] = uint8_t(std::lround(255.0 * linearToSrgb(.05 + .6 * std::max(0.0, dot(n, light)))));
    }
    return out;
}

std::vector<uint8_t> shadeReviewColor(const ReviewScene& scene, const ReviewRaster& raster) {
    std::vector<uint8_t> out(raster.tri.size() * 3, 255);
    for (size_t i = 0; i < raster.tri.size(); ++i) {
        if (raster.tri[i] == kNone) continue;
        const auto color = pixelColorLinear(scene, raster, i);
        for (int c = 0; c < 3; ++c) out[i * 3 + size_t(c)] = uint8_t(std::lround(255.0 * linearToSrgb(color[size_t(c)])));
    }
    return out;
}

ReviewCamera reviewPictureCamera(const ReviewScene& scene, const ReviewPictureOptions& options) {
    Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
    for (const Vec3& p : scene.positions) {
        low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
        high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
    }
    const Vec3 centre = options.centre ? *options.centre : (low + high) * .5;
    const double yaw = options.yawDeg * 3.14159265358979323846 / 180, pitch = options.pitchDeg * 3.14159265358979323846 / 180;
    ReviewCamera camera;
    camera.name = "picture";
    camera.towardCamera = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
    camera.width = options.width, camera.height = options.height;
    const double span = options.widthM > 0 ? options.widthM
                                           : 1.08 * std::max(length(high - low) * double(options.width) / double(options.height), high.y - low.y) *
                                                 double(options.width) / double(options.height);
    camera.pixelsPerMeter = options.width / std::max(span, 1e-6);
    const Basis basis = basisOf(camera);
    camera.originX = options.width * .5 - dot(centre, basis.right) * camera.pixelsPerMeter;
    camera.originY = options.height * .5 + dot(centre, basis.up) * camera.pixelsPerMeter;
    return camera;
}

#include "ReferenceDirectLight.hpp"

std::vector<uint8_t> renderReviewPicture(const ReviewScene& scene, const ReviewPictureOptions& options) {
    const ReviewCamera camera = reviewPictureCamera(scene, options);
    const ReviewRaster raster = rasterizeReview(scene, camera);
    const Basis basis = basisOf(camera);
    const Vec3 light = normalized(options.keyCamera);
    std::optional<DirectShadow> shadow;
    if (options.directPBR) shadow.emplace(scene, basis.right * light.x + basis.up * light.y + basis.toward * light.z);
    std::vector<uint8_t> out(raster.tri.size() * 3, options.clay ? 255 : 26);
    for (size_t i = 0; i < raster.tri.size(); ++i) {
        if (raster.tri[i] == kNone) continue;
        Vec3 shading = pixelNormal(scene, raster, i, basis);
        if (options.normalMaps && scene.tangents.size() == scene.positions.size()) {
            const uint32_t t = raster.tri[i];
            const int materialIndex = scene.triangleMaterial[t];
            if (materialIndex >= 0 && scene.materials[size_t(materialIndex)].normalTexture >= 0) {
                const ReviewTexture& map = scene.textures[size_t(scene.materials[size_t(materialIndex)].normalTexture)];
                const double w3[3] = {raster.bary[i * 2], raster.bary[i * 2 + 1], 1.0 - raster.bary[i * 2] - raster.bary[i * 2 + 1]};
                Vec3 normal{0, 0, 0}, along{0, 0, 0};
                double u = 0, v = 0, hand = 0;
                for (int k = 0; k < 3; ++k) {
                    const uint32_t index = scene.triangles[size_t(t) * 3 + size_t(k)];
                    normal = normal + scene.normals[index] * w3[k];
                    along = along + Vec3{scene.tangents[index][0], scene.tangents[index][1], scene.tangents[index][2]} * w3[k];
                    hand += w3[k] * scene.tangents[index][3];
                    u += w3[k] * scene.uv0[index][0], v += w3[k] * scene.uv0[index][1];
                }
                normal = normalized(normal);
                along = along - normal * dot(along, normal);
                if (length(along) > 1e-8) {
                    along = normalized(along);
                    const Vec3 across = cross(normal, along) * (hand < 0 ? -1.0 : 1.0);
                    const double uu = u - std::floor(u), vv = v - std::floor(v);
                    const double fx = uu * map.width - .5, fy = vv * map.height - .5;
                    const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                    const double tx = fx - x0, ty = fy - y0;
                    double sample[3] = {0, 0, 0};
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) {
                            const int x = ((x0 + dx) % map.width + map.width) % map.width;
                            const int y = ((y0 + dy) % map.height + map.height) % map.height;
                            const double weight = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty);
                            const uint8_t* p = &map.rgba[(size_t(y) * size_t(map.width) + size_t(x)) * 4];
                            for (int c = 0; c < 3; ++c) sample[c] += weight * (p[c] / 127.5 - 1.0);
                        }
                    const Vec3 world = normalized(along * sample[0] + across * sample[1] + normal * sample[2]);
                    shading = {dot(world, basis.right), dot(world, basis.up), dot(world, basis.toward)};
                    if (shading.z < 0) shading = shading * -1.0;
                }
            }
        }
        const double lit = std::max(0.0, dot(shading, light));
        std::array<double, 3> color{.05 + .6 * lit, .05 + .6 * lit, .05 + .6 * lit};
        if (options.directPBR) {
            color = shadeDirectSurface(scene, raster, i, shading, light, *shadow);
        } else if (!options.clay) {
            color = pixelColorLinear(scene, raster, i);
            for (double& c : color) c *= .45 + .75 * lit;
        }
        for (int c = 0; c < 3; ++c) out[i * 3 + size_t(c)] = uint8_t(std::lround(255.0 * linearToSrgb(color[size_t(c)])));
    }
    return out;
}

void writeReviewPNG(const std::string& path, int width, int height, int channels, const std::vector<uint8_t>& samples) {
    writePNG(path, width, height, channels, samples);
}

std::vector<std::vector<int16_t>> reviewPropOwners(const nlohmann::json& document, const std::vector<ReviewView>& views, const ReviewScene* scene,
                                                   std::vector<std::string>& names, int reachPx) {
    names.clear();
    const J props = document.is_object() ? document.value("props", J::array()) : J::array();
    for (const auto& prop : props) {
        const std::string name = prop.at("name").get<std::string>();
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
    }
    std::vector<std::vector<int16_t>> owners(views.size());
    for (size_t v = 0; v < views.size(); ++v) {
        const ReviewCamera& camera = views[v].camera;
        const int w = camera.width, h = camera.height;
        std::vector<int16_t>& owner = owners[v];
        owner.assign(size_t(w) * size_t(h), int16_t(-1));
        if (names.empty()) continue;
        struct Traced {
            int16_t index;
            std::vector<uint8_t> mask;
            size_t area;
        };
        std::vector<Traced> traced;
        for (const auto& prop : props) {
            if (prop.at("view").get<std::string>() != camera.name) continue;
            Traced t{int16_t(std::find(names.begin(), names.end(), prop["name"].get<std::string>()) - names.begin()), std::vector<uint8_t>(owner.size(), 0), 0};
            const auto& outline = prop.at("outline");
            for (int y = 0; y < h; ++y) {
                std::vector<double> crossings;
                const double sy = y + .5;
                for (size_t i = 0; i < outline.size(); ++i) {
                    const double ax = outline[i].at(0).get<double>() - views[v].cropX, ay = outline[i].at(1).get<double>() - views[v].cropY;
                    const double bx = outline[(i + 1) % outline.size()].at(0).get<double>() - views[v].cropX, by = outline[(i + 1) % outline.size()].at(1).get<double>() - views[v].cropY;
                    if ((ay <= sy) == (by <= sy)) continue;
                    crossings.push_back(ax + (bx - ax) * (sy - ay) / (by - ay));
                }
                std::sort(crossings.begin(), crossings.end());
                for (size_t c = 0; c + 1 < crossings.size(); c += 2)
                    for (int x = std::max(0, int(std::ceil(crossings[c] - .5))); x <= std::min(w - 1, int(std::floor(crossings[c + 1] - .5))); ++x) t.mask[size_t(y) * size_t(w) + size_t(x)] = 1, ++t.area;
            }
            traced.push_back(std::move(t));
        }
        std::sort(traced.begin(), traced.end(), [](const Traced& a, const Traced& b) { return a.area > b.area; });
        for (const Traced& t : traced)
            for (size_t i = 0; i < owner.size(); ++i)
                if (t.mask[i]) owner[i] = t.index;
        if (scene && camera.width > 0) {
            const ReviewRaster raster = rasterizeReview(*scene, camera);
            for (size_t i = 0; i < owner.size(); ++i) {
                if (raster.tri[i] == kNone) continue;
                const std::string& part = scene->meshNames[scene->triangleMesh[raster.tri[i]]];
                const auto found = std::find(names.begin(), names.end(), part);
                if (found != names.end()) owner[i] = int16_t(found - names.begin());
            }
        }
        for (int pass = 0; pass < reachPx; ++pass) {
            std::vector<int16_t> grown = owner;
            for (int y = 1; y + 1 < h; ++y)
                for (int x = 1; x + 1 < w; ++x) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    if (owner[i] >= 0) continue;
                    for (size_t n : {i - 1, i + 1, i - size_t(w), i + size_t(w)})
                        if (owner[n] >= 0) {
                            grown[i] = owner[n];
                            break;
                        }
                }
            owner = std::move(grown);
        }
    }
    if (const char* debug = std::getenv("FORGE_OWNER_DEBUG"))
        for (size_t v = 0; v < views.size(); ++v) {
            std::vector<uint8_t> rgb(owners[v].size() * 3, 30);
            for (size_t i = 0; i < owners[v].size(); ++i)
                if (owners[v][i] >= 0) rgb[i * 3] = uint8_t(60 + 45 * (owners[v][i] % 4)), rgb[i * 3 + 1] = uint8_t(255 - 60 * (owners[v][i] % 4)), rgb[i * 3 + 2] = uint8_t(80 * (owners[v][i] % 3));
            writePNG(std::string(debug) + "-" + views[v].camera.name + ".png", views[v].camera.width, views[v].camera.height, 3, rgb);
        }
    return owners;
}

std::vector<float> reviewNearestNearby(const ReviewRaster& raster, int width, int height, int reachPx, const std::vector<int16_t>* ignore) {
    std::vector<float> rows(size_t(width) * size_t(height), -1e30f), out(rows.size(), -1e30f);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            float best = -1e30f;
            for (int k = std::max(0, x - reachPx); k <= std::min(width - 1, x + reachPx); ++k) {
                const size_t i = size_t(y) * size_t(width) + size_t(k);
                if (raster.tri[i] != kNone && !(ignore && (*ignore)[i] >= 0)) best = std::max(best, raster.depth[i]);
            }
            rows[size_t(y) * size_t(width) + size_t(x)] = best;
        }
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            float best = -1e30f;
            for (int k = std::max(0, y - reachPx); k <= std::min(height - 1, y + reachPx); ++k) best = std::max(best, rows[size_t(k) * size_t(width) + size_t(x)]);
            out[size_t(y) * size_t(width) + size_t(x)] = best;
        }
    return out;
}

// The drawn figure: opaque and different from the page colour around the border.
std::vector<uint8_t> reviewDrawnFigure(const std::vector<uint8_t>& rgba, int w, int h) {
    const size_t pixels = size_t(w) * size_t(h);
    if (rgba.size() != pixels * 4) throw std::invalid_argument("A drawing does not match its size");
    std::vector<uint8_t> figure(pixels, 0);
    std::array<std::vector<uint8_t>, 3> border;
    bool anyAlpha = false;
    for (size_t i = 0; i < pixels; ++i) anyAlpha = anyAlpha || rgba[i * 4 + 3] < 128;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2)
                for (int c = 0; c < 3; ++c) border[size_t(c)].push_back(rgba[(size_t(y) * w + x) * 4 + size_t(c)]);
    int page[3];
    for (int c = 0; c < 3; ++c) {
        auto& values = border[size_t(c)];
        std::nth_element(values.begin(), values.begin() + std::ptrdiff_t(values.size() / 2), values.end());
        page[c] = values[values.size() / 2];
    }
    for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = &rgba[i * 4];
        if (p[3] < 128) continue;
        if (anyAlpha) {
            figure[i] = 1;
            continue;
        }
        int difference = 0;
        for (int c = 0; c < 3; ++c) difference = std::max(difference, std::abs(int(p[c]) - page[c]));
        figure[i] = difference > 26;
    }
    return figure;
}

// ---------------------------------------------------------------- agreement

nlohmann::json scoreReferenceAgreement(const AgreementInputs& in, const AgreementOptions& options, const nlohmann::json& regions,
                                       std::vector<uint8_t>* overlay) {
    const int w = in.width, h = in.height;
    const size_t pixels = size_t(w) * size_t(h);
    if (in.drawingRGBA.size() != pixels * 4 || in.modelColorRGB.size() != pixels * 3 || in.modelMask.size() != pixels ||
        in.modelDepth.size() != pixels || in.modelPart.size() != pixels || in.modelClay.empty())
        throw std::invalid_argument("reference-agreement images do not share one size");
    const int tolerance = std::max(1, int(std::lround(options.tolerancePx)));
    const float rim = float(tolerance + 2);

    const std::vector<uint8_t> figure = reviewDrawnFigure(in.drawingRGBA, w, h);
    const auto figureDepth = distanceToOutside(figure, w, h);
    const auto modelInside = distanceToOutside(in.modelMask, w, h);

    // Drawn edges, split into "light and shade only" and "the colour changes too".
    const auto drawingLight = blurred(lightnessOf(in.drawingRGBA.data(), 4, pixels), w, h, options.edgeSigmaPx);
    const Edges drawn = thinEdges(contrastOf(lightnessOf(in.drawingRGBA.data(), 4, pixels), w, h, options.edgeSigmaPx), w, h, options.edgeThreshold);
    std::vector<float> chroma(pixels, 0);
    {
        std::vector<float> r(pixels), g(pixels);
        for (size_t i = 0; i < pixels; ++i) {
            const uint8_t* p = &in.drawingRGBA[i * 4];
            const float sum = float(p[0]) + p[1] + p[2] + 24.f;
            r[i] = p[0] / sum;
            g[i] = p[1] / sum;
        }
        const auto gr = gradientOf(blurred(r, w, h, options.edgeSigmaPx), w, h);
        const auto gg = gradientOf(blurred(g, w, h, options.edgeSigmaPx), w, h);
        for (size_t i = 0; i < pixels; ++i) chroma[i] = std::hypot(gr.magnitude[i], gg.magnitude[i]);
    }

    // Model shape edges: where grey clay changes brightness under any of the lights, or where
    // the surface steps in depth (one layer in front of another).
    Edges shape;
    {
        Gradient strongest;
        for (const auto& clay : in.modelClay) {
            if (clay.size() != pixels) throw std::invalid_argument("reference-agreement clay images do not share one size");
            auto light = lightnessOf(clay.data(), 1, pixels);
            // Outside the model, continue the nearest clay value so the outline is not an edge here.
            const Gradient g = contrastOf(light, w, h, options.edgeSigmaPx);
            if (strongest.magnitude.empty()) {
                strongest = g;
                continue;
            }
            for (size_t i = 0; i < pixels; ++i)
                if (g.magnitude[i] > strongest.magnitude[i]) {
                    strongest.magnitude[i] = g.magnitude[i];
                    strongest.gx[i] = g.gx[i];
                    strongest.gy[i] = g.gy[i];
                }
        }
        shape = thinEdges(strongest, w, h, options.edgeThreshold);
        const double step = std::max(.0025, 1.2 / in.pixelsPerMeter);
        for (int y = 1; y + 1 < h; ++y)
            for (int x = 1; x + 1 < w; ++x) {
                const size_t i = size_t(y) * w + x;
                if (!in.modelMask[i] || !in.modelMask[i - 1] || !in.modelMask[i + 1] || !in.modelMask[i - size_t(w)] || !in.modelMask[i + size_t(w)])
                    continue;
                const double d = in.modelDepth[i];
                const double sx = in.modelDepth[i - 1] + in.modelDepth[i + 1] - 2 * d;
                const double sy = in.modelDepth[i - size_t(w)] + in.modelDepth[i + size_t(w)] - 2 * d;
                if (std::max(std::fabs(sx), std::fabs(sy)) < step) continue;
                double angle = std::atan2(sy, sx);
                if (angle < 0) angle += kPi;
                if (angle >= kPi) angle -= kPi;
                shape.on[i] = 1;
                shape.angle[i] = float(angle);
            }
    }
    const Edges paint = thinEdges(contrastOf(lightnessOf(in.modelColorRGB.data(), 3, pixels), w, h, options.edgeSigmaPx), w, h,
                                  options.edgeThreshold);

    // Bands run from the top of the drawn figure to its bottom.
    int top = h, bottom = -1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (figure[size_t(y) * w + x]) {
                top = std::min(top, y);
                bottom = std::max(bottom, y);
            }
    const int bandCount = std::max(1, options.bands);
    const size_t bandSlots = size_t(bandCount);
    std::vector<EdgeTally> bands(bandSlots), regionTally(regions.size()), parts(in.partNames.size() + 1);
    EdgeTally total;
    struct Rect {
        int x0, y0, x1, y1;
    };
    std::vector<Rect> rects;
    for (const auto& region : regions) {
        const auto& r = region.at("rect_px");
        rects.push_back({r.at(0).get<int>(), r.at(1).get<int>(), r.at(2).get<int>(), r.at(3).get<int>()});
    }
    if (overlay) {
        overlay->assign(pixels * 3, 0);
        for (size_t i = 0; i < pixels; ++i) {
            const uint8_t v = uint8_t(40 + 150 * drawingLight[i] * .6);
            (*overlay)[i * 3] = (*overlay)[i * 3 + 1] = (*overlay)[i * 3 + 2] = figure[i] ? v : 24;
        }
    }
    auto mark = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (!overlay) return;
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                const int xx = std::min(w - 1, x + dx), yy = std::min(h - 1, y + dy);
                uint8_t* p = &(*overlay)[(size_t(yy) * w + xx) * 3];
                p[0] = r, p[1] = g, p[2] = b;
            }
    };
    const int shift = tolerance * 5;
    const int offsets[4][2] = {{shift, 0}, {-shift, 0}, {0, shift}, {0, -shift}};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            if (!drawn.on[i] || !figure[i] || figureDepth[i] <= rim) continue;
            const float angle = drawn.angle[i];
            const bool sculpted = nearEdge(shape, w, h, x, y, angle, tolerance);
            const bool painted = !sculpted && nearEdge(paint, w, h, x, y, angle, tolerance);
            const bool form = chroma[i] < options.chromaThreshold;
            double chanceShape = 0, chancePaint = 0;
            for (const auto& offset : offsets) {
                const bool s = nearEdge(shape, w, h, x + offset[0], y + offset[1], angle, tolerance);
                chanceShape += .25 * s;
                chancePaint += .25 * (s || nearEdge(paint, w, h, x + offset[0], y + offset[1], angle, tolerance));
            }
            // Which part of the model sits here (or nearest, when the outlines differ slightly).
            size_t part = in.partNames.size();
            for (int radius = 0; radius <= tolerance && part == in.partNames.size(); ++radius)
                for (int dy = -radius; dy <= radius && part == in.partNames.size(); ++dy)
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        const uint16_t p = in.modelPart[size_t(yy) * w + xx];
                        if (p != 0xffff && p < in.partNames.size()) {
                            part = p;
                            break;
                        }
                    }
            auto add = [&](EdgeTally& tally) {
                ++tally.drawn;
                tally.sculpted += sculpted;
                tally.paintedOnly += painted;
                tally.missing += !sculpted && !painted;
                tally.drawnForm += form;
                tally.formSculpted += form && sculpted;
                tally.formPaintedOnly += form && painted;
                tally.chanceSculpted += chanceShape;
                tally.chancePainted += chancePaint;
            };
            add(total);
            add(parts[part]);
            if (bottom > top) add(bands[size_t(std::clamp((y - top) * bandCount / (bottom - top + 1), 0, bandCount - 1))]);
            for (size_t r = 0; r < rects.size(); ++r)
                if (x >= rects[r].x0 && x < rects[r].x1 && y >= rects[r].y0 && y < rects[r].y1) add(regionTally[r]);
            if (sculpted) mark(x, y, 70, 210, 110);
            else if (painted) mark(x, y, 240, 180, 40);
            else mark(x, y, 235, 60, 60);
        }
    // Shape in the model that nothing in the drawing explains.
    size_t shapeInterior = 0, shapeUnexplained = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            if (!shape.on[i] || !in.modelMask[i] || modelInside[i] <= rim) continue;
            ++shapeInterior;
            if (!nearEdge(drawn, w, h, x, y, shape.angle[i], tolerance)) {
                ++shapeUnexplained;
                mark(x, y, 70, 130, 255);
            }
        }
    size_t both = 0, either = 0, covered = 0, tooDark = 0;
    for (size_t i = 0; i < pixels; ++i) {
        both += figure[i] && in.modelMask[i];
        either += figure[i] || in.modelMask[i];
        if (!in.modelMask[i]) continue;
        ++covered;
        const uint8_t* p = &in.modelColorRGB[i * 3];
        tooDark += (.2126 * p[0] + .7152 * p[1] + .0722 * p[2]) < 30.0;
    }
    J report = total.json();
    report["silhouette_iou"] = share(both, either);
    report["model_shape_not_in_drawing"] = share(shapeUnexplained, shapeInterior);
    report["colour_darker_than_real_materials"] = share(tooDark, covered);
    // How much the surface stands in and out, in millimetres: depth compared with its own
    // surroundings over a finger's width. Edges in the right places can still be a flat engraving;
    // this says whether pouches, folds and limbs have real depth.
    {
        std::vector<float> depth(pixels, 0), mask(pixels, 0);
        for (size_t i = 0; i < pixels; ++i)
            if (in.modelMask[i]) depth[i] = in.modelDepth[i], mask[i] = 1;
        const double sigma = std::max(2.0, .008 * in.pixelsPerMeter);
        const auto smoothDepth = blurred(depth, w, h, sigma), smoothMask = blurred(mask, w, h, sigma);
        double sum = 0, count = 0;
        for (size_t i = 0; i < pixels; ++i) {
            if (!in.modelMask[i] || modelInside[i] < float(2 * sigma) || smoothMask[i] < .5f) continue;
            const double difference = double(in.modelDepth[i]) - double(smoothDepth[i]) / double(smoothMask[i]);
            sum += difference * difference, count += 1;
        }
        report["surface_relief_mm"] = count > 0 ? std::round(std::sqrt(sum / count) * 1e5) / 100 : 0.0;
    }
    report["bands_top_to_bottom"] = J::array();
    for (int b = 0; b < bandCount; ++b) {
        J band = bands[size_t(b)].json();
        band["from"] = round3(double(b) / bandCount);
        band["to"] = round3(double(b + 1) / bandCount);
        report["bands_top_to_bottom"].push_back(band);
    }
    report["regions"] = J::array();
    for (size_t r = 0; r < rects.size(); ++r) {
        J region = regionTally[r].json();
        region["name"] = regions[r].value("name", "region " + std::to_string(r));
        report["regions"].push_back(region);
    }
    report["parts"] = J::array();
    for (size_t p = 0; p < parts.size(); ++p) {
        if (!parts[p].drawn) continue;
        J part = parts[p].json();
        part["name"] = p < in.partNames.size() ? in.partNames[p] : "outside the model";
        report["parts"].push_back(part);
    }
    return report;
}

std::vector<ReviewCamera> parseReviewCameras(const nlohmann::json& document) {
    const J& list = document.is_array() ? document : document.at("views");
    std::vector<ReviewCamera> cameras;
    for (const auto& view : list) {
        ReviewCamera camera;
        camera.name = view.at("name").get<std::string>();
        if (view.contains("yaw_deg")) {
            const double yaw = view["yaw_deg"].get<double>() * kPi / 180.0, pitch = view.value("pitch_deg", 0.0) * kPi / 180.0;
            camera.towardCamera = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
            if (std::fabs(pitch) > 1.4) camera.up = {-std::sin(yaw), 0, -std::cos(yaw)};
        }
        if (view.contains("toward_camera")) camera.towardCamera = {view["toward_camera"][0], view["toward_camera"][1], view["toward_camera"][2]};
        if (view.contains("up")) camera.up = {view["up"][0], view["up"][1], view["up"][2]};
        camera.originX = view.at("origin_px").at(0).get<double>();
        camera.originY = view.at("origin_px").at(1).get<double>();
        camera.pixelsPerMeter = view.at("pixels_per_meter").get<double>();
        if (camera.pixelsPerMeter <= 0) throw std::invalid_argument("View " + camera.name + " needs a positive pixels_per_meter");
        if (view.contains("crop_px")) {
            const auto& crop = view["crop_px"];
            camera.originX -= crop.at(0).get<double>();
            camera.originY -= crop.at(1).get<double>();
            camera.width = crop.at(2).get<int>() - crop.at(0).get<int>();
            camera.height = crop.at(3).get<int>() - crop.at(1).get<int>();
        } else if (view.contains("size_px")) {
            camera.width = view["size_px"].at(0).get<int>();
            camera.height = view["size_px"].at(1).get<int>();
        }
        cameras.push_back(camera);
    }
    if (cameras.empty()) throw std::invalid_argument("The views file lists no views");
    return cameras;
}

namespace {
const Vec3 kClayLights[4] = {{-.62, .35, .7}, {.62, .35, .7}, {0, .8, .6}, {0, -.6, .8}};

} // namespace
std::vector<ReviewView> loadReviewViews(const J& document, const std::string& base, bool needImages) {
    auto cameras = parseReviewCameras(document);
    const J& list = document.is_array() ? document : document.at("views");
    const std::string shared = document.is_object() ? document.value("image", std::string()) : std::string();
    std::map<std::string, ReviewImage> cache;
    std::vector<ReviewView> views;
    for (size_t v = 0; v < cameras.size(); ++v) {
        ReviewView view{cameras[v], {}, 0, 0};
        const std::string image = list[v].value("image", shared);
        if (image.empty()) {
            if (needImages) throw std::invalid_argument("View " + view.camera.name + " has no image");
            if (view.camera.width <= 0) throw std::invalid_argument("View " + view.camera.name + " needs crop_px or size_px");
            views.push_back(std::move(view));
            continue;
        }
        const std::string path = (std::filesystem::path(image).is_absolute() ? std::filesystem::path(image) : std::filesystem::path(base) / image).string();
        if (!cache.count(path)) {
            if (!needImages && !std::filesystem::exists(path) && view.camera.width > 0) {
                views.push_back(std::move(view));
                continue;
            }
            cache[path] = loadReviewImage(path);
        }
        const ReviewImage& source = cache[path];
        int x0 = 0, y0 = 0, x1 = source.width, y1 = source.height;
        if (list[v].contains("crop_px")) {
            const auto& crop = list[v]["crop_px"];
            x0 = crop.at(0), y0 = crop.at(1), x1 = crop.at(2), y1 = crop.at(3);
            if (x0 < 0 || y0 < 0 || x1 > source.width || y1 > source.height || x1 <= x0 || y1 <= y0)
                throw std::invalid_argument("crop_px of view " + view.camera.name + " is outside its image");
        }
        view.camera.width = x1 - x0;
        view.camera.height = y1 - y0;
        view.cropX = x0;
        view.cropY = y0;
        view.rgba.resize(size_t(view.camera.width) * size_t(view.camera.height) * 4);
        for (int y = 0; y < view.camera.height; ++y)
            std::copy_n(&source.rgba[(size_t(y + y0) * size_t(source.width) + size_t(x0)) * 4], size_t(view.camera.width) * 4,
                        &view.rgba[size_t(y) * size_t(view.camera.width) * 4]);
        views.push_back(std::move(view));
    }
    return views;
}

namespace {
void addTally(J& total, const J& view) {
    // Totals are pixel-weighted across views.
    for (const char* key : {"sculpted", "painted_only", "missing", "chance_sculpted"}) {
        const double weight = view.at("drawn_edge_px").get<double>();
        total[std::string("_") + key] = total.value(std::string("_") + key, 0.0) + weight * view.at(key).get<double>();
    }
    total["_drawn"] = total.value("_drawn", 0.0) + view.at("drawn_edge_px").get<double>();
}
} // namespace

nlohmann::json reviewReferenceAgreement(const std::string& glbPath, const nlohmann::json& document, const std::string& base,
                                        const std::string& outDirectory, const AgreementOptions& options) {
    const ReviewScene scene = loadReviewScene(glbPath);
    const auto views = loadReviewViews(document, base, true);
    if (!outDirectory.empty()) std::filesystem::create_directories(outDirectory);
    J report = {{"schema", "forge.reference-agreement/1"}, {"model", glbPath}, {"triangles", scene.triangles.size() / 3},
                {"tolerance_px", options.tolerancePx}, {"views", J::array()}};
    J totals = J::object();
    std::map<std::string, std::array<double, 5>> regionTotals; // drawn, sculpted, painted, missing, chance
    const J& list = document.is_array() ? document : document.at("views");
    for (size_t v = 0; v < views.size(); ++v) {
        const ReviewView& view = views[v];
        const ReviewRaster raster = rasterizeReview(scene, view.camera);
        const size_t pixels = raster.tri.size();
        AgreementInputs inputs;
        inputs.width = raster.width;
        inputs.height = raster.height;
        inputs.drawingRGBA = view.rgba;
        inputs.modelColorRGB = shadeReviewColor(scene, raster);
        for (const Vec3& light : kClayLights) inputs.modelClay.push_back(shadeReviewClay(scene, view.camera, raster, light));
        inputs.modelDepth = raster.depth;
        inputs.modelMask.resize(pixels);
        inputs.modelPart.resize(pixels);
        for (size_t i = 0; i < pixels; ++i) {
            inputs.modelMask[i] = raster.tri[i] != kNone;
            inputs.modelPart[i] = raster.tri[i] == kNone ? uint16_t(0xffff) : scene.triangleMesh[raster.tri[i]];
        }
        // Give the clay outside the model the page's own brightness so both pictures have an outline.
        inputs.partNames = scene.meshNames;
        inputs.pixelsPerMeter = view.camera.pixelsPerMeter;
        J regions = J::array();
        if (document.is_object() && document.contains("regions"))
            for (const auto& region : document["regions"]) {
                if (region.value("view", view.camera.name) != view.camera.name) continue;
                J local = region;
                const auto& r = region.at("rect_px");
                local["rect_px"] = {r.at(0).get<int>() - view.cropX, r.at(1).get<int>() - view.cropY, r.at(2).get<int>() - view.cropX,
                                    r.at(3).get<int>() - view.cropY};
                regions.push_back(local);
            }
        std::vector<uint8_t> overlay;
        J result = scoreReferenceAgreement(inputs, options, regions, &overlay);
        result["name"] = view.camera.name;
        if (!outDirectory.empty()) {
            // Drawing | model colour | model as clay | verdict, side by side.
            const int w = raster.width, h = raster.height;
            std::vector<uint8_t> strip(size_t(w) * 4 * size_t(h) * 3);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const size_t i = size_t(y) * w + x;
                    uint8_t* row = &strip[size_t(y) * size_t(w) * 4 * 3];
                    const uint8_t* d = &view.rgba[i * 4];
                    const bool page = d[3] < 128;
                    for (int c = 0; c < 3; ++c) {
                        row[size_t(x) * 3 + c] = page ? 255 : d[c];
                        row[(size_t(w) + x) * 3 + c] = inputs.modelColorRGB[i * 3 + size_t(c)];
                        row[(size_t(w) * 2 + x) * 3 + c] = inputs.modelClay[0][i];
                        row[(size_t(w) * 3 + x) * 3 + c] = overlay[i * 3 + size_t(c)];
                    }
                }
            const std::string file = view.camera.name + "-agreement.png";
            writePNG((std::filesystem::path(outDirectory) / file).string(), w * 4, h, 3, strip);
            result["picture"] = file;
        }
        addTally(totals, result);
        for (const auto& region : result["regions"]) {
            auto& sum = regionTotals[region["name"].get<std::string>()];
            const double weight = region["drawn_edge_px"].get<double>();
            sum[0] += weight;
            sum[1] += weight * region["sculpted"].get<double>();
            sum[2] += weight * region["painted_only"].get<double>();
            sum[3] += weight * region["missing"].get<double>();
            sum[4] += weight * region["chance_sculpted"].get<double>();
        }
        (void)list;
        report["views"].push_back(result);
    }
    const double drawn = totals.value("_drawn", 0.0);
    auto mean = [&](const char* key) { return drawn > 0 ? totals.value(std::string("_") + key, 0.0) / drawn : 0.0; };
    report["overall"] = {{"drawn_edge_px", size_t(drawn)}, {"sculpted", round3(mean("sculpted"))}, {"painted_only", round3(mean("painted_only"))},
                         {"missing", round3(mean("missing"))}, {"chance_sculpted", round3(mean("chance_sculpted"))},
                         {"sculpted_score", lift(mean("sculpted"), mean("chance_sculpted"))}};
    report["regions"] = J::array();
    for (const auto& [name, sum] : regionTotals)
        if (sum[0] > 0)
            report["regions"].push_back({{"name", name}, {"drawn_edge_px", size_t(sum[0])}, {"sculpted", round3(sum[1] / sum[0])},
                                         {"painted_only", round3(sum[2] / sum[0])}, {"missing", round3(sum[3] / sum[0])},
                                         {"sculpted_score", lift(sum[1] / sum[0], sum[4] / sum[0])}});
    std::sort(report["regions"].begin(), report["regions"].end(),
              [](const J& a, const J& b) { return a["sculpted_score"].get<double>() < b["sculpted_score"].get<double>(); });
    report["reading"] =
        "Each edge the artist drew inside the outline is looked up in the model, within tolerance_px and at a similar angle. "
        "'sculpted' means real shape is there (grey clay changes brightness, or one layer steps in front of another). "
        "'painted_only' means only the model's colour has the edge. 'missing' means neither. 'sculpted_score' removes what "
        "unrelated edges would score by luck (chance_sculpted): 0 is no better than luck, 1 is every drawn edge sculpted. "
        "Stains and printed patterns are rightly paint, so painted_only is not always a fault; a fold or a tear that is "
        "painted_only is. The check compares edge positions. It does not judge likeness, colour, or depth along the sightline.";
    report["ok"] = true;
    if (!outDirectory.empty()) {
        std::ofstream out(std::filesystem::path(outDirectory) / "agreement.json");
        out << report.dump(2) << "\n";
    }
    return report;
}

// ---------------------------------------------------------------- coverage

namespace {
struct Candidate {
    double yawDeg, pitchDeg;
    ReviewCamera camera;
};

std::string directionWords(double yaw, double pitch) {
    yaw = std::fmod(std::fmod(yaw, 360.0) + 360.0, 360.0);
    if (pitch >= 80) return "directly above";
    if (pitch <= -80) return "directly below";
    std::string side;
    if (yaw < 15 || yaw > 345) side = "the front";
    else if (yaw < 75) side = "the front, turned toward the character's left";
    else if (yaw <= 105) side = "the character's left side";
    else if (yaw < 165) side = "behind, turned toward the character's left";
    else if (yaw <= 195) side = "behind";
    else if (yaw < 255) side = "behind, turned toward the character's right";
    else if (yaw <= 285) side = "the character's right side";
    else side = "the front, turned toward the character's right";
    if (pitch >= 45) return "high above, from " + side;
    if (pitch >= 15) return "a little above, from " + side;
    if (pitch <= -45) return "far below, from " + side;
    if (pitch <= -15) return "a little below, from " + side;
    return side;
}

// Share of four sample points on a triangle that the camera sees, and how squarely it faces it.
double seenCosine(const ReviewScene& scene, const ReviewCamera& camera, const ReviewRaster& raster, const Basis& basis, size_t t,
                  Vec3 faceNormal) {
    const double cosine = dot(faceNormal, basis.toward);
    if (cosine <= .02) return 0;
    const Vec3 a = scene.positions[scene.triangles[t * 3]], b = scene.positions[scene.triangles[t * 3 + 1]],
               c = scene.positions[scene.triangles[t * 3 + 2]];
    const Vec3 centre = (a + b + c) * (1.0 / 3.0);
    const double slope = std::sqrt(std::max(0.0, 1 - cosine * cosine)) / cosine;
    const double bias = .002 + 1.5 * slope / camera.pixelsPerMeter;
    int seen = 0;
    for (const Vec3& p : {centre, (centre + a) * .5, (centre + b) * .5, (centre + c) * .5}) {
        const int x = int(std::floor(camera.originX + dot(p, basis.right) * camera.pixelsPerMeter));
        const int y = int(std::floor(camera.originY - dot(p, basis.up) * camera.pixelsPerMeter));
        if (x < 0 || y < 0 || x >= raster.width || y >= raster.height) continue;
        seen += dot(p, basis.toward) >= raster.depth[size_t(y) * size_t(raster.width) + size_t(x)] - bias;
    }
    return seen >= 2 ? cosine : 0;
}
} // namespace

nlohmann::json reviewReferenceCoverageScene(const ReviewScene& scene, const std::vector<ReviewCamera>& reference,
                                            const std::string& outDirectory, const CoverageOptions& options) {
    const size_t triangleCount = scene.triangles.size() / 3;
    Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
    for (const Vec3& p : scene.positions) {
        low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
        high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
    }
    const Vec3 centre = (low + high) * .5;
    const double radius = .5 * length(high - low);
    const double ppm = options.searchPixelsPerMeter > 0 ? options.searchPixelsPerMeter : std::clamp(450.0 / std::max(radius, 1e-6), 20.0, 4000.0);

    std::vector<Vec3> normals(triangleCount);
    std::vector<double> areas(triangleCount);
    double totalArea = 0;
    for (size_t t = 0; t < triangleCount; ++t) {
        const uint32_t a = scene.triangles[t * 3], b = scene.triangles[t * 3 + 1], c = scene.triangles[t * 3 + 2];
        const Vec3 n = cross(scene.positions[b] - scene.positions[a], scene.positions[c] - scene.positions[a]);
        areas[t] = .5 * length(n);
        Vec3 unit = normalized(n);
        if (dot(unit, scene.normals[a] + scene.normals[b] + scene.normals[c]) < 0) unit = unit * -1.0;
        normals[t] = unit;
        totalArea += areas[t];
    }
    auto quantized = [](double cosine) { return uint8_t(std::lround(std::clamp(cosine, 0.0, 1.0) * 255.0)); };
    const uint8_t well = quantized(options.wellSeenCosine);

    std::vector<uint8_t> byReference(triangleCount, 0);
    for (const ReviewCamera& camera : reference) {
        const ReviewRaster raster = rasterizeReview(scene, camera);
        const Basis basis = basisOf(camera);
        for (size_t t = 0; t < triangleCount; ++t)
            byReference[t] = std::max(byReference[t], quantized(seenCosine(scene, camera, raster, basis, t, normals[t])));
    }

    std::vector<Candidate> candidates;
    auto addCandidate = [&](double yaw, double pitch) {
        Candidate c{yaw, pitch, {}};
        const double y = yaw * kPi / 180, p = pitch * kPi / 180;
        c.camera.name = "yaw " + std::to_string(int(yaw)) + " pitch " + std::to_string(int(pitch));
        c.camera.towardCamera = {std::sin(y) * std::cos(p), std::sin(p), std::cos(y) * std::cos(p)};
        c.camera.up = std::fabs(pitch) > 80 ? Vec3{-std::sin(y), 0, -std::cos(y)} * (pitch > 0 ? 1.0 : -1.0) : Vec3{0, 1, 0};
        c.camera.pixelsPerMeter = ppm;
        c.camera.width = c.camera.height = int(std::ceil(2.1 * radius * ppm));
        const Basis basis = basisOf(c.camera);
        c.camera.originX = c.camera.width * .5 - dot(centre, basis.right) * ppm;
        c.camera.originY = c.camera.height * .5 + dot(centre, basis.up) * ppm;
        candidates.push_back(c);
    };
    for (double pitch : {-60.0, -30.0, 0.0, 30.0, 60.0})
        for (int yaw = 0; yaw < 360; yaw += 30) addCandidate(yaw, pitch);
    addCandidate(0, 90);
    addCandidate(0, -90);

    std::vector<std::vector<uint8_t>> byCandidate(candidates.size(), std::vector<uint8_t>(triangleCount, 0));
    std::vector<uint8_t> exposed(triangleCount, 0);
    for (size_t c = 0; c < candidates.size(); ++c) {
        const ReviewRaster raster = rasterizeReview(scene, candidates[c].camera);
        const Basis basis = basisOf(candidates[c].camera);
        for (size_t t = 0; t < triangleCount; ++t) {
            byCandidate[c][t] = quantized(seenCosine(scene, candidates[c].camera, raster, basis, t, normals[t]));
            exposed[t] = std::max(exposed[t], byCandidate[c][t]);
        }
    }

    // Outside surface = can be seen squarely from somewhere. The gap is the outside surface
    // that no drawing sees squarely.
    std::vector<uint8_t> gap(triangleCount, 0);
    double outsideArea = 0, shownArea = 0, grazingArea = 0, gapArea = 0;
    std::vector<std::array<double, 2>> perPart(scene.meshNames.size(), {0, 0}); // outside, gap
    for (size_t t = 0; t < triangleCount; ++t) {
        if (exposed[t] < well) continue;
        outsideArea += areas[t];
        perPart[scene.triangleMesh[t]][0] += areas[t];
        if (byReference[t] >= well) {
            shownArea += areas[t];
            continue;
        }
        if (byReference[t] > 0) grazingArea += areas[t];
        gap[t] = 1;
        gapArea += areas[t];
        perPart[scene.triangleMesh[t]][1] += areas[t];
    }

    J report = {{"schema", "forge.reference-coverage/1"},
                {"triangles", triangleCount},
                {"surface_m2", round3(totalArea)},
                {"outside_surface_m2", round3(outsideArea)},
                {"shown_squarely", outsideArea > 0 ? round3(shownArea / outsideArea) : 0.0},
                {"shown_only_edge_on", outsideArea > 0 ? round3(grazingArea / outsideArea) : 0.0},
                {"never_shown", outsideArea > 0 ? round3((gapArea - grazingArea) / outsideArea) : 0.0},
                {"guessed", outsideArea > 0 ? round3(gapArea / outsideArea) : 0.0},
                {"parts", J::array()},
                {"requests", J::array()}};
    for (size_t p = 0; p < perPart.size(); ++p)
        if (perPart[p][0] > 0)
            report["parts"].push_back({{"name", scene.meshNames[p]}, {"outside_surface_m2", round3(perPart[p][0])},
                                       {"guessed", round3(perPart[p][1] / perPart[p][0])}});
    std::sort(report["parts"].begin(), report["parts"].end(), [](const J& a, const J& b) {
        return a["guessed"].get<double>() * a["outside_surface_m2"].get<double>() > b["guessed"].get<double>() * b["outside_surface_m2"].get<double>();
    });

    if (!outDirectory.empty()) std::filesystem::create_directories(outDirectory);
    std::vector<uint8_t> remaining = gap;
    double remainingArea = gapArea, requestedArea = 0;
    for (int request = 0; request < options.maxRequests && gapArea > 0; ++request) {
        if (requestedArea >= options.stopAtFraction * gapArea) break;
        size_t best = 0;
        double bestGain = 0, bestScore = 0;
        for (size_t c = 0; c < candidates.size(); ++c) {
            double gain = 0;
            for (size_t t = 0; t < triangleCount; ++t)
                if (remaining[t] && byCandidate[c][t] >= well) gain += areas[t];
            // Level views are what artists and image tools draw best, so they win near-ties.
            const double preference = candidates[c].pitchDeg == 0 ? 1.3 : std::fabs(candidates[c].pitchDeg) >= 80 ? 1.15 : 1.0;
            if (gain * preference > bestScore) bestScore = gain * preference, bestGain = gain, best = c;
        }
        if (bestGain < .01 * gapArea) break;
        const Candidate& chosen = candidates[best];
        const Basis basis = basisOf(chosen.camera);
        double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
        std::vector<double> partGain(scene.meshNames.size(), 0);
        for (size_t t = 0; t < triangleCount; ++t) {
            if (!remaining[t] || byCandidate[best][t] < well) continue;
            partGain[scene.triangleMesh[t]] += areas[t];
            for (int k = 0; k < 3; ++k) {
                const Vec3 p = scene.positions[scene.triangles[t * 3 + size_t(k)]];
                x0 = std::min(x0, dot(p, basis.right)), x1 = std::max(x1, dot(p, basis.right));
                y0 = std::min(y0, dot(p, basis.up)), y1 = std::max(y1, dot(p, basis.up));
            }
        }
        const double pad = .06 * radius, minimum = .3 * radius;
        const double cx = .5 * (x0 + x1), cy = .5 * (y0 + y1);
        const double widthM = std::max(minimum, x1 - x0 + 2 * pad), heightM = std::max(minimum, y1 - y0 + 2 * pad);
        std::vector<size_t> order(scene.meshNames.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return partGain[a] > partGain[b]; });
        J shows = J::array();
        for (size_t k = 0; k < order.size() && k < 4; ++k)
            if (partGain[order[k]] > .05 * bestGain) shows.push_back(scene.meshNames[order[k]]);
        const std::string words = directionWords(chosen.yawDeg, chosen.pitchDeg);
        J item = {{"yaw_deg", chosen.yawDeg},
                  {"pitch_deg", chosen.pitchDeg},
                  {"from", words},
                  {"frame_m", {round3(widthM), round3(heightM)}},
                  {"frame_centre_world_m",
                   {round3(basis.right.x * cx + basis.up.x * cy + basis.toward.x * dot(centre, basis.toward)),
                    round3(basis.right.y * cx + basis.up.y * cy + basis.toward.y * dot(centre, basis.toward)),
                    round3(basis.right.z * cx + basis.up.z * cy + basis.toward.z * dot(centre, basis.toward))}},
                  {"newly_shown_m2", round3(bestGain)},
                  {"share_of_guessed_surface", round3(bestGain / gapArea)},
                  {"mostly_shows", shows}};
        std::string partsList;
        for (const auto& name : shows) partsList += (partsList.empty() ? "" : ", ") + name.get<std::string>();
        item["ask"] = "Same character, same pose, same lighting and finish as the existing sheet, drawn flat-on (no perspective) from " +
                      words + ". The orange areas in the guide picture are what is not yet drawn" +
                      (partsList.empty() ? "." : ": " + partsList + ".");
        if (!outDirectory.empty()) {
            ReviewCamera frame = chosen.camera;
            frame.pixelsPerMeter = 768.0 / std::max(widthM, heightM);
            frame.width = std::max(8, int(std::lround(widthM * frame.pixelsPerMeter)));
            frame.height = std::max(8, int(std::lround(heightM * frame.pixelsPerMeter)));
            frame.originX = frame.width * .5 - cx * frame.pixelsPerMeter;
            frame.originY = frame.height * .5 + cy * frame.pixelsPerMeter;
            const ReviewRaster raster = rasterizeReview(scene, frame);
            const auto clay = shadeReviewClay(scene, frame, raster, {-.45, .5, .74});
            std::vector<uint8_t> rgb(clay.size() * 3);
            for (size_t i = 0; i < clay.size(); ++i) {
                const bool orange = raster.tri[i] != kNone && remaining[raster.tri[i]];
                rgb[i * 3] = orange ? uint8_t(std::min(255, 60 + int(clay[i]))) : clay[i];
                rgb[i * 3 + 1] = orange ? uint8_t(clay[i] * .62) : clay[i];
                rgb[i * 3 + 2] = orange ? uint8_t(clay[i] * .25) : clay[i];
            }
            const std::string file = "request-" + std::to_string(request + 1) + ".png";
            writePNG((std::filesystem::path(outDirectory) / file).string(), frame.width, frame.height, 3, rgb);
            item["guide_picture"] = file;
            item["guide_pixels_per_meter"] = round3(frame.pixelsPerMeter);
            item["guide_origin_px"] = {round3(frame.originX), round3(frame.originY)};
        }
        for (size_t t = 0; t < triangleCount; ++t)
            if (remaining[t] && byCandidate[best][t] >= well) remaining[t] = 0;
        remainingArea -= bestGain;
        requestedArea += bestGain;
        report["requests"].push_back(item);
    }
    report["guessed_after_requests"] = outsideArea > 0 ? round3(std::max(0.0, remainingArea) / outsideArea) : 0.0;
    report["reading"] =
        "'Outside surface' is every part of the model that can be seen squarely from some direction; insides of layers are "
        "left out. 'shown_squarely' is the share of it that at least one drawing faces within about 70 degrees. 'guessed' is "
        "the rest: the builder had no drawing of it, or only an edge-on glimpse. Each request is one more flat-on drawing that "
        "would show the most guessed surface; the guide picture is the current model from that side with the guessed areas in "
        "orange. Front is taken as +Z and up as +Y. The check says what was not drawn; it cannot say whether the guess is good.";
    report["ok"] = true;
    if (!outDirectory.empty()) {
        std::ofstream out(std::filesystem::path(outDirectory) / "coverage.json");
        out << report.dump(2) << "\n";
    }
    return report;
}

nlohmann::json reviewReferenceCoverage(const std::string& glbPath, const nlohmann::json& document, const std::string& base,
                                       const std::string& outDirectory, const CoverageOptions& options) {
    const ReviewScene scene = loadReviewScene(glbPath);
    std::vector<ReviewCamera> cameras;
    for (auto& view : loadReviewViews(document, base, false)) cameras.push_back(view.camera);
    J report = reviewReferenceCoverageScene(scene, cameras, outDirectory, options);
    report["model"] = glbPath;
    J names = J::array();
    for (const auto& camera : cameras) names.push_back(camera.name);
    report["drawings"] = names;
    if (!outDirectory.empty()) {
        std::ofstream out(std::filesystem::path(outDirectory) / "coverage.json");
        out << report.dump(2) << "\n";
    }
    return report;
}
} // namespace forge
