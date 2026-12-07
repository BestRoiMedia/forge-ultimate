#define CGLTF_IMPLEMENTATION
#include "forge/Portable.hpp"
#include "forge/GLB.hpp"
#include "AnimationTimeline.hpp"
#include "GLBScene.hpp"
#include "WristAudit.hpp"
#include "forge/Retarget.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <array>
#include <cgltf.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;
detail::SceneDocument detail::readSceneDocument(const std::string& path) {
    cgltf_options options{};
    cgltf_data* raw = nullptr;
    if (cgltf_parse_file(&options, path.c_str(), &raw) != cgltf_result_success) {
        throw std::runtime_error("GLB parse failed");
    }
    SceneDocument data(raw, cgltf_free);
    if (cgltf_load_buffers(&options, raw, path.c_str()) != cgltf_result_success ||
        cgltf_validate(raw) != cgltf_result_success) {
        throw std::runtime_error("GLB buffers or validation failed");
    }
    return data;
}

using Matrix = std::array<float, 16>;
static Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix m{};
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            for (int k = 0; k < 4; k++) {
                m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
            }
        }
    }
    return m;
}

static Vec3 point(const Matrix& m, const float* p) {
    return {m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]};
}

double detail::validateAnimationTimeline(const cgltf_animation& animation, std::set<double>* keys) {
    std::set<const cgltf_accessor*> seen;
    double duration = 0;
    for (size_t i = 0; i < animation.samplers_count; ++i) {
        const auto* input = animation.samplers[i].input;
        if (!input || !input->count)
            throw std::invalid_argument("clip has an empty animation sampler");
        if (!seen.insert(input).second)
            continue;
        float previous = -1;
        for (size_t k = 0; k < input->count; ++k) {
            float t;
            if (!cgltf_accessor_read_float(input, k, &t, 1) || !std::isfinite(t) || t < 0 ||
                t <= previous) {
                throw std::invalid_argument("clip '" +
                    std::string(animation.name ? animation.name : "<unnamed>") +
                    "' sampler " + std::to_string(i) + " key " + std::to_string(k) +
                    " requires finite, nonnegative, strictly increasing key times");
            }
            if (keys)
                keys->insert(t);
            previous = t;
        }
        duration = std::max(duration, double(previous));
    }
    if (seen.empty())
        throw std::invalid_argument("clip has no keyframes");
    return duration;
}

static const cgltf_animation& findAnimation(cgltf_data* data, const std::string& name) {
    for (size_t i = 0; i < data->animations_count; ++i)
        if (data->animations[i].name && name == data->animations[i].name)
            return data->animations[i];
    for (size_t i = 0; i < data->animations_count; ++i)
        if (name == std::to_string(i))
            return data->animations[i];
    throw std::invalid_argument("animation clip not found: " + name);
}

static void animate(const cgltf_animation* animation, double seconds, bool loop) {
    if (!std::isfinite(seconds) || seconds < 0) {
        throw std::invalid_argument("animation time must be finite nonnegative seconds");
    }

    float clipStart = 0.0f, clipEnd = 0.0f;
    bool hasRange = false;
    for (size_t s = 0; s < animation->samplers_count; s++) {
        auto* in = animation->samplers[s].input;
        if (in && in->count > 0) {
            float f0{}, f1{};
            cgltf_accessor_read_float(in, 0, &f0, 1);
            cgltf_accessor_read_float(in, in->count - 1, &f1, 1);
            if (!hasRange) {
                clipStart = f0;
                clipEnd = f1;
                hasRange = true;
            } else {
                clipStart = std::min(clipStart, f0);
                clipEnd = std::max(clipEnd, f1);
            }
        }
    }
    double evalSeconds = seconds;
    if (loop && hasRange && clipEnd > clipStart + 1e-6f) {
        double dur = double(clipEnd - clipStart);
        double rel = std::fmod(seconds - double(clipStart), dur);
        if (rel < 0.0) {
            rel += dur;
        }
        evalSeconds = double(clipStart) + rel;
    }

    for (size_t channel = 0; channel < animation->channels_count; channel++) {
        auto& c = animation->channels[channel];
        if (!c.target_node || !c.sampler || !c.sampler->input || !c.sampler->output) {
            throw std::runtime_error("invalid animation channel");
        }
        if (c.target_path == cgltf_animation_path_type_weights) {
            throw std::runtime_error("morph-target animation is not implemented yet");
        }
        auto& sampler = *c.sampler;
        auto* input = sampler.input;
        auto* output = sampler.output;
        size_t count = input->count;
        if (count == 0) {
            throw std::runtime_error("empty animation sampler");
        }
        float first{}, last{};
        cgltf_accessor_read_float(input, 0, &first, 1);
        cgltf_accessor_read_float(input, count - 1, &last, 1);
        float time = std::clamp(float(evalSeconds), first, last);
        size_t a = 0, b = count - 1;
        while (a + 1 < b) {
            size_t mid = (a + b) / 2;
            float t;
            cgltf_accessor_read_float(input, mid, &t, 1);
            if (t <= time) {
                a = mid;
            } else {
                b = mid;
            }
        }
        if (count == 1) {
            b = a;
        }
        float ta{}, tb{};
        cgltf_accessor_read_float(input, a, &ta, 1);
        cgltf_accessor_read_float(input, b, &tb, 1);
        float dt = tb - ta, t = dt > 0 ? (time - ta) / dt : 0;
        int components = c.target_path == cgltf_animation_path_type_rotation ? 4 : 3;
        float va[4]{}, vb[4]{}, v[4]{};
        bool cubic = sampler.interpolation == cgltf_interpolation_type_cubic_spline;
        cgltf_accessor_read_float(output, a * (cubic ? 3 : 1) + (cubic ? 1 : 0), va, components);
        cgltf_accessor_read_float(output, b * (cubic ? 3 : 1) + (cubic ? 1 : 0), vb, components);
        if (cubic) {
            float out[4]{}, in[4]{};
            cgltf_accessor_read_float(output, a * 3 + 2, out, components);
            cgltf_accessor_read_float(output, b * 3, in, components);
            for (int i = 0; i < components; i++) {
                v[i] = (2 * t * t * t - 3 * t * t + 1) * va[i] +
                       (t * t * t - 2 * t * t + t) * dt * out[i] +
                       (-2 * t * t * t + 3 * t * t) * vb[i] + (t * t * t - t * t) * dt * in[i];
            }
        } else if (sampler.interpolation == cgltf_interpolation_type_step) {
            std::copy(time >= tb ? vb : va, (time >= tb ? vb : va) + components, v);
        } else if (components == 4) {
            float dot = 0;
            for (int i = 0; i < 4; i++) {
                dot += va[i] * vb[i];
            }
            if (dot < 0) {
                for (float& x : vb) {
                    x = -x;
                }
                dot = -dot;
            }
            if (dot > .9995f) {
                for (int i = 0; i < 4; i++) {
                    v[i] = va[i] + (vb[i] - va[i]) * t;
                }
            } else {
                float theta = std::acos(std::clamp(dot, -1.f, 1.f)), sine = std::sin(theta);
                for (int i = 0; i < 4; i++) {
                    v[i] = (std::sin((1 - t) * theta) * va[i] + std::sin(t * theta) * vb[i]) / sine;
                }
            }
        } else {
            for (int i = 0; i < components; i++) {
                v[i] = va[i] + (vb[i] - va[i]) * t;
            }
        }
        auto& node = *c.target_node;
        if (node.has_matrix) {
            throw std::runtime_error("animated matrix node must use TRS in glTF");
        }
        if (components == 4) {
            float length = 0;
            for (float x : v) {
                length += x * x;
            }
            if (length < 1e-12) {
                throw std::runtime_error("zero animation quaternion");
            }
            for (int i = 0; i < 4; i++) {
                node.rotation[i] = v[i] / std::sqrt(length);
            }
            node.has_rotation = 1;
        } else if (c.target_path == cgltf_animation_path_type_translation) {
            std::copy(v, v + 3, node.translation);
            node.has_translation = 1;
        } else if (c.target_path == cgltf_animation_path_type_scale) {
            std::copy(v, v + 3, node.scale);
            node.has_scale = 1;
        }
    }
}

detail::SceneNodes detail::activeSceneNodes(const cgltf_data& data) {
    const auto* scene = data.scene ? data.scene : (data.scenes_count ? &data.scenes[0] : nullptr);
    // Preserve document order so vertex and joint indexing stays stable across sampling.
    std::vector<bool> visible(data.nodes_count, !scene);
    if (scene) {
        SceneNodes pending;
        for (size_t i = 0; i < scene->nodes_count; ++i)
            pending.push_back(scene->nodes[i]);
        while (!pending.empty()) {
            const auto* node = pending.back();
            pending.pop_back();
            size_t index = node - data.nodes;
            if (visible[index])
                continue;
            visible[index] = true;
            for (size_t i = 0; i < node->children_count; ++i)
                pending.push_back(node->children[i]);
        }
    }
    SceneNodes nodes;
    for (size_t i = 0; i < data.nodes_count; ++i)
        if (visible[i])
            nodes.push_back(&data.nodes[i]);
    return nodes;
}

const cgltf_skin& detail::primarySceneSkin(const SceneNodes& nodes) {
    const cgltf_skin* first = nullptr;
    for (const auto* node : nodes)
        if (node->mesh && node->skin && (!first || node->skin < first))
            first = node->skin;
    if (!first)
        throw std::invalid_argument("selected GLB scene contains no skinned mesh");
    return *first;
}

static void appendProjection(SourceTexturedMesh& source, const cgltf_primitive& primitive,
                             const cgltf_accessor* uv, size_t vertices) {
    for (size_t i = 0; i < vertices; ++i) {
        std::array<float, 2> point{.5f, .5f};
        if (uv && !cgltf_accessor_read_float(uv, i, point.data(), point.size()))
            throw std::runtime_error("texture coordinates cannot be decoded");
        source.uvs.push_back(point);
    }
    if (!primitive.material || !primitive.material->has_pbr_metallic_roughness)
        return;
    const auto& pbr = primitive.material->pbr_metallic_roughness;
    std::copy_n(pbr.base_color_factor, 4, source.baseColorFactor.begin());
    const auto* texture = pbr.base_color_texture.texture;
    if (source.encodedImageBytes.empty() && texture && texture->image) {
        if (texture->sampler) {
            source.wrapS = texture->sampler->wrap_s;
            source.wrapT = texture->sampler->wrap_t;
        }
        const auto* view = texture->image->buffer_view;
        if (view && view->buffer && view->buffer->data) {
            const auto* bytes = static_cast<const uint8_t*>(view->buffer->data) + view->offset;
            source.encodedImageBytes.assign(bytes, bytes + view->size);
        }
    }
}

static Asset geometry(const detail::SceneNodes& nodes, bool skinnedOnly = false,
                      SourceTexturedMesh* projection = nullptr) {
    Mesh mesh;
    std::map<std::string, Socket> sockets;
    size_t triangles = 0;
    for (const auto* entry : nodes) {
        const auto& node = *entry;
        float world[16];
        cgltf_node_transform_world(&node, world);
        if (node.name) {
            sockets[std::string("node.") + node.name] = {{world[12], world[13], world[14]},
                                                         {world[4], world[5], world[6]},
                                                         {world[0], world[1], world[2]}};
        }
        if (!node.mesh || (skinnedOnly && !node.skin)) {
            continue;
        }
        std::vector<Matrix> palette;
        if (node.skin) {
            palette.resize(node.skin->joints_count);
            for (size_t j = 0; j < palette.size(); j++) {
                Matrix global, bind{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
                cgltf_node_transform_world(node.skin->joints[j], global.data());
                if (node.skin->inverse_bind_matrices &&
                    !cgltf_accessor_read_float(node.skin->inverse_bind_matrices, j, bind.data(),
                                               16)) {
                    throw std::runtime_error("inverse bind decode failed");
                }
                palette[j] = multiply(global, bind);
            }
        }
        for (size_t p = 0; p < node.mesh->primitives_count; p++) {
            const auto& primitive = node.mesh->primitives[p];
            if (primitive.type != cgltf_primitive_type_triangles) {
                throw std::runtime_error("native importer currently requires triangle primitives");
            }
            const cgltf_accessor *position = nullptr, *uv = nullptr;
            const cgltf_accessor *joints = nullptr, *weights = nullptr;
            for (size_t a = 0; a < primitive.attributes_count; a++) {
                const auto& attr = primitive.attributes[a];
                if (attr.index != 0) {
                    if (attr.type == cgltf_attribute_type_joints ||
                        attr.type == cgltf_attribute_type_weights) {
                        throw std::runtime_error(
                            "additional skin influence sets are not implemented");
                    }
                    continue;
                }
                if (attr.type == cgltf_attribute_type_position)
                    position = attr.data;
                if (attr.type == cgltf_attribute_type_texcoord)
                    uv = attr.data;
                if (attr.type == cgltf_attribute_type_joints) {
                    joints = attr.data;
                }
                if (attr.type == cgltf_attribute_type_weights) {
                    weights = attr.data;
                }
            }
            if (!position) {
                throw std::runtime_error("primitive has no positions");
            }
            if (position->count > 3000000 || mesh.positions.size() + position->count > 6000000) {
                throw std::runtime_error("model exceeds vertex budget");
            }
            if (projection)
                appendProjection(*projection, primitive, uv, position->count);
            uint32_t base = uint32_t(mesh.positions.size());
            for (size_t i = 0; i < position->count; i++) {
                float v[3];
                if (!cgltf_accessor_read_float(position, i, v, 3)) {
                    throw std::runtime_error("position accessor cannot be decoded");
                }
                for (size_t t = 0; t < primitive.targets_count; t++) {
                    float mw = (node.weights_count > t)
                                   ? node.weights[t]
                                   : (node.mesh->weights_count > t ? node.mesh->weights[t] : 0.0f);
                    if (std::abs(mw) < 1e-6f) {
                        continue;
                    }
                    for (size_t ta = 0; ta < primitive.targets[t].attributes_count; ta++) {
                        const auto& tattr = primitive.targets[t].attributes[ta];
                        if (tattr.type == cgltf_attribute_type_position && tattr.data &&
                            i < tattr.data->count) {
                            float dv[3]{};
                            if (cgltf_accessor_read_float(tattr.data, i, dv, 3)) {
                                v[0] += mw * dv[0];
                                v[1] += mw * dv[1];
                                v[2] += mw * dv[2];
                            }
                        }
                    }
                }
                if (!palette.empty()) {
                    if (!joints || !weights) {
                        throw std::runtime_error("skin is missing JOINTS_0 or WEIGHTS_0");
                    }
                    cgltf_uint ids[4]{};
                    float w[4]{};
                    if (!cgltf_accessor_read_uint(joints, i, ids, 4) ||
                        !cgltf_accessor_read_float(weights, i, w, 4)) {
                        throw std::runtime_error("skin accessor decode failed");
                    }
                    Vec3 p{};
                    double sum = 0;
                    for (int k = 0; k < 4; k++) {
                        if (!std::isfinite(w[k]) || w[k] < 0 || ids[k] >= palette.size()) {
                            throw std::runtime_error("invalid skin influence");
                        }
                        if (w[k] > 0) {
                            auto q = point(palette[ids[k]], v);
                            p.x += q.x * w[k];
                            p.y += q.y * w[k];
                            p.z += q.z * w[k];
                            sum += w[k];
                        }
                    }
                    if (sum < 1e-6) {
                        throw std::runtime_error("unweighted skin vertex");
                    }
                    mesh.positions.push_back({p.x / sum, p.y / sum, p.z / sum});
                } else {
                    Matrix matrix;
                    std::copy(world, world + 16, matrix.begin());
                    mesh.positions.push_back(point(matrix, v));
                }
            }
            size_t count = primitive.indices ? primitive.indices->count : position->count;
            if (count % 3 || count > 6000000 || triangles + count > 6000000) {
                throw std::runtime_error("model exceeds triangle budget");
            }
            triangles += count;
            for (size_t i = 0; i < count; i++) {
                size_t index =
                    primitive.indices ? cgltf_accessor_read_index(primitive.indices, i) : i;
                if (index >= position->count) {
                    throw std::runtime_error("index outside primitive");
                }
                mesh.triangles.push_back(base + uint32_t(index));
            }
            for (size_t i = 0; i < count / 3; i++) {
                mesh.faceMaterials.push_back(primitive.material && primitive.material->name
                                                 ? primitive.material->name
                                                 : "unassigned");
                mesh.faceIDs.push_back(uint32_t(mesh.faceIDs.size()));
                mesh.cutFaces.push_back(0);
            }
        }
    }
    if (mesh.positions.empty()) {
        throw std::runtime_error("model has no meshes");
    }
    Vec3 lo = mesh.positions[0], hi = lo;
    for (auto v : mesh.positions) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
    Vec3 c{(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2};
    sockets["center"] = {c};
    sockets["top"] = {{c.x, hi.y, c.z}};
    sockets["bottom"] = {{c.x, lo.y, c.z}, {0, -1, 0}};
    if (projection) {
        projection->positions = mesh.positions;
        projection->indices = mesh.triangles;
    }
    return {std::move(mesh), std::move(sockets), {}};
}

Mesh detail::restSceneMesh(const SceneNodes& nodes) {
    return geometry(nodes).mesh;
}

Asset importGLB(const std::string& path, const std::string& clip, double seconds, bool loop) {
    return importGLB(path, clip, seconds, loop, false);
}

Asset importGLB(const std::string& path, const std::string& clip, double seconds, bool loop,
                bool reprojectPBR) {
    auto data = detail::readSceneDocument(path);
    if (!clip.empty()) {
        const auto& animation = findAnimation(data.get(), clip);
        detail::validateAnimationTimeline(animation);
        animate(&animation, seconds, loop);
    }
    auto projection = reprojectPBR ? std::make_shared<SourceTexturedMesh>() : nullptr;
    auto asset = geometry(detail::activeSceneNodes(*data), false, projection.get());
    asset.reprojectSource = std::move(projection);
    return asset;
}

J auditGLBMotion(const std::string& path, const std::string& clip) {
    return auditGLBMotion(path, clip, RetargetOptions{}.maxWristBendDeg);
}

J auditGLBMotion(const std::string& path, const std::string& clip, double maxWristBendDeg) {
    auto data = detail::readSceneDocument(path);
    const auto& animation = findAnimation(data.get(), clip);
    if (data->skins_count == 0)
        throw std::invalid_argument("motion-check requires a skinned model");
    detail::WristAudit wrists(maxWristBendDeg);
    auto position = [&](int node) {
        cgltf_float world[16];
        cgltf_node_transform_world(&data->nodes[node], world);
        return Vec3{world[12], world[13], world[14]};
    };
    const auto nodes = detail::activeSceneNodes(*data);
    std::set<const cgltf_skin*> audited;
    for (const auto* node : nodes) {
        if (!node->mesh || !node->skin || !audited.insert(node->skin).second)
            continue;
        const auto& skin = *node->skin;
        std::set<const cgltf_node*> members(skin.joints, skin.joints + skin.joints_count);
        std::vector<detail::MotionJoint> joints;
        for (size_t j = 0; j < skin.joints_count; ++j) {
            const auto* node = skin.joints[j];
            const auto* parent = node->parent;
            while (parent && !members.contains(parent))
                parent = parent->parent;
            joints.push_back({int(node - data->nodes), parent ? int(parent - data->nodes) : -1,
                              node->name ? node->name : ""});
        }
        wrists.addSkin(joints, position);
    }
    auto rest = geometry(nodes, true).mesh;
    std::set<double> keys;
    detail::validateAnimationTimeline(animation, &keys);
    auto times = keys;
    for (auto i = std::next(keys.begin()); i != keys.end(); ++i)
        times.insert((*std::prev(i) + *i) * 0.5);

    auto distance = [](Vec3 a, Vec3 b) {
        double x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
        return std::sqrt(x * x + y * y + z * z);
    };
    Vec3 lo = rest.positions.front(), hi = lo;
    for (Vec3 v : rest.positions) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
            throw std::runtime_error("non-finite bind pose");
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
    double extent = distance(hi, lo);
    struct Edge {
        uint32_t a, b;
        double length;
    };
    std::set<std::pair<uint32_t, uint32_t>> seen;
    std::vector<Edge> edges;
    for (size_t t = 0; t < rest.triangles.size(); t += 3) {
        for (size_t k = 0; k < 3; ++k) {
            auto [a, b] = std::minmax(rest.triangles[t + k], rest.triangles[t + (k + 1) % 3]);
            if (!seen.emplace(a, b).second)
                continue;
            double length = distance(rest.positions[a], rest.positions[b]);
            if (length > extent * 0.0001)
                edges.push_back({a, b, length});
        }
    }
    if (edges.empty())
        throw std::runtime_error("model has no measurable triangle edges");
    double worstFraction = 0, maxRatio = 1, minRatio = 1, maxTravel = 0, worstTime = 0;
    size_t torn = 0, nonFinite = 0;
    std::vector<Vec3> firstPose;
    double endpointDelta = 0;
    J mostStretched, mostCompressed, tornEdges = J::array();
    size_t keyIndex = 0;
    for (double t : times) {
        animate(&animation, t, false);
        const bool atKey = keys.contains(t);
        if (atKey && t > *keys.begin())
            ++keyIndex;
        wrists.observe(position, keyIndex, t, atKey);
        auto mesh = geometry(nodes, true).mesh;
        if (t == *times.begin())
            firstPose = mesh.positions;
        for (size_t v = 0; v < mesh.positions.size(); ++v) {
            if (t == *times.rbegin())
                endpointDelta = std::max(endpointDelta, distance(firstPose[v], mesh.positions[v]));
            auto p = mesh.positions[v];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                ++nonFinite;
            else
                maxTravel = std::max(maxTravel, distance(p, rest.positions[v]));
        }
        size_t extreme = 0, tears = 0;
        J tearsHere = J::array();
        for (const auto& e : edges) {
            double length = distance(mesh.positions[e.a], mesh.positions[e.b]);
            double ratio = length / e.length;
            if (ratio > maxRatio) {
                maxRatio = ratio;
                mostStretched = {{"vertices", {e.a, e.b}},
                                 {"time_s", t},
                                 {"rest_length_m", e.length},
                                 {"posed_length_m", length}};
            }
            if (ratio < minRatio) {
                minRatio = ratio;
                mostCompressed = {{"vertices", {e.a, e.b}},
                                  {"time_s", t},
                                  {"rest_length_m", e.length},
                                  {"posed_length_m", length}};
            }
            if (ratio < 0.3 || ratio > 3.0)
                ++extreme;
            if (ratio > 4 && length - e.length > extent * 0.06) {
                ++tears;
                if (tearsHere.size() < 24) {
                    const Vec3 a = rest.positions[e.a], b = rest.positions[e.b];
                    tearsHere.push_back({{"vertices", {e.a, e.b}},
                                         {"rest_positions_m", {{a.x, a.y, a.z}, {b.x, b.y, b.z}}},
                                         {"rest_length_m", e.length},
                                         {"posed_length_m", length},
                                         {"time_s", t}});
                }
            }
        }
        if (tears > torn)
            tornEdges = std::move(tearsHere);
        double fraction = double(extreme) / double(edges.size());
        if (fraction > worstFraction) {
            worstFraction = fraction;
            worstTime = t;
        }
        torn = std::max(torn, tears);
    }
    return {{"schema", "forge.motion_deformation/1"},
            {"clip", animation.name ? animation.name : clip},
            {"samples", times.size()},
            {"sampling", "all channel keys and interval midpoints"},
            {"vertices", rest.positions.size()},
            {"unique_edges_checked", edges.size()},
            {"min_edge_ratio", minRatio},
            {"max_edge_ratio", maxRatio},
            {"worst_extreme_edge_fraction", worstFraction},
            {"most_stretched_edge", mostStretched},
            {"most_compressed_edge", mostCompressed},
            {"endpoint_max_vertex_delta_m", endpointDelta},
            {"worst_fraction_time_s", worstTime},
            {"max_large_tears_in_one_pose", torn},
            {"torn_edges", tornEdges},
            {"nonfinite_vertex_samples", nonFinite},
            {"max_displacement_from_rest_m", maxTravel},
            {"wrist_bend", wrists.report(animation.name ? animation.name : clip)},
            {"valid", !nonFinite && !torn && worstFraction <= 0.01 && wrists.valid()}};
}

SourceTexturedMesh extractGLBTexturedSurface(const std::string& path) {
    auto asset = importGLB(path, "", 0, false, true);
    return std::move(*asset.reprojectSource);
}

Metrics restBoundsGLB(const std::string& path) {
    struct CacheEntry {
        std::uintmax_t size{};
        fs::file_time_type mtime{};
        Metrics metrics{};
    };
    static std::mutex mtx;
    static std::map<std::string, CacheEntry> cache;
    fs::path absPath = fs::weakly_canonical(path);
    std::string key = absPath.string();
    auto sz = fs::file_size(absPath);
    auto mt = fs::last_write_time(absPath);
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = cache.find(key);
        if (it != cache.end() && it->second.size == sz && it->second.mtime == mt) {
            return it->second.metrics;
        }
    }
    auto rest = importGLB(key);
    auto m = inspect(rest.mesh);
    {
        std::lock_guard<std::mutex> lock(mtx);
        cache[key] = {sz, mt, m};
    }
    return m;
}

J describeGLB(const std::string& path) {
    auto data = detail::readSceneDocument(path);
    J clips = J::array();
    for (size_t i = 0; i < data->animations_count; i++) {
        auto& clip = data->animations[i];
        float duration = 0;
        for (size_t j = 0; j < clip.samplers_count; j++) {
            auto* input = clip.samplers[j].input;
            if (input && input->count) {
                float end;
                cgltf_accessor_read_float(input, input->count - 1, &end, 1);
                duration = std::max(duration, end);
            }
        }
        clips.push_back({{"name", clip.name ? clip.name : std::to_string(i)},
                         {"duration", duration},
                         {"channels", clip.channels_count}});
    }
    return {{"animations", clips},
            {"nodes", data->nodes_count},
            {"skins", data->skins_count},
            {"meshes", data->meshes_count}};
}

J prepareGLB(const std::string& path, const std::string& destination, double targetHeight) {
    if (!std::isfinite(targetHeight) || targetHeight < 0) {
        throw std::invalid_argument("invalid target height");
    }
    fs::path out = destination;
    auto pending = out;
    pending += ".pending";
    for (const auto& writePath : {out, pending}) {
        if (fs::exists(writePath) && fs::equivalent(path, writePath))
            throw std::invalid_argument("prepared GLB output must be separate from its source");
    }
    auto data = detail::readSceneDocument(path);
    auto a = geometry(detail::activeSceneNodes(*data));
    auto lo = a.mesh.positions[0], hi = lo;
    for (auto v : a.mesh.positions) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
    }
    double scale = targetHeight > 0 ? targetHeight / std::max(.00001, hi.y - lo.y) : 1;
    std::ifstream in(path, std::ios::binary);
    uint32_t h[5]{};
    in.read(reinterpret_cast<char*>(h), 20);
    if (!in || h[0] != 0x46546c67 || h[1] != 2 || h[3] > 64 * 1024 * 1024 || h[4] != 0x4e4f534a) {
        throw std::runtime_error("normalization requires binary GLB 2.0");
    }
    std::string json(h[3], ' ');
    in.read(json.data(), json.size());
    J root = J::parse(json);
    std::vector<char> tail((std::istreambuf_iterator<char>(in)), {});
    if (data->scenes_count == 0) {
        J roots = J::array();
        for (size_t i = 0; i < data->nodes_count; ++i)
            if (!data->nodes[i].parent)
                roots.push_back(i);
        root["scenes"] = J::array({{{"nodes", roots}}});
        root["scene"] = 0;
    }
    // A root can appear in several scenes, but a node can only have one parent.
    std::map<size_t, size_t> wrappers;
    for (auto& scene : root["scenes"]) {
        if (!scene.contains("nodes"))
            continue;
        for (auto& id : scene.at("nodes")) {
            auto [it, inserted] = wrappers.emplace(id.get<size_t>(), root["nodes"].size());
            if (inserted)
                root["nodes"].push_back({{"name", "Forge normalization"},
                                         {"children", J::array({id})},
                                         {"scale", {scale, scale, scale}},
                                         {"translation", {0, -lo.y * scale, 0}}});
            id = it->second;
        }
    }
    json = root.dump();
    while (json.size() % 4) {
        json += ' ';
    }
    h[2] = uint32_t(20 + json.size() + tail.size());
    h[3] = uint32_t(json.size());
    if (out.has_parent_path()) {
        fs::create_directories(out.parent_path());
    }
    std::ofstream f(pending, std::ios::binary);
    f.write(reinterpret_cast<char*>(h), 20);
    f.write(json.data(), json.size());
    f.write(tail.data(), tail.size());
    f.close();
    if (!f) {
        throw std::runtime_error("GLB write failed");
    }
    forge::renameReplacing(pending, out);
    J clips = J::array();
    for (size_t i = 0; i < data->animations_count; i++) {
        clips.push_back({{"name", data->animations[i].name ? data->animations[i].name : "unnamed"},
                         {"channels", data->animations[i].channels_count}});
    }
    size_t bones = 0;
    for (size_t i = 0; i < data->skins_count; i++) {
        bones += data->skins[i].joints_count;
    }
    return {{"backend", "native C++20/cgltf"},
            {"source", fs::absolute(path).string()},
            {"prepared_glb", fs::absolute(out).string()},
            {"normalization_scale", scale},
            {"source_bounds_m", {{lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}}},
            {"meshes", data->meshes_count},
            {"bones", bones},
            {"animations", clips},
            {"preserves_embedded_materials_skins_animations", true},
            {"visual_approval", false},
            {"limitations",
             {"rest geometry used for bounds; animated deformation not evaluated by this importer",
              "GPU preview and retargeting are separate stages"}}};
}

void writeMeshGLB(const Mesh& mesh, const std::string& path, bool replace,
                  const std::vector<MorphTarget>& morphTargets) {
    if (mesh.positions.empty() || mesh.triangles.empty() || mesh.triangles.size() % 3) {
        throw std::invalid_argument("cannot write empty or invalid mesh to GLB");
    }
    fs::path dest(path);
    if (dest.empty()) {
        throw std::invalid_argument("empty GLB destination");
    }
    if (!replace && fs::exists(dest)) {
        throw std::invalid_argument("GLB destination exists");
    }
    if (dest.has_parent_path()) {
        fs::create_directories(dest.parent_path());
    }

    size_t nf = mesh.triangles.size() / 3;
    std::map<std::string, std::vector<size_t>> matGroups;
    for (size_t f = 0; f < nf; f++) {
        std::string mat = f < mesh.faceMaterials.size() ? mesh.faceMaterials[f] : "unassigned";
        matGroups[mat].push_back(f);
    }

    std::vector<uint8_t> bin;
    auto pad4 = [&]() {
        while (bin.size() % 4) {
            bin.push_back(0);
        }
    };
    auto appendBytes = [&](const void* ptr, size_t len) -> std::pair<size_t, size_t> {
        pad4();
        size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + len);
        return {off, len};
    };

    J bufferViews = J::array();
    J accessors = J::array();
    J materials = J::array();
    J primitives = J::array();

    for (const auto& [matName, faces] : matGroups) {
        MaterialSpec spec = lookupMaterial(matName);
        size_t matIndex = materials.size();
        materials.push_back(
            {{"name", matName},
             {"pbrMetallicRoughness",
              {{"baseColorFactor", {spec.albedo[0], spec.albedo[1], spec.albedo[2], 1.0f}},
               {"metallicFactor", spec.metallic},
               {"roughnessFactor", spec.roughness}}}});

        std::vector<float> posBuf, normBuf;
        std::vector<uint32_t> idxBuf, origVertMap;
        posBuf.reserve(faces.size() * 9);
        normBuf.reserve(faces.size() * 9);
        idxBuf.reserve(faces.size() * 3);
        origVertMap.reserve(faces.size() * 3);

        std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
        std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};

        for (size_t face : faces) {
            uint32_t triIdx[3] = {mesh.triangles[face * 3], mesh.triangles[face * 3 + 1],
                                  mesh.triangles[face * 3 + 2]};
            Vec3 a = mesh.positions[triIdx[0]];
            Vec3 b = mesh.positions[triIdx[1]];
            Vec3 c = mesh.positions[triIdx[2]];
            Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z};
            Vec3 ac{c.x - a.x, c.y - a.y, c.z - a.z};
            Vec3 cr{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z,
                    ab.x * ac.y - ab.y * ac.x};
            double nl = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
            Vec3 n = nl > 1e-12 ? Vec3{cr.x / nl, cr.y / nl, cr.z / nl} : Vec3{0, 1, 0};
            const Vec3 pts[3] = {a, b, c};
            for (int k = 0; k < 3; k++) {
                const Vec3& p = pts[k];
                uint32_t vIdx = uint32_t(posBuf.size() / 3);
                float fx = float(p.x), fy = float(p.y), fz = float(p.z);
                posBuf.insert(posBuf.end(), {fx, fy, fz});
                normBuf.insert(normBuf.end(), {float(n.x), float(n.y), float(n.z)});
                idxBuf.push_back(vIdx);
                origVertMap.push_back(triIdx[k]);
                lo = {std::min(lo[0], fx), std::min(lo[1], fy), std::min(lo[2], fz)};
                hi = {std::max(hi[0], fx), std::max(hi[1], fy), std::max(hi[2], fz)};
            }
        }

        auto [posOff, posLen] = appendBytes(posBuf.data(), posBuf.size() * sizeof(float));
        size_t posView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", posLen}, {"target", 34962}});
        size_t posAcc = accessors.size();
        accessors.push_back({{"bufferView", posView},
                             {"componentType", 5126},
                             {"count", posBuf.size() / 3},
                             {"type", "VEC3"},
                             {"min", {lo[0], lo[1], lo[2]}},
                             {"max", {hi[0], hi[1], hi[2]}}});

        auto [normOff, normLen] = appendBytes(normBuf.data(), normBuf.size() * sizeof(float));
        size_t normView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", normOff}, {"byteLength", normLen}, {"target", 34962}});
        size_t normAcc = accessors.size();
        accessors.push_back({{"bufferView", normView},
                             {"componentType", 5126},
                             {"count", normBuf.size() / 3},
                             {"type", "VEC3"}});

        auto [idxOff, idxLen] = appendBytes(idxBuf.data(), idxBuf.size() * sizeof(uint32_t));
        size_t idxView = bufferViews.size();
        bufferViews.push_back(
            {{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxLen}, {"target", 34963}});
        size_t idxAcc = accessors.size();
        accessors.push_back({{"bufferView", idxView},
                             {"componentType", 5125},
                             {"count", idxBuf.size()},
                             {"type", "SCALAR"}});

        J primObj = {{"attributes", {{"POSITION", posAcc}, {"NORMAL", normAcc}}},
                     {"indices", idxAcc},
                     {"material", matIndex}};
        if (!morphTargets.empty()) {
            size_t primNv = origVertMap.size();
            J pTargets = J::array();
            for (const auto& mt : morphTargets) {
                std::map<uint32_t, Vec3> deltaByOrig;
                for (size_t k = 0; k < mt.sparseIndices.size(); k++) {
                    deltaByOrig[mt.sparseIndices[k]] = mt.positionDeltas[k];
                }
                std::vector<uint32_t> spIdx;
                std::vector<float> spVal;
                std::array<float, 3> mLo{0.0f, 0.0f, 0.0f}, mHi{0.0f, 0.0f, 0.0f};
                for (uint32_t pv = 0; pv < primNv; pv++) {
                    auto it = deltaByOrig.find(origVertMap[pv]);
                    if (it != deltaByOrig.end()) {
                        float dx = float(it->second.x);
                        float dy = float(it->second.y);
                        float dz = float(it->second.z);
                        spIdx.push_back(pv);
                        spVal.insert(spVal.end(), {dx, dy, dz});
                        mLo = {std::min(mLo[0], dx), std::min(mLo[1], dy), std::min(mLo[2], dz)};
                        mHi = {std::max(mHi[0], dx), std::max(mHi[1], dy), std::max(mHi[2], dz)};
                    }
                }
                size_t mAcc = accessors.size();
                if (!spIdx.empty()) {
                    auto [iOff, iLen] = appendBytes(spIdx.data(), spIdx.size() * sizeof(uint32_t));
                    size_t iBv = bufferViews.size();
                    bufferViews.push_back(
                        {{"buffer", 0}, {"byteOffset", iOff}, {"byteLength", iLen}});
                    auto [vOff, vLen] = appendBytes(spVal.data(), spVal.size() * sizeof(float));
                    size_t vBv = bufferViews.size();
                    bufferViews.push_back(
                        {{"buffer", 0}, {"byteOffset", vOff}, {"byteLength", vLen}});
                    accessors.push_back(
                        {{"componentType", 5126},
                         {"count", primNv},
                         {"type", "VEC3"},
                         {"min", {mLo[0], mLo[1], mLo[2]}},
                         {"max", {mHi[0], mHi[1], mHi[2]}},
                         {"sparse",
                          {{"count", spIdx.size()},
                           {"indices", {{"bufferView", iBv}, {"componentType", 5125}}},
                           {"values", {{"bufferView", vBv}}}}}});
                } else {
                    std::vector<float> zeroVec(3, 0.0f);
                    uint32_t zeroIdx = 0;
                    auto [iOff, iLen] = appendBytes(&zeroIdx, sizeof(uint32_t));
                    size_t iBv = bufferViews.size();
                    bufferViews.push_back(
                        {{"buffer", 0}, {"byteOffset", iOff}, {"byteLength", iLen}});
                    auto [vOff, vLen] = appendBytes(zeroVec.data(), 3 * sizeof(float));
                    size_t vBv = bufferViews.size();
                    bufferViews.push_back(
                        {{"buffer", 0}, {"byteOffset", vOff}, {"byteLength", vLen}});
                    accessors.push_back(
                        {{"componentType", 5126},
                         {"count", primNv},
                         {"type", "VEC3"},
                         {"min", {0.0f, 0.0f, 0.0f}},
                         {"max", {0.0f, 0.0f, 0.0f}},
                         {"sparse",
                          {{"count", 1},
                           {"indices", {{"bufferView", iBv}, {"componentType", 5125}}},
                           {"values", {{"bufferView", vBv}}}}}});
                }
                pTargets.push_back({{"POSITION", mAcc}});
            }
            primObj["targets"] = pTargets;
        }
        primitives.push_back(primObj);
    }

    pad4();
    J meshObj = {{"name", dest.stem().string()}, {"primitives", primitives}};
    if (!morphTargets.empty()) {
        J wArr = J::array(), nArr = J::array();
        for (const auto& mt : morphTargets) {
            wArr.push_back(mt.defaultWeight);
            nArr.push_back(mt.name);
        }
        meshObj["weights"] = wArr;
        meshObj["extras"] = {{"targetNames", nArr}};
    }
    J root = {{"asset", {{"version", "2.0"}, {"generator", "Forge 0.4"}}},
              {"scene", 0},
              {"scenes", J::array({J{{"nodes", {0}}}})},
              {"nodes", J::array({J{{"name", dest.stem().string()}, {"mesh", 0}}})},
              {"meshes", J::array({meshObj})},
              {"materials", materials},
              {"buffers", J::array({J{{"byteLength", bin.size()}}})},
              {"bufferViews", bufferViews},
              {"accessors", accessors}};

    std::string json = root.dump();
    while (json.size() % 4) {
        json += ' ';
    }
    uint32_t header[5] = {0x46546c67u, 2u, uint32_t(28 + json.size() + bin.size()),
                          uint32_t(json.size()), 0x4e4f534au};
    uint32_t binHeader[2] = {uint32_t(bin.size()), 0x004e4942u};

    auto pending = dest;
    pending += ".pending";
    std::ofstream out(pending, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(json.data(), std::streamsize(json.size()));
    out.write(reinterpret_cast<const char*>(binHeader), sizeof(binHeader));
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("failed writing GLB: " + dest.string());
    }
    forge::renameReplacing(pending, dest);
}

void writeBakedPBRGLB(const UnwrappedMesh& mesh, const std::vector<uint8_t>& baseColorPNG,
                      const std::vector<uint8_t>& normalPNG, const std::vector<uint8_t>& ormPNG,
                      const std::string& path, bool replace,
                      const std::vector<uint8_t>& emissivePNG) {
    if (mesh.positions.empty() || mesh.triangles.empty() || baseColorPNG.empty() ||
        normalPNG.empty() || ormPNG.empty()) {
        throw std::invalid_argument("cannot write baked PBR GLB with empty geometry or maps");
    }
    fs::path dest(path);
    if (!replace && fs::exists(dest)) {
        throw std::invalid_argument("baked PBR GLB destination exists");
    }
    if (dest.has_parent_path()) {
        fs::create_directories(dest.parent_path());
    }

    std::vector<uint8_t> bin;
    auto pad4 = [&]() {
        while (bin.size() % 4) {
            bin.push_back(0);
        }
    };
    auto appendRaw = [&](const void* ptr, size_t len) -> std::pair<size_t, size_t> {
        pad4();
        size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + len);
        return {off, len};
    };

    size_t nv = mesh.positions.size();
    std::vector<float> posBuf(nv * 3), normBuf(nv * 3), uvBuf(nv * 2), tanBuf(nv * 4);
    std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
    std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < nv; i++) {
        float px = float(mesh.positions[i].x);
        float py = float(mesh.positions[i].y);
        float pz = float(mesh.positions[i].z);
        posBuf[i * 3] = px;
        posBuf[i * 3 + 1] = py;
        posBuf[i * 3 + 2] = pz;
        lo = {std::min(lo[0], px), std::min(lo[1], py), std::min(lo[2], pz)};
        hi = {std::max(hi[0], px), std::max(hi[1], py), std::max(hi[2], pz)};
        normBuf[i * 3] = float(mesh.normals[i].x);
        normBuf[i * 3 + 1] = float(mesh.normals[i].y);
        normBuf[i * 3 + 2] = float(mesh.normals[i].z);
        uvBuf[i * 2] = mesh.uvs[i][0];
        uvBuf[i * 2 + 1] = mesh.uvs[i][1];
        std::copy_n(mesh.tangents[i].begin(), 4, tanBuf.data() + i * 4);
    }

    J bufferViews = J::array();
    J accessors = J::array();
    auto addView = [&](const void* ptr, size_t len, int target = 0) -> size_t {
        auto [off, blen] = appendRaw(ptr, len);
        size_t idx = bufferViews.size();
        J bv = {{"buffer", 0}, {"byteOffset", off}, {"byteLength", blen}};
        if (target != 0) {
            bv["target"] = target;
        }
        bufferViews.push_back(bv);
        return idx;
    };

    size_t posView = addView(posBuf.data(), posBuf.size() * sizeof(float), 34962);
    accessors.push_back({{"bufferView", posView},
                         {"componentType", 5126},
                         {"count", nv},
                         {"type", "VEC3"},
                         {"min", {lo[0], lo[1], lo[2]}},
                         {"max", {hi[0], hi[1], hi[2]}}});
    size_t normView = addView(normBuf.data(), normBuf.size() * sizeof(float), 34962);
    accessors.push_back(
        {{"bufferView", normView}, {"componentType", 5126}, {"count", nv}, {"type", "VEC3"}});
    size_t tanView = addView(tanBuf.data(), tanBuf.size() * sizeof(float), 34962);
    accessors.push_back(
        {{"bufferView", tanView}, {"componentType", 5126}, {"count", nv}, {"type", "VEC4"}});
    size_t uvView = addView(uvBuf.data(), uvBuf.size() * sizeof(float), 34962);
    accessors.push_back(
        {{"bufferView", uvView}, {"componentType", 5126}, {"count", nv}, {"type", "VEC2"}});
    size_t idxView =
        addView(mesh.triangles.data(), mesh.triangles.size() * sizeof(uint32_t), 34963);
    accessors.push_back({{"bufferView", idxView},
                         {"componentType", 5125},
                         {"count", mesh.triangles.size()},
                         {"type", "SCALAR"}});

    size_t baseImgView = addView(baseColorPNG.data(), baseColorPNG.size());
    size_t normImgView = addView(normalPNG.data(), normalPNG.size());
    size_t ormImgView = addView(ormPNG.data(), ormPNG.size());

    J images = J::array({J{{"bufferView", baseImgView}, {"mimeType", "image/png"}},
                         J{{"bufferView", normImgView}, {"mimeType", "image/png"}},
                         J{{"bufferView", ormImgView}, {"mimeType", "image/png"}}});
    J textures = J::array({J{{"sampler", 0}, {"source", 0}}, J{{"sampler", 0}, {"source", 1}},
                           J{{"sampler", 0}, {"source", 2}}});
    J matDef = {{"name", dest.stem().string() + "_pbr"},
                {"pbrMetallicRoughness",
                 {{"baseColorTexture", {{"index", 0}}},
                  {"metallicRoughnessTexture", {{"index", 2}}},
                  {"metallicFactor", 1.0},
                  {"roughnessFactor", 1.0}}},
                {"normalTexture", {{"index", 1}}},
                {"occlusionTexture", {{"index", 2}}}};
    if (!emissivePNG.empty()) {
        size_t emImgView = addView(emissivePNG.data(), emissivePNG.size());
        images.push_back({{"bufferView", emImgView}, {"mimeType", "image/png"}});
        textures.push_back({{"sampler", 0}, {"source", 3}});
        matDef["emissiveTexture"] = {{"index", 3}};
        matDef["emissiveFactor"] = {1.0, 1.0, 1.0};
    }

    pad4();
    J root = {
        {"asset", {{"version", "2.0"}, {"generator", "Forge 0.4 Raytraced PBR Baker"}}},
        {"scene", 0},
        {"scenes", J::array({J{{"nodes", {0}}}})},
        {"nodes", J::array({J{{"name", dest.stem().string()}, {"mesh", 0}}})},
        {"meshes",
         J::array(
             {J{{"name", dest.stem().string()},
                {"primitives",
                 J::array({J{{"attributes",
                              {{"POSITION", 0}, {"NORMAL", 1}, {"TANGENT", 2}, {"TEXCOORD_0", 3}}},
                             {"indices", 4},
                             {"material", 0}}})}}})},
        {"samplers",
         J::array(
             {J{{"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", 10497}, {"wrapT", 10497}}})},
        {"images", images},
        {"textures", textures},
        {"materials", J::array({matDef})},
        {"buffers", J::array({J{{"byteLength", bin.size()}}})},
        {"bufferViews", bufferViews},
        {"accessors", accessors}};

    std::string json = root.dump();
    while (json.size() % 4) {
        json += ' ';
    }
    uint32_t header[5] = {0x46546c67u, 2u, uint32_t(28 + json.size() + bin.size()),
                          uint32_t(json.size()), 0x4e4f534au};
    uint32_t binHeader[2] = {uint32_t(bin.size()), 0x004e4942u};
    auto pending = dest;
    pending += ".pending";
    std::ofstream out(pending, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(json.data(), std::streamsize(json.size()));
    out.write(reinterpret_cast<const char*>(binHeader), sizeof(binHeader));
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("failed writing baked PBR GLB: " + dest.string());
    }
    forge::renameReplacing(pending, dest);
}
} // namespace forge
