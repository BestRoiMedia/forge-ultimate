#include "forge/Portable.hpp"
#include "forge/FBX.hpp"
#include "ufbx.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

bool isFBXPath(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return ext == ".fbx";
}

J convertFBXMotionToGLB(const std::string& fbxPath, const std::string& glbPath,
                        const std::string& clip, double fps) {
    if (!std::isfinite(fps) || fps < 1 || fps > 240)
        throw std::invalid_argument("FBX sampling rate must be between 1 and 240 frames per second");
    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    ufbx_error error{};
    using Scene = std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)>;
    Scene scene(ufbx_load_file(fbxPath.c_str(), &opts, &error), ufbx_free_scene);
    if (!scene)
        throw std::runtime_error("cannot read FBX '" + fbxPath + "': " +
                                 std::string(error.description.data, error.description.length));
    if (scene->anim_stacks.count == 0)
        throw std::invalid_argument("FBX contains no animations: " + fbxPath);
    const ufbx_anim_stack* stack = scene->anim_stacks.data[0];
    if (!clip.empty()) {
        stack = nullptr;
        for (size_t i = 0; i < scene->anim_stacks.count; ++i) {
            const auto* candidate = scene->anim_stacks.data[i];
            if (clip == std::string(candidate->name.data, candidate->name.length) ||
                clip == std::to_string(i))
                stack = candidate;
        }
        if (!stack)
            throw std::invalid_argument("FBX clip not found: " + clip);
    }
    const double begin = stack->time_begin, duration = stack->time_end - stack->time_begin;
    if (!(duration > 0) || !std::isfinite(duration) || duration > 3600)
        throw std::invalid_argument("FBX animation has no usable length: " + fbxPath);
    const size_t frames = std::max<size_t>(2, size_t(std::llround(duration * fps)) + 1);
    const size_t nodes = scene->nodes.count;
    if (nodes == 0 || nodes > 4096)
        throw std::invalid_argument("FBX has an unsupported number of nodes: " + fbxPath);

    // Read each node's world position and rotation, where the file's units and axes are
    // already resolved, and rebuild rigid parent-relative transforms from those.
    struct Rigid {
        double p[3], q[4];
    };
    auto rotate = [](const double q[4], const double v[3], double out[3]) {
        const double t[3] = {2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]),
                             2 * (q[0] * v[1] - q[1] * v[0])};
        out[0] = v[0] + q[3] * t[0] + q[1] * t[2] - q[2] * t[1];
        out[1] = v[1] + q[3] * t[1] + q[2] * t[0] - q[0] * t[2];
        out[2] = v[2] + q[3] * t[2] + q[0] * t[1] - q[1] * t[0];
    };
    auto locals = [&](const ufbx_scene* posed) {
        std::vector<Rigid> world(nodes), local(nodes);
        for (size_t n = 0; n < nodes; ++n) {
            const ufbx_transform t = ufbx_matrix_to_transform(&posed->nodes.data[n]->node_to_world);
            double q[4] = {t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w};
            const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            if (!(length > 1e-9) || !std::isfinite(t.translation.x + t.translation.y + t.translation.z + length))
                throw std::runtime_error("FBX animation has a nonfinite transform: " + fbxPath);
            world[n] = {{t.translation.x, t.translation.y, t.translation.z},
                        {q[0] / length, q[1] / length, q[2] / length, q[3] / length}};
        }
        for (size_t n = 0; n < nodes; ++n) {
            const ufbx_node* parent = posed->nodes.data[n]->parent;
            if (!parent) {
                local[n] = world[n];
                continue;
            }
            const Rigid& up = world[parent->typed_id];
            const double inverse[4] = {-up.q[0], -up.q[1], -up.q[2], up.q[3]};
            const double offset[3] = {world[n].p[0] - up.p[0], world[n].p[1] - up.p[1],
                                      world[n].p[2] - up.p[2]};
            rotate(inverse, offset, local[n].p);
            const double* a = inverse;
            const double* b = world[n].q;
            local[n].q[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
            local[n].q[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
            local[n].q[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
            local[n].q[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
        }
        return local;
    };
    const std::vector<Rigid> rest = locals(scene.get());

    // times, then per node: translations and rotations
    std::vector<float> times(frames), translations(nodes * frames * 3), rotations(nodes * frames * 4);
    for (size_t f = 0; f < frames; ++f) {
        const double t = duration * double(f) / double(frames - 1);
        times[f] = float(t);
        Scene posed(ufbx_evaluate_scene(scene.get(), stack->anim, begin + t, nullptr, &error),
                    ufbx_free_scene);
        if (!posed)
            throw std::runtime_error("FBX animation evaluation failed: " + fbxPath);
        const std::vector<Rigid> pose = locals(posed.get());
        for (size_t n = 0; n < nodes; ++n) {
            const double* p = pose[n].p;
            const double* q = pose[n].q;
            const double length = 1.0;
            for (size_t k = 0; k < 3; ++k)
                translations[(n * frames + f) * 3 + k] = float(p[k]);
            // Keep each track on one side of the quaternion sphere.
            float* out = &rotations[(n * frames + f) * 4];
            double sign = 1;
            if (f > 0) {
                const float* previous = out - 4;
                if (previous[0] * q[0] + previous[1] * q[1] + previous[2] * q[2] + previous[3] * q[3] < 0)
                    sign = -1;
            }
            for (size_t k = 0; k < 4; ++k)
                out[k] = float(sign * q[k] / length);
        }
    }

    J gltf = {{"asset", {{"version", "2.0"}, {"generator", "Forge FBX motion import"}}},
              {"scene", 0}};
    J nodeList = J::array(), roots = J::array();
    for (size_t n = 0; n < nodes; ++n) {
        const ufbx_node* node = scene->nodes.data[n];
        std::string name(node->name.data, node->name.length);
        J entry = {{"name", name.empty() ? (node->is_root ? "fbx_root" : "node" + std::to_string(n)) : name},
                   {"translation", {rest[n].p[0], rest[n].p[1], rest[n].p[2]}},
                   {"rotation", {rest[n].q[0], rest[n].q[1], rest[n].q[2], rest[n].q[3]}}};
        J children = J::array();
        for (size_t c = 0; c < node->children.count; ++c)
            children.push_back(node->children.data[c]->typed_id);
        if (!children.empty())
            entry["children"] = children;
        if (!node->parent)
            roots.push_back(n);
        nodeList.push_back(std::move(entry));
    }
    gltf["nodes"] = nodeList;
    gltf["scenes"] = J::array({{{"nodes", roots}}});

    const size_t timeBytes = frames * 4, translationBytes = translations.size() * 4,
                 rotationBytes = rotations.size() * 4;
    gltf["buffers"] = J::array({{{"byteLength", timeBytes + translationBytes + rotationBytes}}});
    gltf["bufferViews"] = J::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", timeBytes}},
                                    {{"buffer", 0}, {"byteOffset", timeBytes}, {"byteLength", translationBytes}},
                                    {{"buffer", 0}, {"byteOffset", timeBytes + translationBytes}, {"byteLength", rotationBytes}}});
    J accessors = J::array(), samplers = J::array(), channels = J::array();
    accessors.push_back({{"bufferView", 0}, {"componentType", 5126}, {"count", frames}, {"type", "SCALAR"},
                         {"min", {0.0}}, {"max", {times.back()}}});
    for (size_t n = 0; n < nodes; ++n) {
        accessors.push_back({{"bufferView", 1}, {"byteOffset", n * frames * 12}, {"componentType", 5126},
                             {"count", frames}, {"type", "VEC3"}});
        accessors.push_back({{"bufferView", 2}, {"byteOffset", n * frames * 16}, {"componentType", 5126},
                             {"count", frames}, {"type", "VEC4"}});
        samplers.push_back({{"input", 0}, {"output", 1 + n * 2}, {"interpolation", "LINEAR"}});
        samplers.push_back({{"input", 0}, {"output", 2 + n * 2}, {"interpolation", "LINEAR"}});
        channels.push_back({{"sampler", n * 2}, {"target", {{"node", n}, {"path", "translation"}}}});
        channels.push_back({{"sampler", n * 2 + 1}, {"target", {{"node", n}, {"path", "rotation"}}}});
    }
    gltf["accessors"] = accessors;
    std::string clipName(stack->name.data, stack->name.length);
    if (clipName.empty() || clipName == "Take 001" || clipName == "Unreal Take")
        clipName = fs::path(fbxPath).stem().string();
    gltf["animations"] = J::array({{{"name", clipName}, {"samplers", samplers}, {"channels", channels}}});

    std::string json = gltf.dump();
    while (json.size() % 4)
        json.push_back(' ');
    const uint32_t binBytes = uint32_t(timeBytes + translationBytes + rotationBytes);
    const uint32_t total = 12 + 8 + uint32_t(json.size()) + 8 + binBytes;
    fs::path destination(glbPath);
    if (destination.has_parent_path())
        fs::create_directories(destination.parent_path());
    fs::path staging = destination;
    staging += ".partial";
    {
        std::ofstream out(staging, std::ios::binary | std::ios::trunc);
        auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
        u32(0x46546C67);
        u32(2);
        u32(total);
        u32(uint32_t(json.size()));
        u32(0x4E4F534A);
        out.write(json.data(), std::streamsize(json.size()));
        u32(binBytes);
        u32(0x004E4942);
        out.write(reinterpret_cast<const char*>(times.data()), std::streamsize(timeBytes));
        out.write(reinterpret_cast<const char*>(translations.data()), std::streamsize(translationBytes));
        out.write(reinterpret_cast<const char*>(rotations.data()), std::streamsize(rotationBytes));
        if (!out)
            throw std::runtime_error("cannot write '" + glbPath + "'");
    }
    forge::renameReplacing(staging, destination);
    return {{"clip", clipName}, {"duration_s", duration}, {"frames", frames}, {"nodes", nodes},
            {"fps", fps}, {"glb", fs::absolute(destination).string()}};
}

FBXMotionSamples sampleFBXMotion(const std::string& fbxPath, double fps) {
    ufbx_load_opts opts{};
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    opts.ignore_geometry = true;
    opts.ignore_embedded = true;
    ufbx_error error{};
    using Scene = std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)>;
    Scene scene(ufbx_load_file(fbxPath.c_str(), &opts, &error), ufbx_free_scene);
    if (!scene)
        throw std::runtime_error("cannot read FBX '" + fbxPath + "': " +
                                 std::string(error.description.data, error.description.length));
    if (scene->anim_stacks.count == 0)
        throw std::invalid_argument("FBX contains no animations: " + fbxPath);
    const ufbx_anim_stack* stack = scene->anim_stacks.data[0];
    const double begin = stack->time_begin, duration = stack->time_end - stack->time_begin;
    if (!(duration > 0) || !std::isfinite(duration) || duration > 3600)
        throw std::invalid_argument("FBX animation has no usable length: " + fbxPath);
    const size_t nodes = scene->nodes.count;
    if (nodes == 0 || nodes > 4096)
        throw std::invalid_argument("FBX has an unsupported number of nodes: " + fbxPath);
    FBXMotionSamples out;
    out.durationSeconds = duration;
    out.frames = std::max<size_t>(2, size_t(std::llround(duration * fps)) + 1);
    for (size_t n = 0; n < nodes; ++n) {
        const ufbx_node* node = scene->nodes.data[n];
        out.names.emplace_back(node->name.data, node->name.length);
        out.parents.push_back(node->parent ? int(node->parent->typed_id) : -1);
    }
    out.positions.resize(out.frames * nodes);
    // Composing local transforms by hand is much faster than evaluating the whole scene.
    // Check it against a full evaluation once, and fall back if this file disagrees.
    bool composed = true;
    {
        Scene posed(ufbx_evaluate_scene(scene.get(), stack->anim, begin, nullptr, &error), ufbx_free_scene);
        if (!posed)
            throw std::runtime_error("FBX animation evaluation failed: " + fbxPath);
        std::vector<ufbx_matrix> check(nodes);
        for (size_t n = 0; n < nodes && composed; ++n) {
            const ufbx_node* node = scene->nodes.data[n];
            const ufbx_transform local = ufbx_evaluate_transform(stack->anim, node, begin);
            ufbx_matrix m = ufbx_transform_to_matrix(&local);
            if (node->parent) {
                if (node->parent->typed_id >= n) {
                    composed = false;
                    break;
                }
                m = ufbx_matrix_mul(&check[node->parent->typed_id], &m);
            }
            check[n] = m;
            const ufbx_matrix& truth = posed->nodes.data[n]->node_to_world;
            if (std::abs(m.m03 - truth.m03) + std::abs(m.m13 - truth.m13) + std::abs(m.m23 - truth.m23) > 1e-3)
                composed = false;
        }
    }
    if (!composed) {
        for (size_t f = 0; f < out.frames; ++f) {
            const double t = begin + duration * double(f) / double(out.frames - 1);
            Scene posed(ufbx_evaluate_scene(scene.get(), stack->anim, t, nullptr, &error), ufbx_free_scene);
            if (!posed)
                throw std::runtime_error("FBX animation evaluation failed: " + fbxPath);
            for (size_t n = 0; n < nodes; ++n) {
                const ufbx_matrix& m = posed->nodes.data[n]->node_to_world;
                out.positions[f * nodes + n] = {m.m03, m.m13, m.m23};
            }
        }
        return out;
    }
    // Nodes are stored parents first, so one pass composes each frame.
    std::vector<ufbx_matrix> world(nodes);
    for (size_t f = 0; f < out.frames; ++f) {
        const double t = begin + duration * double(f) / double(out.frames - 1);
        for (size_t n = 0; n < nodes; ++n) {
            const ufbx_node* node = scene->nodes.data[n];
            const ufbx_transform local = ufbx_evaluate_transform(stack->anim, node, t);
            ufbx_matrix m = ufbx_transform_to_matrix(&local);
            if (node->parent) {
                ufbx_matrix up = world[node->parent->typed_id];
                m = ufbx_matrix_mul(&up, &m);
            }
            world[n] = m;
            const Vec3 p{m.m03, m.m13, m.m23};
            if (!std::isfinite(p.x + p.y + p.z))
                throw std::runtime_error("FBX animation has a nonfinite transform: " + fbxPath);
            out.positions[f * nodes + n] = p;
        }
    }
    return out;
}

std::string motionSourceAsGLB(const std::string& path) {
    if (!isFBXPath(path))
        return path;
    std::error_code ec;
    const fs::path source = fs::canonical(path, ec);
    if (ec)
        throw std::invalid_argument("cannot open motion source '" + path + "'");
    const auto stamp = fs::last_write_time(source).time_since_epoch().count();
    const std::string key = source.string() + "|" + std::to_string(static_cast<long long>(stamp)) + "|" +
                            std::to_string(fs::file_size(source));
    const fs::path glb = fs::temp_directory_path() / "forge-fbx-motion" /
                         (source.stem().string() + "-" + std::to_string(std::hash<std::string>{}(key)) + ".glb");
    if (!fs::exists(glb)) { // shared cache across processes: write privately, then publish whole
        fs::create_directories(glb.parent_path());
        const fs::path mine = forge::processTempDir() / glb.filename();
        convertFBXMotionToGLB(source.string(), mine.string());
        std::error_code ec;
        if (!fs::exists(glb)) forge::renameReplacing(mine, glb);
        else fs::remove(mine, ec);
    }
    return glb.string();
}
} // namespace forge
