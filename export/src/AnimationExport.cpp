#include "forge/AnimationExport.hpp"
#include "GLBScene.hpp"
#include "forge/GLB.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include "forge/Portable.hpp"

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
using Quat = std::array<float, 4>;

Quat product(Quat a, Quat b) {
    auto [x, y, z, w] = a;
    auto [i, j, k, r] = b;
    return {w * i + x * r + y * k - z * j, w * j + y * r + z * i - x * k,
            w * k + z * r + x * j - y * i, w * r - x * i - y * j - z * k};
}

Quat normalized(Quat q) {
    double len = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
    if (!std::isfinite(len) || len < 1e-8)
        throw std::runtime_error("invalid animation rotation");
    for (float& v : q)
        v /= len;
    return q;
}

// The rig loader folds non-joint ancestors into each root. Undo their world transform
// when writing absolute root translation to the source node's local glTF channel.
Vec3 localPoint(const cgltf_node* parent, Vec3 p) {
    if (!parent)
        return p;
    float m[16];
    cgltf_node_transform_world(parent, m);
    auto cross = [](Vec3 a, Vec3 b) -> Vec3 {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto dot = [](Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    Vec3 x{m[0], m[1], m[2]}, y{m[4], m[5], m[6]}, z{m[8], m[9], m[10]};
    double det = dot(x, cross(y, z));
    if (!std::isfinite(det) || std::abs(det) < 1e-15)
        throw std::runtime_error("singular rig parent");
    Vec3 d{p.x - m[12], p.y - m[13], p.z - m[14]};
    return {dot(d, cross(y, z)) / det, dot(d, cross(z, x)) / det, dot(d, cross(x, y)) / det};
}

class StagedFile {
  public:
    fs::path path;
    explicit StagedFile(const fs::path& dest) {
        std::string pattern = (dest.parent_path() / ".forge-motion-XXXXXX").string();
        if (!forge::makeUniqueFile(pattern))
            throw std::runtime_error("cannot stage animation beside output");
        path = pattern;
    }
    ~StagedFile() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};
} // namespace

J publishRetargetGLB(const std::string& target, const std::string& donor,
                     const RetargetResult& motion, const std::string& output) {
    fs::path dest = fs::absolute(output);
    for (const auto& input : {target, donor}) {
        if (fs::weakly_canonical(dest) == fs::canonical(input) ||
            (fs::exists(dest) && fs::equivalent(dest, input)))
            throw std::invalid_argument("animation output must be separate from both input files");
    }
    J report = {{"published", false}, {"clip", motion.clip.name}};
    if (!motion.quality.valid) {
        report["hint"] = motion.quality.hint;
        if (!motion.quality.wristBend.is_null())
            report["wrist_bend"] = motion.quality.wristBend;
        return report;
    }

    cgltf_options options{};
    cgltf_data* raw = nullptr;
    if (cgltf_parse_file(&options, target.c_str(), &raw) != cgltf_result_success)
        throw std::runtime_error("cannot read original target");
    std::unique_ptr<cgltf_data, decltype(&cgltf_free)> data(raw, cgltf_free);
    if (!raw->bin || raw->buffers_count == 0 || raw->buffers[0].uri || !raw->skins_count)
        throw std::runtime_error("animation export requires a binary GLB with embedded skin data");
    J doc = J::parse(raw->json, raw->json + raw->json_size);
    if (fs::file_size(target) != 28 + raw->json_size + raw->bin_size)
        throw std::runtime_error("cannot preserve additional GLB chunks");
    if (fs::weakly_canonical(dest.parent_path()) != fs::canonical(fs::path(target)).parent_path()) {
        for (const char* kind : {"buffers", "images"}) {
            for (const auto& resource : doc.value(kind, J::array())) {
                auto uri = resource.value("uri", "");
                if (!uri.empty() && !uri.starts_with("data:") && uri.find(':') == std::string::npos)
                    throw std::runtime_error(
                        "target has external resources; export next to the target");
            }
        }
    }
    const auto& rig = motion.targetRig;
    const auto& clip = motion.clip;
    const auto& skin = detail::primarySceneSkin(detail::activeSceneNodes(*raw));
    if (skin.joints_count != rig.joints.size() || clip.frames.empty())
        throw std::runtime_error("animation does not match the imported rig");
    std::set<std::string> names;
    for (const auto& a : doc.value("animations", J::array()))
        names.insert(a.value("name", ""));
    std::string name = clip.name;
    for (unsigned i = 1; names.contains(name); ++i)
        name = clip.name + "_forge" + (i == 1 ? "" : std::to_string(i));
    report["clip"] = name;

    auto begin = static_cast<const uint8_t*>(raw->bin);
    std::vector<uint8_t> bin(begin, begin + raw->bin_size);
    auto accessor = [&](const std::vector<float>& values, const char* type, size_t count) {
        while (bin.size() % 4)
            bin.push_back(0);
        size_t length = values.size() * sizeof(float);
        size_t view = doc["bufferViews"].size();
        doc["bufferViews"].push_back(
            {{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", length}});
        auto bytes = reinterpret_cast<const uint8_t*>(values.data());
        bin.insert(bin.end(), bytes, bytes + length);
        size_t index = doc["accessors"].size();
        doc["accessors"].push_back(
            {{"bufferView", view}, {"componentType", 5126}, {"count", count}, {"type", type}});
        return index;
    };
    std::vector<float> times;
    for (const auto& f : clip.frames) {
        float t = float(f.timeSeconds);
        if (!std::isfinite(t) || t < 0 || (!times.empty() && t <= times.back()) ||
            f.localRotations.size() != rig.joints.size())
            throw std::runtime_error("invalid clip frame");
        times.push_back(t);
    }
    size_t input = accessor(times, "SCALAR", times.size());
    doc["accessors"][input]["min"] = {times.front()};
    doc["accessors"][input]["max"] = {times.back()};
    J samplers = J::array(), channels = J::array();
    auto channel = [&](size_t node, const char* path, const std::vector<float>& values,
                       const char* type) {
        size_t index = samplers.size();
        samplers.push_back({{"input", input},
                            {"output", accessor(values, type, times.size())},
                            {"interpolation", "LINEAR"}});
        channels.push_back({{"sampler", index}, {"target", {{"node", node}, {"path", path}}}});
    };
    bool wroteRoot = false;
    for (size_t j = 0; j < rig.joints.size(); ++j) {
        const auto* joint = skin.joints[j];
        size_t node = size_t(joint - raw->nodes);
        if (joint->has_matrix)
            throw std::runtime_error("animation target joint requires TRS");
        if (rig.joints[j].parent < 0 && !wroteRoot) {
            std::vector<float> xyz;
            for (const auto& f : clip.frames) {
                auto p = localPoint(joint->parent, f.rootTranslation);
                for (double v : {p.x, p.y, p.z}) {
                    if (!std::isfinite(float(v)))
                        throw std::runtime_error("invalid root translation");
                    xyz.push_back(float(v));
                }
            }
            channel(node, "translation", xyz, "VEC3");
            wroteRoot = true;
        }
        Quat original{0, 0, 0, 1};
        if (joint->has_rotation)
            std::copy_n(joint->rotation, 4, original.begin());
        Quat inverse = normalized(rig.joints[j].localRotation);
        for (int k = 0; k < 3; ++k)
            inverse[k] = -inverse[k];
        Quat toOriginal = product(normalized(original), inverse);
        std::vector<float> xyzw;
        Quat previous = original;
        for (const auto& f : clip.frames) {
            Quat q = normalized(product(toOriginal, f.localRotations[j]));
            if (q[0] * previous[0] + q[1] * previous[1] + q[2] * previous[2] + q[3] * previous[3] <
                0)
                for (float& v : q)
                    v = -v;
            xyzw.insert(xyzw.end(), q.begin(), q.end());
            previous = q;
        }
        channel(node, "rotation", xyzw, "VEC4");
    }
    doc["animations"].push_back({{"name", name}, {"channels", channels}, {"samplers", samplers}});
    doc["buffers"][0]["byteLength"] = bin.size();
    auto json = doc.dump();
    while (json.size() % 4)
        json.push_back(' ');
    size_t total = 28 + json.size() + bin.size();
    if (total > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("animation exceeds GLB size limit");

    fs::create_directories(dest.parent_path());
    StagedFile stage(dest);
    std::ofstream out(stage.path, std::ios::binary);
    uint32_t header[]{0x46546c67, 2, uint32_t(total), uint32_t(json.size()), 0x4e4f534a};
    uint32_t binary[]{uint32_t(bin.size()), 0x004e4942};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(json.data(), json.size());
    out.write(reinterpret_cast<const char*>(binary), sizeof(binary));
    out.write(reinterpret_cast<const char*>(bin.data()), bin.size());
    out.close();
    if (!out)
        throw std::runtime_error("failed staging animation");
    const auto& wrist = motion.quality.wristBend;
    const double limit =
        wrist.is_null() ? RetargetOptions{}.maxWristBendDeg : wrist.at("limit_deg").get<double>();
    report["deformation"] = auditGLBMotion(stage.path.string(), name, limit);
    if (report["deformation"].at("valid").get<bool>()) {
        forge::renameReplacing(stage.path, dest);
        report["published"] = true;
    }
    return report;
}
} // namespace forge
