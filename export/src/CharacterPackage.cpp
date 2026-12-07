#include "forge/CharacterPackage.hpp"
#include "RigMath.hpp"
#include "PngWrite.hpp"
#include "forge/GLB.hpp"
#include "forge/Materials.hpp"
#include "forge/PoseLimits.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace forge {
using namespace rigmath;
using J = nlohmann::json;
namespace fs = std::filesystem;
namespace {
void append(std::vector<uint8_t>& out, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + bytes);
}
struct SourceImages {
    std::vector<uint8_t> base, normal, metalRough;
    std::string baseKind, normalKind, metalRoughKind;
    bool doubleSided{false};
};
// The character's own texture files, taken from the model it was imported from.
SourceImages readSourceImages(const std::string& path) {
    SourceImages out;
    cgltf_options options{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success)
        return out;
    if (cgltf_load_buffers(&options, data, path.c_str()) == cgltf_result_success && data->materials_count > 0) {
        const cgltf_material& m = data->materials[0];
        out.doubleSided = m.double_sided;
        auto take = [](const cgltf_texture* texture, std::vector<uint8_t>& bytes, std::string& kind) {
            if (!texture || !texture->image || !texture->image->buffer_view || !texture->image->buffer_view->buffer->data)
                return;
            const cgltf_buffer_view* view = texture->image->buffer_view;
            const auto* start = static_cast<const uint8_t*>(view->buffer->data) + view->offset;
            if (view->size < 4)
                return;
            kind = start[0] == 0x89 ? "png" : start[0] == 0xFF ? "jpg" : "";
            if (!kind.empty())
                bytes.assign(start, start + view->size);
        };
        if (m.has_pbr_metallic_roughness) {
            take(m.pbr_metallic_roughness.base_color_texture.texture, out.base, out.baseKind);
            take(m.pbr_metallic_roughness.metallic_roughness_texture.texture, out.metalRough, out.metalRoughKind);
        }
        take(m.normal_texture.texture, out.normal, out.normalKind);
    }
    cgltf_free(data);
    return out;
}
} // namespace

CharacterPackage packCharacter(const RiggedModel& source, const std::vector<PackageClip>& clips,
                               const CharacterPackageOptions& o) {
    if (clips.empty())
        throw std::invalid_argument("character_package needs at least one clip");
    const size_t nv = source.mesh.positions.size(), nj = source.joints.size();
    if (nv == 0 || nj == 0 || source.skinJoints.size() != nv || source.skinWeights.size() != nv)
        throw std::invalid_argument("character_package needs a skinned character");
    if (nj > 1024)
        throw std::invalid_argument("character_package supports up to 1024 joints");
    for (const auto& c : clips)
        if (!c.clip || c.clip->frames.empty() || c.clip->frames.front().localRotations.size() != nj)
            throw std::invalid_argument("character_package clip '" + c.name +
                                        "' is on a different skeleton; give every clip the same character and prop");
    for (size_t a = 0; a < clips.size(); ++a)
        for (size_t b = a + 1; b < clips.size(); ++b)
            if (clips[a].name == clips[b].name)
                throw std::invalid_argument("character_package has two clips named '" + clips[a].name + "'");

    CharacterPackage package;
    package.name = o.name;
    // Stand the character on the floor at the asked size.
    RiggedModel& rig = package.rig;
    rig = source;
    double low = 1e30, high = -1e30;
    for (const auto& p : rig.mesh.positions)
        low = std::min(low, p.y), high = std::max(high, p.y);
    const double scale = o.heightM > 0 ? o.heightM / std::max(1e-6, high - low) : 1.0;
    const size_t rootJoint = rigMotionRoot(rig);
    for (auto& p : rig.mesh.positions)
        p.y -= low;
    for (size_t j = 0; j < nj; ++j) {
        auto& joint = rig.joints[j];
        joint.restWorldPos.y -= low;
        if (joint.parent < 0)
            joint.localTranslation.y -= low;
        auto& m = joint.inverseBindMatrix; // the mesh moved down by `low`, so bones must look for it there
        m[12] += float(m[4] * low), m[13] += float(m[5] * low), m[14] += float(m[6] * low);
    }
    scaleRig(rig, scale);

    const HumanoidJoints human = findHumanoidJoints(rig);
    const bool humanoid = human.hips >= 0 && human.upperLeg[0] >= 0 && human.upperLeg[1] >= 0 &&
                          human.lowerLeg[0] >= 0 && human.lowerLeg[1] >= 0;
    J clipList = J::array(), verify = J::array();
    double worstOver = 0;
    auto span = [](const RiggedModel& model) {
        double bottom = 1e30, top = -1e30;
        for (const auto& p : model.mesh.positions)
            bottom = std::min(bottom, p.y), top = std::max(top, p.y);
        return std::make_pair(bottom, top);
    };
    for (const auto& c : clips) {
        RigAnimationClip clip = *c.clip;
        clip.name = c.name;
        if (c.rig && c.rig != &source) { // bring the clip to the size of the model being packaged
            const auto [bottom, top] = span(*c.rig);
            const double ratio = (high - low) / std::max(1e-6, top - bottom);
            if (std::abs(ratio - 1.0) > 1e-6 || std::abs(bottom - low) > 1e-6)
                for (auto& frame : clip.frames) {
                    frame.rootTranslation.y -= bottom;
                    frame.rootTranslation = frame.rootTranslation * ratio;
                    frame.rootTranslation.y += low;
                }
        }
        const double start = clip.frames.front().timeSeconds, duration = clip.frames.back().timeSeconds - start;
        const Vec3 gone = (clip.frames.back().rootTranslation - clip.frames.front().rootTranslation) * scale;
        const Vec3 travel{gone.x, 0, gone.z};
        std::vector<std::array<float, 4>> previous;
        for (auto& frame : clip.frames) {
            frame.timeSeconds -= start;
            frame.rootTranslation.y -= low;
            frame.rootTranslation = frame.rootTranslation * scale;
            if (o.inPlace && duration > 1e-9)
                frame.rootTranslation = frame.rootTranslation - travel * (frame.timeSeconds / duration);
            // Keep each joint on one side of the quaternion sphere so engines can interpolate components.
            if (!previous.empty())
                for (size_t j = 0; j < nj; ++j) {
                    auto& q = frame.localRotations[j];
                    const auto& p = previous[j];
                    if (q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3] * p[3] < 0)
                        q = {-q[0], -q[1], -q[2], -q[3]};
                }
            previous = frame.localRotations;
        }
        clip.durationSeconds = duration;
        auto jointsAt = [&](const RigAnimationFrame& frame, Vec3 shift) {
            std::vector<Vec3> out;
            for (const auto& m : computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation))
                out.push_back(Vec3{m[12], m[13], m[14]} - shift);
            return out;
        };
        // A loop ends in the pose it began, once steady travel is set aside.
        const Vec3 left = o.inPlace ? Vec3{} : travel;
        const auto first = jointsAt(clip.frames.front(), {}), last = jointsAt(clip.frames.back(), left);
        double gap = 0;
        for (size_t j = 0; j < nj; ++j)
            gap = std::max(gap, length(first[j] - last[j]));
        const bool loop = duration > 0.2 && gap < 0.08 * (high - low) * scale;
        if (loop && gap > 1e-6) {
            // Ease the last fifth of the clip into its first pose so the loop closes exactly.
            const RigAnimationFrame opening = clip.frames.front();
            for (auto& frame : clip.frames) {
                const double w = smoothstep((frame.timeSeconds - 0.8 * duration) / (0.2 * duration));
                if (w <= 0)
                    continue;
                for (size_t j = 0; j < nj; ++j)
                    frame.localRotations[j] = toQuat(slerp(fromQuat(frame.localRotations[j]), fromQuat(opening.localRotations[j]), w));
                const Vec3 target = opening.rootTranslation + left * (frame.timeSeconds / duration);
                frame.rootTranslation = frame.rootTranslation + (target - frame.rootTranslation) * w;
            }
        }
        J limits = nullptr;
        if (humanoid) {
            const PoseLimitsReport report = checkPoseLimits(rig, clip);
            worstOver = std::max(worstOver, report.worstOverDegrees);
            limits = {{"worst_over_deg", report.worstOverDegrees}, {"frames_over", report.framesOver}, {"valid", report.valid}};
        }
        const size_t middle = clip.frames.size() / 2;
        J points = J::array();
        for (const Vec3& p : jointsAt(clip.frames[middle], {}))
            points.insert(points.end(), {p.x, p.y, p.z});
        verify.push_back({{"clip", c.name}, {"frame", middle}, {"time_s", clip.frames[middle].timeSeconds},
                          {"joint_positions_xyz", points}});
        const Vec3 perSecond = duration > 1e-9 ? travel * (1.0 / duration) : Vec3{};
        clipList.push_back({{"name", c.name},
                            {"frames", clip.frames.size()},
                            {"seconds", duration},
                            {"loop", loop},
                            {"first_to_last_gap_m", gap},
                            {"travel_m_per_s", {perSecond.x, 0.0, perSecond.z}},
                            {"speed_m_per_s", length(perSecond)},
                            {"travel_in_clip", !o.inPlace},
                            {"joint_ranges", limits}});
        package.clips.push_back(std::move(clip));
    }

    // Body first, then anything added after import (a held prop), which has no texture coordinates.
    std::vector<float> uv(nv * 2, 0.f), colors(nv * 3, 1.f);
    size_t bodyVertices = 0;
    SourceImages images;
    if (!rig.sourceGLB.empty()) {
        try {
            const SourceTexturedMesh surface = extractGLBTexturedSurface(rig.sourceGLB);
            if (!surface.uvs.empty() && surface.uvs.size() <= nv) {
                bodyVertices = surface.uvs.size();
                for (size_t v = 0; v < bodyVertices; ++v)
                    uv[v * 2] = surface.uvs[v][0], uv[v * 2 + 1] = surface.uvs[v][1];
                images = readSourceImages(rig.sourceGLB);
            }
        } catch (const std::exception&) {
        }
    }
    if (images.base.empty())
        bodyVertices = 0; // no texture: everything is drawn from vertex colours
    if (rig.mesh.vertexColors.size() == nv)
        for (size_t v = bodyVertices; v < nv; ++v)
            for (int k = 0; k < 3; ++k)
                colors[v * 3 + size_t(k)] = rig.mesh.vertexColors[v][size_t(k)];
    // Painted parts get a small palette image, one texel per colour, so every engine can
    // draw them with an ordinary textured material.
    std::vector<uint8_t> palette;
    if (bodyVertices < nv) {
        const size_t side = 16;
        std::vector<std::array<uint8_t, 3>> swatches;
        auto encode = [](float linear) {
            const double c = std::clamp(double(linear), 0.0, 1.0);
            return uint8_t(std::lround((c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1 / 2.4) - 0.055) * 255));
        };
        for (size_t v = bodyVertices; v < nv; ++v) {
            const std::array<uint8_t, 3> rgb{encode(colors[v * 3]), encode(colors[v * 3 + 1]), encode(colors[v * 3 + 2])};
            size_t slot = std::find(swatches.begin(), swatches.end(), rgb) - swatches.begin();
            if (slot == swatches.size() && swatches.size() < side * side)
                swatches.push_back(rgb);
            slot = std::min(slot, swatches.size() - 1);
            uv[v * 2] = float((double(slot % side) + 0.5) / double(side));
            uv[v * 2 + 1] = float((double(slot / side) + 0.5) / double(side));
        }
        std::vector<uint8_t> pixels(side * side * 3, 128);
        for (size_t k = 0; k < swatches.size(); ++k)
            std::copy(swatches[k].begin(), swatches[k].end(), pixels.begin() + long(k * 3));
        palette = detail::png(side, side, 3, 8, pixels);
    }
    std::vector<uint32_t> bodyIndices, propIndices;
    for (size_t t = 0; t + 2 < rig.mesh.triangles.size(); t += 3) {
        const uint32_t a = rig.mesh.triangles[t], b = rig.mesh.triangles[t + 1], c = rig.mesh.triangles[t + 2];
        auto& into = a < bodyVertices && b < bodyVertices && c < bodyVertices ? bodyIndices : propIndices;
        into.insert(into.end(), {a, b, c});
    }
    // Smooth normals, shared where vertices coincide.
    std::vector<float> positions(nv * 3), normals(nv * 3);
    {
        std::map<std::array<int64_t, 3>, uint32_t> seen;
        std::vector<uint32_t> group(nv);
        for (size_t v = 0; v < nv; ++v) {
            const Vec3 p = rig.mesh.positions[v];
            positions[v * 3] = float(p.x), positions[v * 3 + 1] = float(p.y), positions[v * 3 + 2] = float(p.z);
            group[v] = seen.emplace(std::array<int64_t, 3>{int64_t(std::llround(p.x * 2e5)), int64_t(std::llround(p.y * 2e5)),
                                                           int64_t(std::llround(p.z * 2e5))},
                                    uint32_t(v))
                           .first->second;
        }
        std::vector<Vec3> sum(nv);
        for (size_t t = 0; t + 2 < rig.mesh.triangles.size(); t += 3) {
            const uint32_t a = rig.mesh.triangles[t], b = rig.mesh.triangles[t + 1], c = rig.mesh.triangles[t + 2];
            const Vec3 n = cross(rig.mesh.positions[b] - rig.mesh.positions[a], rig.mesh.positions[c] - rig.mesh.positions[a]);
            for (uint32_t v : {a, b, c})
                sum[group[v]] = sum[group[v]] + n;
        }
        for (size_t v = 0; v < nv; ++v) {
            Vec3 n = sum[group[v]];
            n = length(n) > 1e-12 ? n * (1.0 / length(n)) : Vec3{0, 1, 0};
            normals[v * 3] = float(n.x), normals[v * 3 + 1] = float(n.y), normals[v * 3 + 2] = float(n.z);
        }
    }
    std::vector<uint16_t> skinJoints(nv * 4);
    std::vector<float> skinWeights(nv * 4);
    for (size_t v = 0; v < nv; ++v) {
        double total = 0;
        for (int k = 0; k < 4; ++k)
            total += rig.skinWeights[v][size_t(k)];
        for (int k = 0; k < 4; ++k) {
            const float w = total > 1e-9 ? float(rig.skinWeights[v][size_t(k)] / total) : (k == 0 ? 1.f : 0.f);
            skinWeights[v * 4 + size_t(k)] = w;
            skinJoints[v * 4 + size_t(k)] = w > 0 ? rig.skinJoints[v][size_t(k)] : uint16_t(0);
        }
    }
    std::vector<float> inverseBind(nj * 16), rest(nj * 10);
    J jointList = J::array();
    for (size_t j = 0; j < nj; ++j) {
        const auto& joint = rig.joints[j];
        std::copy(joint.inverseBindMatrix.begin(), joint.inverseBindMatrix.end(), inverseBind.begin() + long(j * 16));
        const float trs[10] = {float(joint.localTranslation.x), float(joint.localTranslation.y), float(joint.localTranslation.z),
                               joint.localRotation[0], joint.localRotation[1], joint.localRotation[2], joint.localRotation[3],
                               joint.localScale[0], joint.localScale[1], joint.localScale[2]};
        std::copy(trs, trs + 10, rest.begin() + long(j * 10));
        jointList.push_back({{"name", joint.name}, {"parent", joint.parent}});
    }

    std::vector<uint8_t> bin;
    J layout = J::object();
    auto section = [&](const std::string& key, const void* data, size_t bytes, const char* type, size_t count) {
        while (bin.size() % 4)
            bin.push_back(0);
        layout[key] = {{"offset", bin.size()}, {"count", count}, {"type", type}};
        append(bin, data, bytes);
    };
    section("positions", positions.data(), positions.size() * 4, "float32 x3", nv);
    section("normals", normals.data(), normals.size() * 4, "float32 x3", nv);
    section("uv0", uv.data(), uv.size() * 4, "float32 x2", nv);
    section("colors", colors.data(), colors.size() * 4, "float32 x3, linear RGB", nv);
    section("skin_joints", skinJoints.data(), skinJoints.size() * 2, "uint16 x4", nv);
    section("skin_weights", skinWeights.data(), skinWeights.size() * 4, "float32 x4", nv);
    section("indices_body", bodyIndices.data(), bodyIndices.size() * 4, "uint32", bodyIndices.size());
    section("indices_prop", propIndices.data(), propIndices.size() * 4, "uint32", propIndices.size());
    section("inverse_bind", inverseBind.data(), inverseBind.size() * 4, "float32 x16, column major", nj);
    section("joint_rest", rest.data(), rest.size() * 4, "float32 x10: translation, rotation xyzw, scale", nj);
    struct ClipSections {
        size_t times, root, rotations, frames;
    };
    std::vector<ClipSections> clipSections;
    for (size_t c = 0; c < package.clips.size(); ++c) {
        const auto& clip = package.clips[c];
        const size_t frames = clip.frames.size();
        std::vector<float> times(frames), root(frames * 3), rotations(frames * nj * 4);
        for (size_t f = 0; f < frames; ++f) {
            times[f] = float(clip.frames[f].timeSeconds);
            root[f * 3] = float(clip.frames[f].rootTranslation.x), root[f * 3 + 1] = float(clip.frames[f].rootTranslation.y),
                     root[f * 3 + 2] = float(clip.frames[f].rootTranslation.z);
            // Joint by joint, so each joint's track is one contiguous run.
            for (size_t j = 0; j < nj; ++j)
                std::copy(clip.frames[f].localRotations[j].begin(), clip.frames[f].localRotations[j].end(),
                          rotations.begin() + long((j * frames + f) * 4));
        }
        const std::string key = "clip." + clip.name;
        section(key + ".times", times.data(), times.size() * 4, "float32 seconds", frames);
        const size_t timesAt = layout[key + ".times"]["offset"];
        section(key + ".root_translation", root.data(), root.size() * 4, "float32 x3, of the root joint", frames);
        const size_t rootAt = layout[key + ".root_translation"]["offset"];
        section(key + ".rotations", rotations.data(), rotations.size() * 4,
                "float32 x4 (xyzw), local; joint by joint, each joint's frames together", frames * nj);
        clipSections.push_back({timesAt, rootAt, size_t(layout[key + ".rotations"]["offset"]), frames});
        clipList[c]["sections"] = key;
        clipList[c]["times_offset"] = timesAt;
        clipList[c]["root_offset"] = rootAt;
        clipList[c]["rotations_offset"] = clipSections.back().rotations;
    }

    // The same content as a standard GLB.
    std::vector<uint8_t> glb;
    {
        std::vector<uint8_t> buffer = bin;
        J views = J::array(), accessors = J::array();
        auto view = [&](size_t offset, size_t bytes, int target = 0) {
            J v = {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", bytes}};
            if (target)
                v["target"] = target;
            views.push_back(v);
            return views.size() - 1;
        };
        auto accessor = [&](size_t viewIndex, int component, size_t count, const char* type) {
            accessors.push_back({{"bufferView", viewIndex}, {"componentType", component}, {"count", count}, {"type", type}});
            return accessors.size() - 1;
        };
        auto at = [&](const char* key) { return layout[key]["offset"].get<size_t>(); };
        Vec3 a{1e30, 1e30, 1e30}, b{-1e30, -1e30, -1e30};
        for (const Vec3& p : rig.mesh.positions) {
            a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z)};
            b = {std::max(b.x, p.x), std::max(b.y, p.y), std::max(b.z, p.z)};
        }
        const size_t aPosition = accessor(view(at("positions"), nv * 12, 34962), 5126, nv, "VEC3");
        accessors[aPosition]["min"] = {a.x, a.y, a.z};
        accessors[aPosition]["max"] = {b.x, b.y, b.z};
        const size_t aNormal = accessor(view(at("normals"), nv * 12, 34962), 5126, nv, "VEC3");
        const size_t aUV = accessor(view(at("uv0"), nv * 8, 34962), 5126, nv, "VEC2");
        const size_t aJoints = accessor(view(at("skin_joints"), nv * 8, 34962), 5123, nv, "VEC4");
        const size_t aWeights = accessor(view(at("skin_weights"), nv * 16, 34962), 5126, nv, "VEC4");
        const size_t aBind = accessor(view(at("inverse_bind"), nj * 64), 5126, nj, "MAT4");
        J materials = J::array(), textures = J::array(), imageList = J::array(), primitives = J::array();
        auto addImage = [&](const std::vector<uint8_t>& bytes, const std::string& kind) {
            while (buffer.size() % 4)
                buffer.push_back(0);
            const size_t offset = buffer.size();
            append(buffer, bytes.data(), bytes.size());
            imageList.push_back({{"bufferView", view(offset, bytes.size())}, {"mimeType", kind == "png" ? "image/png" : "image/jpeg"}});
            textures.push_back({{"source", imageList.size() - 1}});
            return textures.size() - 1;
        };
        if (!bodyIndices.empty()) {
            J material = {{"name", o.name}, {"doubleSided", images.doubleSided},
                          {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", addImage(images.base, images.baseKind)}}}}}};
            if (!images.metalRough.empty())
                material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {{"index", addImage(images.metalRough, images.metalRoughKind)}};
            else
                material["pbrMetallicRoughness"]["metallicFactor"] = 0.0, material["pbrMetallicRoughness"]["roughnessFactor"] = 0.9;
            if (!images.normal.empty())
                material["normalTexture"] = {{"index", addImage(images.normal, images.normalKind)}};
            materials.push_back(material);
            const size_t indices = accessor(view(at("indices_body"), bodyIndices.size() * 4, 34963), 5125, bodyIndices.size(), "SCALAR");
            primitives.push_back({{"attributes", {{"POSITION", aPosition}, {"NORMAL", aNormal}, {"TEXCOORD_0", aUV}, {"JOINTS_0", aJoints}, {"WEIGHTS_0", aWeights}}},
                                  {"indices", indices}, {"material", materials.size() - 1}});
        }
        if (!propIndices.empty()) {
            materials.push_back({{"name", o.name + "_painted"},
                                 {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", addImage(palette, "png")}}},
                                                           {"metallicFactor", 0.0}, {"roughnessFactor", 0.6}}}});
            const size_t indices = accessor(view(at("indices_prop"), propIndices.size() * 4, 34963), 5125, propIndices.size(), "SCALAR");
            primitives.push_back({{"attributes", {{"POSITION", aPosition}, {"NORMAL", aNormal}, {"TEXCOORD_0", aUV}, {"JOINTS_0", aJoints}, {"WEIGHTS_0", aWeights}}},
                                  {"indices", indices}, {"material", materials.size() - 1}});
        }
        J nodes = J::array(), roots = J::array(), skinJointList = J::array();
        for (size_t j = 0; j < nj; ++j) {
            const auto& joint = rig.joints[j];
            J node = {{"name", joint.name},
                      {"translation", {joint.localTranslation.x, joint.localTranslation.y, joint.localTranslation.z}},
                      {"rotation", {joint.localRotation[0], joint.localRotation[1], joint.localRotation[2], joint.localRotation[3]}},
                      {"scale", {joint.localScale[0], joint.localScale[1], joint.localScale[2]}}};
            J children = J::array();
            for (size_t k = 0; k < nj; ++k)
                if (rig.joints[k].parent == int(j))
                    children.push_back(k);
            if (!children.empty())
                node["children"] = children;
            if (joint.parent < 0)
                roots.push_back(j);
            nodes.push_back(node);
            skinJointList.push_back(j);
        }
        nodes.push_back({{"name", o.name}, {"mesh", 0}, {"skin", 0}});
        roots.push_back(nj);
        J animations = J::array();
        for (size_t c = 0; c < package.clips.size(); ++c) {
            const auto& s = clipSections[c];
            const size_t input = accessor(view(s.times, s.frames * 4), 5126, s.frames, "SCALAR");
            accessors[input]["min"] = {0.0};
            accessors[input]["max"] = {package.clips[c].frames.back().timeSeconds};
            J samplers = J::array(), channels = J::array();
            samplers.push_back({{"input", input}, {"output", accessor(view(s.root, s.frames * 12), 5126, s.frames, "VEC3")}, {"interpolation", "LINEAR"}});
            channels.push_back({{"sampler", 0}, {"target", {{"node", rootJoint}, {"path", "translation"}}}});
            const size_t rotationView = view(s.rotations, s.frames * nj * 16);
            for (size_t j = 0; j < nj; ++j) {
                accessors.push_back({{"bufferView", rotationView}, {"byteOffset", j * s.frames * 16}, {"componentType", 5126},
                                     {"count", s.frames}, {"type", "VEC4"}});
                samplers.push_back({{"input", input}, {"output", accessors.size() - 1}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", j}, {"path", "rotation"}}}});
            }
            animations.push_back({{"name", package.clips[c].name}, {"samplers", samplers}, {"channels", channels}});
        }
        while (buffer.size() % 4)
            buffer.push_back(0);
        J gltf = {{"asset", {{"version", "2.0"}, {"generator", "Forge character package"}}},
                  {"scene", 0},
                  {"scenes", J::array({{{"nodes", roots}}})},
                  {"nodes", nodes},
                  {"meshes", J::array({{{"name", o.name}, {"primitives", primitives}}})},
                  {"skins", J::array({{{"joints", skinJointList}, {"inverseBindMatrices", aBind}, {"skeleton", rootJoint}}})},
                  {"materials", materials},
                  {"animations", animations},
                  {"accessors", accessors},
                  {"bufferViews", views},
                  {"buffers", J::array({{{"byteLength", buffer.size()}}})}};
        if (!textures.empty())
            gltf["textures"] = textures, gltf["images"] = imageList;
        std::string json = gltf.dump();
        while (json.size() % 4)
            json.push_back(' ');
        auto u32 = [&](uint32_t v) { append(glb, &v, 4); };
        u32(0x46546C67), u32(2), u32(uint32_t(28 + json.size() + buffer.size()));
        u32(uint32_t(json.size())), u32(0x4E4F534A);
        append(glb, json.data(), json.size());
        u32(uint32_t(buffer.size())), u32(0x004E4942);
        append(glb, buffer.data(), buffer.size());
    }

    const std::string n = o.name;
    J fileNames = {{"model", n + ".glb"}, {"raw", n + ".character.bin"}, {"base_color", nullptr}, {"normal", nullptr},
                   {"metallic_roughness", nullptr}, {"painted_palette", nullptr}};
    if (!palette.empty()) {
        package.files[n + ".palette.png"] = palette;
        fileNames["painted_palette"] = n + ".palette.png";
    }
    package.files[n + ".glb"] = std::move(glb);
    package.files[n + ".character.bin"] = std::move(bin);
    auto keep = [&](const char* role, const std::vector<uint8_t>& bytes, const std::string& kind) {
        if (bytes.empty() || bodyIndices.empty())
            return;
        const std::string file = n + "." + role + "." + kind;
        package.files[file] = bytes;
        fileNames[role] = file;
    };
    keep("base_color", images.base, images.baseKind);
    keep("normal", images.normal, images.normalKind);
    keep("metallic_roughness", images.metalRough, images.metalRoughKind);
    J humanMap = nullptr;
    if (humanoid) {
        humanMap = J::object();
        auto name = [&](const char* role, int j) {
            if (j >= 0)
                humanMap[role] = rig.joints[size_t(j)].name;
        };
        name("hips", human.hips), name("spine", human.spine), name("chest", human.chest), name("neck", human.neck), name("head", human.head);
        const char* sides[2] = {"left", "right"};
        for (int s = 0; s < 2; ++s) {
            const std::string side = sides[s];
            name((side + "_shoulder").c_str(), human.shoulder[s]), name((side + "_upper_arm").c_str(), human.upperArm[s]);
            name((side + "_lower_arm").c_str(), human.lowerArm[s]), name((side + "_hand").c_str(), human.hand[s]);
            name((side + "_upper_leg").c_str(), human.upperLeg[s]), name((side + "_lower_leg").c_str(), human.lowerLeg[s]);
            name((side + "_foot").c_str(), human.foot[s]), name((side + "_toes").c_str(), human.toes[s]);
        }
    }
    J constraintsManifest = J::array();
    if (!rig.constraintsJSON.empty()) {
        const J parsed = J::parse(rig.constraintsJSON, nullptr, false);
        if (parsed.is_array()) {
            for (const J& cj : parsed) {
                J entry = cj;
                // Scale any world-space `target_pos` / `pole_pos` / `rest_length_m` to match packaged height & floor!
                if (entry.contains("target_pos") && entry["target_pos"].is_array() && entry["target_pos"].size() >= 3) {
                    entry["target_pos"] = {entry["target_pos"][0].get<double>() * scale,
                                           (entry["target_pos"][1].get<double>() - low) * scale,
                                           entry["target_pos"][2].get<double>() * scale};
                }
                if (entry.contains("pole_pos") && entry["pole_pos"].is_array() && entry["pole_pos"].size() >= 3) {
                    entry["pole_pos"] = {entry["pole_pos"][0].get<double>() * scale,
                                         (entry["pole_pos"][1].get<double>() - low) * scale,
                                         entry["pole_pos"][2].get<double>() * scale};
                }
                if (entry.contains("rest_length_m") && entry["rest_length_m"].is_number()) {
                    entry["rest_length_m"] = entry["rest_length_m"].get<double>() * scale;
                }
                constraintsManifest.push_back(std::move(entry));
            }
        }
    }
    size_t all = 0;
    J sizes = J::object();
    for (const auto& [file, bytes] : package.files)
        sizes[file] = bytes.size(), all += bytes.size();
    package.manifest = {
        {"format", "forge character package"},
        {"version", 1},
        {"name", n},
        {"units", "metres, +Y up, right-handed; rest pose stands on y = 0"},
        {"height_m", (high - low) * scale},
        {"vertices", nv},
        {"triangles", (bodyIndices.size() + propIndices.size()) / 3},
        {"parts", {{"body_triangles", bodyIndices.size() / 3}, {"painted_triangles", propIndices.size() / 3},
                   {"note", "The body uses the character's textures through uv0. Painted triangles (a held prop) use the palette image through the same uv0."}}},
        {"joints", jointList},
        {"root_joint", rig.joints[rootJoint].name},
        {"humanoid", humanMap},
        {"constraints", constraintsManifest},
        {"double_sided", images.doubleSided},
        {"clips", clipList},
        {"files", fileNames},
        {"raw_layout", layout},
        {"how_to_read",
         {{"model", "A standard glTF 2.0 binary with the skin, the textures and every clip as an animation."},
          {"raw", "The same arrays as plain little-endian data at the offsets in raw_layout, for importers without a glTF reader."},
          {"clips", "Each clip rotates every joint and moves only the root joint. Rotations are local, xyzw."},
          {"travel", "travel_in_clip true: the root moves through the world inside the clip. false: the clip plays on the "
                     "spot and the game moves the character by travel_m_per_s in its facing."},
          {"uv0", "glTF convention, v = 0 at the top of the image."}}},
        {"verify", verify},
        {"bytes", sizes}};
    package.report.kind = "character_package";
    package.report.value = 0; // the joint-range result is in the details; this check has nothing to measure in metres
    package.report.valid = true;
    package.report.details = {{"kind", "character_package"},
                              {"name", n},
                              {"height_m", (high - low) * scale},
                              {"vertices", nv},
                              {"triangles", (bodyIndices.size() + propIndices.size()) / 3},
                              {"painted_triangles", propIndices.size() / 3},
                              {"joints", nj},
                              {"constraints", constraintsManifest.size()},
                              {"clips", clipList},
                              {"textures", {{"base_color", !images.base.empty() && !bodyIndices.empty()},
                                            {"normal", !images.normal.empty() && !bodyIndices.empty()},
                                            {"metallic_roughness", !images.metalRough.empty() && !bodyIndices.empty()}}},
                              {"humanoid", humanoid},
                              {"worst_joint_range_over_deg", worstOver},
                              {"total_bytes", all},
                              {"valid", true},
                              {"hint", "Files are written to NODE.character/ beside the other outputs. Each clip's "
                                       "joint_ranges shows whether it stays inside anatomical limits."}};
    return package;
}

void writeCharacterPackage(const CharacterPackage& package, const std::string& directory) {
    fs::create_directories(directory);
    for (const auto& [file, bytes] : package.files) {
        std::ofstream out(fs::path(directory) / file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!out)
            throw std::runtime_error("cannot write '" + (fs::path(directory) / file).string() + "'");
    }
    std::ofstream manifest(fs::path(directory) / (package.name + ".character.json"));
    manifest << package.manifest.dump(1) << "\n";
}
} // namespace forge
