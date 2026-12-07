#include "forge/CrowdBake.hpp"
#include "RigMath.hpp"
#include "PngWrite.hpp"
#include "forge/GLB.hpp"
#include "forge/Materials.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <meshoptimizer.h>
#include <stdexcept>
#include <zlib.h>

namespace forge {
using namespace rigmath;
using J = nlohmann::json;
namespace fs = std::filesystem;
namespace {
void append(std::vector<uint8_t>& out, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + bytes);
}
using detail::png;
RigAnimationFrame frameAt(const RigAnimationClip& clip, double seconds) {
    const auto& f = clip.frames;
    if (f.size() == 1 || seconds <= f.front().timeSeconds)
        return f.front();
    if (seconds >= f.back().timeSeconds)
        return f.back();
    size_t b = 1;
    while (b + 1 < f.size() && f[b].timeSeconds < seconds)
        ++b;
    const size_t a = b - 1;
    const double span = f[b].timeSeconds - f[a].timeSeconds, t = span > 1e-9 ? (seconds - f[a].timeSeconds) / span : 0.0;
    RigAnimationFrame out = f[a];
    out.timeSeconds = seconds;
    out.rootTranslation = f[a].rootTranslation + (f[b].rootTranslation - f[a].rootTranslation) * t;
    for (size_t j = 0; j < out.localRotations.size(); ++j)
        out.localRotations[j] = toQuat(slerp(fromQuat(f[a].localRotations[j]), fromQuat(f[b].localRotations[j]), t));
    return out;
}
} // namespace

CrowdBake bakeCrowd(const RiggedModel& rig, const std::vector<CrowdClip>& clips, const CrowdBakeOptions& o) {
    if (clips.empty())
        throw std::invalid_argument("crowd_bake needs at least one clip");
    if (!(o.fps >= 1) || o.fps > 60 || o.maxTriangles < 12 || o.maxTriangles > 200000 || o.heightM < 0 ||
        o.maxTextureWidth < 64 || o.maxTextureWidth > 16384)
        throw std::invalid_argument("crowd_bake fps must be 1 to 60 and triangles 12 to 200000");
    const size_t nv = rig.mesh.positions.size();
    if (nv == 0 || rig.skinJoints.size() != nv || rig.mesh.triangles.size() < 3)
        throw std::invalid_argument("crowd_bake needs a skinned character");
    for (const auto& c : clips)
        if (!c.clip || c.clip->frames.empty() || c.clip->frames.front().localRotations.size() != rig.joints.size())
            throw std::invalid_argument("crowd_bake clip '" + c.name + "' does not belong to this character");

    // Reduce the model. Vertices are only removed, never moved, so texture coordinates and
    // skinning stay exact for the ones that remain.
    std::vector<float> flat(nv * 3);
    double low = 1e30, high = -1e30;
    for (size_t v = 0; v < nv; ++v) {
        flat[v * 3] = float(rig.mesh.positions[v].x), flat[v * 3 + 1] = float(rig.mesh.positions[v].y),
                 flat[v * 3 + 2] = float(rig.mesh.positions[v].z);
        low = std::min(low, rig.mesh.positions[v].y), high = std::max(high, rig.mesh.positions[v].y);
    }
    const double scale = o.heightM > 0 ? o.heightM / std::max(1e-6, high - low) : 1.0;
    const size_t sourceIndices = rig.mesh.triangles.size();
    std::vector<unsigned int> reduced(rig.mesh.triangles.begin(), rig.mesh.triangles.end());
    float reductionError = 0;
    bool keepsTexture = true;
    std::vector<uint32_t> sameSpot(nv); // every vertex -> the first vertex at its position
    {
        std::map<std::array<int64_t, 3>, uint32_t> seen;
        for (size_t v = 0; v < nv; ++v) {
            const Vec3 p = rig.mesh.positions[v];
            const std::array<int64_t, 3> key{int64_t(std::llround(p.x * 2e5)), int64_t(std::llround(p.y * 2e5)),
                                             int64_t(std::llround(p.z * 2e5))};
            sameSpot[v] = seen.emplace(key, uint32_t(v)).first->second;
        }
    }
    if (sourceIndices / 3 > o.maxTriangles) {
        const size_t target = o.maxTriangles * 3, enough = target + target / 4;
        std::vector<unsigned int> kept(sourceIndices);
        size_t count = meshopt_simplify(kept.data(), reduced.data(), sourceIndices, flat.data(), nv, 12, target, 0.25f, 0,
                                        &reductionError);
        if (count > enough) {
            // A texture cut into many small islands cannot be reduced without tearing it.
            // Join the surface where vertices coincide, reduce that, and carry colour on the
            // vertices instead of in the texture.
            keepsTexture = false;
            std::vector<unsigned int> joined(sourceIndices);
            for (size_t k = 0; k < sourceIndices; ++k)
                joined[k] = sameSpot[rig.mesh.triangles[k]];
            count = meshopt_simplify(kept.data(), joined.data(), sourceIndices, flat.data(), nv, 12, target, 0.5f, 0,
                                     &reductionError);
            if (count > enough)
                count = meshopt_simplifySloppy(kept.data(), joined.data(), sourceIndices, flat.data(), nv, 12, target,
                                               0.5f, &reductionError);
        }
        kept.resize(count);
        reduced = std::move(kept);
    }
    if (reduced.size() < 12)
        throw std::runtime_error("crowd_bake reduced the model to nothing; raise triangles");
    std::vector<uint32_t> keep;            // new vertex -> source vertex
    std::vector<int> renumber(nv, -1);     // source vertex -> new vertex
    for (auto& index : reduced) {
        if (renumber[index] < 0) {
            renumber[index] = int(keep.size());
            keep.push_back(index);
        }
        index = unsigned(renumber[index]);
    }
    const size_t kv = keep.size(), kt = reduced.size() / 3;
    // Vertices that share a place share a normal, so texture seams do not show as creases.
    std::vector<uint32_t> group(kv);
    {
        std::map<std::array<int64_t, 3>, uint32_t> seen;
        for (size_t v = 0; v < kv; ++v) {
            const Vec3 p = rig.mesh.positions[keep[v]];
            const std::array<int64_t, 3> key{int64_t(std::llround(p.x * 2e5)), int64_t(std::llround(p.y * 2e5)),
                                             int64_t(std::llround(p.z * 2e5))};
            group[v] = seen.emplace(key, uint32_t(v)).first->second;
        }
    }
    auto place = [&](Vec3 p) { return Vec3{p.x * scale, (p.y - low) * scale, p.z * scale}; };
    auto normalsOf = [&](const std::vector<Vec3>& p) {
        std::vector<Vec3> sum(kv);
        for (size_t t = 0; t < kt; ++t) {
            const uint32_t a = reduced[t * 3], b = reduced[t * 3 + 1], c = reduced[t * 3 + 2];
            const Vec3 n = cross(p[b] - p[a], p[c] - p[a]);
            for (uint32_t v : {a, b, c})
                sum[group[v]] = sum[group[v]] + n;
        }
        std::vector<Vec3> out(kv);
        for (size_t v = 0; v < kv; ++v) {
            const Vec3 n = sum[group[v]];
            out[v] = length(n) > 1e-12 ? n * (1.0 / length(n)) : Vec3{0, 1, 0};
        }
        return out;
    };

    CrowdBake bake;
    bake.name = o.name;
    bake.fps = o.fps;
    std::vector<std::vector<Vec3>> exact, normals;
    J clipList = J::array();
    for (const auto& c : clips) {
        const auto& source = *c.clip;
        const double duration = std::max(0.0, source.frames.back().timeSeconds - source.frames.front().timeSeconds);
        // Travel is taken out so every copy animates on the spot; the game moves the unit.
        const Vec3 gone = source.frames.back().rootTranslation - source.frames.front().rootTranslation;
        const Vec3 travel{gone.x, 0, gone.z};
        auto pose = [&](double seconds) {
            const RigAnimationFrame frame = frameAt(source, source.frames.front().timeSeconds + seconds);
            const Asset posed = evaluateRigPose(rig, frame.localRotations, frame.rootTranslation);
            const Vec3 shift = duration > 1e-9 ? travel * (seconds / duration) : Vec3{};
            std::vector<Vec3> out(kv);
            for (size_t v = 0; v < kv; ++v)
                out[v] = place(posed.mesh.positions[keep[v]] - shift);
            return out;
        };
        CrowdBake::Span span;
        double loopGap = 0;
        span.name = c.name;
        span.start = exact.size();
        {
            const auto first = pose(0), last = pose(duration);
            double apart = 0;
            for (size_t v = 0; v < kv; ++v)
                apart = std::max(apart, length(first[v] - last[v]));
            span.loop = duration > 0.2 && apart < 0.06 * (high - low) * scale;
            loopGap = apart;
        }
        span.frames = std::max<size_t>(1, size_t(std::llround(duration * o.fps)) + (span.loop ? 0 : 1));
        // A loop must come back exactly to where it began, or every copy twitches once a
        // cycle. Whatever gap the clip has is spread evenly across it.
        std::vector<Vec3> gap(kv);
        if (span.loop) {
            const auto first = pose(0), last = pose(duration);
            for (size_t v = 0; v < kv; ++v)
                gap[v] = last[v] - first[v];
        }
        for (size_t k = 0; k < span.frames; ++k) {
            const double seconds = std::min(duration, double(k) / o.fps);
            auto frame = pose(seconds);
            if (span.loop)
                for (size_t v = 0; v < kv; ++v)
                    frame[v] = frame[v] - gap[v] * (seconds / duration);
            exact.push_back(std::move(frame));
            normals.push_back(normalsOf(exact.back()));
        }
        span.travelPerSecond = duration > 1e-9 ? travel * (scale / duration) : Vec3{};
        clipList.push_back({{"name", span.name},
                            {"start_frame", span.start},
                            {"frames", span.frames},
                            {"seconds", double(span.frames) / o.fps},
                            {"loop", span.loop},
                            {"first_to_last_gap_m", loopGap},
                            {"travel_m_per_s", {span.travelPerSecond.x, 0.0, span.travelPerSecond.z}},
                            {"speed_m_per_s", length(span.travelPerSecond)}});
        bake.clips.push_back(span);
    }
    const size_t total = exact.size();
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const auto& frame : exact)
        for (const Vec3& p : frame) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
    lo = lo - Vec3{1e-4, 1e-4, 1e-4};
    hi = hi + Vec3{1e-4, 1e-4, 1e-4};
    const size_t width = std::min(kv, o.maxTextureWidth), rows = (kv + width - 1) / width, height = total * rows;
    if (height > 16384)
        throw std::invalid_argument("crowd_bake: these clips need a texture " + std::to_string(height) +
                                    " rows tall; lower fps, bake fewer clips or lower triangles");
    std::vector<uint8_t> position16(width * height * 8, 0), normal8(width * height * 3, 128);
    std::vector<float> positionFloat(width * height * 4, 0.f);
    double worst = 0;
    bake.frames.assign(total, std::vector<Vec3>(kv));
    for (size_t f = 0; f < total; ++f)
        for (size_t v = 0; v < kv; ++v) {
            const size_t texel = (f * rows + v / width) * width + v % width;
            const Vec3 p = exact[f][v];
            const double span[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}, value[3] = {p.x - lo.x, p.y - lo.y, p.z - lo.z};
            double decoded[3];
            for (int k = 0; k < 3; ++k) {
                const uint16_t q = uint16_t(std::clamp<long>(std::lround(value[k] / span[k] * 65535.0), 0, 65535));
                position16[texel * 8 + size_t(k) * 2] = uint8_t(q >> 8);
                position16[texel * 8 + size_t(k) * 2 + 1] = uint8_t(q & 255);
                decoded[k] = double(q) / 65535.0 * span[k];
            }
            position16[texel * 8 + 6] = position16[texel * 8 + 7] = 255;
            bake.frames[f][v] = {lo.x + decoded[0], lo.y + decoded[1], lo.z + decoded[2]};
            worst = std::max(worst, length(bake.frames[f][v] - p));
            positionFloat[texel * 4] = float(p.x), positionFloat[texel * 4 + 1] = float(p.y),
                                  positionFloat[texel * 4 + 2] = float(p.z), positionFloat[texel * 4 + 3] = 1.f;
            const Vec3 n = normals[f][v];
            normal8[texel * 3] = uint8_t(std::lround((n.x * 0.5 + 0.5) * 255));
            normal8[texel * 3 + 1] = uint8_t(std::lround((n.y * 0.5 + 0.5) * 255));
            normal8[texel * 3 + 2] = uint8_t(std::lround((n.z * 0.5 + 0.5) * 255));
        }

    // The reduced model in its rest pose.
    std::vector<Vec3> restPositions(kv);
    for (size_t v = 0; v < kv; ++v)
        restPositions[v] = place(rig.mesh.positions[keep[v]]);
    const auto restNormals = normalsOf(restPositions);
    bake.mesh.positions = restPositions;
    bake.mesh.triangles.assign(reduced.begin(), reduced.end());
    bake.mesh.faceMaterials.assign(kt, rig.mesh.faceMaterials.empty() ? std::string("clay") : rig.mesh.faceMaterials.front());
    if (rig.mesh.vertexColors.size() == nv) {
        // A joined vertex takes the average colour of every texture corner that met there.
        std::vector<std::array<double, 4>> sum(nv, {0, 0, 0, 0});
        for (size_t v = 0; v < nv; ++v)
            for (int k = 0; k < 4; ++k)
                sum[sameSpot[v]][size_t(k)] += k < 3 ? double(rig.mesh.vertexColors[v][size_t(k)]) : 1.0;
        for (uint32_t v : keep) {
            const auto& s = keepsTexture ? std::array<double, 4>{rig.mesh.vertexColors[v][0], rig.mesh.vertexColors[v][1],
                                                                 rig.mesh.vertexColors[v][2], 1.0}
                                         : sum[sameSpot[v]];
            bake.mesh.vertexColors.push_back({float(s[0] / s[3]), float(s[1] / s[3]), float(s[2] / s[3])});
        }
    }
    std::vector<float> uv0(kv * 2, 0.f), uv1(kv * 2);
    std::vector<uint8_t> image;
    std::string imageKind;
    if (keepsTexture && !rig.sourceGLB.empty()) {
        try {
            const SourceTexturedMesh surface = extractGLBTexturedSurface(rig.sourceGLB);
            if (surface.uvs.size() == nv) {
                for (size_t v = 0; v < kv; ++v)
                    uv0[v * 2] = surface.uvs[keep[v]][0], uv0[v * 2 + 1] = surface.uvs[keep[v]][1];
                image = surface.encodedImageBytes;
                if (image.size() > 4)
                    imageKind = image[0] == 0x89 ? "png" : image[0] == 0xFF ? "jpg" : "";
                if (imageKind.empty())
                    image.clear();
            }
        } catch (const std::exception&) {
        }
    }
    for (size_t v = 0; v < kv; ++v) {
        uv1[v * 2] = float((double(v % width) + 0.5) / double(width));
        uv1[v * 2 + 1] = float((double(v / width) + 0.5) / double(height));
    }
    std::vector<float> meshPositions(kv * 3), meshNormals(kv * 3);
    for (size_t v = 0; v < kv; ++v)
        for (int k = 0; k < 3; ++k) {
            meshPositions[v * 3 + size_t(k)] = float(k == 0 ? restPositions[v].x : k == 1 ? restPositions[v].y : restPositions[v].z);
            meshNormals[v * 3 + size_t(k)] = float(k == 0 ? restNormals[v].x : k == 1 ? restNormals[v].y : restNormals[v].z);
        }
    std::vector<uint32_t> indices(reduced.begin(), reduced.end());

    // Raw mesh for engines without a glTF reader, and a GLB for those with one.
    std::vector<uint8_t> meshBin;
    J layout = J::object();
    auto section = [&](const char* key, const void* data, size_t bytes, const char* type, size_t count) {
        layout[key] = {{"offset", meshBin.size()}, {"count", count}, {"type", type}};
        append(meshBin, data, bytes);
    };
    section("positions", meshPositions.data(), meshPositions.size() * 4, "float32 x3", kv);
    section("normals", meshNormals.data(), meshNormals.size() * 4, "float32 x3", kv);
    section("uv0", uv0.data(), uv0.size() * 4, "float32 x2", kv);
    section("uv1", uv1.data(), uv1.size() * 4, "float32 x2", kv);
    std::vector<float> colors;
    for (const auto& c : bake.mesh.vertexColors)
        colors.insert(colors.end(), {c[0], c[1], c[2]});
    if (colors.size() == kv * 3)
        section("colors", colors.data(), colors.size() * 4, "float32 x3, linear RGB", kv);
    section("indices", indices.data(), indices.size() * 4, "uint32", indices.size());
    std::vector<uint8_t> glb;
    {
        std::vector<uint8_t> bin = meshBin;
        const size_t imageOffset = bin.size();
        append(bin, image.data(), image.size());
        while (bin.size() % 4)
            bin.push_back(0);
        Vec3 a{1e30, 1e30, 1e30}, b{-1e30, -1e30, -1e30};
        for (const Vec3& p : restPositions) {
            a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z)};
            b = {std::max(b.x, p.x), std::max(b.y, p.y), std::max(b.z, p.z)};
        }
        J views = J::array(), accessors = J::array();
        auto view = [&](const char* key, size_t bytes, int target) {
            views.push_back({{"buffer", 0}, {"byteOffset", layout[key]["offset"]}, {"byteLength", bytes}, {"target", target}});
            return views.size() - 1;
        };
        accessors.push_back({{"bufferView", view("positions", kv * 12, 34962)}, {"componentType", 5126}, {"count", kv},
                             {"type", "VEC3"}, {"min", {a.x, a.y, a.z}}, {"max", {b.x, b.y, b.z}}});
        accessors.push_back({{"bufferView", view("normals", kv * 12, 34962)}, {"componentType", 5126}, {"count", kv}, {"type", "VEC3"}});
        accessors.push_back({{"bufferView", view("uv0", kv * 8, 34962)}, {"componentType", 5126}, {"count", kv}, {"type", "VEC2"}});
        accessors.push_back({{"bufferView", view("uv1", kv * 8, 34962)}, {"componentType", 5126}, {"count", kv}, {"type", "VEC2"}});
        accessors.push_back({{"bufferView", view("indices", indices.size() * 4, 34963)}, {"componentType", 5125},
                             {"count", indices.size()}, {"type", "SCALAR"}});
        J attributes = {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}, {"TEXCOORD_1", 3}};
        if (colors.size() == kv * 3) {
            accessors.push_back({{"bufferView", view("colors", kv * 12, 34962)}, {"componentType", 5126}, {"count", kv}, {"type", "VEC3"}});
            attributes["COLOR_0"] = 5;
        }
        J material = {{"name", o.name}, {"pbrMetallicRoughness", {{"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}}};
        J gltf = {{"asset", {{"version", "2.0"}, {"generator", "Forge crowd bake"}}},
                  {"scene", 0},
                  {"scenes", J::array({{{"nodes", {0}}}})},
                  {"nodes", J::array({{{"name", o.name}, {"mesh", 0}}})},
                  {"meshes", J::array({{{"name", o.name},
                                        {"primitives", J::array({{{"attributes", attributes}, {"indices", 4}, {"material", 0}}})}}})},
                  {"accessors", accessors}};
        if (!image.empty()) {
            views.push_back({{"buffer", 0}, {"byteOffset", imageOffset}, {"byteLength", image.size()}});
            gltf["images"] = J::array({{{"bufferView", views.size() - 1}, {"mimeType", imageKind == "png" ? "image/png" : "image/jpeg"}}});
            gltf["textures"] = J::array({{{"source", 0}}});
            material["pbrMetallicRoughness"]["baseColorTexture"] = {{"index", 0}};
        }
        gltf["materials"] = J::array({material});
        gltf["bufferViews"] = views;
        gltf["buffers"] = J::array({{{"byteLength", bin.size()}}});
        std::string json = gltf.dump();
        while (json.size() % 4)
            json.push_back(' ');
        auto u32 = [&](uint32_t v) { append(glb, &v, 4); };
        u32(0x46546C67), u32(2), u32(uint32_t(28 + json.size() + bin.size()));
        u32(uint32_t(json.size())), u32(0x4E4F534A);
        append(glb, json.data(), json.size());
        u32(uint32_t(bin.size())), u32(0x004E4942);
        append(glb, bin.data(), bin.size());
    }
    const std::string n = o.name;
    bake.files[n + ".glb"] = std::move(glb);
    bake.files[n + ".mesh.bin"] = std::move(meshBin);
    bake.files[n + ".positions.png"] = png(width, height, 4, 16, position16);
    bake.files[n + ".normals.png"] = png(width, height, 3, 8, normal8);
    {
        std::vector<uint8_t> raw;
        append(raw, positionFloat.data(), positionFloat.size() * 4);
        bake.files[n + ".positions.f32"] = std::move(raw);
    }
    if (!image.empty())
        bake.files[n + ".basecolor." + imageKind] = image;
    const size_t sourceTriangles = sourceIndices / 3;
    bake.manifest = {
        {"format", "forge crowd bake"},
        {"version", 1},
        {"name", n},
        {"units", "metres, +Y up"},
        {"vertices", kv},
        {"triangles", kt},
        {"source_triangles", sourceTriangles},
        {"colour", image.empty() ? "vertex colours (COLOR_0, linear RGB)" : "base colour texture through TEXCOORD_0"},
        {"fps", o.fps},
        {"total_frames", total},
        {"clips", clipList},
        {"texture", {{"width", width}, {"height", height}, {"rows_per_frame", rows}}},
        {"bounds", {{"min", {lo.x, lo.y, lo.z}}, {"max", {hi.x, hi.y, hi.z}}}},
        {"files", {{"model", n + ".glb"}, {"mesh_raw", n + ".mesh.bin"}, {"positions_png16", n + ".positions.png"},
                   {"positions_float", n + ".positions.f32"}, {"normals_png", n + ".normals.png"},
                   {"base_color", image.empty() ? J(nullptr) : J(n + ".basecolor." + imageKind)}}},
        {"mesh_raw_layout", layout},
        {"how_to_read",
         {{"lookup", "TEXCOORD_1 is the vertex's texel in frame 0, counting rows from the first row of the file. "
                     "For frame f add f * rows_per_frame / height to v. Sample without filtering or mipmaps, "
                     "and blend two frames in the shader."},
          {"positions_png16", "RGB, 16 bits each, not colour: position = bounds.min + rgb * (bounds.max - bounds.min)."},
          {"positions_float", "width * height texels of 4 float32 (x, y, z, 1), rows in the same order; no decoding needed."},
          {"normals_png", "RGB, 8 bits each: normal = rgb * 2 - 1."},
          {"travel", "Clips play on the spot. Move the unit by travel_m_per_s, turned to its facing, while the clip plays."},
          {"uv0", "glTF convention, v = 0 at the top of the base colour image."}}},
        {"max_position_error_m", worst},
        {"reduction_error", reductionError},
        {"bytes", J::object()}};
    size_t all = 0;
    for (const auto& [file, bytes] : bake.files) {
        bake.manifest["bytes"][file] = bytes.size();
        all += bytes.size();
    }
    bake.report.kind = "crowd_bake";
    bake.report.value = worst;
    const bool overBudget = kt > o.maxTriangles + o.maxTriangles / 4;
    bake.report.valid = worst < 5e-4 && !overBudget;
    bake.report.details = {{"kind", "crowd_bake"},
                           {"vertices", kv},
                           {"triangles", kt},
                           {"source_triangles", sourceTriangles},
                           {"triangle_budget", o.maxTriangles},
                           {"clips", clipList},
                           {"total_frames", total},
                           {"texture", {width, height}},
                           {"max_position_error_m", worst},
                           {"colour", image.empty() ? "vertex" : "texture"},
                           {"total_bytes", all},
                           {"valid", bake.report.valid},
                           {"hint", overBudget ? "The model could not be reduced to the triangle budget without tearing it; "
                                                 "raise triangles or start from a simpler model."
                                               : "Files are written to NODE.crowd/ beside the other outputs; read "
                                                 "the manifest there for how an engine decodes them."}};
    return bake;
}

Mesh crowdBakeAt(const CrowdBake& bake, double seconds) {
    Mesh out = bake.mesh;
    if (bake.frames.empty())
        return out;
    const double total = double(bake.frames.size()) / bake.fps;
    seconds = std::fmod(std::max(0.0, seconds), total);
    const size_t frame = std::min(bake.frames.size() - 1, size_t(seconds * bake.fps));
    out.positions = bake.frames[frame];
    return out;
}

void writeCrowdBake(const CrowdBake& bake, const std::string& directory) {
    fs::create_directories(directory);
    for (const auto& [file, bytes] : bake.files) {
        std::ofstream out(fs::path(directory) / file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!out)
            throw std::runtime_error("cannot write '" + (fs::path(directory) / file).string() + "'");
    }
    std::ofstream manifest(fs::path(directory) / (bake.name + ".crowd.json"));
    manifest << bake.manifest.dump(2) << "\n";
}
} // namespace forge
