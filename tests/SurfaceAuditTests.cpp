#include "forge/Portable.hpp"
#include "forge/SurfaceAudit.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

// The material selects a healthy UV1 over a collapsed UV0. Its 16:1 atlas
// matches the model's 16:1 world-space scale, inherited from a parent node.
J fixture() {
    auto j = J::parse(R"({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"children":[1],"scale":[16,1,1]},{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2},"material":0}]}],
        "buffers":[{"byteLength":84}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":24}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                     {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
                     {"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}],
        "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}}}],
        "textures":[{"source":0}],"images":[{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAABCAIAAABYG7kIAAAAD0lEQVR4nGM0CEhmIAUAACncAOWmSfMSAAAAAElFTkSuQmCC"}]
    })");
    return j;
}
void writeModel(const fs::path& path, const J& model) {
    const std::array<float, 21> values{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
                                       0, 0, 0, 0, 0, 0, 1, 0, 0, 1};
    std::string json = model.dump();
    while (json.size() % 4)
        json.push_back(' ');
    std::ofstream out(path, std::ios::binary);
    auto word = [&](uint32_t x) { out.write(reinterpret_cast<const char*>(&x), 4); };
    word(0x46546c67);
    word(2);
    word(28 + json.size() + sizeof(values));
    word(json.size());
    word(0x4e4f534a);
    out << json;
    word(sizeof(values));
    word(0x004e4942);
    out.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
}
void test(const fs::path& dir) {
    auto file = dir / "sample.glb";
    auto run = [&](J model) {
        writeModel(file, model);
        return forge::auditSurface(file.string());
    };
    auto model = fixture();
    auto good = run(model);
    require(good.at("ok"), "UV set, non-square image or inherited world transform lost");
    require(good["uv"]["views"].size() == 16, "default full-character orbit");
    model["materials"][0]["normalTexture"] = {{"index", 0}, {"texCoord", 0}};
    auto bad = run(model);
    require(!bad.at("ok") && bad["uv"]["worst_view"]["hotspots"][0]["texture"] == "normal",
            "collapsed secondary material texture must be identified");
    // Stack two instances. The unhealthy rear triangle should only be exposed
    // from the back. Its triangle count alone must not fail a front view.
    model = fixture();
    model["meshes"].push_back(model["meshes"][0]);
    model["materials"].push_back(model["materials"][0]);
    model["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 0;
    model["meshes"][1]["primitives"][0]["material"] = 1;
    model["nodes"].push_back({{"mesh", 1}, {"translation", {0, 0, -.02}}});
    model["nodes"][0]["children"] = {1, 2};
    auto layered = run(model);
    double front = -1, back = -1;
    for (const auto& view : layered["uv"]["views"]) {
        if (view["yaw_deg"] == 0)
            front = view["largest_patch_fraction"];
        if (view["yaw_deg"] == 180)
            back = view["largest_patch_fraction"];
    }
    require(front >= 0 && front < .05 && back > .95,
            "hidden surfaces must respect camera-depth visibility");
    model["nodes"][0]["children"] = {1};
    require(run(model).at("ok"), "inactive mesh instances should be ignored");
    model = fixture();
    model["nodes"][0]["scale"] = {1, 1, 1};
    require(!run(model).at("ok"), "1:16 texel density requires a failing patch");
    auto& texture = model["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"];
    texture["extensions"]["KHR_texture_transform"] = {{"scale", {.0625, 1}}, {"texCoord", 1}};
    texture["texCoord"] = 0;
    model["extensionsUsed"] = {"KHR_texture_transform"};
    require(run(model).at("ok"), "KHR_texture_transform and its texcoord override are effective");
    model = fixture();
    model["materials"][0] = J::object();
    auto plain = run(model);
    require(!plain.at("ok") && plain["uv"]["verdict"] == "no_textured_surface",
            "untextured assets need an explicit verdict");
    model = fixture();
    model["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 3;
    bool missing = false;
    try {
        run(model);
    } catch (const std::exception&) {
        missing = true;
    }
    require(missing, "a referenced UV set is required");
    writeModel(file, fixture());
    auto contract = dir / "contract.json";
    std::ofstream(contract) << R"({"version":1,"uv":{"pitches_deg":[-65,4,65]}})";
    auto sample = forge::auditSurface(file.string(), contract.string());
    require(sample.at("ok") && sample["uv"]["views"].size() == 48,
            "contract elevations are measured");
    std::ofstream(file, std::ios::trunc) << "malformed GLB";
    bool malformed = false;
    try {
        forge::auditSurface(file.string());
    } catch (const std::exception&) {
        malformed = true;
    }
    require(malformed, "structurally invalid GLB must fail");
}
} // namespace
int main() {
    auto dir = std::filesystem::temp_directory_path() /
               ("forge-uv-audit-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(forge::processId()));
    try {
        std::filesystem::create_directory(dir);
        test(dir);
        std::filesystem::remove_all(dir);
        return 0;
    } catch (const std::exception& e) {
        std::filesystem::remove_all(dir);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
