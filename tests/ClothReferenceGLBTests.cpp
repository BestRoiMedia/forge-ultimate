#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "forge/ClothFray.hpp"
#include "forge/GLB.hpp"
#include <cgltf.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using J = nlohmann::json;
void require(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

int main(int argc, char** argv) {
    try {
        const fs::path dir = argv[1], input = dir / "cloth.glb", output = dir / "edited.glb";
        fs::create_directories(dir);
        forge::writeMeshGLB(forge::box({.2, .2, .01}), input.string());
        auto base = forge::detail::readSceneDocument(input.string());
        J doc = J::parse(base->json, base->json + base->json_size);
        auto raw = static_cast<const uint8_t*>(base->bin);
        std::vector<uint8_t> bin(raw, raw + base->buffers[0].size);
        // Share source accessors with an untouched instance of a *different* mesh.
        auto prim = doc.at("meshes")[0]["primitives"][0];
        const auto& positions = base->accessors[prim["attributes"]["POSITION"].get<size_t>()];
        std::vector<float> uv(positions.count * 2);
        for (size_t i = 0; i < positions.count; i++) {
            float v[3];
            cgltf_accessor_read_float(&positions, i, v, 3);
            uv[2 * i] = .5f + v[0];
            uv[2 * i + 1] = .5f + v[1];
        }
        auto& views = doc["bufferViews"];
        views.push_back({{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", uv.size() * 4}});
        auto uvBytes = reinterpret_cast<const uint8_t*>(uv.data());
        bin.insert(bin.end(), uvBytes, uvBytes + uv.size() * 4);
        doc["buffers"][0]["byteLength"] = bin.size();
        auto& acc = doc["accessors"];
        acc.push_back({{"bufferView", views.size() - 1},
                       {"componentType", 5126},
                       {"count", positions.count},
                       {"type", "VEC2"}});
        doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = acc.size() - 1;
        J unedited = doc["meshes"][0];
        unedited["name"] = "lining";
        doc["meshes"].push_back(unedited);
        doc["nodes"].push_back({{"name", "lining"}, {"mesh", 1}, {"translation", {0, 0, -.04}}});
        doc["scenes"][0]["nodes"].push_back(1);
        forge::detail::writeEmbeddedGLB(doc, bin, input.string());

        J cut = {{"type", "cut"},
                 {"view", "front"},
                 {"polygon_px", {{-4, 12}, {0, 2}, {4, 12}}},
                 {"depth_m", {-.015, .015}}};
        J check = {{"name", "near bottom"},
                   {"view", "front"},
                   {"edge_px", {{-9, 10}, {-6, 10}}},
                   {"region_y_px", {-12, 12}},
                   {"max_mean_error_px", .5}};
        J guide = {{"version", 1},
                   {"node", "cloth"},
                   {"views",
                    {{"front",
                      {{"right", {1, 0, 0}},
                       {"down", {0, -1, 0}},
                       {"origin_px", {0, 0}},
                       {"pixels_per_m", 100.}}}}},
                   {"operations", J::array({cut})},
                   {"checks", J::array({check})}};
        auto edited =
            forge::applyClothReferenceGLB(input.string(), "cloth", guide, output.string());
        require(edited.at("ok") && edited.at("topology_changed"),
                "cut or calibration check failed");
        auto glb = forge::detail::readSceneDocument(output.string());
        auto d = J::parse(glb->json, glb->json + glb->json_size);
        require(d.at("meshes").at(1) == unedited, "editing the garment altered another mesh");
        require(std::equal(bin.begin(), bin.end(), static_cast<const uint8_t*>(glb->bin)),
                "shared original buffer was mutated");
        auto target = d["meshes"][0]["primitives"][0]["attributes"];
        const auto& outUV = glb->accessors[target["TEXCOORD_0"].get<size_t>()];
        const auto& outPos = glb->accessors[target["POSITION"].get<size_t>()];
        require(outUV.count == outPos.count, "invalid UV count after clipping");
        bool found = false;
        for (size_t i = 0; i < outPos.count; i++) {
            float p[3], t[2];
            cgltf_accessor_read_float(&outPos, i, p, 3);
            cgltf_accessor_read_float(&outUV, i, t, 2);
            if (p[1] > .09) {
                found = true;
                require(std::abs(t[0] - .5f - p[0]) < 1e-5f && std::abs(t[1] - .5f - p[1]) < 1e-5f,
                        "untouched cloth UV seam lost its texture coordinates");
            }
        }
        require(found, "untouched upper hem missing");
        guide["checks"][0]["edge_px"] = {{-9, 2}, {-6, 2}};
        const auto previousSize = fs::file_size(output);
        auto failed =
            forge::applyClothReferenceGLB(input.string(), "cloth", guide, output.string());
        require(!failed.at("ok") && !failed.at("output_written") &&
                    fs::file_size(output) == previousSize,
                "failed reference check overwrote a published garment");
        guide.erase("checks");
        auto contract = dir / "integrity.json";
        J meshCheck = {{"type", "mesh_integrity"},
                       {"id", "connected hem"},
                       {"part", "cloth"},
                       {"expected_components", 1},
                       {"require_closed", true}};
        auto publish = [&] {
            std::ofstream(contract) << J{{"version", 1}, {"geometry", {{"checks", {meshCheck}}}}};
            return forge::applyClothReferenceGLB(input.string(), "cloth", guide, output.string(),
                                                 contract.string());
        };
        require(publish().at("output_written"), "valid staged GLB must pass the integrity gate");
        auto contents = [&] {
            std::ifstream data(output, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(data), {});
        };
        auto published = contents();
        meshCheck["expected_components"] = 2;
        auto rejected = publish();
        require(!rejected.at("ok") && !rejected.at("output_written") &&
                    rejected.at("integrity").at("checks").at(0).at("components") == 1 &&
                    contents() == published,
                "failed integrity check must retain the previous output byte for byte");
        guide["operations"][0]["depth_m"] = {1., 2.};
        auto miss = forge::applyClothReferenceGLB(input.string(), "cloth", guide, output.string());
        require(miss.at("ok") && !miss.at("topology_changed"), "missed cut changed topology");
        // Rigid garment instances can have a transformed parent. Paths remain garment-local.
        doc["nodes"][0]["translation"] = {1., 2., 3.};
        forge::detail::writeEmbeddedGLB(doc, bin, input.string());
        J patch = {{"name", "open hem"},         {"path_m", {{-.07, -.1, .005}, {.07, -.1, .005}}},
                   {"direction", {0., -1., .1}}, {"spacing_m", .008},
                   {"length_m", {.01, .025}},    {"radius_m", {.0008, .002}},
                   {"max_snap_m", .002}};
        J yarn = {{"version", 1}, {"seed", 7}, {"groups", J::array({patch})}};
        auto fringe = forge::applyClothFrayGLB(input.string(), "cloth", yarn, output.string());
        require(fringe.at("output_written") && fringe.at("fray").at("strand_count") > 2,
                "fraying the named cloth should emit separate strands");
        auto frayed = forge::detail::readSceneDocument(output.string());
        auto f = J::parse(frayed->json, frayed->json + frayed->json_size);
        const auto& parent = f.at("nodes")[0];
        const size_t child = parent.at("children")[0];
        require(f.at("nodes")[child].at("name") == "cloth.fray" &&
                    f.at("meshes")[0] == doc.at("meshes")[0] && f.at("meshes")[1] == unedited &&
                    f.at("nodes")[1] == doc.at("nodes")[1] &&
                    std::equal(bin.begin(), bin.end(), static_cast<const uint8_t*>(frayed->bin)),
                "fraying changed a source mesh, texture buffer or unrelated instance");
        float world[16];
        cgltf_node_transform_world(&frayed->nodes[child], world);
        require(world[12] == 1 && world[13] == 2 && world[14] == 3,
                "fray child must follow the garment transform exactly once");
        published = contents();
        auto blocked = forge::applyClothFrayGLB(input.string(), "cloth", yarn, output.string(),
                                                contract.string());
        require(!blocked.at("ok") && !blocked.at("output_written") && contents() == published,
                "a rejected fray must preserve the last good file");
        bool duplicateRejected = false;
        try {
            forge::applyClothFrayGLB(output.string(), "cloth", yarn,
                                     (dir / "duplicate.glb").string());
        } catch (const std::invalid_argument&) {
            duplicateRejected = true;
        }
        require(duplicateRejected, "accidentally adding a second copy of the fringe must fail");
        // Inherit the actual local base color. With a red texel and a .4 red factor the
        // exported yarn should contain baked red vertex colors and have a neutral PBR factor.
        auto tinted = doc;
        auto& colorMaterial =
            tinted["materials"][prim.at("material").get<size_t>()]["pbrMetallicRoughness"];
        colorMaterial["baseColorFactor"] = {.4, 0., 0., 1.};
        auto tintedBin = bin;
#ifdef __APPLE__
        const std::vector<uint8_t> redPNG = {
            137, 80,  78,  71, 13, 10,  26,  10, 0,   0,   0,   13,  73,  72, 68,  82, 0, 0,
            0,   1,   0,   0,  0,  1,   8,   2,  0,   0,   0,   144, 119, 83, 222, 0,  0, 0,
            12,  73,  68,  65, 84, 120, 156, 99, 248, 207, 192, 0,   0,   3,  1,   1,  0, 201,
            254, 146, 239, 0,  0,  0,   0,   73, 69,  78,  68,  174, 66,  96, 130};
        auto viewIndex = tinted["bufferViews"].size();
        tinted["bufferViews"].push_back(
            {{"buffer", 0}, {"byteOffset", tintedBin.size()}, {"byteLength", redPNG.size()}});
        tintedBin.insert(tintedBin.end(), redPNG.begin(), redPNG.end());
        tinted["buffers"][0]["byteLength"] = tintedBin.size();
        tinted["images"] = {{{"mimeType", "image/png"}, {"bufferView", viewIndex}}};
        tinted["textures"] = {{{"source", 0}}};
        colorMaterial["baseColorTexture"] = {{"index", 0}};
        colorMaterial["baseColorFactor"] = {.4, .6, .8, 1.};
#endif
        forge::detail::writeEmbeddedGLB(tinted, tintedBin, input.string());
        yarn["inherit_base_color"] = true;
        require(forge::applyClothFrayGLB(input.string(), "cloth", yarn, output.string()).at("ok"),
                "inherit garment color");
        auto dyed = forge::detail::readSceneDocument(output.string());
        const auto& strand = dyed->meshes[dyed->meshes_count - 1].primitives[0];
        auto* dye = cgltf_find_accessor(&strand, cgltf_attribute_type_color, 0);
        float rgb[3]{};
        require(dye && cgltf_accessor_read_float(dye, 0, rgb, 3) && rgb[0] > .33 &&
                    rgb[0] <= .401 && rgb[1] < .0001 && rgb[2] < .0001 &&
                    strand.material->pbr_metallic_roughness.base_color_factor[0] == 1.,
                "inherited linear texture was lost or multiplied twice");

        // A flap and a distant panel share a mesh but have different material primitives.
        // The distant panel must be retained even when it contains no fit anchors.
        auto split = doc;
        split["nodes"][0].erase("translation");
        std::vector<float> displaced;
        for (size_t i = 0; i < positions.count; ++i) {
            float v[3];
            cgltf_accessor_read_float(&positions, i, v, 3);
            displaced.insert(displaced.end(), {v[0] + 1, v[1], v[2]});
        }
        auto pIndex = forge::detail::appendClothAccessor(split, bin, displaced, 3);
        split["accessors"][pIndex]["min"] = {.9, -.1, -.005};
        split["accessors"][pIndex]["max"] = {1.1, .1, .005};
        auto remote = split["meshes"][0]["primitives"][0];
        remote["attributes"]["POSITION"] = pIndex;
        split["meshes"][0]["primitives"].push_back(remote);
        split["buffers"][0]["byteLength"] = bin.size();
        forge::detail::writeEmbeddedGLB(split, bin, input.string());
        J fit = {{"type", "body_clearance"},
                 {"body", "lining"},
                 {"clearance_m", .01},
                 {"max_move_m", .05},
                 {"anchors", {{{"anchor_m", {.1, .1, -.005}}, {"radius_m", .06}}}}};
        J settle = {{"version", 1}, {"node", "cloth"}, {"operations", {fit}}};
        auto fitted =
            forge::applyClothReferenceGLB(input.string(), "cloth", settle, output.string());
        require(fitted.at("ok") && fitted.at("clearance").size() == 1 &&
                    fitted.at("clearance")[0].at("controls")[0].at("after_m") < .011,
                "material split interrupted a single clearance solve");
        auto resolved = forge::detail::readSceneDocument(output.string());
        auto* farPos = cgltf_find_accessor(&resolved->meshes[0].primitives[1],
                                           cgltf_attribute_type_position, 0);
        std::vector<float> unchanged(displaced.size());
        require(cgltf_accessor_unpack_floats(farPos, unchanged.data(), unchanged.size()) ==
                        unchanged.size() &&
                    unchanged == displaced,
                "body clearance shifted an unrelated primitive");
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
