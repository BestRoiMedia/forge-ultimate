#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "forge/ClothFray.hpp"
#include "forge/Materials.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <cgltf.h>
#include <filesystem>
#include <string_view>

namespace forge {
namespace {
using J = nlohmann::json;
using namespace rigmath;

const cgltf_node& selectGarment(const cgltf_data& scene, const std::string& name) {
    const cgltf_node* selected = nullptr;
    for (auto node : detail::activeSceneNodes(scene)) {
        if (!node->mesh || ((!node->name || node->name != name) &&
                            (!node->mesh->name || node->mesh->name != name)))
            continue;
        if (selected)
            throw std::invalid_argument("ambiguous cloth part; select a unique active node name: " +
                                        name);
        selected = node;
    }
    if (!selected)
        throw std::invalid_argument("unknown cloth part: " + name);
    if (selected->skin || selected->has_mesh_gpu_instancing)
        throw std::invalid_argument("fray a rigid garment before skinning or GPU instancing");
    for (size_t i = 0; i < selected->mesh->primitives_count; ++i) {
        const auto& p = selected->mesh->primitives[i];
        if (p.targets_count || p.has_draco_mesh_compression)
            throw std::invalid_argument(
                "fray requires a triangle garment without morphs or compressed geometry");
        const auto* position = cgltf_find_accessor(&p, cgltf_attribute_type_position, 0);
        for (const auto* a : {position, static_cast<const cgltf_accessor*>(p.indices)})
            if (a && (a->is_sparse || (a->buffer_view && a->buffer_view->has_meshopt_compression)))
                throw std::invalid_argument(
                    "expand compressed or sparse garment accessors before fraying");
    }
    float m[16];
    cgltf_node_transform_world(selected, m);
    const Vec3 basis[] = {{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}};
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            if (std::abs(dot(basis[i], basis[j]) - (i == j ? 1. : 0.)) > .0001)
                throw std::invalid_argument(
                    "apply garment scale and shear before specifying fray distances in metres");
    return *selected;
}

using Color = std::array<float, 3>;

void blendRootNormals(const Mesh& yarn, std::vector<Vec3>& normals, const ClothFrayRoot& root,
                      Vec3 contact, Vec3 normal) {
    const double mag = length(normal);
    if (mag < 1e-8)
        return;
    normal = normal * (1. / mag);
    const auto end = root.firstVertex + root.vertexCount;
    double reach = 0.;
    for (size_t i = root.firstVertex; i < end; ++i)
        reach = std::max(reach, length(yarn.positions[i] - contact));
    if (reach <= 0)
        return;
    for (size_t i = root.firstVertex; i < end; ++i) {
        const double m = length(normals[i]);
        if (m == 0)
            continue;
        Vec3 n = normals[i] * (1. / m);
        double facing = dot(n, normal);
        // A hem has two sides. Match their shading at the root, then restore the
        // strand's own curvature over the first half of its length.
        double t = std::clamp(1. - length(yarn.positions[i] - contact) / (.5 * reach), 0., 1.);
        const double follow = .9 * t * t * (3. - 2. * t) * std::min(1., std::abs(facing) * 2.);
        normals[i] = n * (1. - follow) + normal * std::copysign(follow, facing);
    }
}

void inheritRootAppearance(Mesh& yarn, std::vector<Vec3>& normals, const cgltf_mesh& garment,
                           const std::vector<ClothFrayRoot>& roots) {
    // Imported triangles retain primitive/index order. Sample within the root triangle's own
    // UV chart, including split texture seams, and bake its color into the strand vertices.
    size_t firstFace = 0;
    std::vector<size_t> ends;
    std::vector<std::vector<const ClothFrayRoot*>> grouped(garment.primitives_count);
    for (size_t i = 0; i < garment.primitives_count; ++i) {
        const auto& p = garment.primitives[i];
        auto* pos = cgltf_find_accessor(&p, cgltf_attribute_type_position, 0);
        firstFace += (p.indices ? p.indices->count : pos->count) / 3;
        ends.push_back(firstFace);
    }
    for (const auto& root : roots) {
        const auto bucket =
            size_t(std::upper_bound(ends.begin(), ends.end(), root.face) - ends.begin());
        grouped.at(bucket).push_back(&root);
    }
    for (size_t i = 0; i < grouped.size(); ++i) {
        if (grouped[i].empty())
            continue;
        const auto& prim = garment.primitives[i];
        const auto* mat = prim.material;
        if (mat && mat->alpha_mode != cgltf_alpha_mode_opaque)
            throw std::invalid_argument("inherit_base_color requires an opaque cloth material");
        SourceTexturedMesh swatches;
        const auto* view = mat && mat->has_pbr_metallic_roughness
                               ? &mat->pbr_metallic_roughness.base_color_texture
                               : nullptr;
        if (mat && mat->has_pbr_metallic_roughness)
            std::copy_n(mat->pbr_metallic_roughness.base_color_factor, 4,
                        swatches.baseColorFactor.begin());
        const cgltf_accessor* uv = nullptr;
        if (view && view->texture) {
            const auto* tex = view->texture;
            const auto* img = tex->image ? tex->image : tex->webp_image;
            if (!img || !img->buffer_view || !img->buffer_view->buffer ||
                !img->buffer_view->buffer->data)
                throw std::invalid_argument(
                    "embed the source base color image in a GLB buffer view for inheritance");
            const auto* v = img->buffer_view;
            const auto* data = static_cast<const uint8_t*>(v->buffer->data) + v->offset;
            swatches.encodedImageBytes.assign(data, data + v->size);
            int set = view->has_transform && view->transform.has_texcoord ? view->transform.texcoord
                                                                          : view->texcoord;
            uv = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, set);
            if (!uv)
                throw std::invalid_argument("missing UV set for cloth base color texture");
            if (tex->sampler) {
                swatches.wrapS = tex->sampler->wrap_s;
                swatches.wrapT = tex->sampler->wrap_t;
            }
        }
        const auto* rgb = cgltf_find_accessor(&prim, cgltf_attribute_type_color, 0);
        const auto* normal = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
        const auto* pos = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
        std::vector<Color> localColors;
        for (auto root : grouped[i]) {
            const size_t offset = (root->face - (i ? ends[i - 1] : 0)) * 3;
            Color tint = rgb ? Color{0, 0, 0} : Color{1, 1, 1};
            std::array<float, 2> coord{};
            Vec3 contact{}, smooth{};
            for (size_t k = 0; k < 3; ++k) {
                auto index =
                    prim.indices ? cgltf_accessor_read_index(prim.indices, offset + k) : offset + k;
                auto weight = float(root->bary[k]);
                float value[4]{};
                if (normal) {
                    if (!cgltf_accessor_read_float(normal, index, value, 3))
                        throw std::invalid_argument("unable to sample garment normals");
                    smooth = smooth + Vec3{value[0], value[1], value[2]} * weight;
                    if (!cgltf_accessor_read_float(pos, index, value, 3))
                        throw std::invalid_argument("unable to sample garment position");
                    contact = contact + Vec3{value[0], value[1], value[2]} * weight;
                }
                if (rgb) {
                    if (!cgltf_accessor_read_float(rgb, index, value, 4))
                        throw std::invalid_argument("unable to sample garment COLOR_0");
                    for (size_t c = 0; c < 3; ++c)
                        tint[c] += weight * value[c];
                }
                if (uv) {
                    if (!cgltf_accessor_read_float(uv, index, value, 2))
                        throw std::invalid_argument("unable to sample garment texture coordinates");
                    for (size_t c = 0; c < 2; ++c)
                        coord[c] += weight * value[c];
                }
            }
            if (normal)
                blendRootNormals(yarn, normals, *root, contact, smooth);
            if (uv && view->has_transform) {
                const auto& tr = view->transform;
                float u = coord[0] * tr.scale[0], v = coord[1] * tr.scale[1];
                coord = {tr.offset[0] + std::cos(tr.rotation) * u - std::sin(tr.rotation) * v,
                         tr.offset[1] + std::sin(tr.rotation) * u + std::cos(tr.rotation) * v};
            }
            if (uv)
                swatches.uvs.push_back(coord);
            localColors.push_back(tint);
        }
        const auto sampled = uv ? sampleBaseColorAtVertices(swatches) : std::vector<Color>{};
        if (uv && sampled.size() != localColors.size())
            throw std::invalid_argument(
                "native base color sampler could not decode garment texture");
        for (size_t j = 0; j < grouped[i].size(); ++j) {
            const auto& r = *grouped[i][j];
            for (size_t k = r.firstVertex; k < r.firstVertex + r.vertexCount; ++k)
                for (size_t c = 0; c < 3; ++c) {
                    // Keep the parent material's value at the attachment with subtle yarn
                    // variation.
                    float shade = .85f + .15f * yarn.vertexColors[k][c];
                    yarn.vertexColors[k][c] = shade * localColors[j][c] *
                                              (uv ? sampled[j][c] : swatches.baseColorFactor[c]);
                }
        }
    }
}

size_t writeYarnMesh(J& doc, std::vector<uint8_t>& bin, const Mesh& mesh,
                     const std::vector<Vec3>& yarnNormals, size_t material,
                     const std::string& name) {
    const auto bounds = meshBounds(mesh);
    if (mesh.triangles.empty())
        throw std::invalid_argument("fray guide produced no strand triangles");
    std::vector<float> coordinates, normals, colors;
    coordinates.reserve(mesh.positions.size() * 3);
    normals.reserve(coordinates.capacity());
    for (auto p : mesh.positions)
        coordinates.insert(coordinates.end(), {float(p.x), float(p.y), float(p.z)});
    for (auto n : yarnNormals) {
        const auto mag = length(n);
        if (!(mag > 0) || !std::isfinite(mag))
            throw std::runtime_error("fray generated a vertex without a normal");
        normals.insert(normals.end(), {float(n.x / mag), float(n.y / mag), float(n.z / mag)});
    }
    auto pos = detail::appendClothAccessor(doc, bin, coordinates, 3);
    auto extrema = [](Vec3 p) { return J::array({float(p.x), float(p.y), float(p.z)}); };
    doc["accessors"][pos]["min"] = extrema(bounds.minimum);
    doc["accessors"][pos]["max"] = extrema(bounds.maximum);
    J attributes = {{"POSITION", pos},
                    {"NORMAL", detail::appendClothAccessor(doc, bin, normals, 3)}};
    if (!mesh.vertexColors.empty()) {
        if (mesh.vertexColors.size() != mesh.positions.size())
            throw std::runtime_error("wrong fray vertex color count");
        colors.reserve(coordinates.size());
        for (const auto& c : mesh.vertexColors)
            colors.insert(colors.end(), c.begin(), c.end());
        attributes["COLOR_0"] = detail::appendClothAccessor(doc, bin, colors, 3);
    }
    const size_t index = detail::appendClothAccessor(doc, bin, mesh.triangles, 1, true);
    J primitive = {{"attributes", attributes}, {"indices", index}, {"material", material}};
    doc["meshes"].push_back({{"name", name}, {"primitives", J::array({primitive})}});
    return doc["meshes"].size() - 1;
}
} // namespace

nlohmann::json applyClothFrayGLB(const std::string& input, const std::string& meshName,
                                 const J& guide, const std::string& output,
                                 const std::string& integrityContract) {
    namespace fs = std::filesystem;
    if (meshName.empty() || input.empty() || output.empty() ||
        fs::weakly_canonical(input) == fs::weakly_canonical(output))
        throw std::invalid_argument("provide a cloth part name and a separate output GLB");
    const auto scene = detail::readSceneDocument(input);
    if (!scene->bin || scene->buffers_count != 1 || scene->buffers[0].uri)
        throw std::invalid_argument("cloth-fray requires a self-contained GLB");
    for (size_t i = 0; i < scene->images_count; ++i)
        if (scene->images[i].uri && !std::string_view(scene->images[i].uri).starts_with("data:"))
            throw std::invalid_argument("embed external textures before editing the garment");
    const auto& target = selectGarment(*scene, meshName);
    const std::string name = meshName + ".fray";
    for (auto node : detail::activeSceneNodes(*scene))
        if ((node->name && node->name == name) ||
            (node->mesh && node->mesh->name && node->mesh->name == name))
            throw std::invalid_argument(
                "fray layer already exists; rebuild from the unfrayed garment: " + name);

    // Read triangles in garment-local coordinates. The new node inherits exactly this frame.
    cgltf_node local{};
    local.mesh = target.mesh;
    local.has_matrix = true;
    local.matrix[0] = local.matrix[5] = local.matrix[10] = local.matrix[15] = 1;
    J stats;
    const bool inherit = guide.value("inherit_base_color", false);
    std::vector<ClothFrayRoot> roots;
    auto yarn =
        makeClothFray(detail::restSceneMesh({&local}), guide, &stats, inherit ? &roots : nullptr);
    auto normals = detail::clothVertexNormals(yarn);
    if (inherit)
        inheritRootAppearance(yarn, normals, *target.mesh, roots);
    stats["inherited_base_color"] = inherit;
    J doc = J::parse(scene->json, scene->json + scene->json_size);
    const auto* bytes = static_cast<const uint8_t*>(scene->bin);
    std::vector<uint8_t> bin(bytes, bytes + scene->buffers[0].size);
    J color =
        inherit ? J::array({1., 1., 1.}) : guide.value("color_linear", J::array({.14, .115, .10}));
    const auto roughness = guide.value("roughness", .92);
    color.push_back(1.);
    doc["materials"].push_back(
        {{"name", name + ".yarn"},
         {"pbrMetallicRoughness",
          {{"baseColorFactor", color}, {"metallicFactor", 0.}, {"roughnessFactor", roughness}}}});
    const size_t layer = writeYarnMesh(doc, bin, yarn, normals, doc["materials"].size() - 1, name);
    const size_t parent = &target - scene->nodes;
    const auto child = doc["nodes"].size();
    doc["nodes"][parent]["children"].push_back(child);
    doc["nodes"].push_back({{"name", name}, {"mesh", layer}});
    doc["buffers"][0]["byteLength"] = bin.size();
    J report = {{"ok", false},       {"schema", "forge.cloth-fray/1"}, {"mesh", meshName},
                {"fray_part", name}, {"output_written", false},        {"fray", std::move(stats)}};
    const bool accepted =
        detail::writeEmbeddedGLB(doc, bin, output, [&](const std::string& staged) {
            if (integrityContract.empty())
                return true;
            auto audit = auditSurfaceGeometry(staged, integrityContract);
            if (!audit.at("applied").get<bool>())
                throw std::invalid_argument("cloth integrity contract requires geometry checks");
            const bool ok = audit.at("ok");
            report["integrity"] = std::move(audit);
            return ok;
        });
    if (accepted) {
        report["ok"] = true;
        report["output_written"] = true;
        report["output"] = fs::absolute(output).string();
    }
    return report;
}
} // namespace forge
