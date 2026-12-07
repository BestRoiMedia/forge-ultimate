// Edits one mesh definition in a self-contained GLB. Unchanged accessors and images
// continue to reference their original bytes, including accessors shared by other meshes.
#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "RigMath.hpp"
#include "forge/ClothReference.hpp"
#include "forge/GLB.hpp"
#include "forge/SurfaceGeometryAudit.hpp"
#include <cgltf.h>
#include <map>
#include <meshoptimizer.h>
#include <numeric>

namespace forge {
namespace {
using J = nlohmann::json;
using namespace rigmath;
using detail::appendClothAccessor;
using detail::clothVertexNormals;

struct Attribute {
    size_t width;
    std::vector<float> values;

    Vec3 vectorAt(size_t i) const {
        return {values[i * width], values[i * width + 1], values[i * width + 2]};
    }
    void setVector(size_t i, Vec3 v) {
        values[i * width] = float(v.x);
        values[i * width + 1] = float(v.y);
        values[i * width + 2] = float(v.z);
    }
};

Attribute readAttribute(const cgltf_data& doc, size_t index) {
    const auto& a = doc.accessors[index];
    Attribute out{cgltf_num_components(a.type), {}};
    out.values.resize(a.count * out.width);
    if (cgltf_accessor_unpack_floats(&a, out.values.data(), out.values.size()) != out.values.size())
        throw std::invalid_argument("unreadable cloth vertex attribute");
    return out;
}

Vec3 unitOr(Vec3 n, Vec3 fallback) {
    auto mag = length(n);
    return mag > 1e-16 ? n * (1. / mag) : fallback;
}

Vec3 transport(Vec3 value, Vec3 before, Vec3 after) {
    auto a = unitOr(before, {}), b = unitOr(after, {});
    if (!length(a) || !length(b))
        return value;
    auto axis = cross(a, b);
    auto cosine = std::clamp(dot(a, b), -1., 1.);
    if (cosine < -0.9999999) {
        axis = unitOr(cross(a, std::abs(a.x) < .8 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}), {});
        return axis * (2 * dot(axis, value)) - value;
    }
    return value + cross(axis, value) + cross(axis, cross(axis, value)) * (1. / (1. + cosine));
}

using Attributes = std::map<std::string, Attribute>;
void rotateShading(Attributes& attributes, const Mesh& before, const Mesh& after) {
    const auto oldNormals = clothVertexNormals(before), newNormals = clothVertexNormals(after);
    for (const std::string key : {"NORMAL", "TANGENT"}) {
        auto it = attributes.find(key);
        if (it == attributes.end())
            continue;
        auto& att = it->second;
        for (size_t i = 0; i < after.positions.size(); ++i)
            att.setVector(i, transport(att.vectorAt(i), oldNormals[i], newNormals[i]));
    }
}

// Existing faces are identified by the Boolean kernel. Transferring each face
// separately retains authored UV and normal discontinuities, even at shared positions.
std::array<double, 3> barycentric(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 u = b - a, v = c - a, r = p - a, n = cross(u, v);
    double denom = dot(n, n);
    if (denom <= 1e-35)
        return {1, 0, 0};
    double y = dot(cross(r, v), n) / denom, z = dot(cross(u, r), n) / denom;
    return {1. - y - z, y, z};
}

std::array<double, 2> rimUV(Vec3 p, Vec3 n) {
    if (std::abs(n.x) >= std::abs(n.y) && std::abs(n.x) >= std::abs(n.z))
        return {p.z, p.y};
    if (std::abs(n.y) >= std::abs(n.z))
        return {p.x, p.z};
    return {p.x, p.y};
}

void transferCut(const Mesh& before, Mesh& after, Attributes& attrs) {
    if (after.faceIDs.size() != after.triangles.size() / 3 ||
        after.faceMaterials.size() != after.faceIDs.size())
        throw std::runtime_error("missing cloth cut face provenance");
    Attributes next;
    for (const auto& [name, a] : attrs)
        next.emplace(name, Attribute{a.width, {}});
    std::vector<Vec3> positions;
    const auto count = after.triangles.size();
    positions.reserve(count);
    for (size_t f = 0; f < count / 3; f++) {
        const auto id = after.faceIDs[f];
        const bool rim = after.faceMaterials[f] == "cloth_cut_edge";
        if (!rim && id >= before.triangles.size() / 3)
            throw std::runtime_error("invalid cloth cut face provenance");
        const auto* tri = after.triangles.data() + f * 3;
        const auto normal = unitOr(cross(after.positions[tri[1]] - after.positions[tri[0]],
                                         after.positions[tri[2]] - after.positions[tri[0]]),
                                   {0, 1, 0});
        for (int k = 0; k < 3; k++) {
            auto p = after.positions[tri[k]];
            std::array<uint32_t, 3> source{};
            std::array<double, 3> weights{};
            if (!rim) {
                std::copy_n(before.triangles.data() + size_t(id) * 3, 3, source.begin());
                weights = barycentric(p, before.positions[source[0]], before.positions[source[1]],
                                      before.positions[source[2]]);
            }
            for (auto& [name, result] : next) {
                const auto& a = attrs.at(name);
                size_t offset = result.values.size();
                for (size_t c = 0; c < a.width; c++) {
                    double value = 0;
                    if (!rim) {
                        for (size_t j = 0; j < 3; j++)
                            value += weights[j] * a.values[source[j] * a.width + c];
                    } else if (name.starts_with("TEXCOORD_"))
                        value = rimUV(p, normal)[c];
                    else if (name.starts_with("COLOR_"))
                        value = 1.;
                    result.values.push_back(float(value));
                }
                if (name == "NORMAL")
                    result.setVector(offset / a.width,
                                     rim ? normal
                                         : unitOr(result.vectorAt(offset / a.width), normal));
                if (name == "TANGENT") {
                    auto tangent = unitOr(
                        cross(std::abs(normal.y) < .8 ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, normal),
                        {1, 0, 0});
                    result.setVector(offset / a.width,
                                     rim ? tangent
                                         : unitOr(result.vectorAt(offset / a.width), tangent));
                    result.values[offset + 3] = result.values[offset + 3] < 0 ? -1.f : 1.f;
                }
            }
            positions.push_back(p);
        }
    }
    after.positions = std::move(positions);
    // Weld identical exported corner tuples, keeping intentional UV and shading seams.
    std::vector<meshopt_Stream> streams{{after.positions.data(), sizeof(Vec3), sizeof(Vec3)}};
    for (const auto& [name, a] : next)
        streams.push_back({a.values.data(), a.width * sizeof(float), a.width * sizeof(float)});
    if (streams.size() <= 16) {
        size_t unique = meshopt_generateVertexRemapMulti(after.triangles.data(), nullptr, count,
                                                         count, streams.data(), streams.size());
        std::vector<Vec3> compact(unique);
        meshopt_remapVertexBuffer(compact.data(), after.positions.data(), count, sizeof(Vec3),
                                  after.triangles.data());
        after.positions = std::move(compact);
        for (auto& [name, a] : next) {
            std::vector<float> values(unique * a.width);
            meshopt_remapVertexBuffer(values.data(), a.values.data(), count,
                                      a.width * sizeof(float), after.triangles.data());
            a.values = std::move(values);
        }
    } else {
        std::iota(after.triangles.begin(), after.triangles.end(), 0u);
    }
    attrs = std::move(next);
}

void appendGeometry(Mesh& whole, const Mesh& part) {
    const size_t base = whole.positions.size();
    if (base + part.positions.size() > UINT32_MAX)
        throw std::length_error("garment exceeds index range");
    whole.positions.insert(whole.positions.end(), part.positions.begin(), part.positions.end());
    for (auto i : part.triangles)
        whole.triangles.push_back(uint32_t(base + i));
}

struct EditablePrimitive {
    Mesh mesh;
    Attributes attributes;
    bool topologyChanged = false;
};

EditablePrimitive readPrimitive(const cgltf_data& data, const J& primitive, bool cutting) {
    if (primitive.value("mode", 4) != 4 || primitive.contains("extensions"))
        throw std::invalid_argument("cloth-cut requires an uncompressed triangle primitive");
    if (primitive.contains("targets"))
        throw std::invalid_argument("edit the garment bind mesh before adding morph targets");
    Mesh mesh;
    auto& bindings = primitive.at("attributes");
    auto pos = readAttribute(data, bindings.at("POSITION"));
    for (size_t i = 0; i < pos.values.size() / 3; i++)
        mesh.positions.push_back(pos.vectorAt(i));
    if (primitive.contains("indices")) {
        const auto& indices = data.accessors[primitive.at("indices").get<size_t>()];
        mesh.triangles.resize(indices.count);
        if (cgltf_accessor_unpack_indices(&indices, mesh.triangles.data(), 4, indices.count) !=
            indices.count)
            throw std::invalid_argument("unreadable cloth indices");
    } else {
        mesh.triangles.resize(mesh.positions.size());
        std::iota(mesh.triangles.begin(), mesh.triangles.end(), 0u);
    }
    meshBounds(mesh);
    Attributes attrs;
    for (const auto& [name, index] : bindings.items()) {
        if (name == "POSITION")
            continue;
        const bool shading = name == "NORMAL" || name == "TANGENT";
        if (cutting && !shading && !name.starts_with("COLOR_") && !name.starts_with("TEXCOORD_"))
            throw std::invalid_argument("topology cut cannot remap garment attribute " + name +
                                        "; cut before binding");
        if (cutting || shading)
            attrs.emplace(name, readAttribute(data, index));
    }
    return {std::move(mesh), std::move(attrs)};
}

void editPrimitives(std::vector<EditablePrimitive>& parts, const J& guide,
                    const std::map<std::string, Mesh>& colliders, J& clearanceReports) {
    const auto& operations = guide.at("operations");
    if (!operations.is_array() || operations.empty())
        throw std::invalid_argument("empty cloth operations");
    for (const auto& op : operations) {
        J step = guide;
        step["operations"] = J::array({op});
        const bool clearance = op.at("type") == "body_clearance";
        const Mesh* collider =
            clearance ? &colliders.at(op.at("body").get<std::string>()) : nullptr;
        // A material boundary can split a single physical flap into several primitives.
        // Fit all its vertices together, then return them to their original accessors.
        if (clearance && parts.size() > 1) {
            Mesh whole;
            for (const auto& part : parts)
                appendGeometry(whole, part.mesh);
            const auto fitted = applyClothReference(whole, step, collider, &clearanceReports);
            auto cursor = fitted.positions.begin();
            for (auto& part : parts) {
                Mesh next = part.mesh;
                std::copy_n(cursor, next.positions.size(), next.positions.begin());
                cursor += next.positions.size();
                rotateShading(part.attributes, part.mesh, next);
                part.mesh = std::move(next);
            }
            continue;
        }
        for (auto& part : parts) {
            auto& mesh = part.mesh;
            mesh.faceIDs.clear();
            mesh.faceMaterials.clear();
            Mesh next = applyClothReference(mesh, step, collider, &clearanceReports);
            if (op.at("type") == "cut") {
                if (next.triangles.empty())
                    throw std::invalid_argument("cut would remove the entire garment");
                if (next.faceIDs.empty() && next.triangles == mesh.triangles)
                    continue;
                transferCut(mesh, next, part.attributes);
                part.topologyChanged = true;
            } else {
                rotateShading(part.attributes, mesh, next);
            }
            mesh = std::move(next);
        }
    }
}

void writePrimitive(J& doc, std::vector<uint8_t>& bin, J& primitive,
                    const EditablePrimitive& part) {
    auto& bindings = primitive.at("attributes");
    const auto& mesh = part.mesh;
    auto bounds = meshBounds(mesh);
    std::vector<float> coordinates;
    coordinates.reserve(mesh.positions.size() * 3);
    for (auto p : mesh.positions)
        coordinates.insert(coordinates.end(), {float(p.x), float(p.y), float(p.z)});
    auto positionIndex = appendClothAccessor(doc, bin, coordinates, 3);
    auto& accessor = doc.at("accessors").at(positionIndex);
    auto extrema = [](Vec3 p) { return J::array({float(p.x), float(p.y), float(p.z)}); };
    accessor["min"] = extrema(bounds.minimum);
    accessor["max"] = extrema(bounds.maximum);
    bindings["POSITION"] = positionIndex;
    for (const auto& [name, a] : part.attributes)
        bindings[name] = appendClothAccessor(doc, bin, a.values, a.width);
    if (part.topologyChanged)
        primitive["indices"] = appendClothAccessor(doc, bin, mesh.triangles, 1, true);
}

// Check the other active scene nodes in the garment definition’s coordinate system.
Mesh referenceOccluders(const cgltf_data& data, size_t meshIndex,
                        const std::string& colliderName = {}) {
    const cgltf_node* selected = nullptr;
    detail::SceneNodes others;
    for (auto node : detail::activeSceneNodes(data)) {
        if (!node->mesh)
            continue;
        if (node->mesh == data.meshes + meshIndex) {
            if (selected)
                throw std::invalid_argument(
                    "visibility checks require one active instance of the garment");
            if (node->skin || node->has_mesh_gpu_instancing)
                throw std::invalid_argument(
                    "run visibility checks on a static, uninstanced garment pose");
            selected = node;
        } else if (colliderName.empty() ||
                   ((node->mesh->name && colliderName == node->mesh->name) ||
                    (node->name && colliderName == node->name))) {
            if (!colliderName.empty() && (node->skin || node->has_mesh_gpu_instancing))
                throw std::invalid_argument(
                    "body clearance requires a static, uninstanced collider");
            others.push_back(node);
        }
    }
    if (!selected)
        throw std::invalid_argument(
            "garment needs an active scene instance for visible-edge checks");
    if (!colliderName.empty() && others.size() != 1)
        throw std::invalid_argument(
            "body clearance requires exactly one distinct active collider mesh named " +
            colliderName);
    if (others.empty())
        return {};
    float m[16];
    cgltf_node_transform_world(selected, m);
    const Vec3 x{m[0], m[1], m[2]}, y{m[4], m[5], m[6]}, z{m[8], m[9], m[10]},
        t{m[12], m[13], m[14]};
    if (!colliderName.empty() &&
        (std::abs(length(x) - 1.) > 1e-5 || std::abs(length(y) - 1.) > 1e-5 ||
         std::abs(length(z) - 1.) > 1e-5 || std::abs(dot(x, y)) > 1e-5 ||
         std::abs(dot(x, z)) > 1e-5 || std::abs(dot(y, z)) > 1e-5))
        throw std::invalid_argument(
            "apply garment node scale and shear before fitting clearance in metres");
    double det = dot(x, cross(y, z));
    if (std::abs(det) < 1e-14)
        throw std::invalid_argument("singular garment instance transform");
    auto occluders = detail::restSceneMesh(others);
    for (auto& p : occluders.positions) {
        auto v = p - t;
        p = {dot(v, cross(y, z)) / det, dot(v, cross(z, x)) / det, dot(v, cross(x, y)) / det};
    }
    return occluders;
}

} // namespace
J applyClothReferenceGLB(const std::string& input, const std::string& meshName, const J& guide,
                         const std::string& output, const std::string& integrityContract) {
    namespace fs = std::filesystem;
    if (meshName.empty() || output.empty() ||
        fs::weakly_canonical(input) == fs::weakly_canonical(output))
        throw std::invalid_argument("provide a mesh name and a separate output GLB");
    if (guide.contains("node") && guide.at("node") != meshName)
        throw std::invalid_argument("guide node does not match selected mesh name");
    auto data = detail::readSceneDocument(input);
    if (!data->bin || data->buffers_count != 1 || data->buffers[0].uri)
        throw std::invalid_argument("cloth-cut requires a self-contained GLB");
    for (size_t i = 0; i < data->images_count; i++)
        if (data->images[i].uri && !std::string_view(data->images[i].uri).starts_with("data:"))
            throw std::invalid_argument("embed external textures before editing a GLB");
    J doc = J::parse(data->json, data->json + data->json_size);
    auto bytes = static_cast<const uint8_t*>(data->bin);
    std::vector<uint8_t> bin(bytes, bytes + data->buffers[0].size);
    const auto& meshes = doc.at("meshes");
    size_t selectedIndex = meshes.size();
    for (size_t i = 0; i < meshes.size(); ++i) {
        if (meshes.at(i).value("name", std::string{}) != meshName)
            continue;
        if (selectedIndex != meshes.size())
            throw std::invalid_argument("ambiguous mesh name: " + meshName);
        selectedIndex = i;
    }
    if (selectedIndex == meshes.size())
        throw std::invalid_argument("unknown mesh name: " + meshName);
    auto& primitives = doc.at("meshes").at(selectedIndex).at("primitives");
    const auto& ops = guide.at("operations");
    bool cutting =
        std::any_of(ops.begin(), ops.end(), [](const J& op) { return op.at("type") == "cut"; });
    if (cutting && primitives.size() != 1)
        throw std::invalid_argument("topology cut requires a single closed garment primitive");
    const bool checking = guide.contains("checks");
    bool changed = false;
    std::map<std::string, Mesh> colliders;
    for (const auto& op : ops)
        if (op.at("type") == "body_clearance") {
            const auto name = op.at("body").get<std::string>();
            if (name.empty() || name == meshName)
                throw std::invalid_argument("body clearance needs a distinct named collider");
            if (!colliders.contains(name))
                colliders.emplace(name, referenceOccluders(*data, selectedIndex, name));
        }
    J clearanceReports = J::array();
    Mesh before, after;
    std::vector<EditablePrimitive> parts;
    for (auto& prim : primitives) {
        parts.push_back(readPrimitive(*data, prim, cutting));
        if (checking)
            appendGeometry(before, parts.back().mesh);
    }
    editPrimitives(parts, guide, colliders, clearanceReports);
    for (size_t i = 0; i < parts.size(); ++i) {
        changed |= parts[i].topologyChanged;
        writePrimitive(doc, bin, primitives[i], parts[i]);
        if (checking)
            appendGeometry(after, parts[i].mesh);
    }
    J report = {{"schema", "forge.cloth-cut/1"},
                {"ok", true},
                {"mesh", meshName},
                {"operations", ops.size()},
                {"topology_changed", changed},
                {"output_written", false}};
    if (!clearanceReports.empty())
        report["clearance"] = std::move(clearanceReports);
    if (checking) {
        auto occluders = referenceOccluders(*data, selectedIndex);
        report["before"] = checkClothReference(before, occluders, guide);
        auto checks = checkClothReference(after, occluders, guide);
        bool pass = std::all_of(checks.begin(), checks.end(),
                                [](const J& v) { return v.at("ok") == true; });
        report["after"] = std::move(checks);
        if (!pass) {
            report["ok"] = false;
            return report;
        }
    }
    doc.at("buffers").at(0)["byteLength"] = bin.size();
    auto validate = [&](const std::string& stagedPath) {
        if (integrityContract.empty())
            return true;
        auto audit = auditSurfaceGeometry(stagedPath, integrityContract);
        if (!audit.at("applied").get<bool>())
            throw std::invalid_argument("cloth integrity contract requires geometry checks");
        const bool ok = audit.at("ok");
        report["integrity"] = std::move(audit);
        return ok;
    };
    if (!detail::writeEmbeddedGLB(doc, bin, output, validate)) {
        report["ok"] = false;
        return report;
    }
    report["output_written"] = true;
    report["output"] = fs::absolute(output).string();
    return report;
}
} // namespace forge
