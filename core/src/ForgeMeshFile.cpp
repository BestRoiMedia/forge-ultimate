#include "forge/Portable.hpp"
#include "forge/blender/ForgeMeshFile.hpp"
#include "forge/blender/Multires.hpp"
#include "GlbEdit.hpp"
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace forge::blender {
namespace {

using J = nlohmann::json;
namespace fs = std::filesystem;

constexpr char kMagic[8] = {'F', 'O', 'R', 'G', 'E', 'M', 'S', 'H'};
constexpr uint32_t kVersion = 1;

bool sidecarEnabled() {
    const char* env = std::getenv("FORGE_MESH_FILE");
    return !(env && std::string(env) == "0");
}

// FNV-1a 64 over the float32 positions and triangle indices a GLB primitive holds.
std::string fingerprintTriangles(const std::vector<float>& pos, const std::vector<uint32_t>& idx) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    const uint64_t np = pos.size(), ni = idx.size();
    mix(&np, sizeof np);
    mix(&ni, sizeof ni);
    if (!pos.empty()) mix(pos.data(), pos.size() * sizeof(float));
    if (!idx.empty()) mix(idx.data(), idx.size() * sizeof(uint32_t));
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

struct GlbPrim {
    std::string fingerprint;
    size_t vertices{0}, triangles{0};
};

// Fingerprint of every triangle primitive in a GLB, keyed by (mesh index, primitive index).
std::map<std::pair<int, int>, GlbPrim> fingerprintGlb(const std::string& path) {
    std::map<std::pair<int, int>, GlbPrim> out;
    glbedit::Editor ed(path);
    const auto& meshes = ed.json.value("meshes", J::array());
    for (size_t mi = 0; mi < meshes.size(); ++mi) {
        const auto& prims = meshes[mi].value("primitives", J::array());
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            const auto& prim = prims[pi];
            if (prim.value("mode", 4) != 4 || !prim.contains("attributes") || !prim["attributes"].contains("POSITION")) continue;
            const auto posS = ed.read(prim["attributes"]["POSITION"].get<size_t>());
            std::vector<float> pos(posS.count * 3);
            for (size_t i = 0; i < posS.count; ++i)
                for (int c = 0; c < 3; ++c) pos[3 * i + size_t(c)] = float(posS.at(i, c));
            std::vector<uint32_t> idx;
            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"].get<size_t>());
                idx.resize(idxS.count);
                for (size_t k = 0; k < idxS.count; ++k) idx[k] = uint32_t(idxS.at(k, 0));
            } else {
                idx.resize(posS.count);
                for (size_t k = 0; k < posS.count; ++k) idx[k] = uint32_t(k);
            }
            out[{int(mi), int(pi)}] = {fingerprintTriangles(pos, idx), posS.count, idx.size() / 3};
        }
    }
    return out;
}

bool isStandardGlbAttribute(const AttributeLayer& a) {
    if (a.name.rfind("region:", 0) == 0) return a.domain == AttrDomain::Point;
    if (a.domain != AttrDomain::Point) return false;
    static const std::set<std::string> standard = {"normal", "tangent", "uv", "uv1", "color"};
    return standard.count(a.name) > 0;
}

// ---- binary blob writer / reader ----
struct Blob {
    std::vector<uint8_t> bytes;
    template <class T>
    J put(const std::vector<T>& v) {
        const size_t off = bytes.size(), len = v.size() * sizeof(T);
        bytes.resize(off + len);
        if (len) std::memcpy(bytes.data() + off, v.data(), len);
        while (bytes.size() % 8) bytes.push_back(0);
        return J::array({off, v.size()});
    }
};

template <class T>
std::vector<T> take(const std::vector<uint8_t>& blob, const J& ref) {
    const size_t off = ref.at(0).get<size_t>(), n = ref.at(1).get<size_t>();
    if (off + n * sizeof(T) > blob.size()) throw std::runtime_error("forgemesh: blob reference runs past the file");
    std::vector<T> v(n);
    if (n) std::memcpy(v.data(), blob.data() + off, n * sizeof(T));
    return v;
}

J encodeLayer(const ForgeMesh& m, Blob& blob);
ForgeMesh decodeLayer(const J& L, const std::vector<uint8_t>& blob, const std::string& name);

J encodeLayer(const ForgeMesh& m, Blob& blob) {
    J L;
    L["points"] = m.numPoints();
    L["faces"] = m.numFaces();
    L["corners"] = m.numCorners();
    std::vector<double> pos(m.positions.size() * 3);
    for (size_t i = 0; i < m.positions.size(); ++i) {
        pos[3 * i] = m.positions[i].x;
        pos[3 * i + 1] = m.positions[i].y;
        pos[3 * i + 2] = m.positions[i].z;
    }
    L["positions"] = blob.put(pos);
    L["face_offsets"] = blob.put(m.faceOffsets);
    L["corner_verts"] = blob.put(m.cornerVerts);
    if (!m.skinJoints.empty()) {
        std::vector<uint16_t> j(m.skinJoints.size() * 4);
        std::vector<float> w(m.skinWeights.size() * 4);
        for (size_t i = 0; i < m.skinJoints.size(); ++i)
            for (int k = 0; k < 4; ++k) j[4 * i + size_t(k)] = m.skinJoints[i][size_t(k)];
        for (size_t i = 0; i < m.skinWeights.size(); ++i)
            for (int k = 0; k < 4; ++k) w[4 * i + size_t(k)] = m.skinWeights[i][size_t(k)];
        L["skin_joints"] = blob.put(j);
        L["skin_weights"] = blob.put(w);
    }
    bool anyEdgeAttr = false;
    J attrs = J::array();
    for (const auto& [key, a] : m.attributes) {
        J A = {{"name", a.name}, {"domain", domainName(a.domain)}, {"type", int(a.type)}, {"count", a.count()}};
        if (!a.fdata.empty()) A["fdata"] = blob.put(a.fdata);
        if (!a.idata.empty()) A["idata"] = blob.put(a.idata);
        if (!a.sdata.empty()) A["sdata"] = a.sdata;
        if (a.domain == AttrDomain::Edge) anyEdgeAttr = true;
        attrs.push_back(std::move(A));
    }
    L["attributes"] = std::move(attrs);
    if (m.extras) {
        J E = {{"meta", m.extras->meta}};
        if (m.extras->multires) {
            const MultiresStack& st = *m.extras->multires;
            J D = J::array();
            for (const auto& d : st.detail) D.push_back(d.empty() ? J() : blob.put(d));
            E["multires"] = {{"base", encodeLayer(st.base, blob)},
                             {"base_crease", blob.put(st.baseCrease)},
                             {"levels", st.levels},
                             {"current", st.current},
                             {"fingerprint", st.currentFingerprint},
                             {"detail", D}};
        }
        L["extras"] = std::move(E);
    }
    if (anyEdgeAttr) { // edge order comes from buildTopology(); store endpoints so values can be remapped exactly
        std::vector<uint32_t> ev(m.edges.size() * 2);
        for (size_t e = 0; e < m.edges.size(); ++e) {
            ev[2 * e] = m.edges[e].v0;
            ev[2 * e + 1] = m.edges[e].v1;
        }
        L["edge_verts"] = blob.put(ev);
    }
    return L;
}

ForgeMesh decodeLayer(const J& L, const std::vector<uint8_t>& blob, const std::string& name) {
    ForgeMesh m;
    m.name = name;
    const auto pos = take<double>(blob, L.at("positions"));
    m.positions.resize(pos.size() / 3);
    for (size_t i = 0; i < m.positions.size(); ++i) m.positions[i] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
    m.faceOffsets = take<uint32_t>(blob, L.at("face_offsets"));
    m.cornerVerts = take<uint32_t>(blob, L.at("corner_verts"));
    if (m.faceOffsets.empty() || m.faceOffsets.back() != m.cornerVerts.size())
        throw std::runtime_error("forgemesh: face offsets do not match corners");
    for (uint32_t v : m.cornerVerts)
        if (v >= m.positions.size()) throw std::runtime_error("forgemesh: corner points past the vertex list");
    if (L.contains("skin_joints")) {
        const auto j = take<uint16_t>(blob, L["skin_joints"]);
        const auto w = take<float>(blob, L["skin_weights"]);
        m.skinJoints.resize(j.size() / 4);
        m.skinWeights.resize(w.size() / 4);
        for (size_t i = 0; i < m.skinJoints.size(); ++i)
            for (int k = 0; k < 4; ++k) m.skinJoints[i][size_t(k)] = j[4 * i + size_t(k)];
        for (size_t i = 0; i < m.skinWeights.size(); ++i)
            for (int k = 0; k < 4; ++k) m.skinWeights[i][size_t(k)] = w[4 * i + size_t(k)];
    }
    m.buildTopology();
    std::vector<int64_t> edgeMap; // stored edge index -> rebuilt edge index
    if (L.contains("edge_verts")) {
        const auto ev = take<uint32_t>(blob, L["edge_verts"]);
        edgeMap.assign(ev.size() / 2, -1);
        for (size_t e = 0; e < edgeMap.size(); ++e) edgeMap[e] = m.findEdge(ev[2 * e], ev[2 * e + 1]);
    }
    for (const auto& A : L.at("attributes")) {
        const AttrDomain d = parseDomain(A.at("domain").get<std::string>());
        const auto type = AttrType(A.at("type").get<int>());
        AttributeLayer& a = m.ensureAttribute(d, A.at("name").get<std::string>(), type);
        AttributeLayer stored = a;
        stored.fdata = A.contains("fdata") ? take<double>(blob, A["fdata"]) : std::vector<double>{};
        stored.idata = A.contains("idata") ? take<int32_t>(blob, A["idata"]) : std::vector<int32_t>{};
        stored.sdata = A.contains("sdata") ? A["sdata"].get<std::vector<std::string>>() : std::vector<std::string>{};
        if (d != AttrDomain::Edge) {
            a.fdata = std::move(stored.fdata);
            a.idata = std::move(stored.idata);
            a.sdata = std::move(stored.sdata);
            continue;
        }
        const int comps = std::max(1, attrComponents(type));
        for (size_t e = 0; e < edgeMap.size(); ++e) {
            if (edgeMap[e] < 0) continue;
            const size_t t = size_t(edgeMap[e]);
            for (int c = 0; c < comps; ++c) {
                const size_t s = e * size_t(comps) + size_t(c), dst = t * size_t(comps) + size_t(c);
                if (s < stored.fdata.size() && dst < a.fdata.size()) a.fdata[dst] = stored.fdata[s];
            }
            if (e < stored.idata.size() && t < a.idata.size()) a.idata[t] = stored.idata[e];
            if (e < stored.sdata.size() && t < a.sdata.size()) a.sdata[t] = stored.sdata[e];
        }
    }
    if (L.contains("extras")) {
        auto ext = std::make_shared<ForgeMeshExtras>();
        ext->meta = L["extras"].value("meta", J::object());
        if (L["extras"].contains("multires")) {
            const J& M = L["extras"]["multires"];
            MultiresStack st;
            st.base = decodeLayer(M.at("base"), blob, name + ".base");
            st.baseCrease = take<double>(blob, M.at("base_crease"));
            st.levels = M.at("levels").get<int>();
            st.current = M.at("current").get<int>();
            st.currentFingerprint = M.at("fingerprint").get<std::string>();
            for (const auto& d : M.at("detail")) st.detail.push_back(d.is_null() ? std::vector<double>{} : take<double>(blob, d));
            ext->multires = std::move(st);
        }
        m.extras = ext;
    }
    m.modified = false;
    return m;
}

struct SidecarFile {
    J header;
    std::vector<uint8_t> blob;
};

SidecarFile readSidecar(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[8];
    uint32_t version = 0, jsonLen = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.read(reinterpret_cast<char*>(&jsonLen), 4);
    if (!in || std::memcmp(magic, kMagic, 8) != 0) throw std::runtime_error("not a .forgemesh file: " + path);
    if (version != kVersion) throw std::runtime_error("unsupported .forgemesh version " + std::to_string(version));
    std::string js(jsonLen, '\0');
    in.read(js.data(), jsonLen);
    SidecarFile f;
    f.header = J::parse(js);
    f.blob.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return f;
}

} // namespace

std::string forgeMeshSidecarPath(const std::string& glbPath) {
    // CLI commands save to `OUT.staged.glb` and then rename it to `OUT`; the side file belongs to `OUT`.
    static const std::string staged = ".staged.glb";
    std::string p = glbPath;
    if (p.size() > staged.size() && p.compare(p.size() - staged.size(), staged.size(), staged) == 0)
        p.resize(p.size() - staged.size());
    return fs::path(p).replace_extension(".forgemesh").string();
}

bool forgeMeshNeedsSidecar(const ForgeMesh& mesh) {
    if (mesh.extras && (mesh.extras->multires || !mesh.extras->meta.empty())) return true;
    for (size_t f = 0; f < mesh.numFaces(); ++f)
        if (mesh.faceDegree(uint32_t(f)) != 3) return true;
    for (const auto& [key, a] : mesh.attributes)
        if (!isStandardGlbAttribute(a)) return true;
    return false;
}

J writeForgeMeshSidecar(const ForgeScene& scene, const std::string& glbPath) {
    const std::string side = forgeMeshSidecarPath(glbPath);
    J rep = {{"path", side}, {"layers", 0}};
    if (!sidecarEnabled()) return rep;
    std::vector<const ForgeSceneLayer*> keep;
    for (const auto& l : scene.layers)
        if (forgeMeshNeedsSidecar(l.mesh)) keep.push_back(&l);
    std::error_code ec;
    if (keep.empty()) {
        // Remove a side file left over from an earlier save of this path, but only if it is ours.
        if (fs::exists(side, ec)) {
            std::ifstream in(side, std::ios::binary);
            char magic[8] = {};
            in.read(magic, 8);
            in.close();
            if (std::memcmp(magic, kMagic, 8) == 0) fs::remove(side, ec);
        }
        return rep;
    }
    const auto prims = fingerprintGlb(glbPath);
    Blob blob;
    J layers = J::array();
    for (const ForgeSceneLayer* l : keep) {
        const auto it = prims.find({l->meshIndex, l->primitiveIndex});
        if (it == prims.end()) continue;
        J L = encodeLayer(l->mesh, blob);
        L["name"] = l->name;
        L["mesh_index"] = l->meshIndex;
        L["primitive_index"] = l->primitiveIndex;
        L["glb_fingerprint"] = it->second.fingerprint;
        L["glb_vertices"] = it->second.vertices;
        L["glb_triangles"] = it->second.triangles;
        layers.push_back(std::move(L));
    }
    const J header = {{"schema", "forge.mesh-file/1"}, {"glb", fs::path(glbPath).filename().string()}, {"layers", layers}};
    const std::string js = header.dump();
    const fs::path tmp = side + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + tmp.string());
        const uint32_t version = kVersion, jsonLen = uint32_t(js.size());
        out.write(kMagic, 8);
        out.write(reinterpret_cast<const char*>(&version), 4);
        out.write(reinterpret_cast<const char*>(&jsonLen), 4);
        out.write(js.data(), std::streamsize(js.size()));
        out.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
        if (!out) throw std::runtime_error("short write " + tmp.string());
    }
    forge::renameReplacing(tmp, side);
    rep["layers"] = layers.size();
    return rep;
}

J applyForgeMeshSidecar(ForgeScene& scene, const std::string& glbPath) {
    const std::string side = forgeMeshSidecarPath(glbPath);
    J rep = {{"path", side}, {"restored", J::array()}, {"stale", J::array()}};
    std::error_code ec;
    if (!sidecarEnabled() || !fs::exists(side, ec)) return rep;
    SidecarFile f;
    try {
        f = readSidecar(side);
    } catch (const std::exception& e) {
        std::cerr << "forge: ignoring " << side << ": " << e.what() << "\n";
        rep["error"] = e.what();
        return rep;
    }
    const auto prims = fingerprintGlb(glbPath);
    for (const auto& L : f.header.value("layers", J::array())) {
        const int mi = L.value("mesh_index", -1), pi = L.value("primitive_index", 0);
        const auto it = prims.find({mi, pi});
        ForgeSceneLayer* target = nullptr;
        for (auto& l : scene.layers)
            if (l.meshIndex == mi && l.primitiveIndex == pi) target = &l;
        const std::string name = L.value("name", std::string());
        if (!target || it == prims.end() || it->second.fingerprint != L.value("glb_fingerprint", std::string())) {
            rep["stale"].push_back(name);
            continue;
        }
        try {
            target->mesh = decodeLayer(L, f.blob, target->name);
            rep["restored"].push_back(name);
        } catch (const std::exception& e) {
            std::cerr << "forge: could not restore layer " << name << " from " << side << ": " << e.what() << "\n";
            rep["stale"].push_back(name);
        }
    }
    return rep;
}

J inspectForgeMeshSidecar(const std::string& glbPath) {
    const std::string side = forgeMeshSidecarPath(glbPath);
    J rep = {{"schema", "forge.mesh-file-report/1"}, {"glb", glbPath}, {"path", side}};
    std::error_code ec;
    if (!fs::exists(side, ec)) {
        rep["ok"] = true;
        rep["present"] = false;
        rep["hint"] = "No side file: every layer of this GLB is plain triangles with standard streams.";
        return rep;
    }
    const SidecarFile f = readSidecar(side);
    const auto prims = fingerprintGlb(glbPath);
    J layers = J::array();
    bool allMatch = true;
    for (const auto& L : f.header.value("layers", J::array())) {
        const auto it = prims.find({L.value("mesh_index", -1), L.value("primitive_index", 0)});
        const bool match = it != prims.end() && it->second.fingerprint == L.value("glb_fingerprint", std::string());
        allMatch = allMatch && match;
        const ForgeMesh m = decodeLayer(L, f.blob, L.value("name", std::string()));
        const TopologySummary t = m.summarizeTopology();
        J attrs = J::array();
        for (const auto& [key, a] : m.attributes)
            if (!isStandardGlbAttribute(a)) attrs.push_back(key);
        layers.push_back({{"name", L.value("name", std::string())},
                          {"matches_glb", match},
                          {"faces", t.faces},
                          {"quads", t.quads},
                          {"triangles", t.triangles},
                          {"ngons", t.ngons},
                          {"kept_attributes", attrs}});
    }
    rep["ok"] = true;
    rep["present"] = true;
    rep["all_layers_match"] = allMatch;
    rep["layers"] = layers;
    rep["hint"] = allMatch ? "Every stored layer matches its GLB and loads with quads, creases, masks and levels intact."
                           : "Some layers no longer match the GLB (it was changed elsewhere); those load from the GLB as triangles.";
    return rep;
}

std::optional<int> forgeMeshFileCommand(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) != "mesh-file") return std::nullopt;
    if (argc < 3) {
        std::cout << J{{"ok", false}, {"error", "usage: forge-ultimate mesh-file IN.glb"}}.dump(2) << "\n";
        return 2;
    }
    const J rep = inspectForgeMeshSidecar(argv[2]);
    std::cout << rep.dump(2) << "\n";
    return rep.value("ok", false) ? 0 : 1;
}

ForgeMeshSidecarOnSave::ForgeMeshSidecarOnSave(const ForgeScene& scene, std::string glbPath)
    : scene_(scene), glbPath_(std::move(glbPath)), exceptionsAtStart_(std::uncaught_exceptions()) {}

ForgeMeshSidecarOnSave::~ForgeMeshSidecarOnSave() {
    if (std::uncaught_exceptions() > exceptionsAtStart_) return;
    try {
        writeForgeMeshSidecar(scene_, glbPath_);
    } catch (const std::exception& e) {
        std::cerr << "forge: could not write " << forgeMeshSidecarPath(glbPath_) << ": " << e.what() << "\n";
    }
}

} // namespace forge::blender
