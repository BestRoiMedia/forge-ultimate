#include "forge/blender/SeparateParts.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>

namespace forge::blender {
namespace {
using J = nlohmann::json;
double r4(double v) { return std::round(v * 10000.0) / 10000.0; }

// Copy the faces `keep` of `m` (and only the points they use) into a new mesh, with every attribute.
ForgeMesh subset(const ForgeMesh& m, const std::vector<uint32_t>& keep, const std::string& name) {
    ForgeMesh out;
    out.name = name;
    std::vector<int32_t> remap(m.numPoints(), -1);
    std::vector<uint32_t> order;
    for (uint32_t f : keep)
        for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c)
            if (remap[m.cornerVerts[c]] < 0) {
                remap[m.cornerVerts[c]] = int32_t(order.size());
                order.push_back(m.cornerVerts[c]);
            }
    for (uint32_t v : order) out.positions.push_back(m.positions[v]);
    if (!m.skinJoints.empty())
        for (uint32_t v : order) {
            out.skinJoints.push_back(m.skinJoints[v]);
            out.skinWeights.push_back(m.skinWeights[v]);
        }
    std::vector<uint32_t> cornerSrc;
    for (uint32_t f : keep) {
        for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c) {
            out.cornerVerts.push_back(uint32_t(remap[m.cornerVerts[c]]));
            cornerSrc.push_back(c);
        }
        out.faceOffsets.push_back(uint32_t(out.cornerVerts.size()));
    }
    for (const auto& [k, a] : m.attributes) {
        if (a.domain == AttrDomain::Edge) continue;
        AttributeLayer d;
        d.name = a.name;
        d.domain = a.domain;
        d.type = a.type;
        const std::vector<uint32_t>* src = nullptr;
        std::vector<uint32_t> faceList(keep.begin(), keep.end());
        if (a.domain == AttrDomain::Point) src = &order;
        else if (a.domain == AttrDomain::Face) src = &faceList;
        else src = &cornerSrc;
        const int comps = std::max(1, attrComponents(a.type));
        for (uint32_t s : *src) {
            for (int c = 0; c < comps; ++c)
                if (!a.fdata.empty()) d.fdata.push_back(a.fdata[size_t(s) * size_t(comps) + size_t(c)]);
            if (!a.idata.empty()) d.idata.push_back(a.idata[s]);
            if (!a.sdata.empty()) d.sdata.push_back(a.sdata[s]);
        }
        out.attributes[k] = std::move(d);
    }
    out.buildTopology();
    out.modified = true;
    return out;
}
} // namespace

J separateParts(ForgeScene& scene, const std::string& layerNameArg, double minAreaShare) {
    const std::string layerName = layerNameArg; // own copy: callers pass a layer's name, and adding layers moves it
    ForgeSceneLayer* layer = scene.findLayer(layerName);
    if (!layer) throw std::invalid_argument("separate-parts: no layer named '" + layerName + "'");
    ForgeMesh& m = layer->mesh;
    m.buildTopology();
    const size_t nf = m.numFaces();
    // Points at the same position count as one (GLB splits them at UV seams) when building face connections.
    std::map<std::array<double, 3>, uint32_t> weld;
    std::vector<uint32_t> wid(m.numPoints());
    for (uint32_t i = 0; i < m.numPoints(); ++i)
        wid[i] = weld.emplace(std::array<double, 3>{m.positions[i].x, m.positions[i].y, m.positions[i].z}, uint32_t(weld.size())).first->second;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeFaces;
    for (uint32_t f = 0; f < nf; ++f) {
        const uint32_t s = m.faceOffsets[f], e = m.faceOffsets[f + 1];
        for (uint32_t c = s; c < e; ++c) {
            const uint32_t a = wid[m.cornerVerts[c]], b = wid[m.cornerVerts[c + 1 < e ? c + 1 : s]];
            if (a != b) edgeFaces[std::minmax(a, b)].push_back(f);
        }
    }
    std::vector<uint32_t> parent(nf);
    std::iota(parent.begin(), parent.end(), 0u);
    std::function<uint32_t(uint32_t)> find = [&](uint32_t x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
    size_t nonManifold = 0;
    for (const auto& [e, fs] : edgeFaces) {
        if (fs.size() == 2) parent[find(fs[0])] = find(fs[1]);
        else if (fs.size() > 2) ++nonManifold;
    }
    std::map<uint32_t, std::vector<uint32_t>> comps;
    for (uint32_t f = 0; f < nf; ++f) comps[find(f)].push_back(f);
    double total = 0.0;
    std::vector<std::pair<double, std::vector<uint32_t>>> pieces;
    for (auto& [r, fs] : comps) {
        double a = 0.0;
        for (uint32_t f : fs) a += m.faceArea(f);
        total += a;
        pieces.push_back({a, std::move(fs)});
    }
    std::sort(pieces.begin(), pieces.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    if (pieces.size() < 2)
        return {{"schema", "forge.separate-parts/1"}, {"ok", true}, {"layer", layerName}, {"parts", 0}, {"non_manifold_edges", nonManifold},
                {"hint", "One connected surface: nothing to separate."}};
    std::vector<uint32_t> mainFaces = pieces[0].second;
    std::vector<std::pair<double, std::vector<uint32_t>>> parts;
    size_t crumbs = 0;
    for (size_t k = 1; k < pieces.size(); ++k) {
        if (pieces[k].first >= minAreaShare * total) parts.push_back(std::move(pieces[k]));
        else {
            mainFaces.insert(mainFaces.end(), pieces[k].second.begin(), pieces[k].second.end());
            ++crumbs;
        }
    }
    const ForgeMesh src = m;
    const int tmpl = layer->meshIndex >= 0 ? layer->meshIndex : layer->newFromMeshIndex;
    J list = J::array();
    std::vector<ForgeSceneLayer> added;
    for (size_t k = 0; k < parts.size(); ++k) {
        ForgeSceneLayer nl;
        nl.name = layerName + ".part" + std::to_string(k + 1);
        nl.meshIndex = -1;
        nl.newFromMeshIndex = tmpl;
        nl.mesh = subset(src, parts[k].second, nl.name);
        const auto t = nl.mesh.summarizeTopology();
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const Vec3& p : nl.mesh.positions) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        list.push_back({{"layer", nl.name},
                        {"faces", t.faces},
                        {"area_share", r4(parts[k].first / total)},
                        {"center", J::array({r4((lo.x + hi.x) / 2), r4((lo.y + hi.y) / 2), r4((lo.z + hi.z) / 2)})},
                        {"size_mm", J::array({std::round((hi.x - lo.x) * 1000), std::round((hi.y - lo.y) * 1000), std::round((hi.z - lo.z) * 1000)})}});
        added.push_back(std::move(nl));
    }
    layer->mesh = subset(src, mainFaces, layerName);
    for (auto& nl : added) scene.layers.push_back(std::move(nl));
    return {{"schema", "forge.separate-parts/1"},
            {"ok", true},
            {"layer", layerName},
            {"non_manifold_edges", nonManifold},
            {"pieces_found", pieces.size()},
            {"parts", list},
            {"crumbs_kept_on_layer", crumbs},
            {"main_area_share", r4(pieces[0].first / total)},
            {"hint", "Each part is its own layer now: remesh, unwrap and bake them one by one; rig parts with layer-rig --rigid."},
            {"next_actions", J::array({"density-remesh --mesh PART", "mesh-analyze"})}};
}

} // namespace forge::blender
