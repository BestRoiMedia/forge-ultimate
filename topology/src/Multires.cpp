#include "forge/blender/Multires.hpp"
#include "SurfaceBVH.hpp"
#include "forge/Parallel.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace forge::blender {
namespace {

using J = nlohmann::json;
using namespace surf;

double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

bool skipPointAttr(const std::string& n) { return n == "normal" || n == "tangent"; }

// Weld a GLB-style layer (split at UV seams) into one point per position; UVs move to the corners.
ForgeMesh weldFromLayer(const ForgeMesh& layer) {
    ForgeMesh w;
    w.name = layer.name;
    // Merge points at the same position (GLB splits them at UV seams), but never two points of one face: a remesh can
    // leave distinct points on one spot, and merging those would make faces degenerate and open holes.
    std::vector<std::vector<uint32_t>> facesOf(layer.numPoints());
    for (size_t f = 0; f < layer.numFaces(); ++f)
        for (uint32_t c = layer.faceOffsets[f]; c < layer.faceOffsets[f + 1]; ++c) facesOf[layer.cornerVerts[c]].push_back(uint32_t(f));
    std::map<std::array<int64_t, 3>, std::vector<uint32_t>> seen; // quantized position (1 um) -> welded points there
    std::vector<std::vector<uint32_t>> weldedFaces;
    std::vector<uint32_t> map(layer.numPoints());
    std::vector<uint32_t> firstSplit;
    for (uint32_t i = 0; i < layer.numPoints(); ++i) {
        const Vec3 p = layer.positions[i];
        auto& cands = seen[std::array<int64_t, 3>{std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)}];
        int32_t target = -1;
        for (uint32_t wv : cands) {
            bool clash = false;
            for (uint32_t f : facesOf[i])
                clash = clash || std::find(weldedFaces[wv].begin(), weldedFaces[wv].end(), f) != weldedFaces[wv].end();
            if (!clash) {
                target = int32_t(wv);
                break;
            }
        }
        if (target < 0) {
            target = int32_t(w.positions.size());
            w.positions.push_back(p);
            firstSplit.push_back(i);
            weldedFaces.emplace_back();
            cands.push_back(uint32_t(target));
        }
        map[i] = uint32_t(target);
        weldedFaces[size_t(target)].insert(weldedFaces[size_t(target)].end(), facesOf[i].begin(), facesOf[i].end());
    }
    const auto* uv = layer.findAttribute(AttrDomain::Point, "uv");
    std::vector<int32_t> keptFace;
    for (size_t f = 0; f < layer.numFaces(); ++f) {
        std::vector<uint32_t> vs;
        for (uint32_t c = layer.faceOffsets[f]; c < layer.faceOffsets[f + 1]; ++c) vs.push_back(map[layer.cornerVerts[c]]);
        std::vector<uint32_t> u = vs;
        std::sort(u.begin(), u.end());
        if (std::unique(u.begin(), u.end()) != u.end()) continue; // degenerate after welding
        w.faceOffsets.push_back(w.faceOffsets.back() + uint32_t(vs.size()));
        w.cornerVerts.insert(w.cornerVerts.end(), vs.begin(), vs.end());
        keptFace.push_back(int32_t(f));
    }
    if (!layer.skinJoints.empty()) {
        for (uint32_t s : firstSplit) {
            w.skinJoints.push_back(layer.skinJoints[s]);
            w.skinWeights.push_back(layer.skinWeights[s]);
        }
    }
    for (const auto& [key, a] : layer.attributes) {
        if (a.domain == AttrDomain::Point) {
            if (skipPointAttr(a.name) || a.name == "uv") continue;
            AttributeLayer& d = w.ensureAttribute(AttrDomain::Point, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t i = 0; i < firstSplit.size(); ++i) {
                const size_t s = firstSplit[i];
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) d.fdata[i * size_t(comps) + size_t(c)] = a.fdata[s * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) d.idata[i] = a.idata[s];
                if (!a.sdata.empty()) d.sdata[i] = a.sdata[s];
            }
        } else if (a.domain == AttrDomain::Face) {
            AttributeLayer& d = w.ensureAttribute(AttrDomain::Face, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t f = 0; f < keptFace.size(); ++f) {
                const size_t s = size_t(keptFace[f]);
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) d.fdata[f * size_t(comps) + size_t(c)] = a.fdata[s * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) d.idata[f] = a.idata[s];
                if (!a.sdata.empty()) d.sdata[f] = a.sdata[s];
            }
        }
    }
    if (uv) {
        AttributeLayer& cu = w.ensureAttribute(AttrDomain::Corner, "uv", AttrType::Vec2);
        size_t c = 0;
        for (int32_t f : keptFace)
            for (uint32_t lc = layer.faceOffsets[size_t(f)]; lc < layer.faceOffsets[size_t(f) + 1]; ++lc, ++c) {
                cu.fdata[2 * c] = uv->fdata[2 * layer.cornerVerts[lc]];
                cu.fdata[2 * c + 1] = uv->fdata[2 * layer.cornerVerts[lc] + 1];
            }
    }
    w.buildTopology();
    // Edge attributes (crease, feature): take the largest value seen on the split edges.
    for (const auto& [key, a] : layer.attributes) {
        if (a.domain != AttrDomain::Edge || (a.type != AttrType::Float && a.type != AttrType::Bool && a.type != AttrType::Int)) continue;
        AttributeLayer& d = w.ensureAttribute(AttrDomain::Edge, a.name, a.type);
        for (size_t e = 0; e < layer.numEdges(); ++e) {
            const int32_t we = w.findEdge(map[layer.edges[e].v0], map[layer.edges[e].v1]);
            if (we < 0) continue;
            if (!a.fdata.empty()) d.fdata[size_t(we)] = std::max(d.fdata[size_t(we)], a.fdata[e]);
            if (!a.idata.empty()) d.idata[size_t(we)] = std::max(d.idata[size_t(we)], a.idata[e]);
        }
    }
    return w;
}

// One Catmull-Clark step on a welded mesh, carrying corner UVs, face attributes and kept-edge marks to the children.
ForgeMesh subdivideWelded(const ForgeMesh& w, std::vector<double>& crease) {
    ForgeMesh d = catmullClarkSubdivideOnce(w, crease);
    const size_t np = w.numPoints(), nf = w.numFaces();
    if (const auto* cu = w.findAttribute(AttrDomain::Corner, "uv")) {
        AttributeLayer& du = d.ensureAttribute(AttrDomain::Corner, "uv", AttrType::Vec2);
        size_t child = 0;
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t s = w.faceOffsets[f], n = w.faceDegree(uint32_t(f));
            double cx = 0, cy = 0;
            for (uint32_t k = 0; k < n; ++k) {
                cx += cu->fdata[2 * (s + k)];
                cy += cu->fdata[2 * (s + k) + 1];
            }
            cx /= n;
            cy /= n;
            for (uint32_t k = 0; k < n; ++k, ++child) {
                const uint32_t cc = s + k, cn = s + (k + 1) % n, cp = s + (k + n - 1) % n;
                const double ux = cu->fdata[2 * cc], uy = cu->fdata[2 * cc + 1];
                const double corners[4][2] = {{ux, uy},
                                              {(ux + cu->fdata[2 * cn]) / 2, (uy + cu->fdata[2 * cn + 1]) / 2},
                                              {cx, cy},
                                              {(ux + cu->fdata[2 * cp]) / 2, (uy + cu->fdata[2 * cp + 1]) / 2}};
                const uint32_t dc = d.faceOffsets[child];
                for (int q = 0; q < 4; ++q) {
                    du.fdata[2 * (dc + uint32_t(q))] = corners[q][0];
                    du.fdata[2 * (dc + uint32_t(q)) + 1] = corners[q][1];
                }
            }
        }
    }
    for (const auto& [key, a] : w.attributes) { // face attributes other than material: children inherit
        if (a.domain != AttrDomain::Face || a.name == "material") continue;
        AttributeLayer& da = d.ensureAttribute(AttrDomain::Face, a.name, a.type);
        const int comps = std::max(1, attrComponents(a.type));
        size_t child = 0;
        for (size_t f = 0; f < nf; ++f)
            for (uint32_t k = 0; k < w.faceDegree(uint32_t(f)); ++k, ++child) {
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) da.fdata[child * size_t(comps) + size_t(c)] = a.fdata[f * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) da.idata[child] = a.idata[f];
                if (!a.sdata.empty()) da.sdata[child] = a.sdata[f];
            }
    }
    if (const auto* fe = w.findAttribute(AttrDomain::Edge, "feature")) {
        AttributeLayer& df = d.ensureAttribute(AttrDomain::Edge, "feature", AttrType::Bool);
        for (size_t e = 0; e < w.numEdges(); ++e) {
            if (e >= fe->idata.size() || !fe->idata[e]) continue;
            const uint32_t ep = uint32_t(np + nf + e);
            for (uint32_t end : {w.edges[e].v0, w.edges[e].v1}) {
                const int32_t de = d.findEdge(end, ep);
                if (de >= 0) df.idata[size_t(de)] = 1;
            }
        }
    }
    return d;
}

struct Frames {
    std::vector<Vec3> n, t, b;
};

Frames framesOf(const ForgeMesh& s) {
    Frames fr;
    fr.n = s.computePointNormals();
    fr.t.resize(s.numPoints());
    fr.b.resize(s.numPoints());
    for (size_t i = 0; i < s.numPoints(); ++i) {
        const Vec3 n = fr.n[i];
        Vec3 t{1, 0, 0};
        if (!s.pointEdges[i].empty()) {
            const uint32_t e = s.pointEdges[i][0];
            const uint32_t j = s.edges[e].v0 == i ? s.edges[e].v1 : s.edges[e].v0;
            t = vSub(s.positions[j], s.positions[i]);
        }
        t = vSub(t, vScale(n, vDot(t, n)));
        if (vLen(t) < 1e-12) t = vCross(n, std::abs(n.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
        fr.t[i] = vUnit(t);
        fr.b[i] = vCross(n, fr.t[i]);
    }
    return fr;
}

// Level k welded mesh; `creaseOut` gets the crease of level k's edges.
ForgeMesh weldedLevelImpl(const MultiresStack& st, int k, std::vector<double>* creaseOut) {
    ForgeMesh w = st.base;
    w.extras.reset();
    w.buildTopology();
    std::vector<double> crease = st.baseCrease;
    crease.resize(w.numEdges(), 0.0);
    for (int j = 1; j <= k; ++j) {
        ForgeMesh s = subdivideWelded(w, crease);
        if (size_t(j) < st.detail.size() && !st.detail[size_t(j)].empty()) {
            const auto& d = st.detail[size_t(j)];
            if (d.size() != 3 * s.numPoints()) throw std::runtime_error("levels: stored detail does not fit level " + std::to_string(j));
            const Frames fr = framesOf(s);
            for (size_t i = 0; i < s.numPoints(); ++i)
                s.positions[i] = vAdd(s.positions[i], vAdd(vAdd(vScale(fr.t[i], d[3 * i]), vScale(fr.b[i], d[3 * i + 1])), vScale(fr.n[i], d[3 * i + 2])));
        }
        w = std::move(s);
    }
    if (creaseOut) *creaseOut = crease;
    return w;
}

std::shared_ptr<ForgeMeshExtras> extrasCopy(const ForgeMesh& m) {
    return m.extras ? std::make_shared<ForgeMeshExtras>(*m.extras) : std::make_shared<ForgeMeshExtras>();
}

// Put level `k` on the layer (split at seams), keeping name, and record its topology.
void showLevel(ForgeMesh& mesh, std::shared_ptr<ForgeMeshExtras> ext, int k) {
    MultiresStack& st = *ext->multires;
    st.current = k;
    const ForgeMesh w = weldedLevelImpl(st, k, nullptr);
    ForgeMesh split = multiresSplitForLayer(w);
    split.name = mesh.name;
    st.currentFingerprint = meshTopologyFingerprint(split);
    split.extras = ext;
    split.modified = true;
    mesh = std::move(split);
}

J detailStats(const MultiresStack& st) {
    J levels = J::array();
    size_t pts = st.base.numPoints(), faces = st.base.numFaces(), edges = st.base.numEdges(), corners = st.base.numCorners();
    levels.push_back({{"level", 0}, {"points", pts}, {"faces", faces}});
    for (int k = 1; k <= st.levels; ++k) {
        const size_t np = pts + faces + edges, ne = 2 * edges + corners, nf = corners;
        pts = np;
        edges = ne;
        faces = nf;
        corners = 4 * nf;
        double mx = 0.0, sum = 0.0;
        const auto& d = size_t(k) < st.detail.size() ? st.detail[size_t(k)] : std::vector<double>{};
        for (size_t i = 0; i + 2 < d.size(); i += 3) {
            const double m = std::sqrt(d[i] * d[i] + d[i + 1] * d[i + 1] + d[i + 2] * d[i + 2]) * 1000.0;
            mx = std::max(mx, m);
            sum += m;
        }
        levels.push_back({{"level", k},
                          {"points", pts},
                          {"faces", faces},
                          {"detail_max_mm", r3(mx)},
                          {"detail_mean_mm", d.empty() ? 0.0 : r3(sum / double(d.size() / 3))}});
    }
    return levels;
}

} // namespace

std::string meshTopologyFingerprint(const ForgeMesh& mesh) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    const uint64_t np = mesh.numPoints();
    mix(&np, sizeof np);
    mix(mesh.faceOffsets.data(), mesh.faceOffsets.size() * sizeof(uint32_t));
    mix(mesh.cornerVerts.data(), mesh.cornerVerts.size() * sizeof(uint32_t));
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

ForgeMesh multiresWeldedLevel(const MultiresStack& stack, int k) { return weldedLevelImpl(stack, k, nullptr); }

ForgeMesh multiresSplitForLayer(const ForgeMesh& w, std::vector<uint32_t>* splitToWelded) {
    const auto* cu = w.findAttribute(AttrDomain::Corner, "uv");
    ForgeMesh out;
    out.name = w.name;
    std::vector<uint32_t> map;
    std::vector<uint32_t> cornerToSplit(w.numCorners());
    if (!cu) {
        out.positions = w.positions;
        map.resize(w.numPoints());
        std::iota(map.begin(), map.end(), 0u);
        cornerToSplit = w.cornerVerts;
    } else {
        std::map<std::tuple<uint32_t, double, double>, uint32_t> key;
        for (size_t c = 0; c < w.numCorners(); ++c) {
            const uint32_t v = w.cornerVerts[c];
            auto [it, inserted] = key.emplace(std::tuple<uint32_t, double, double>{v, cu->fdata[2 * c], cu->fdata[2 * c + 1]}, uint32_t(out.positions.size()));
            if (inserted) {
                out.positions.push_back(w.positions[v]);
                map.push_back(v);
            }
            cornerToSplit[c] = it->second;
        }
    }
    out.faceOffsets = w.faceOffsets;
    out.cornerVerts = cornerToSplit;
    if (!w.skinJoints.empty())
        for (uint32_t v : map) {
            out.skinJoints.push_back(w.skinJoints[v]);
            out.skinWeights.push_back(w.skinWeights[v]);
        }
    for (const auto& [k, a] : w.attributes) {
        if (a.domain == AttrDomain::Point) {
            AttributeLayer& d = out.ensureAttribute(AttrDomain::Point, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t i = 0; i < map.size(); ++i) {
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) d.fdata[i * size_t(comps) + size_t(c)] = a.fdata[map[i] * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) d.idata[i] = a.idata[map[i]];
                if (!a.sdata.empty()) d.sdata[i] = a.sdata[map[i]];
            }
        } else if (a.domain == AttrDomain::Face) {
            out.attributes[k] = a;
        }
    }
    if (cu) {
        AttributeLayer& uv = out.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2);
        for (size_t c = 0; c < w.numCorners(); ++c) {
            uv.fdata[2 * cornerToSplit[c]] = cu->fdata[2 * c];
            uv.fdata[2 * cornerToSplit[c] + 1] = cu->fdata[2 * c + 1];
        }
    }
    out.buildTopology();
    for (const auto& [k, a] : w.attributes) {
        if (a.domain != AttrDomain::Edge) continue;
        AttributeLayer& d = out.ensureAttribute(AttrDomain::Edge, a.name, a.type);
        for (size_t e = 0; e < out.numEdges(); ++e) {
            const int32_t we = w.findEdge(map[out.edges[e].v0], map[out.edges[e].v1]);
            if (we < 0) continue;
            if (!a.fdata.empty() && attrComponents(a.type) == 1) d.fdata[e] = a.fdata[size_t(we)];
            if (!a.idata.empty()) d.idata[e] = a.idata[size_t(we)];
        }
    }
    if (splitToWelded) *splitToWelded = std::move(map);
    return out;
}

bool multiresAbsorb(ForgeMesh& mesh, std::string* why) {
    if (!mesh.extras || !mesh.extras->multires) {
        if (why) *why = "this layer has no levels (run `levels --add N` first)";
        return false;
    }
    const MultiresStack& st = *mesh.extras->multires;
    if (meshTopologyFingerprint(mesh) != st.currentFingerprint) {
        if (why) *why = "the layer's topology changed since its levels were built (a remesh or edge split): the levels no longer apply";
        return false;
    }
    std::vector<double> crease;
    const ForgeMesh cur = weldedLevelImpl(st, st.current, nullptr);
    std::vector<uint32_t> map;
    const ForgeMesh split = multiresSplitForLayer(cur, &map);
    if (split.numPoints() != mesh.numPoints()) {
        if (why) *why = "levels: layer point count does not match the stack";
        return false;
    }
    std::vector<Vec3> W(cur.numPoints(), Vec3{0, 0, 0});
    std::vector<int> cnt(cur.numPoints(), 0);
    for (size_t i = 0; i < map.size(); ++i) {
        W[map[i]] = vAdd(W[map[i]], mesh.positions[i]);
        ++cnt[map[i]];
    }
    for (size_t v = 0; v < W.size(); ++v) W[v] = cnt[v] ? vScale(W[v], 1.0 / cnt[v]) : cur.positions[v];
    auto ext = extrasCopy(mesh);
    MultiresStack& ns = *ext->multires;
    if (ns.current == 0) {
        ns.base.positions = W;
    } else {
        const ForgeMesh below = weldedLevelImpl(ns, ns.current - 1, &crease);
        const ForgeMesh s = subdivideWelded(below, crease);
        const Frames fr = framesOf(s);
        auto& d = ns.detail[size_t(ns.current)];
        d.assign(3 * s.numPoints(), 0.0);
        for (size_t i = 0; i < s.numPoints(); ++i) {
            const Vec3 off = vSub(W[i], s.positions[i]);
            d[3 * i] = vDot(off, fr.t[i]);
            d[3 * i + 1] = vDot(off, fr.b[i]);
            d[3 * i + 2] = vDot(off, fr.n[i]);
        }
    }
    mesh.extras = ext;
    return true;
}

J multiresAddLevels(ForgeMesh& mesh, int count, const LevelOptions& opts) {
    if (count < 1 || count > 6) throw std::invalid_argument("levels --add: 1 to 6 levels");
    std::shared_ptr<ForgeMeshExtras> ext;
    bool created = false;
    if (!mesh.extras || !mesh.extras->multires) {
        ext = extrasCopy(mesh);
        MultiresStack st;
        mesh.buildTopology();
        st.base = weldFromLayer(mesh);
        st.baseCrease.assign(st.base.numEdges(), 0.0);
        if (const auto* cr = st.base.findAttribute(AttrDomain::Edge, "crease"))
            for (size_t e = 0; e < st.baseCrease.size() && e < cr->fdata.size(); ++e) st.baseCrease[e] = cr->fdata[e];
        if (opts.creaseKeptEdges)
            if (const auto* fe = st.base.findAttribute(AttrDomain::Edge, "feature"))
                for (size_t e = 0; e < st.baseCrease.size() && e < fe->idata.size(); ++e)
                    if (fe->idata[e]) st.baseCrease[e] = 100.0;
        st.detail.resize(1);
        ext->multires = std::move(st);
        created = true;
    } else {
        std::string why;
        if (!multiresAbsorb(mesh, &why)) throw std::invalid_argument("levels --add: " + why);
        ext = extrasCopy(mesh);
        if (ext->multires->current != ext->multires->levels)
            throw std::invalid_argument("levels --add: go to the top level first (levels --go " + std::to_string(ext->multires->levels) + ")");
    }
    MultiresStack& st = *ext->multires;
    for (int i = 0; i < count; ++i) {
        ++st.levels;
        st.detail.emplace_back();
    }
    showLevel(mesh, ext, st.levels);
    return {{"schema", "forge.levels/1"},
            {"ok", true},
            {"action", "add"},
            {"created_base", created},
            {"levels", st.levels},
            {"current", st.current},
            {"per_level", detailStats(st)},
            {"hint", "Sculpt at any level; `levels --go K` moves between them and keeps every level's detail."},
            {"next_actions", J::array({"project --all-levels", "sculpt", "levels --go", "bake-levels"})}};
}

J multiresGoToLevel(ForgeMesh& mesh, int level) {
    std::string why;
    if (!multiresAbsorb(mesh, &why)) throw std::invalid_argument("levels --go: " + why);
    auto ext = extrasCopy(mesh);
    MultiresStack& st = *ext->multires;
    if (level < 0 || level > st.levels) throw std::invalid_argument("levels --go: level must be 0.." + std::to_string(st.levels));
    if (ext->meta.contains("sculpt_layers") && !ext->meta["sculpt_layers"].empty())
        throw std::invalid_argument("levels --go: this level has sculpt layers; bake or delete them first (sculpt-layer --bake NAME)");
    const int from = st.current;
    showLevel(mesh, ext, level);
    return {{"schema", "forge.levels/1"},
            {"ok", true},
            {"action", "go"},
            {"from", from},
            {"current", level},
            {"levels", st.levels},
            {"points", mesh.numPoints()},
            {"faces", mesh.numFaces()},
            {"per_level", detailStats(st)}};
}

J multiresDeleteLevels(ForgeMesh& mesh, bool lower) {
    std::string why;
    if (!multiresAbsorb(mesh, &why)) throw std::invalid_argument("levels --delete: " + why);
    auto ext = extrasCopy(mesh);
    MultiresStack& st = *ext->multires;
    const int cur = st.current;
    if (lower) {
        std::vector<double> crease;
        ForgeMesh nb = weldedLevelImpl(st, cur, &crease);
        std::vector<std::vector<double>> nd(1);
        for (int k = cur + 1; k <= st.levels; ++k) nd.push_back(st.detail[size_t(k)]);
        st.base = std::move(nb);
        st.baseCrease = crease;
        st.levels -= cur;
        st.detail = std::move(nd);
        showLevel(mesh, ext, 0);
    } else {
        st.levels = cur;
        st.detail.resize(size_t(cur) + 1);
        showLevel(mesh, ext, cur);
    }
    return {{"schema", "forge.levels/1"}, {"ok", true}, {"action", lower ? "delete-lower" : "delete-higher"},
            {"levels", st.levels}, {"current", st.current}, {"per_level", detailStats(st)}};
}

J multiresInfo(const ForgeMesh& mesh) {
    if (!mesh.extras || !mesh.extras->multires)
        return {{"schema", "forge.levels/1"}, {"ok", true}, {"levels", 0}, {"hint", "No levels on this layer."}};
    const MultiresStack& st = *mesh.extras->multires;
    const bool matches = meshTopologyFingerprint(mesh) == st.currentFingerprint;
    return {{"schema", "forge.levels/1"},
            {"ok", matches},
            {"levels", st.levels},
            {"current", st.current},
            {"layer_matches_stack", matches},
            {"per_level", detailStats(st)},
            {"hint", matches ? "Levels are in step with the layer." : "The layer's topology changed after its levels were built; they no longer apply."}};
}

// ---------------------------------------------------------------------------
// Detail projection
// ---------------------------------------------------------------------------

namespace {

J projectOnce(ForgeMesh& mesh, const SurfaceProjectorBVH& bvh, const ProjectOptions& o) {
    mesh.buildTopology();
    const size_t n = mesh.numPoints();
    const double maxD = o.maxDistanceMm * 0.001;
    std::vector<uint8_t> movable(n, 1);
    if (!o.region.empty()) movable = mesh.getRegionMask(AttrDomain::Point, o.region);
    std::vector<uint8_t> hitKind(n, 0); // 0 none, 1 ray, 2 closest
    auto projectPoint = [&](size_t i, const std::vector<Vec3>& P, const std::vector<Vec3>& N) -> Vec3 {
        const Vec3 p = P[i], nn = N[i];
        double tOut = 1e30, tIn = 1e30;
        uint32_t tri;
        std::array<double, 3> bary;
        const bool wantOut = o.mode != "inner", wantIn = o.mode != "outer";
        if (o.mode != "closest") {
            if (wantOut) bvh.raycast(p, nn, 0.0, maxD, tOut, tri, bary);
            if (wantIn) bvh.raycast(p, vScale(nn, -1.0), 0.0, maxD, tIn, tri, bary);
        }
        const bool hasOut = tOut < 1e29, hasIn = tIn < 1e29;
        if (hasOut || hasIn) {
            hitKind[i] = 1;
            double t;
            if (o.mode == "farthest") t = (hasOut && hasIn) ? (tOut > tIn ? tOut : -tIn) : (hasOut ? tOut : -tIn);
            else t = (hasOut && (!hasIn || tOut <= tIn)) ? tOut : -tIn;
            return vAdd(p, vScale(nn, t));
        }
        const auto hit = bvh.closestAligned(p, nn, 0.2, maxD);
        if (hit.dist2 <= maxD * maxD) {
            hitKind[i] = 2;
            return hit.point;
        }
        return p;
    };
    std::vector<Vec3> before = mesh.positions;
    std::vector<Vec3> N = mesh.computePointNormals();
    std::vector<Vec3> next = mesh.positions;
    parallelFor(n, [&](size_t i) {
        if (movable[i]) next[i] = projectPoint(i, mesh.positions, N);
    });
    mesh.positions = next;
    for (int pass = 0; pass < o.smoothPasses; ++pass) {
        // relax tangentially (keeps points spread), then project again
        N = mesh.computePointNormals();
        std::vector<Vec3> rel = mesh.positions;
        parallelFor(n, [&](size_t i) {
            if (!movable[i] || mesh.pointEdges[i].empty()) return;
            bool boundary = false;
            Vec3 avg{};
            for (uint32_t e : mesh.pointEdges[i]) {
                boundary = boundary || mesh.edges[e].valence != 2;
                avg = vAdd(avg, mesh.positions[mesh.edges[e].v0 == i ? mesh.edges[e].v1 : mesh.edges[e].v0]);
            }
            if (boundary) return;
            avg = vScale(avg, 1.0 / double(mesh.pointEdges[i].size()));
            const Vec3 d = vSub(avg, mesh.positions[i]);
            rel[i] = vAdd(mesh.positions[i], vScale(vSub(d, vScale(N[i], vDot(d, N[i]))), 0.5));
        });
        mesh.positions = rel;
        N = mesh.computePointNormals();
        next = mesh.positions;
        parallelFor(n, [&](size_t i) {
            if (movable[i]) next[i] = projectPoint(i, mesh.positions, N);
        });
        mesh.positions = next;
    }
    size_t rays = 0, closest = 0, missed = 0, moved = 0;
    double maxMove = 0.0, sumMove = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!movable[i]) continue;
        ++moved;
        if (hitKind[i] == 1) ++rays;
        else if (hitKind[i] == 2) ++closest;
        else ++missed;
        const double m = vLen(vSub(mesh.positions[i], before[i])) * 1000.0;
        maxMove = std::max(maxMove, m);
        sumMove += m;
    }
    std::vector<double> dev(n);
    parallelFor(n, [&](size_t i) { dev[i] = std::sqrt(bvh.closest(mesh.positions[i]).dist2) * 1000.0; });
    mesh.modified = true;
    return {{"points", moved},
            {"ray_hits", rays},
            {"closest_fallback", closest},
            {"missed", missed},
            {"missed_share", moved ? r3(double(missed) / double(moved)) : 0.0},
            {"moved_max_mm", r3(maxMove)},
            {"moved_mean_mm", moved ? r3(sumMove / double(moved)) : 0.0},
            {"after_distance_max_mm", r3(dev.empty() ? 0.0 : *std::max_element(dev.begin(), dev.end()))},
            {"after_distance_mean_mm", dev.empty() ? 0.0 : r3(std::accumulate(dev.begin(), dev.end(), 0.0) / double(dev.size()))}};
}

} // namespace

J projectDetail(ForgeMesh& mesh, const ForgeMesh& source, const ProjectOptions& o) {
    const auto t0 = std::chrono::steady_clock::now();
    static const std::vector<std::string> modes = {"normal", "outer", "inner", "farthest", "closest"};
    if (std::find(modes.begin(), modes.end(), o.mode) == modes.end())
        throw std::invalid_argument("project --mode: normal, outer, inner, farthest or closest");
    if (source.numFaces() == 0) throw std::invalid_argument("project: the source has no faces");
    const SurfaceProjectorBVH bvh(source);
    J rep = {{"schema", "forge.project/1"}, {"mode", o.mode}, {"max_distance_mm", o.maxDistanceMm}};
    if (!o.movePoints) {
        rep["result"] = {{"points", mesh.numPoints()}, {"missed_share", 0.0}, {"moved_max_mm", 0.0}};
    } else if (o.allLevels) {
        if (!mesh.extras || !mesh.extras->multires) throw std::invalid_argument("project --all-levels: this layer has no levels");
        const int top = mesh.extras->multires->levels;
        J per = J::array();
        for (int k = 1; k <= top; ++k) {
            multiresGoToLevel(mesh, k);
            J r = projectOnce(mesh, bvh, o);
            r["level"] = k;
            per.push_back(r);
        }
        std::string why;
        if (!multiresAbsorb(mesh, &why)) throw std::runtime_error("project: " + why);
        rep["per_level"] = per;
        rep["result"] = per.back();
    } else {
        J r = projectOnce(mesh, bvh, o);
        if (mesh.extras && mesh.extras->multires) {
            std::string why;
            if (multiresAbsorb(mesh, &why)) r["absorbed_into_level"] = mesh.extras->multires->current;
        }
        rep["result"] = r;
    }
    if (!o.takeAttributes.empty()) { // sample named point attributes from the source where each point now sits
        J taken = J::array();
        std::vector<ClosestTriHit> hits(mesh.numPoints());
        parallelFor(mesh.numPoints(), [&](size_t i) { hits[i] = bvh.closest(mesh.positions[i]); });
        for (const auto& name : o.takeAttributes) {
            const AttributeLayer* sa = source.findAttribute(AttrDomain::Point, name);
            if (!sa || sa->fdata.empty()) continue;
            AttributeLayer& da = mesh.ensureAttribute(AttrDomain::Point, name, sa->type);
            const int comps = std::max(1, attrComponents(sa->type));
            for (size_t i = 0; i < mesh.numPoints(); ++i) {
                const auto& tr = bvh.tris[hits[i].triIdx];
                const uint32_t v[3] = {tr.v0, tr.v1, tr.v2};
                for (int c = 0; c < comps; ++c) {
                    double x = 0.0;
                    for (int k = 0; k < 3; ++k) x += hits[i].bary[size_t(k)] * sa->fdata[v[k] * size_t(comps) + size_t(c)];
                    da.fdata[i * size_t(comps) + size_t(c)] = x;
                }
            }
            taken.push_back(name);
        }
        rep["attributes_taken"] = taken;
    }
    const J& res = rep["result"];
    const double missedShare = res["missed_share"].get<double>();
    rep["ok"] = missedShare < 0.02;
    rep["seconds"] = r3(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    rep["hint"] = missedShare < 0.02 ? "Projected onto the source; detail now sits on this topology."
                                     : "Some points found no source surface within --max-mm; raise it or check the two meshes overlap.";
    rep["next_actions"] = J::array({"levels --go", "bake-levels", "reference-agreement"});
    return rep;
}

} // namespace forge::blender
