#pragma once
#include <unordered_map>
// Helpers shared by Forge's remeshers (tessimate, density-remesh match/split/field). Internal to src/blender.
#include "SurfaceBVH.hpp"
#include "forge/Parallel.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <vector>

namespace forge::blender::remesh {
using namespace surf;
using J = nlohmann::json;

inline double cornerAngle(Vec3 apex, Vec3 p, Vec3 q) {
    const Vec3 u = vUnit(vSub(p, apex)), v = vUnit(vSub(q, apex));
    return std::acos(std::clamp(vDot(u, v), -1.0, 1.0));
}

// Share of faces whose normal disagrees with the original surface beneath them (folded, twisted or snapped across).
inline double foldedFaceShare(const ForgeMesh& m, const SurfaceProjectorBVH& srcBvh) {
    if (m.numFaces() == 0) return 0.0;
    std::vector<uint8_t> bad(m.numFaces(), 0);
    parallelFor(m.numFaces(), [&](size_t f) {
        const Vec3 n = vUnit(m.faceNormal(uint32_t(f)));
        const auto hit = srcBvh.closest(m.faceCentroid(uint32_t(f)));
        bad[f] = vDot(n, srcBvh.tris[hit.triIdx].n) < 0.0 ? 1 : 0;
    });
    return double(std::accumulate(bad.begin(), bad.end(), size_t(0))) / double(m.numFaces());
}

// What is wrong with the source itself, so an agent fixes the model instead of blaming the remesher.
inline J sourceWarnings(const TopologySummary& t) {
    J w = J::array();
    if (t.nonManifoldEdges > 0)
        w.push_back("source has " + std::to_string(t.nonManifoldEdges) +
                    " non-manifold edges (parts fused or sunk into each other): remeshing keeps those folds; check `mesh-analyze` "
                    "self_intersecting_faces and build such parts as separate layers");
    if (t.loosePoints > 0) w.push_back("source has " + std::to_string(t.loosePoints) + " loose points");
    return w;
}

inline double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5))];
}

// Copy or reproject every attribute onto the output, so new points and faces carry what the source had.
inline void transferAttributes(const ForgeMesh& src, const SurfaceProjectorBVH& bvh, ForgeMesh& out,
                        const std::vector<int32_t>& outOrig, const std::vector<int32_t>& outSrcFace) {
    const bool hasSkin = src.skinJoints.size() == src.numPoints() && src.skinWeights.size() == src.numPoints() && src.numPoints();
    if (hasSkin) {
        out.skinJoints.assign(out.numPoints(), {0, 0, 0, 0});
        out.skinWeights.assign(out.numPoints(), {1.f, 0.f, 0.f, 0.f});
    }
    std::vector<ClosestTriHit> hits(out.numPoints());
    parallelFor(out.numPoints(), [&](size_t i) {
        if (outOrig[i] < 0) hits[i] = bvh.closest(out.positions[i]);
    });
    for (const auto& [key, a] : src.attributes) {
        if (a.domain == AttrDomain::Point) {
            if (a.name == "tangent") continue; // recomputed downstream from the new UVs
            // "normal" is carried over (and renormalised below): the light mesh keeps the shading of the detailed one
            AttributeLayer& d = out.ensureAttribute(AttrDomain::Point, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t i = 0; i < out.numPoints(); ++i) {
                if (outOrig[i] >= 0) {
                    const size_t s = size_t(outOrig[i]);
                    for (int c = 0; c < comps; ++c)
                        if (!a.fdata.empty()) d.fdata[i * size_t(comps) + size_t(c)] = a.fdata[s * size_t(comps) + size_t(c)];
                    if (!a.idata.empty()) d.idata[i] = a.idata[s];
                    if (!a.sdata.empty()) d.sdata[i] = a.sdata[s];
                    continue;
                }
                const auto& tr = bvh.tris[hits[i].triIdx];
                const uint32_t v[3] = {tr.v0, tr.v1, tr.v2};
                const auto& b = hits[i].bary;
                if (!a.fdata.empty())
                    for (int c = 0; c < comps; ++c)
                        d.fdata[i * size_t(comps) + size_t(c)] = b[0] * a.fdata[v[0] * size_t(comps) + size_t(c)] +
                                                                 b[1] * a.fdata[v[1] * size_t(comps) + size_t(c)] +
                                                                 b[2] * a.fdata[v[2] * size_t(comps) + size_t(c)];
                const int k = b[0] >= b[1] && b[0] >= b[2] ? 0 : (b[1] >= b[2] ? 1 : 2);
                if (!a.idata.empty()) d.idata[i] = a.idata[v[k]];
                if (!a.sdata.empty()) d.sdata[i] = a.sdata[v[k]];
            }
        } else if (a.domain == AttrDomain::Face) {
            AttributeLayer& d = out.ensureAttribute(AttrDomain::Face, a.name, a.type);
            const int comps = std::max(1, attrComponents(a.type));
            for (size_t f = 0; f < out.numFaces(); ++f) {
                const int32_t s = outSrcFace[f];
                if (s < 0) continue;
                for (int c = 0; c < comps; ++c)
                    if (!a.fdata.empty()) d.fdata[f * size_t(comps) + size_t(c)] = a.fdata[size_t(s) * size_t(comps) + size_t(c)];
                if (!a.idata.empty()) d.idata[f] = a.idata[size_t(s)];
                if (!a.sdata.empty()) d.sdata[f] = a.sdata[size_t(s)];
            }
        }
    }
    if (auto* nrm = out.findAttribute(AttrDomain::Point, "normal"); nrm && nrm->type == AttrType::Vec3)
        for (size_t i = 0; i + 2 < nrm->fdata.size(); i += 3) {
            const double l = std::sqrt(nrm->fdata[i] * nrm->fdata[i] + nrm->fdata[i + 1] * nrm->fdata[i + 1] + nrm->fdata[i + 2] * nrm->fdata[i + 2]);
            if (l > 1e-12)
                for (int c = 0; c < 3; ++c) nrm->fdata[i + size_t(c)] /= l;
        }
    if (hasSkin) {
        for (size_t i = 0; i < out.numPoints(); ++i) {
            if (outOrig[i] >= 0) {
                out.skinJoints[i] = src.skinJoints[size_t(outOrig[i])];
                out.skinWeights[i] = src.skinWeights[size_t(outOrig[i])];
                continue;
            }
            const auto& tr = bvh.tris[hits[i].triIdx];
            const uint32_t v[3] = {tr.v0, tr.v1, tr.v2};
            std::map<uint16_t, double> acc;
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 4; ++k)
                    if (src.skinWeights[v[c]][size_t(k)] > 1e-7f)
                        acc[src.skinJoints[v[c]][size_t(k)]] += hits[i].bary[size_t(c)] * double(src.skinWeights[v[c]][size_t(k)]);
            std::vector<std::pair<double, uint16_t>> ranked;
            for (const auto& [j, wt] : acc) ranked.push_back({wt, j});
            std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
            double sum = 0.0;
            for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) sum += ranked[k].first;
            if (sum <= 1e-12) continue;
            out.skinWeights[i] = {0.f, 0.f, 0.f, 0.f};
            for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) {
                out.skinJoints[i][k] = ranked[k].second;
                out.skinWeights[i][k] = float(ranked[k].first / sum);
            }
        }
    }
}

// Make every face agree with its neighbours' winding (walk across manifold edges; a face that runs a shared edge the
// same way as its neighbour is reversed), then turn each closed piece outward (positive signed volume). Corner
// attributes are reversed with their faces. Returns the number of faces reversed.
inline size_t orientFacesConsistently(ForgeMesh& m) {
    const size_t nf = m.numFaces();
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, bool>>> edgeFaces; // face, runs low->high
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c) {
            const uint32_t a = m.cornerVerts[c], b = m.cornerVerts[c + 1 < m.faceOffsets[f + 1] ? c + 1 : m.faceOffsets[f]];
            if (a == b) continue;
            edgeFaces[(uint64_t(std::min(a, b)) << 32) | std::max(a, b)].push_back({uint32_t(f), a < b});
        }
    std::vector<int8_t> flip(nf, -1); // -1 unvisited, 0 keep, 1 reverse
    std::vector<uint32_t> comp(nf, 0);
    uint32_t comps = 0;
    for (size_t seed = 0; seed < nf; ++seed) {
        if (flip[seed] >= 0) continue;
        flip[seed] = 0;
        comp[seed] = comps;
        std::vector<uint32_t> stack = {uint32_t(seed)};
        while (!stack.empty()) {
            const uint32_t f = stack.back();
            stack.pop_back();
            for (uint32_t c = m.faceOffsets[f]; c < m.faceOffsets[f + 1]; ++c) {
                const uint32_t a = m.cornerVerts[c], b = m.cornerVerts[c + 1 < m.faceOffsets[f + 1] ? c + 1 : m.faceOffsets[f]];
                if (a == b) continue;
                const auto& list = edgeFaces[(uint64_t(std::min(a, b)) << 32) | std::max(a, b)];
                if (list.size() != 2) continue; // border or non-manifold: no reliable neighbour
                const bool myDir = (a < b) != (flip[f] == 1);
                for (const auto& [g, gDir] : list) {
                    if (g == f || flip[g] >= 0) continue;
                    // consistent when the two faces run the shared edge in opposite directions
                    flip[g] = (gDir == myDir) ? 1 : 0;
                    comp[g] = comps;
                    stack.push_back(g);
                }
            }
        }
        ++comps;
    }
    // outward: signed volume per piece (only pieces whose orientation is decidable; open sheets give small volumes)
    std::vector<double> vol(comps, 0.0);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s0 = m.faceOffsets[f];
        const Vec3 p0 = m.positions[m.cornerVerts[s0]];
        double v = 0;
        for (uint32_t c = s0 + 1; c + 1 < m.faceOffsets[f + 1]; ++c) {
            const Vec3 p1 = m.positions[m.cornerVerts[c]], p2 = m.positions[m.cornerVerts[c + 1]];
            v += (p0.x * (p1.y * p2.z - p1.z * p2.y) - p0.y * (p1.x * p2.z - p1.z * p2.x) + p0.z * (p1.x * p2.y - p1.y * p2.x)) / 6.0;
        }
        vol[comp[f]] += flip[f] == 1 ? -v : v;
    }
    size_t reversed = 0;
    for (size_t f = 0; f < nf; ++f) {
        const bool rev = (flip[f] == 1) != (vol[comp[f]] < 0);
        if (!rev) continue;
        ++reversed;
        const uint32_t s0 = m.faceOffsets[f], s1 = m.faceOffsets[f + 1];
        std::reverse(m.cornerVerts.begin() + s0, m.cornerVerts.begin() + s1);
        for (auto& [name, layer] : m.attributes) {
            if (layer.domain != AttrDomain::Corner) continue;
            const size_t width = layer.count() ? (layer.fdata.size() / std::max<size_t>(1, layer.count())) : 0;
            if (width > 0 && !layer.fdata.empty())
                for (uint32_t i = 0, j = s1 - s0 - 1; i < j; ++i, --j)
                    for (size_t k = 0; k < width; ++k) std::swap(layer.fdata[(s0 + i) * width + k], layer.fdata[(s0 + j) * width + k]);
            if (!layer.idata.empty() && layer.idata.size() == m.cornerVerts.size()) std::reverse(layer.idata.begin() + s0, layer.idata.begin() + s1);
            if (!layer.sdata.empty() && layer.sdata.size() == m.cornerVerts.size()) std::reverse(layer.sdata.begin() + s0, layer.sdata.begin() + s1);
        }
    }
    if (reversed) m.buildTopology();
    return reversed;
}

} // namespace forge::blender::remesh
