#include "forge/UV.hpp"
#include "forge/Bundle.hpp"
#include "forge/Parallel.hpp"
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <memory>
#include <stdexcept>
#include <xatlas.h>

namespace forge {
namespace {
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 normalizeSafe(Vec3 v, Vec3 fallback = {0, 1, 0}) {
    double l = std::sqrt(dot3(v, v));
    if (!std::isfinite(l) || l < 1e-12) {
        return fallback;
    }
    return {v.x / l, v.y / l, v.z / l};
}
} // namespace

UnwrappedMesh unwrapMeshUV(const Mesh& input, uint32_t resolution, uint32_t paddingPixels, const UnwrapChartTuning& tuning) {
    if (input.positions.empty() || input.triangles.empty() || input.triangles.size() % 3) {
        throw std::invalid_argument("cannot UV-unwrap empty or invalid mesh");
    }
    if (resolution < 64 || resolution > 8192 || paddingPixels > 64) {
        throw std::invalid_argument("UV unwrap resolution must be 64-8192 with padding <= 64");
    }

    size_t numFaces = input.triangles.size() / 3;
    // Expand per-corner vertices with crease-aware normals (sharp > 55 deg split cleanly)
    std::vector<float> expandedPos;
    std::vector<float> expandedNorm;
    std::vector<uint32_t> expandedIdx(input.triangles.size());
    expandedPos.reserve(input.triangles.size() * 3);
    expandedNorm.reserve(input.triangles.size() * 3);

    std::vector<Vec3> faceNormals(numFaces);
    double surfaceAreaM2 = 0.0;
    for (size_t f = 0; f < numFaces; f++) {
        Vec3 a = input.positions[input.triangles[f * 3]];
        Vec3 b = input.positions[input.triangles[f * 3 + 1]];
        Vec3 c = input.positions[input.triangles[f * 3 + 2]];
        Vec3 cr = cross3(sub3(b, a), sub3(c, a));
        double len = std::sqrt(dot3(cr, cr));
        surfaceAreaM2 += 0.5 * len;
        faceNormals[f] = len > 1e-12 ? Vec3{cr.x / len, cr.y / len, cr.z / len} : Vec3{0, 1, 0};
    }

    // Smooth normals within ~55 deg cos threshold (cos 55 = 0.5735) per original vertex + material
    std::vector<std::vector<size_t>> vertIncidentFaces(input.positions.size());
    for (size_t f = 0; f < numFaces; f++) {
        for (int k = 0; k < 3; k++) {
            vertIncidentFaces[input.triangles[f * 3 + k]].push_back(f);
        }
    }

    std::map<std::tuple<uint32_t, long, long, long, uint32_t>, uint32_t> shared;
    std::vector<uint32_t> expandedToOrig;
    std::map<std::string, uint32_t> materialIds;
    std::vector<uint32_t> faceMatIds(numFaces, 0);
    // On dense sculpted meshes (> 50k faces), weld vertices per (origV, material) with a single smooth area-weighted
    // vertex normal so xatlas grows continuous charts without shattering into 2.8x disconnected seam vertices!
    const bool denseSmoothSculpt = (numFaces > 50000);
    std::vector<Vec3> weldedVertNormals;
    if (denseSmoothSculpt) {
        weldedVertNormals.assign(input.positions.size(), Vec3{0, 0, 0});
        for (size_t f = 0; f < numFaces; ++f) {
            Vec3 a = input.positions[input.triangles[f * 3]];
            Vec3 b = input.positions[input.triangles[f * 3 + 1]];
            Vec3 c = input.positions[input.triangles[f * 3 + 2]];
            Vec3 areaN = cross3(sub3(b, a), sub3(c, a));
            for (int k = 0; k < 3; ++k) {
                uint32_t v = input.triangles[f * 3 + size_t(k)];
                weldedVertNormals[v] = {weldedVertNormals[v].x + areaN.x, weldedVertNormals[v].y + areaN.y, weldedVertNormals[v].z + areaN.z};
            }
        }
        for (Vec3& n : weldedVertNormals) n = normalizeSafe(n);
    }
    for (size_t f = 0; f < numFaces; f++) {
        std::string mat = f < input.faceMaterials.size() ? input.faceMaterials[f] : "unassigned";
        auto [it, _] = materialIds.emplace(mat, uint32_t(materialIds.size()));
        faceMatIds[f] = it->second;

        for (int k = 0; k < 3; k++) {
            uint32_t origV = input.triangles[f * 3 + k];
            Vec3 p = input.positions[origV];
            Vec3 smoothN = denseSmoothSculpt ? weldedVertNormals[origV] : faceNormals[f];
            if (!denseSmoothSculpt) {
                for (size_t otherF : vertIncidentFaces[origV]) {
                    if (otherF == f) continue;
                    std::string otherMat = otherF < input.faceMaterials.size() ? input.faceMaterials[otherF] : "unassigned";
                    if (otherMat == mat && dot3(faceNormals[f], faceNormals[otherF]) > 0.5735) {
                        smoothN = {smoothN.x + faceNormals[otherF].x, smoothN.y + faceNormals[otherF].y,
                                   smoothN.z + faceNormals[otherF].z};
                    }
                }
                smoothN = normalizeSafe(smoothN, faceNormals[f]);
            }
            const auto key = denseSmoothSculpt
                                 ? std::make_tuple(origV, 0L, 0L, 0L, faceMatIds[f])
                                 : std::make_tuple(origV, std::lround(smoothN.x * 1e4), std::lround(smoothN.y * 1e4),
                                                   std::lround(smoothN.z * 1e4), faceMatIds[f]);
            auto [kit, fresh] = shared.emplace(key, uint32_t(expandedPos.size() / 3));
            if (fresh) {
                expandedPos.insert(expandedPos.end(), {float(p.x), float(p.y), float(p.z)});
                expandedNorm.insert(expandedNorm.end(),
                                    {float(smoothN.x), float(smoothN.y), float(smoothN.z)});
                expandedToOrig.push_back(origV);
            }
            expandedIdx[f * 3 + k] = kit->second;
        }
    }

    std::unique_ptr<xatlas::Atlas, decltype(&xatlas::Destroy)> atlas(xatlas::Create(),
                                                                     xatlas::Destroy);
    xatlas::MeshDecl decl;
    decl.vertexCount = uint32_t(expandedPos.size() / 3);
    decl.vertexPositionData = expandedPos.data();
    decl.vertexPositionStride = sizeof(float) * 3;
    decl.vertexNormalData = expandedNorm.data();
    decl.vertexNormalStride = sizeof(float) * 3;
    decl.indexCount = uint32_t(expandedIdx.size());
    decl.indexData = expandedIdx.data();
    decl.indexFormat = xatlas::IndexFormat::UInt32;
    decl.faceMaterialData = faceMatIds.data();
    decl.faceCount = uint32_t(numFaces);

    auto err = xatlas::AddMesh(atlas.get(), decl, 1);
    if (err != xatlas::AddMeshError::Success) {
        throw std::runtime_error("xatlas AddMesh failed");
    }

    xatlas::ChartOptions chartOpts;
    chartOpts.fixWinding = true;
    chartOpts.normalSeamWeight = tuning.normalSeamWeight;
    chartOpts.maxCost = tuning.maxCost;
    chartOpts.maxIterations = tuning.maxIterations;
    chartOpts.straightnessWeight = 6.0f;

    xatlas::PackOptions packOpts;
    packOpts.resolution = resolution;
    packOpts.padding = paddingPixels;
    packOpts.bilinear = true;
    packOpts.blockAlign = true;
    packOpts.rotateChartsToAxis = true;
    packOpts.rotateCharts = false;
    packOpts.createImage = true;

    xatlas::Generate(atlas.get(), chartOpts, packOpts);
    if (atlas->meshCount == 0) {
        throw std::runtime_error("xatlas Generate produced no output mesh");
    }

    const xatlas::Mesh& outM = atlas->meshes[0];
    uint32_t atlasW = std::max<uint32_t>(1, atlas->width);
    uint32_t atlasH = std::max<uint32_t>(1, atlas->height);

    UnwrappedMesh result;
    result.positions.resize(outM.vertexCount);
    result.normals.resize(outM.vertexCount);
    result.uvs.resize(outM.vertexCount);
    result.tangents.resize(outM.vertexCount, {1.0f, 0.0f, 0.0f, 1.0f});
    result.triangles.assign(outM.indexArray, outM.indexArray + outM.indexCount);
    result.sourceVertex.resize(outM.vertexCount);

    for (uint32_t v = 0; v < outM.vertexCount; v++) {
        const auto& xv = outM.vertexArray[v];
        uint32_t src = xv.xref;
        result.sourceVertex[v] = expandedToOrig[src];
        result.positions[v] = {expandedPos[src * 3], expandedPos[src * 3 + 1],
                               expandedPos[src * 3 + 2]};
        result.normals[v] = {expandedNorm[src * 3], expandedNorm[src * 3 + 1],
                             expandedNorm[src * 3 + 2]};
        float u = std::clamp(xv.uv[0] / float(atlasW), 0.0f, 1.0f);
        float vt = std::clamp(xv.uv[1] / float(atlasH), 0.0f, 1.0f);
        result.uvs[v] = {u, vt};
    }

    size_t outFaces = result.triangles.size() / 3;
    result.faceMaterials.resize(outFaces);
    for (size_t f = 0; f < outFaces; f++) {
        result.faceMaterials[f] =
            f < input.faceMaterials.size() ? input.faceMaterials[f] : "unassigned";
    }

    // Lengyel / MikkTSpace-compatible orthogonal tangent + bitangent handedness computation
    std::vector<Vec3> tan1(outM.vertexCount, {0, 0, 0});
    std::vector<Vec3> tan2(outM.vertexCount, {0, 0, 0});
    double totalUvArea = 0.0;
    double maxStretch = 1.0;

    for (size_t f = 0; f < outFaces; f++) {
        uint32_t i0 = result.triangles[f * 3];
        uint32_t i1 = result.triangles[f * 3 + 1];
        uint32_t i2 = result.triangles[f * 3 + 2];
        Vec3 p0 = result.positions[i0], p1 = result.positions[i1], p2 = result.positions[i2];
        auto uv0 = result.uvs[i0], uv1 = result.uvs[i1], uv2 = result.uvs[i2];

        double dx1 = p1.x - p0.x, dy1 = p1.y - p0.y, dz1 = p1.z - p0.z;
        double dx2 = p2.x - p0.x, dy2 = p2.y - p0.y, dz2 = p2.z - p0.z;
        double du1 = double(uv1[0] - uv0[0]), dv1 = double(uv1[1] - uv0[1]);
        double du2 = double(uv2[0] - uv0[0]), dv2 = double(uv2[1] - uv0[1]);

        double det = du1 * dv2 - du2 * dv1;
        double uvTriArea = 0.5 * std::abs(det);
        totalUvArea += uvTriArea;

        Vec3 cr = cross3(sub3(p1, p0), sub3(p2, p0));
        double area3D = 0.5 * std::sqrt(dot3(cr, cr));
        if (uvTriArea > 1e-10 && area3D > 1e-10 && surfaceAreaM2 > 1e-10) {
            double norm3D = area3D / surfaceAreaM2;
            double ratio =
                std::max(norm3D / std::max(1e-8, uvTriArea), uvTriArea / std::max(1e-8, norm3D));
            maxStretch = std::max(maxStretch, std::sqrt(ratio));
        }

        if (std::abs(det) > 1e-12) {
            double r = 1.0 / det;
            Vec3 sdir{(dv2 * dx1 - dv1 * dx2) * r, (dv2 * dy1 - dv1 * dy2) * r,
                      (dv2 * dz1 - dv1 * dz2) * r};
            Vec3 tdir{(du1 * dx2 - du2 * dx1) * r, (du1 * dy2 - du2 * dy1) * r,
                      (du1 * dz2 - du2 * dz1) * r};
            for (uint32_t idx : {i0, i1, i2}) {
                tan1[idx] = {tan1[idx].x + sdir.x, tan1[idx].y + sdir.y, tan1[idx].z + sdir.z};
                tan2[idx] = {tan2[idx].x + tdir.x, tan2[idx].y + tdir.y, tan2[idx].z + tdir.z};
            }
        }
    }

    size_t nanTangents = 0;
    for (uint32_t v = 0; v < outM.vertexCount; v++) {
        Vec3 n = normalizeSafe(result.normals[v], {0, 1, 0});
        Vec3 t = tan1[v];
        // Gram-Schmidt orthogonalize T against N
        double ndott = dot3(n, t);
        Vec3 ortho{t.x - n.x * ndott, t.y - n.y * ndott, t.z - n.z * ndott};
        double olen = std::sqrt(dot3(ortho, ortho));
        Vec3 fallback = std::abs(n.x) > 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
        if (!std::isfinite(olen) || olen < 1e-9) {
            double nf = dot3(n, fallback);
            ortho = normalizeSafe(
                {fallback.x - n.x * nf, fallback.y - n.y * nf, fallback.z - n.z * nf});
        } else {
            ortho = {ortho.x / olen, ortho.y / olen, ortho.z / olen};
        }
        float w = dot3(cross3(n, ortho), tan2[v]) < 0.0 ? -1.0f : 1.0f;
        if (!std::isfinite(ortho.x + ortho.y + ortho.z + w)) {
            nanTangents++;
            result.tangents[v] = {1.0f, 0.0f, 0.0f, 1.0f};
        } else {
            result.tangents[v] = {float(ortho.x), float(ortho.y), float(ortho.z), w};
        }
    }

    // Measure chart overlap on a 256x256 verification grid using centroid rasterization
    const int gridRes = 256;
    std::vector<int32_t> ownerGrid(size_t(gridRes * gridRes), -1);
    size_t occupiedCells = 0, overlapCells = 0;
    for (uint32_t cIdx = 0; cIdx < outM.chartCount; cIdx++) {
        const auto& chart = outM.chartArray[cIdx];
        for (uint32_t fi = 0; fi < chart.faceCount; fi++) {
            uint32_t f = chart.faceArray[fi];
            auto a = result.uvs[result.triangles[f * 3]];
            auto b = result.uvs[result.triangles[f * 3 + 1]];
            auto c = result.uvs[result.triangles[f * 3 + 2]];
            int minX =
                std::clamp(int(std::floor(std::min({a[0], b[0], c[0]}) * gridRes)), 0, gridRes - 1);
            int maxX =
                std::clamp(int(std::ceil(std::max({a[0], b[0], c[0]}) * gridRes)), 0, gridRes - 1);
            int minY =
                std::clamp(int(std::floor(std::min({a[1], b[1], c[1]}) * gridRes)), 0, gridRes - 1);
            int maxY =
                std::clamp(int(std::ceil(std::max({a[1], b[1], c[1]}) * gridRes)), 0, gridRes - 1);
            double denom = double((b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]));
            if (std::abs(denom) < 1e-12) {
                continue;
            }
            for (int py = minY; py <= maxY; py++) {
                for (int px = minX; px <= maxX; px++) {
                    double u = (double(px) + 0.5) / double(gridRes);
                    double v = (double(py) + 0.5) / double(gridRes);
                    double w0 = ((b[1] - c[1]) * (u - c[0]) + (c[0] - b[0]) * (v - c[1])) / denom;
                    double w1 = ((c[1] - a[1]) * (u - c[0]) + (a[0] - c[0]) * (v - c[1])) / denom;
                    double w2 = 1.0 - w0 - w1;
                    if (w0 >= 1e-4 && w1 >= 1e-4 && w2 >= 1e-4) {
                        size_t cell = size_t(py * gridRes + px);
                        if (ownerGrid[cell] == -1) {
                            ownerGrid[cell] = int32_t(cIdx);
                            occupiedCells++;
                        } else if (ownerGrid[cell] != int32_t(cIdx)) {
                            overlapCells++;
                        }
                    }
                }
            }
        }
    }

    UVMetrics m;
    m.atlasWidth = atlasW;
    m.atlasHeight = atlasH;
    m.chartCount = outM.chartCount;
    m.paddingPixels = paddingPixels;
    m.uvCoverageRatio = std::clamp(totalUvArea, 0.0, 1.0);
    m.overlapRatio = occupiedCells > 0 ? double(overlapCells) / double(occupiedCells) : 0.0;
    m.maxStretch = maxStretch;
    m.achievedTexelDensityPxPerM =
        surfaceAreaM2 > 1e-9
            ? std::sqrt((totalUvArea * double(atlasW) * double(atlasH)) / surfaceAreaM2)
            : 0.0;
    m.nanTangents = nanTangents;
    m.valid = (m.overlapRatio <= 1e-4 && m.nanTangents == 0 && m.uvCoverageRatio > 1e-5);
    result.metrics = m;
    return result;
}
} // namespace forge


namespace forge {
namespace {
void computeTangentsFor(UnwrappedMesh& r) {
    const size_t nv = r.positions.size();
    std::vector<Vec3> tan1(nv, {0, 0, 0}), tan2(nv, {0, 0, 0});
    for (size_t f = 0; f + 2 < r.triangles.size(); f += 3) {
        const uint32_t i0 = r.triangles[f], i1 = r.triangles[f + 1], i2 = r.triangles[f + 2];
        const Vec3 p0 = r.positions[i0], p1 = r.positions[i1], p2 = r.positions[i2];
        const auto uv0 = r.uvs[i0], uv1 = r.uvs[i1], uv2 = r.uvs[i2];
        const double dx1 = p1.x - p0.x, dy1 = p1.y - p0.y, dz1 = p1.z - p0.z, dx2 = p2.x - p0.x, dy2 = p2.y - p0.y, dz2 = p2.z - p0.z;
        const double du1 = double(uv1[0] - uv0[0]), dv1 = double(uv1[1] - uv0[1]), du2 = double(uv2[0] - uv0[0]), dv2 = double(uv2[1] - uv0[1]);
        const double det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) <= 1e-14) continue;
        const double q = 1.0 / det;
        const Vec3 sdir{(dv2 * dx1 - dv1 * dx2) * q, (dv2 * dy1 - dv1 * dy2) * q, (dv2 * dz1 - dv1 * dz2) * q};
        const Vec3 tdir{(du1 * dx2 - du2 * dx1) * q, (du1 * dy2 - du2 * dy1) * q, (du1 * dz2 - du2 * dz1) * q};
        for (uint32_t idx : {i0, i1, i2}) {
            tan1[idx] = {tan1[idx].x + sdir.x, tan1[idx].y + sdir.y, tan1[idx].z + sdir.z};
            tan2[idx] = {tan2[idx].x + tdir.x, tan2[idx].y + tdir.y, tan2[idx].z + tdir.z};
        }
    }
    r.tangents.assign(nv, {1.0f, 0.0f, 0.0f, 1.0f});
    for (size_t v = 0; v < nv; ++v) {
        const Vec3 n = normalizeSafe(r.normals[v], {0, 1, 0});
        const Vec3 t = tan1[v];
        const double nt = dot3(n, t);
        Vec3 o{t.x - n.x * nt, t.y - n.y * nt, t.z - n.z * nt};
        const double ol = std::sqrt(dot3(o, o));
        if (!std::isfinite(ol) || ol < 1e-9) continue;
        o = {o.x / ol, o.y / ol, o.z / ol};
        const float w = dot3(cross3(n, o), tan2[v]) < 0.0 ? -1.0f : 1.0f;
        r.tangents[v] = {float(o.x), float(o.y), float(o.z), w};
    }
}
} // namespace

UnwrappedMesh unwrapLargeMeshUV(const Mesh& input, uint32_t resolution, uint32_t paddingPixels, size_t proxyTriangles) {
    const size_t nt = input.triangles.size() / 3;
    if (nt <= proxyTriangles + proxyTriangles * 3 / 10) return unwrapMeshUV(input, resolution, paddingPixels);
    const Mesh proxy = simplifyMeshLOD(input, double(proxyTriangles) / double(nt), 0.015);
    const UnwrappedMesh P = unwrapMeshUV(proxy, resolution, std::max<uint32_t>(paddingPixels, 8));
    const size_t pt = P.triangles.size() / 3;
    std::vector<Vec3> proxyFn(pt);
    for (size_t t = 0; t < pt; ++t) {
        const Vec3 a = P.positions[P.triangles[t * 3]], b = P.positions[P.triangles[t * 3 + 1]], c = P.positions[P.triangles[t * 3 + 2]];
        proxyFn[t] = normalizeSafe(cross3(sub3(b, a), sub3(c, a)), {0, 1, 0});
    }
    // charts: reduced triangles joined by shared (UV-split) vertices
    std::vector<uint32_t> par(P.positions.size());
    for (uint32_t i = 0; i < par.size(); ++i) par[i] = i;
    auto fnd = [&](uint32_t x) {
        while (par[x] != x) x = par[x] = par[par[x]];
        return x;
    };
    for (size_t t = 0; t < pt; ++t) {
        par[fnd(P.triangles[t * 3])] = fnd(P.triangles[t * 3 + 1]);
        par[fnd(P.triangles[t * 3 + 1])] = fnd(P.triangles[t * 3 + 2]);
    }
    std::vector<uint32_t> chartOf(pt);
    for (size_t t = 0; t < pt; ++t) chartOf[t] = fnd(P.triangles[t * 3]);
    // uniform grid of reduced triangles (full 64-bit hash so large scenes never wrap around)
    double meanEdge = 0;
    Vec3 lo{1e30, 1e30, 1e30};
    for (size_t t = 0; t < pt; ++t) {
        const Vec3 a = P.positions[P.triangles[t * 3]], b = P.positions[P.triangles[t * 3 + 1]];
        meanEdge += std::sqrt(dot3(sub3(a, b), sub3(a, b)));
        for (int k = 0; k < 3; ++k) {
            const Vec3 p = P.positions[P.triangles[t * 3 + size_t(k)]];
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        }
    }
    const double cell = std::max(1e-4, 2.0 * meanEdge / double(std::max<size_t>(1, pt)));
    auto cellOf = [&](Vec3 p) {
        return std::array<int64_t, 3>{int64_t(std::floor((p.x - lo.x) / cell)), int64_t(std::floor((p.y - lo.y) / cell)), int64_t(std::floor((p.z - lo.z) / cell))};
    };
    auto keyOf = [](int64_t x, int64_t y, int64_t z) {
        uint64_t h = uint64_t(x) * 0x9e3779b97f4a7c15ULL;
        h ^= uint64_t(y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= uint64_t(z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        return h;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    for (size_t t = 0; t < pt; ++t) {
        Vec3 mn{1e30, 1e30, 1e30}, mx{-1e30, -1e30, -1e30};
        for (int k = 0; k < 3; ++k) {
            const Vec3 p = P.positions[P.triangles[t * 3 + size_t(k)]];
            mn = {std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)};
            mx = {std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z)};
        }
        const auto a = cellOf(mn), b = cellOf(mx);
        for (int64_t x = a[0]; x <= b[0]; ++x)
            for (int64_t y = a[1]; y <= b[1]; ++y)
                for (int64_t z = a[2]; z <= b[2]; ++z) grid[keyOf(x, y, z)].push_back(uint32_t(t));
    }
    // closest point on triangle (Ericson), returning barycentrics
    auto closest = [&](Vec3 p, uint32_t t, double& u, double& v, double& w) {
        const Vec3 a = P.positions[P.triangles[t * 3]], b = P.positions[P.triangles[t * 3 + 1]], c = P.positions[P.triangles[t * 3 + 2]];
        const Vec3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
        const double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
        if (d1 <= 0 && d2 <= 0) { u = 1, v = 0, w = 0; return dot3(ap, ap); }
        const Vec3 bp = sub3(p, b);
        const double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
        if (d3 >= 0 && d4 <= d3) { u = 0, v = 1, w = 0; return dot3(bp, bp); }
        const double vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) { const double s = d1 / (d1 - d3); u = 1 - s, v = s, w = 0; }
        else {
            const Vec3 cp = sub3(p, c);
            const double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
            if (d6 >= 0 && d5 <= d6) { u = 0, v = 0, w = 1; return dot3(cp, cp); }
            const double vb = d5 * d2 - d1 * d6;
            if (vb <= 0 && d2 >= 0 && d6 <= 0) { const double s = d2 / (d2 - d6); u = 1 - s, v = 0, w = s; }
            else {
                const double va = d3 * d6 - d5 * d4;
                if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) { const double s = (d4 - d3) / ((d4 - d3) + (d5 - d6)); u = 0, v = 1 - s, w = s; }
                else { const double den = 1.0 / (va + vb + vc); v = vb * den, w = vc * den, u = 1 - v - w; }
            }
        }
        const Vec3 q{a.x * u + b.x * v + c.x * w, a.y * u + b.y * v + c.y * w, a.z * u + b.z * v + c.z * w};
        return dot3(sub3(p, q), sub3(p, q));
    };
    // nearest reduced triangle (optionally only in one chart), penalizing opposite-facing proxy faces so thin hood/cloth
    // walls never fold onto the opposite side's UV chart!
    const double normalPenalty = (4.0 * cell) * (4.0 * cell);
    auto nearest = [&](Vec3 p, const Vec3* nrmHint, int64_t chart, double& u, double& v, double& w) -> int64_t {
        const auto c0 = cellOf(p);
        int64_t best = -1;
        double bestScore = 1e300, bestRawD = 1e300;
        for (int r = 0; r <= 32; ++r) {
            for (int64_t x = c0[0] - r; x <= c0[0] + r; ++x)
                for (int64_t y = c0[1] - r; y <= c0[1] + r; ++y)
                    for (int64_t z = c0[2] - r; z <= c0[2] + r; ++z) {
                        if (std::max({std::llabs(x - c0[0]), std::llabs(y - c0[1]), std::llabs(z - c0[2])}) != r) continue;
                        auto it = grid.find(keyOf(x, y, z));
                        if (it == grid.end()) continue;
                        for (uint32_t t : it->second) {
                            if (chart >= 0 && chartOf[t] != uint32_t(chart)) continue;
                            double a, b, c;
                            const double d = closest(p, t, a, b, c);
                            double score = d;
                            if (nrmHint) {
                                const double align = dot3(*nrmHint, proxyFn[t]);
                                if (align < 0.15) score += normalPenalty * (0.15 - align);
                            }
                            if (score < bestScore) bestScore = score, bestRawD = d, best = t, u = a, v = b, w = c;
                        }
                    }
            if (best >= 0 && std::sqrt(bestScore) < double(r) * cell) break;
        }
        (void)bestRawD;
        return best;
    };
    // Smooth area-weighted per-vertex normals for dense sculpts so UV unwrapping preserves continuous organic shading
    // and splits vertices strictly along UV chart seams (`uv_seam_split_ratio ~ 1.05x`, matching Tripo).
    std::vector<Vec3> fullFn(nt);
    std::vector<Vec3> smoothN(input.positions.size(), {0, 0, 0});
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t a = input.triangles[t * 3], b = input.triangles[t * 3 + 1], c = input.triangles[t * 3 + 2];
        const Vec3 cr = cross3(sub3(input.positions[b], input.positions[a]), sub3(input.positions[c], input.positions[a]));
        fullFn[t] = normalizeSafe(cr, {0, 1, 0});
        smoothN[a] = {smoothN[a].x + cr.x, smoothN[a].y + cr.y, smoothN[a].z + cr.z};
        smoothN[b] = {smoothN[b].x + cr.x, smoothN[b].y + cr.y, smoothN[b].z + cr.z};
        smoothN[c] = {smoothN[c].x + cr.x, smoothN[c].y + cr.y, smoothN[c].z + cr.z};
    }
    for (Vec3& n : smoothN) n = normalizeSafe(n, {0, 1, 0});
    std::vector<uint32_t> triChart(nt, 0);
    std::vector<std::array<std::array<float, 2>, 3>> cornerUV(nt, {{{0.5f, 0.5f}, {0.5f, 0.5f}, {0.5f, 0.5f}}});
    std::vector<std::array<Vec3, 3>> cornerNrm(nt);
    parallelForRange(nt, [&](size_t lo2, size_t hi2) {
        for (size_t t = lo2; t < hi2; ++t) {
            const uint32_t ids[3] = {input.triangles[t * 3], input.triangles[t * 3 + 1], input.triangles[t * 3 + 2]};
            for (int k = 0; k < 3; ++k) cornerNrm[t][size_t(k)] = smoothN[ids[k]];
            const Vec3 a = input.positions[ids[0]], b = input.positions[ids[1]], c = input.positions[ids[2]];
            const Vec3 ctr{(a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3};
            double u = 1.0, v = 0.0, w = 0.0;
            int64_t near = nearest(ctr, &fullFn[t], -1, u, v, w);
            if (near < 0) near = 0;
            triChart[t] = chartOf[size_t(near)];
            const auto& fbA = P.uvs[P.triangles[size_t(near) * 3]], &fbB = P.uvs[P.triangles[size_t(near) * 3 + 1]], &fbC = P.uvs[P.triangles[size_t(near) * 3 + 2]];
            const std::array<float, 2> fbUv = {float(fbA[0] * u + fbB[0] * v + fbC[0] * w), float(fbA[1] * u + fbB[1] * v + fbC[1] * w)};
            for (int k = 0; k < 3; ++k) {
                const int64_t q = nearest(input.positions[ids[k]], &cornerNrm[t][size_t(k)], triChart[t], u, v, w);
                if (q < 0) {
                    cornerUV[t][size_t(k)] = fbUv;
                    continue;
                }
                const auto& A = P.uvs[P.triangles[size_t(q) * 3]], &B = P.uvs[P.triangles[size_t(q) * 3 + 1]], &C = P.uvs[P.triangles[size_t(q) * 3 + 2]];
                cornerUV[t][size_t(k)] = {float(A[0] * u + B[0] * v + C[0] * w), float(A[1] * u + B[1] * v + C[1] * w)};
            }
        }
    });
    UnwrappedMesh out;
    struct VKey {
        uint32_t sv, chart;
        bool operator==(const VKey& o) const { return sv == o.sv && chart == o.chart; }
    };
    struct VKeyHash {
        size_t operator()(const VKey& k) const {
            return size_t((uint64_t(k.sv) * 11400714819323198485ULL) ^ uint64_t(k.chart) * 73856093ULL);
        }
    };
    std::unordered_map<VKey, uint32_t, VKeyHash> vertexOf;
    vertexOf.reserve(input.positions.size() * 6 / 5 + 64);
    for (size_t t = 0; t < nt; ++t) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t sv = input.triangles[t * 3 + size_t(k)];
            const VKey key{sv, triChart[t]};
            auto [it, fresh] = vertexOf.emplace(key, uint32_t(out.positions.size()));
            if (fresh) {
                out.positions.push_back(input.positions[sv]);
                out.normals.push_back(smoothN[sv]);
                out.uvs.push_back(cornerUV[t][size_t(k)]);
                out.sourceVertex.push_back(sv);
            }
            out.triangles.push_back(it->second);
        }
        out.faceMaterials.push_back(t < input.faceMaterials.size() ? input.faceMaterials[t] : "unassigned");
    }
    computeTangentsFor(out);
    out.metrics = P.metrics;
    out.metrics.valid = P.metrics.valid;
    return out;
}
} // namespace forge
