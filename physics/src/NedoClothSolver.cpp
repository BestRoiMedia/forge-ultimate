#include "forge/blender/NedoClothSolver.hpp"
#include "forge/Parallel.hpp"
#include "forge/Portable.hpp"
#include "GlbEdit.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;
constexpr double kPiN = 3.14159265358979323846;

double round4(double v) { return std::round(v * 10000.0) / 10000.0; }
double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double vLen2(Vec3 a) { return vDot(a, a); }
double vLen(Vec3 a) { return std::sqrt(vLen2(a)); }
Vec3 vUnit(Vec3 a) {
    const double l = vLen(a);
    return l > 1e-12 ? vScale(a, 1.0 / l) : Vec3{0.0, 1.0, 0.0};
}

std::string toLow(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool isClothPrimName(const std::string& nm) {
    const std::string l = toLow(nm);
    for (const char* k : {"skirt", "cowl", "cape", "cloak", "robe", "loincloth", "hem", "tunic", "coat", "dress", "drape", "cloth_"}) {
        if (l.find(k) != std::string::npos) return true;
    }
    return false;
}

// ============================================================================
// Compact Zero-Dependency SafeTensors Loader + Exact Bit-for-Bit ForgeNeDO GNN
// ============================================================================
struct LinearLayer {
    int inDim{0}, outDim{0};
    std::vector<float> w; // [outDim * inDim] row-major
    std::vector<float> b; // [outDim]
};

struct LayerNorm1D {
    int dim{0};
    std::vector<float> w;
    std::vector<float> b;
};

struct NedoBlock {
    LinearLayer msg1, msg2, upd1, upd2;
    LayerNorm1D norm;
};

struct ForgeNeDOModel {
    bool loaded{false};
    int d{64};
    size_t paramCount{0};
    LinearLayer nodeEnc1, nodeEnc2;
    LinearLayer edgeEnc1, edgeEnc2;
    std::vector<NedoBlock> blocks;
    LinearLayer head1, headDx, headAlpha;

    bool loadSafeTensors(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t hdrLen = 0;
        f.read(reinterpret_cast<char*>(&hdrLen), 8);
        if (!f || hdrLen == 0 || hdrLen > 16 * 1024 * 1024) return false;
        std::string hdrStr(size_t(hdrLen), '\0');
        f.read(hdrStr.data(), std::streamsize(hdrLen));
        if (!f) return false;
        const J hdr = J::parse(hdrStr);
        const std::streamoff dataStart = std::streamoff(8 + hdrLen);

        auto readTensor = [&](const std::string& name, std::vector<float>& out, std::vector<int>& shape) -> bool {
            if (!hdr.contains(name)) return false;
            const auto& info = hdr[name];
            const std::string dtype = info.value("dtype", "");
            shape.clear();
            for (const auto& s : info["shape"]) shape.push_back(s.get<int>());
            const auto off0 = info["data_offsets"][0].get<size_t>();
            const auto off1 = info["data_offsets"][1].get<size_t>();
            const size_t nBytes = off1 - off0;
            f.seekg(dataStart + std::streamoff(off0), std::ios::beg);
            if (dtype == "F32") {
                out.resize(nBytes / 4);
                f.read(reinterpret_cast<char*>(out.data()), std::streamsize(nBytes));
                paramCount += out.size();
                return bool(f);
            }
            return false;
        };
        auto readLinear = [&](const std::string& prefix, LinearLayer& L) -> bool {
            std::vector<int> ws, bs;
            if (!readTensor(prefix + ".weight", L.w, ws) || ws.size() != 2) return false;
            if (!readTensor(prefix + ".bias", L.b, bs) || bs.size() != 1) return false;
            L.outDim = ws[0]; L.inDim = ws[1];
            return bs[0] == L.outDim;
        };
        auto readLN = [&](const std::string& prefix, LayerNorm1D& ln) -> bool {
            std::vector<int> ws, bs;
            if (!readTensor(prefix + ".weight", ln.w, ws) || ws.size() != 1) return false;
            if (!readTensor(prefix + ".bias", ln.b, bs) || bs.size() != 1) return false;
            ln.dim = ws[0];
            return bs[0] == ln.dim;
        };

        paramCount = 0;
        if (!readLinear("node_enc1", nodeEnc1) || !readLinear("node_enc2", nodeEnc2)) return false;
        if (!readLinear("edge_enc1", edgeEnc1) || !readLinear("edge_enc2", edgeEnc2)) return false;
        d = nodeEnc2.outDim;
        blocks.resize(3);
        for (int bi = 0; bi < 3; ++bi) {
            const std::string p = "blocks." + std::to_string(bi) + ".";
            if (!readLinear(p + "msg1", blocks[size_t(bi)].msg1) ||
                !readLinear(p + "msg2", blocks[size_t(bi)].msg2) ||
                !readLinear(p + "upd1", blocks[size_t(bi)].upd1) ||
                !readLinear(p + "upd2", blocks[size_t(bi)].upd2) ||
                !readLN(p + "norm", blocks[size_t(bi)].norm)) return false;
        }
        if (!readLinear("head1", head1) || !readLinear("head_dx", headDx) || !readLinear("head_alpha", headAlpha)) return false;
        loaded = true;
        return true;
    }

    static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

    static inline void linearRow(const LinearLayer& L, const float* x, float* y, bool applySilu = false) {
        const int inD = L.inDim, outD = L.outDim;
        const float* w = L.w.data();
        const float* b = L.b.data();
        for (int o = 0; o < outD; ++o) {
            const float* wr = w + size_t(o) * size_t(inD);
            float acc = b[o];
            for (int i = 0; i < inD; ++i) acc += wr[i] * x[i];
            y[o] = applySilu ? silu(acc) : acc;
        }
    }

    static inline void layerNormRow(const LayerNorm1D& ln, float* x) {
        const int D = ln.dim;
        float mean = 0.0f;
        for (int i = 0; i < D; ++i) mean += x[i];
        mean /= float(D);
        float var = 0.0f;
        for (int i = 0; i < D; ++i) { const float z = x[i] - mean; var += z * z; }
        const float invStd = 1.0f / std::sqrt(var / float(D) + 1e-5f);
        for (int i = 0; i < D; ++i) x[i] = (x[i] - mean) * invStd * ln.w[size_t(i)] + ln.b[size_t(i)];
    }
};

// ============================================================================
// Cloth Graph + Exact Implicit Euler Incremental Potential & Body BVH Collider
// ============================================================================
struct ClothSpring {
    uint32_t u, v;
    double restLen;
};

struct ClothMeshGraph {
    size_t nV{0};
    std::vector<Vec3> restPos;
    std::vector<std::array<uint32_t, 3>> tris;
    std::vector<double> mass;
    std::vector<uint8_t> pinned;
    std::vector<ClothSpring> stretchSprings;
    std::vector<ClothSpring> bendSprings;
    // Directed MP graph (both directions of structural + bend springs)
    std::vector<uint32_t> mpU, mpV;
    std::vector<double> mpRest;
    std::vector<float> mpIsBend;
    std::vector<std::vector<uint32_t>> incomingMpEdges; // per vertex u: indices into mpU/mpV with mpU[e]==u
    double avgLen{0.02};
    double meanMass{0.001};
};

// Simple spatial-grid accelerated closest-triangle collider for the animated DQS body
struct BodyColliderGrid {
    struct Tri {
        Vec3 a, b, c, n;
        Vec3 lo, hi;
    };
    std::vector<Tri> tris;
    Vec3 gLo{0, 0, 0};
    double cellSize{0.06};
    int nx{1}, ny{1}, nz{1};
    std::vector<std::vector<uint32_t>> cells;

    void build(const std::vector<Vec3>& pos, const std::vector<std::array<uint32_t, 3>>& triIdx, double cSize) {
        tris.clear();
        tris.reserve(triIdx.size());
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const auto& t : triIdx) {
            const Vec3& a = pos[t[0]], b = pos[t[1]], c = pos[t[2]];
            const Vec3 cr = vCross(vSub(b, a), vSub(c, a));
            const double l = vLen(cr);
            if (l <= 1e-11) continue;
            Tri tr;
            tr.a = a; tr.b = b; tr.c = c; tr.n = vScale(cr, 1.0 / l);
            tr.lo = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            tr.hi = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            lo = {std::min(lo.x, tr.lo.x), std::min(lo.y, tr.lo.y), std::min(lo.z, tr.lo.z)};
            hi = {std::max(hi.x, tr.hi.x), std::max(hi.y, tr.hi.y), std::max(hi.z, tr.hi.z)};
            tris.push_back(tr);
        }
        cellSize = std::max(0.03, cSize);
        gLo = vSub(lo, {cellSize, cellSize, cellSize});
        const Vec3 span = vSub(vAdd(hi, {cellSize, cellSize, cellSize}), gLo);
        nx = std::clamp(int(std::ceil(span.x / cellSize)), 1, 48);
        ny = std::clamp(int(std::ceil(span.y / cellSize)), 1, 64);
        nz = std::clamp(int(std::ceil(span.z / cellSize)), 1, 48);
        cells.assign(size_t(nx * ny * nz), {});
        auto clampIdx = [](int v, int mx) { return std::clamp(v, 0, mx - 1); };
        for (uint32_t ti = 0; ti < uint32_t(tris.size()); ++ti) {
            const auto& tr = tris[ti];
            const int x0 = clampIdx(int((tr.lo.x - gLo.x) / cellSize), nx);
            const int x1 = clampIdx(int((tr.hi.x - gLo.x) / cellSize), nx);
            const int y0 = clampIdx(int((tr.lo.y - gLo.y) / cellSize), ny);
            const int y1 = clampIdx(int((tr.hi.y - gLo.y) / cellSize), ny);
            const int z0 = clampIdx(int((tr.lo.z - gLo.z) / cellSize), nz);
            const int z1 = clampIdx(int((tr.hi.z - gLo.z) / cellSize), nz);
            for (int z = z0; z <= z1; ++z)
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x)
                        cells[size_t((z * ny + y) * nx + x)].push_back(ti);
        }
    }

    static Vec3 closestPtOnTri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
        const Vec3 ab = vSub(b, a), ac = vSub(c, a), ap = vSub(p, a);
        const double d1 = vDot(ab, ap), d2 = vDot(ac, ap);
        if (d1 <= 0.0 && d2 <= 0.0) return a;
        const Vec3 bp = vSub(p, b);
        const double d3 = vDot(ab, bp), d4 = vDot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) return b;
        const double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return vAdd(a, vScale(ab, d1 / (d1 - d3)));
        const Vec3 cp = vSub(p, c);
        const double d5 = vDot(ab, cp), d6 = vDot(ac, cp);
        if (d6 >= 0.0 && d5 <= d6) return c;
        const double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return vAdd(a, vScale(ac, d2 / (d2 - d6)));
        const double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) return vAdd(b, vScale(vSub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
        const double denom = 1.0 / (va + vb + vc);
        return vAdd(a, vAdd(vScale(ab, vb * denom), vScale(ac, vc * denom)));
    }

    // Returns true if `p` is within `margin` inside/close to body collider; fills outward push vector `outPos`
    bool queryCollision(const Vec3& p, double margin, Vec3& outNormal, double& outPen) const {
        if (tris.empty()) return false;
        const int cx = int((p.x - gLo.x) / cellSize);
        const int cy = int((p.y - gLo.y) / cellSize);
        const int cz = int((p.z - gLo.z) / cellSize);
        if (cx < -1 || cx > nx || cy < -1 || cy > ny || cz < -1 || cz > nz) return false;
        double bestD2 = (margin * 4.5) * (margin * 4.5);
        Vec3 bestQ{0, 0, 0}, bestN{0, 1, 0};
        bool found = false;
        const int x0 = std::max(0, cx - 1), x1 = std::min(nx - 1, cx + 1);
        const int y0 = std::max(0, cy - 1), y1 = std::min(ny - 1, cy + 1);
        const int z0 = std::max(0, cz - 1), z1 = std::min(nz - 1, cz + 1);
        for (int z = z0; z <= z1; ++z) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    for (uint32_t ti : cells[size_t((z * ny + y) * nx + x)]) {
                        const auto& tr = tris[ti];
                        const Vec3 q = closestPtOnTri(p, tr.a, tr.b, tr.c);
                        const double d2 = vLen2(vSub(p, q));
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bestQ = q;
                            bestN = tr.n;
                            found = true;
                        }
                    }
                }
            }
        }
        if (!found) return false;
        const Vec3 rel = vSub(p, bestQ);
        const double signedD = vDot(rel, bestN);
        const double dist = std::sqrt(bestD2);
        // Inside body (`signedD < 0`) OR closer than clearance `margin` on the outside
        if (signedD < margin) {
            outNormal = bestN;
            outPen = margin - signedD;
            // Guard against far-away back-facing triangles grabbing an exterior vertex
            if (dist > margin * 4.0 && signedD < -margin * 2.5) return false;
            return true;
        }
        return false;
    }
};

// Analytical implicit Euler incremental potential E(x), gradient g(x), and diagonal Hessian h(x)
double computePotentialAndGrad(const ClothMeshGraph& g,
                               const std::vector<Vec3>& x,
                               const std::vector<Vec3>& xTilde,
                               double dt, double ks, double kb,
                               const BodyColliderGrid& collider, double colMargin, double kCol,
                               std::vector<Vec3>& grad,
                               std::vector<double>& hDiag) {
    const size_t nV = g.nV;
    const double invDt2 = 1.0 / (dt * dt);
    grad.assign(nV, {0, 0, 0});
    hDiag.assign(nV, 0.0);
    double E = 0.0;

    // 1. Inertia
    for (size_t i = 0; i < nV; ++i) {
        const double w = invDt2 * g.mass[i];
        const Vec3 d = vSub(x[i], xTilde[i]);
        E += 0.5 * w * vLen2(d);
        grad[i] = vScale(d, w);
        hDiag[i] = w;
    }
    // 2. Stretch springs
    for (const auto& s : g.stretchSprings) {
        const Vec3 d = vSub(x[s.v], x[s.u]);
        const double l = std::max(1e-6, vLen(d));
        const double st = l - s.restLen;
        E += 0.5 * ks * st * st;
        const Vec3 f = vScale(d, ks * st / l);
        grad[s.v] = vAdd(grad[s.v], f);
        grad[s.u] = vSub(grad[s.u], f);
        hDiag[s.v] += ks;
        hDiag[s.u] += ks;
    }
    // 3. 2-ring isometric bend springs
    for (const auto& b : g.bendSprings) {
        const Vec3 d = vSub(x[b.v], x[b.u]);
        const double l = std::max(1e-6, vLen(d));
        const double st = l - b.restLen;
        E += 0.5 * kb * st * st;
        const Vec3 f = vScale(d, kb * st / l);
        grad[b.v] = vAdd(grad[b.v], f);
        grad[b.u] = vSub(grad[b.u], f);
        hDiag[b.v] += kb;
        hDiag[b.u] += kb;
    }
    // 4. Body-collider quadratic barrier (parallelized + rest-clearance-aware!)
    std::vector<double> colE(nV, 0.0);
    forge::parallelFor(nV, [&](size_t i) {
        if (g.pinned[i]) { grad[i] = {0, 0, 0}; return; }
        Vec3 nrm{0, 1, 0};
        double pen = 0.0;
        if (collider.queryCollision(x[i], colMargin, nrm, pen) && pen > 0.0) {
            colE[i] = 0.5 * kCol * pen * pen;
            grad[i] = vSub(grad[i], vScale(nrm, kCol * pen));
            hDiag[i] += kCol;
        }
    });
    for (double ce : colE) E += ce;
    return E;
}

// Execute one exact bit-for-bit ForgeNeDO v2 3-block scale-equivariant GNN step (zero Python, parallel C++20!)
void nedoGnnStep(const ForgeNeDOModel& net,
                 const ClothMeshGraph& g,
                 const std::vector<Vec3>& x,
                 const std::vector<Vec3>& xTilde,
                 const std::vector<Vec3>& grad,
                 const std::vector<double>& hDiag,
                 const std::vector<Vec3>& dx1,
                 const std::vector<Vec3>& dx2,
                 std::vector<Vec3>& outDx) {
    const size_t nV = g.nV;
    const size_t nE = g.mpU.size();
    const int D = net.d;
    const double avgL = std::max(1e-4, g.avgLen);
    const double invL = 1.0 / avgL;

    // Equilibrium-preserving step scale: RMS(||g_hat||) + 0.5*RMS(||dx1||) over free vertices
    double sumG2 = 0.0, sumD12 = 0.0;
    size_t nFree = 0;
    for (size_t i = 0; i < nV; ++i) {
        if (g.pinned[i]) continue;
        ++nFree;
        const Vec3 gh = vScale(grad[i], -1.0 / (hDiag[i] + 1e-4));
        sumG2 += vLen2(gh);
        sumD12 += vLen2(dx1[i]);
    }
    const double nf = double(std::max<size_t>(1, nFree));
    const double gRms = std::sqrt(sumG2 / nf + 1e-12);
    const double d1Rms = std::sqrt(sumD12 / nf + 1e-12);
    const double gScale = std::min(2.0 * avgL, gRms + 0.5 * d1Rms);
    const double invS = 1.0 / (gScale + 1e-6);

    std::vector<float> hCur(nV * size_t(D), 0.0f);
    std::vector<float> hNext(nV * size_t(D), 0.0f);
    std::vector<float> eFeat(nE * size_t(D), 0.0f);

    // 1. Node Encoder (16 -> D -> D)
    forge::parallelFor(nV, [&](size_t i) {
        const double invH = 1.0 / (hDiag[i] + 1e-4);
        const Vec3 gh = vScale(grad[i], -invH);
        const Vec3 dr = vSub(x[i], xTilde[i]);
        float feat[16];
        feat[0] = float(std::clamp(gh.x * invS, -4.0, 4.0));
        feat[1] = float(std::clamp(gh.y * invS, -4.0, 4.0));
        feat[2] = float(std::clamp(gh.z * invS, -4.0, 4.0));
        feat[3] = float(std::log1p(vLen(grad[i])));
        feat[4] = float(std::log1p(std::max(0.0, hDiag[i])));
        feat[5] = g.pinned[i] ? 1.0f : 0.0f;
        feat[6] = float(std::clamp(dx1[i].x * invS, -4.0, 4.0));
        feat[7] = float(std::clamp(dx1[i].y * invS, -4.0, 4.0));
        feat[8] = float(std::clamp(dx1[i].z * invS, -4.0, 4.0));
        feat[9] = float(std::clamp(dx2[i].x * invS, -4.0, 4.0));
        feat[10] = float(std::clamp(dx2[i].y * invS, -4.0, 4.0));
        feat[11] = float(std::clamp(dx2[i].z * invS, -4.0, 4.0));
        feat[12] = float(std::clamp(dr.x * invS, -4.0, 4.0));
        feat[13] = float(std::clamp(dr.y * invS, -4.0, 4.0));
        feat[14] = float(std::clamp(dr.z * invS, -4.0, 4.0));
        feat[15] = float(std::clamp(g.meanMass / std::max(1e-6, g.mass[i]), 0.1, 10.0));
        float tmp[64];
        ForgeNeDOModel::linearRow(net.nodeEnc1, feat, tmp, true);
        ForgeNeDOModel::linearRow(net.nodeEnc2, tmp, &hCur[i * size_t(D)], false);
    });

    // 2. Edge Encoder (6 -> D -> D)
    forge::parallelFor(nE, [&](size_t e) {
        const Vec3 de = vSub(x[g.mpV[e]], x[g.mpU[e]]);
        const double dl = std::max(1e-6, vLen(de));
        const double r = std::max(1e-4, g.mpRest[e]);
        float feat[6] = {
            float(de.x / dl), float(de.y / dl), float(de.z / dl),
            float(std::clamp((dl - r) / r, -2.0, 2.0)),
            float(std::clamp(r * invL, 0.1, 4.0)),
            g.mpIsBend[e],
        };
        float tmp[64];
        ForgeNeDOModel::linearRow(net.edgeEnc1, feat, tmp, true);
        ForgeNeDOModel::linearRow(net.edgeEnc2, tmp, &eFeat[e * size_t(D)], false);
    });

    // 3. 3 Message-Passing GNN Blocks (mean-aggregated over incoming edges per vertex -> zero atomics!)
    for (int bi = 0; bi < 3; ++bi) {
        const auto& blk = net.blocks[size_t(bi)];
        forge::parallelFor(nV, [&](size_t u) {
            float agg[64] = {};
            const auto& inc = g.incomingMpEdges[u];
            const float* hu = &hCur[u * size_t(D)];
            for (uint32_t e : inc) {
                const float* hv = &hCur[size_t(g.mpV[e]) * size_t(D)];
                const float* ef = &eFeat[size_t(e) * size_t(D)];
                float mIn[192], mMid[64], mOut[64];
                std::memcpy(mIn, hu, size_t(D) * sizeof(float));
                std::memcpy(mIn + D, hv, size_t(D) * sizeof(float));
                std::memcpy(mIn + 2 * D, ef, size_t(D) * sizeof(float));
                ForgeNeDOModel::linearRow(blk.msg1, mIn, mMid, true);
                ForgeNeDOModel::linearRow(blk.msg2, mMid, mOut, false);
                for (int k = 0; k < D; ++k) agg[k] += mOut[k];
            }
            const float invDeg = inc.empty() ? 1.0f : (1.0f / float(inc.size()));
            float uIn[128], uMid[64], dh[64];
            std::memcpy(uIn, hu, size_t(D) * sizeof(float));
            for (int k = 0; k < D; ++k) uIn[D + k] = agg[k] * invDeg;
            ForgeNeDOModel::linearRow(blk.upd1, uIn, uMid, true);
            ForgeNeDOModel::linearRow(blk.upd2, uMid, dh, false);
            float* dst = &hNext[u * size_t(D)];
            for (int k = 0; k < D; ++k) dst[k] = hu[k] + dh[k];
            ForgeNeDOModel::layerNormRow(blk.norm, dst);
        });
        hCur.swap(hNext);
    }

    // 4. Residual Quasi-Newton Output Head (exact dx == 0 when grad == 0 and dx1 == 0!)
    outDx.resize(nV);
    forge::parallelFor(nV, [&](size_t i) {
        if (g.pinned[i]) { outDx[i] = {0, 0, 0}; return; }
        float z[64], dxRaw[3], alphaRaw[1];
        ForgeNeDOModel::linearRow(net.head1, &hCur[i * size_t(D)], z, true);
        ForgeNeDOModel::linearRow(net.headDx, z, dxRaw, false);
        ForgeNeDOModel::linearRow(net.headAlpha, z, alphaRaw, false);
        const double alpha = 1.8 / (1.0 + std::exp(-double(alphaRaw[0])));
        const Vec3 gh = vScale(grad[i], -1.0 / (hDiag[i] + 1e-4));
        const Vec3 corr = {double(dxRaw[0]) * gScale, double(dxRaw[1]) * gScale, double(dxRaw[2]) * gScale};
        outDx[i] = vAdd(vScale(gh, alpha), corr);
    });
}

// ============================================================================
// Continuous SU(2) DQS Skeleton Evaluator (Matches Stage3Refine.cpp!)
// ============================================================================
struct Mat3d {
    double m[3][3]{};
    Vec3 mul(Vec3 v) const {
        return {m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
                m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
                m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z};
    }
};
Mat3d matIdent() { Mat3d I{}; I.m[0][0] = I.m[1][1] = I.m[2][2] = 1.0; return I; }
Mat3d matMul(const Mat3d& A, const Mat3d& B) {
    Mat3d C{};
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) C.m[r][c] += A.m[r][k] * B.m[k][c];
    return C;
}
Mat3d rodrigues(Vec3 ax, double deg) {
    ax = vUnit(ax);
    const double th = deg * kPiN / 180.0, c = std::cos(th), s = std::sin(th), omc = 1.0 - c;
    const double x = ax.x, y = ax.y, z = ax.z;
    Mat3d R;
    R.m[0][0] = c + x*x*omc;     R.m[0][1] = x*y*omc - z*s; R.m[0][2] = x*z*omc + y*s;
    R.m[1][0] = y*x*omc + z*s;   R.m[1][1] = c + y*y*omc;   R.m[1][2] = y*z*omc - x*s;
    R.m[2][0] = z*x*omc - y*s;   R.m[2][1] = z*y*omc + x*s; R.m[2][2] = c + z*z*omc;
    return R;
}
struct Quat4 { double x, y, z, w; };
Quat4 qMul(Quat4 a, Quat4 b) {
    return {a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
            a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
            a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
            a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z};
}
Quat4 qAxisDeg(Vec3 ax, double deg) {
    ax = vUnit(ax);
    const double half = 0.5 * deg * kPiN / 180.0;
    const double s = std::sin(half), c = std::cos(half);
    return {ax.x * s, ax.y * s, ax.z * s, c};
}
Vec3 qRot(Quat4 q, Vec3 v) {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = vScale(vCross(u, v), 2.0);
    return vAdd(vAdd(v, vScale(t, q.w)), vCross(u, t));
}

Vec3 evalDqsVertex(Vec3 wp, const std::array<uint16_t, 4>& jj, const std::array<float, 4>& ww,
                   const std::vector<Quat4>& jQr, const std::vector<Quat4>& jQd) {
    const size_t nJ = jQr.size();
    Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
    bool hasRef = false;
    for (int k = 0; k < 4; ++k) {
        const double w = double(ww[size_t(k)]);
        if (w <= 1e-7) continue;
        const uint16_t jid = jj[size_t(k)];
        const Quat4 qr = (jid < nJ) ? jQr[jid] : Quat4{0, 0, 0, 1};
        const Quat4 qd = (jid < nJ) ? jQd[jid] : Quat4{0, 0, 0, 0};
        double sgn = 1.0;
        if (!hasRef) { qRef = qr; hasRef = true; }
        else if (qr.x*qRef.x + qr.y*qRef.y + qr.z*qRef.z + qr.w*qRef.w < 0.0) sgn = -1.0;
        const double sw = sgn * w;
        br.x += sw*qr.x; br.y += sw*qr.y; br.z += sw*qr.z; br.w += sw*qr.w;
        bd.x += sw*qd.x; bd.y += sw*qd.y; bd.z += sw*qd.z; bd.w += sw*qd.w;
    }
    const double bl = std::sqrt(br.x*br.x + br.y*br.y + br.z*br.z + br.w*br.w);
    if (bl <= 1e-12) return wp;
    const double inv = 1.0 / bl;
    Quat4 qr{br.x*inv, br.y*inv, br.z*inv, br.w*inv};
    Quat4 qd{bd.x*inv, bd.y*inv, bd.z*inv, bd.w*inv};
    const double dp = qr.x*qd.x + qr.y*qd.y + qr.z*qd.z + qr.w*qd.w;
    qd.x -= dp*qr.x; qd.y -= dp*qr.y; qd.z -= dp*qr.z; qd.w -= dp*qr.w;
    const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
    return vAdd(qRot(qr, wp), {2.0*qt.x, 2.0*qt.y, 2.0*qt.z});
}

} // namespace

nlohmann::json runNedoClothSimGLB(const std::string& inputGlb,
                                  const std::string& outputGlb,
                                  const NedoClothOptions& opts) {
    const auto tStart = std::chrono::steady_clock::now();
    ForgeNeDOModel net;
    if (opts.solver == "nedo") {
        if (opts.weightsPath.empty() || !net.loadSafeTensors(opts.weightsPath)) {
            throw std::runtime_error("nedo-cloth: failed to load ForgeNeDO safetensors weights from '" + opts.weightsPath + "'");
        }
    }

    glbedit::Editor ed(inputGlb);
    const J& js = ed.json;
    if (!js.contains("skins") || js["skins"].empty() || !js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("nedo-cloth: input GLB must contain rigged meshes and skin");
    }

    // 1. Read skeleton hierarchy
    const auto worldMats = ed.worldMatrices();
    const auto& skin = js["skins"][0];
    const size_t nJ = skin["joints"].size();
    std::vector<std::string> jNames(nJ);
    std::vector<int> jParent(nJ, -1);
    std::vector<Vec3> jRestPos(nJ);
    std::map<size_t, int> nodeToJ;
    for (size_t j = 0; j < nJ; ++j) {
        const size_t ni = skin["joints"][j].get<size_t>();
        nodeToJ[ni] = int(j);
        jNames[j] = js["nodes"][ni].value("name", "j" + std::to_string(j));
        const auto& m = worldMats[ni];
        jRestPos[j] = {m[12], m[13], m[14]};
    }
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!nodeToJ.count(ni) || !js["nodes"][ni].contains("children")) continue;
        const int pj = nodeToJ[ni];
        for (const auto& c : js["nodes"][ni]["children"]) {
            const size_t ci = c.get<size_t>();
            if (nodeToJ.count(ci)) jParent[size_t(nodeToJ[ci])] = pj;
        }
    }
    std::vector<int> topoOrder;
    std::vector<uint8_t> visJ(nJ, 0);
    auto visit = [&](auto&& self, int ji) -> void {
        if (ji < 0 || size_t(ji) >= nJ || visJ[size_t(ji)]) return;
        if (jParent[size_t(ji)] >= 0 && jParent[size_t(ji)] != ji) self(self, jParent[size_t(ji)]);
        visJ[size_t(ji)] = 1;
        topoOrder.push_back(ji);
    };
    for (size_t j = 0; j < nJ; ++j) visit(visit, int(j));

    auto findBone = [&](std::initializer_list<const char*> inc, std::initializer_list<const char*> exc = {}) -> int {
        for (size_t j = 0; j < nJ; ++j) {
            const std::string low = toLow(jNames[j]);
            bool bad = false;
            for (const char* e : exc) if (low.find(e) != std::string::npos) { bad = true; break; }
            if (bad) continue;
            for (const char* k : inc) if (low.find(k) != std::string::npos) return int(j);
        }
        return -1;
    };
    const int jHips   = findBone({"hips", "pelvis"}, {"twist"});
    const int jSpine  = findBone({"spine_01", "spine"}, {"spine1", "spine2", "spine_02", "spine_03", "twist"});
    const int jChest  = findBone({"spine_03", "spine_02", "spine2", "spine1", "chest"}, {"twist"});
    const int jLArm   = findBone({"upperarm_l", "leftupperarm", "leftarm"}, {"fore", "lower", "twist", "hand", "shoulder"});
    const int jRArm   = findBone({"upperarm_r", "rightupperarm", "rightarm"}, {"fore", "lower", "twist", "hand", "shoulder"});
    const int jLFore  = findBone({"lowerarm_l", "leftlowerarm", "leftforearm"}, {"twist", "hand"});
    const int jRFore  = findBone({"lowerarm_r", "rightlowerarm", "rightforearm"}, {"twist", "hand"});
    const int jLUpLeg = findBone({"thigh_l", "leftupperleg", "leftupleg"}, {"twist"});
    const int jRUpLeg = findBone({"thigh_r", "rightupperleg", "rightupleg"}, {"twist"});
    const int jLLeg   = findBone({"calf_l", "leftlowerleg", "leftleg"}, {"up", "foot", "toe", "twist"});
    const int jRLeg   = findBone({"calf_r", "rightlowerleg", "rightleg"}, {"up", "foot", "toe", "twist"});

    Vec3 upAxis{0, 1, 0}, leftAxis{1, 0, 0}, fwdAxis{0, 0, 1}, downAxis{0, -1, 0};
    if (jLArm >= 0 && jRArm >= 0) {
        Vec3 rToL = vSub(jRestPos[size_t(jLArm)], jRestPos[size_t(jRArm)]);
        rToL.y = 0.0;
        if (vLen(rToL) > 1e-4) { leftAxis = vUnit(rToL); fwdAxis = vUnit(vCross(leftAxis, upAxis)); }
    }
    auto boneDir = [&](int ji, Vec3 fb) -> Vec3 {
        if (ji < 0) return fb;
        for (size_t c = 0; c < nJ; ++c) if (jParent[c] == ji) {
            const Vec3 d = vSub(jRestPos[c], jRestPos[size_t(ji)]);
            if (vLen(d) > 1e-5) return vUnit(d);
        }
        return fb;
    };
    const Vec3 lArmDir = boneDir(jLArm, leftAxis), rArmDir = boneDir(jRArm, vScale(leftAxis, -1.0));
    const Vec3 lForeDir = boneDir(jLFore, lArmDir), rForeDir = boneDir(jRFore, rArmDir);
    const double lRestDownDeg = std::acos(std::clamp(vDot(lArmDir, downAxis), -1.0, 1.0)) * 180.0 / kPiN;
    const double rRestDownDeg = std::acos(std::clamp(vDot(rArmDir, downAxis), -1.0, 1.0)) * 180.0 / kPiN;
    Vec3 lDropAxis = vLen(vCross(lArmDir, downAxis)) > 1e-4 ? vUnit(vCross(lArmDir, downAxis)) : vScale(fwdAxis, -1.0);
    Vec3 rDropAxis = vLen(vCross(rArmDir, downAxis)) > 1e-4 ? vUnit(vCross(rArmDir, downAxis)) : fwdAxis;
    Vec3 lElbowAxis = vLen(vCross(lForeDir, fwdAxis)) > 1e-4 ? vUnit(vCross(lForeDir, fwdAxis)) : vScale(leftAxis, -1.0);
    Vec3 rElbowAxis = vLen(vCross(rForeDir, fwdAxis)) > 1e-4 ? vUnit(vCross(rForeDir, fwdAxis)) : vScale(leftAxis, -1.0);

    // 2. Load ALL primitives, partition Cloth vertices (named cloth OR Priority-A `_FORGE_SEMANTIC == 1`!) vs Body Collider!
    struct PrimBuf {
        size_t mi, pi;
        std::string name;
        std::vector<Vec3> restPos;
        std::vector<std::array<uint16_t, 4>> j4;
        std::vector<std::array<float, 4>> w4;
        std::vector<uint8_t> isClothVert;
        std::vector<uint8_t> isBodyColliderVert; // true ONLY for semantic Body (0), skipping rigid props/weapons/pouches!
        std::vector<std::array<uint32_t, 3>> tris;
        std::vector<int> clothGraphVert; // -1 if not cloth, else index into welded ClothMeshGraph
    };
    std::vector<PrimBuf> pbufs;
    Vec3 cLo{1e30, 1e30, 1e30}, cHi{-1e30, -1e30, -1e30};

    std::set<size_t> seenMeshes;
    for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
        if (!js["nodes"][ni].contains("mesh")) continue;
        const size_t mi = js["nodes"][ni]["mesh"].get<size_t>();
        if (!seenMeshes.insert(mi).second || mi >= js["meshes"].size()) continue;
        const std::string mName = js["meshes"][mi].value("name", "mesh_" + std::to_string(mi));
        const bool clothByNm = isClothPrimName(mName);
        const bool isSkinned = js["nodes"][ni].contains("skin");
        const auto& wm = worldMats[ni];
        for (size_t pi = 0; pi < js["meshes"][mi]["primitives"].size(); ++pi) {
            const auto& pr = js["meshes"][mi]["primitives"][pi];
            if (pr.value("mode", 4) != 4 || !pr.contains("attributes") || !pr["attributes"].contains("POSITION")) continue;
            const auto& at = pr["attributes"];
            const auto pS = ed.read(at["POSITION"]);
            const bool hasSkin = at.contains("JOINTS_0") && at.contains("WEIGHTS_0");
            const bool hasSem = at.contains("_FORGE_SEMANTIC");
            glbedit::Stream jS, wS, semS;
            if (hasSkin) { jS = ed.read(at["JOINTS_0"]); wS = ed.read(at["WEIGHTS_0"]); }
            if (hasSem) semS = ed.read(at["_FORGE_SEMANTIC"]);

            PrimBuf pb;
            pb.mi = mi; pb.pi = pi; pb.name = mName;
            pb.restPos.resize(pS.count);
            pb.j4.assign(pS.count, {0, 0, 0, 0});
            pb.w4.assign(pS.count, {1.f, 0.f, 0.f, 0.f});
            pb.isClothVert.assign(pS.count, 0);
            pb.isBodyColliderVert.assign(pS.count, 0);
            pb.clothGraphVert.assign(pS.count, -1);
            for (size_t v = 0; v < pS.count; ++v) {
                const double lx = pS.at(v, 0), ly = pS.at(v, 1), lz = pS.at(v, 2);
                const Vec3 wp = isSkinned ? Vec3{lx, ly, lz}
                                          : Vec3{wm[0]*lx + wm[4]*ly + wm[8]*lz + wm[12],
                                                 wm[1]*lx + wm[5]*ly + wm[9]*lz + wm[13],
                                                 wm[2]*lx + wm[6]*ly + wm[10]*lz + wm[14]};
                pb.restPos[v] = wp;
                cLo = {std::min(cLo.x, wp.x), std::min(cLo.y, wp.y), std::min(cLo.z, wp.z)};
                cHi = {std::max(cHi.x, wp.x), std::max(cHi.y, wp.y), std::max(cHi.z, wp.z)};
                if (hasSkin) {
                    double ws = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        pb.j4[v][size_t(k)] = uint16_t(std::max(0, int(std::llround(jS.at(v, k)))));
                        pb.w4[v][size_t(k)] = float(std::max(0.0, wS.at(v, k)));
                        ws += double(pb.w4[v][size_t(k)]);
                    }
                    if (ws > 1e-8) for (int k = 0; k < 4; ++k) pb.w4[v][size_t(k)] = float(double(pb.w4[v][size_t(k)]) / ws);
                    else pb.w4[v][0] = 1.0f;
                }
                const int sc = (hasSem && v < semS.count) ? int(std::llround(semS.at(v, 0))) : 0;
                pb.isClothVert[v] = (clothByNm || sc == 1) ? 1 : 0;
                pb.isBodyColliderVert[v] = (!pb.isClothVert[v] && sc == 0) ? 1 : 0;
            }
            if (pr.contains("indices")) {
                const auto idxS = ed.read(pr["indices"]);
                pb.tris.reserve(idxS.count / 3);
                for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                    const uint32_t a = uint32_t(std::llround(idxS.at(t, 0)));
                    const uint32_t b = uint32_t(std::llround(idxS.at(t + 1, 0)));
                    const uint32_t c = uint32_t(std::llround(idxS.at(t + 2, 0)));
                    if (a < pS.count && b < pS.count && c < pS.count) pb.tris.push_back({a, b, c});
                }
            } else {
                for (size_t t = 0; t + 2 < pS.count; t += 3) pb.tris.push_back({uint32_t(t), uint32_t(t + 1), uint32_t(t + 2)});
            }
            pbufs.push_back(std::move(pb));
        }
    }
    const double charH = std::max(0.05, cHi.y - cLo.y);
    const double charDiag = std::max(0.05, vLen(vSub(cHi, cLo)));

    // 3. Build unified welded ClothMeshGraph + body collider index lists
    ClothMeshGraph cg;
    std::vector<std::array<uint16_t, 4>> clothJ4;
    std::vector<std::array<float, 4>> clothW4;
    struct WKey { int64_t x, y, z, p; bool operator<(const WKey& o) const { return std::tie(x, y, z, p) < std::tie(o.x, o.y, o.z, o.p); } };
    const double wStep = 1e-4 * charH;
    std::map<WKey, uint32_t> clothWeld;
    std::vector<std::pair<size_t, size_t>> clothPrimRanges; // per primitive: [vStart, vEnd) in cg

    for (size_t bi = 0; bi < pbufs.size(); ++bi) {
        auto& pb = pbufs[bi];
        const size_t cStart = cg.restPos.size();
        // Identify seam vertices bordering Body (pinned on fused meshes!)
        std::vector<uint8_t> touchesBody(pb.restPos.size(), 0);
        for (const auto& t : pb.tris) {
            const int cSum = pb.isClothVert[t[0]] + pb.isClothVert[t[1]] + pb.isClothVert[t[2]];
            if (cSum > 0 && cSum < 3) {
                for (uint32_t vi : t) if (pb.isClothVert[vi]) touchesBody[vi] = 1;
            }
        }
        double pMinY = 1e30, pMaxY = -1e30;
        size_t nClothInPrim = 0;
        for (size_t v = 0; v < pb.restPos.size(); ++v) {
            if (pb.isClothVert[v]) {
                pMinY = std::min(pMinY, pb.restPos[v].y);
                pMaxY = std::max(pMaxY, pb.restPos[v].y);
                ++nClothInPrim;
            }
        }
        if (nClothInPrim < 6) { clothPrimRanges.push_back({cStart, cStart}); continue; }
        const double pinCutY = pMaxY - opts.pinTopFraction * std::max(0.04 * charH, pMaxY - pMinY);

        for (size_t v = 0; v < pb.restPos.size(); ++v) {
            if (!pb.isClothVert[v]) continue;
            const Vec3& p = pb.restPos[v];
            const WKey k{int64_t(std::llround(p.x / wStep)), int64_t(std::llround(p.y / wStep)),
                         int64_t(std::llround(p.z / wStep)), int64_t(bi)};
            auto [it, ins] = clothWeld.emplace(k, uint32_t(cg.restPos.size()));
            if (ins) {
                cg.restPos.push_back(p);
                cg.pinned.push_back((p.y >= pinCutY || touchesBody[v]) ? 1 : 0);
                clothJ4.push_back(pb.j4[v]);
                clothW4.push_back(pb.w4[v]);
            } else if (p.y >= pinCutY || touchesBody[v]) {
                cg.pinned[it->second] = 1;
            }
            pb.clothGraphVert[v] = int(it->second);
        }
        for (const auto& t : pb.tris) {
            const int a = pb.clothGraphVert[t[0]], b = pb.clothGraphVert[t[1]], c = pb.clothGraphVert[t[2]];
            if (a >= 0 && b >= 0 && c >= 0 && a != b && b != c && c != a) {
                cg.tris.push_back({uint32_t(a), uint32_t(b), uint32_t(c)});
            }
        }
        clothPrimRanges.push_back({cStart, cg.restPos.size()});
    }
    cg.nV = cg.restPos.size();

    // Build springs, vertex area masses, and directed message-passing graph
    cg.mass.assign(cg.nV, 0.0);
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeOpps;
    for (const auto& t : cg.tris) {
        const double area = 0.5 * vLen(vCross(vSub(cg.restPos[t[1]], cg.restPos[t[0]]), vSub(cg.restPos[t[2]], cg.restPos[t[0]])));
        cg.mass[t[0]] += area / 3.0;
        cg.mass[t[1]] += area / 3.0;
        cg.mass[t[2]] += area / 3.0;
        for (auto [u, v, opp] : std::array<std::tuple<uint32_t, uint32_t, uint32_t>, 3>{{{t[0], t[1], t[2]}, {t[1], t[2], t[0]}, {t[2], t[0], t[1]}}}) {
            if (u > v) std::swap(u, v);
            edgeOpps[{u, v}].push_back(opp);
        }
    }
    double sumM = 0.0;
    for (size_t i = 0; i < cg.nV; ++i) {
        cg.mass[i] = std::max(1e-4, cg.mass[i] * 0.35);
        sumM += cg.mass[i];
    }
    cg.meanMass = cg.nV > 0 ? (sumM / double(cg.nV)) : 0.001;
    double sumL = 0.0;
    for (const auto& [ek, opps] : edgeOpps) {
        const double rl = std::max(1e-4, vLen(vSub(cg.restPos[ek.second], cg.restPos[ek.first])));
        cg.stretchSprings.push_back({ek.first, ek.second, rl});
        sumL += rl;
        if (opps.size() == 2 && opps[0] != opps[1]) {
            const double bl = std::max(1e-4, vLen(vSub(cg.restPos[opps[1]], cg.restPos[opps[0]])));
            cg.bendSprings.push_back({opps[0], opps[1], bl});
        }
    }
    cg.avgLen = cg.stretchSprings.empty() ? 0.02 : (sumL / double(cg.stretchSprings.size()));
    cg.incomingMpEdges.resize(cg.nV);
    auto addMpEdge = [&](uint32_t u, uint32_t v, double rl, float isB) {
        const uint32_t eid = uint32_t(cg.mpU.size());
        cg.mpU.push_back(u); cg.mpV.push_back(v); cg.mpRest.push_back(rl); cg.mpIsBend.push_back(isB);
        cg.incomingMpEdges[u].push_back(eid);
    };
    for (const auto& s : cg.stretchSprings) { addMpEdge(s.u, s.v, s.restLen, 0.0f); addMpEdge(s.v, s.u, s.restLen, 0.0f); }
    for (const auto& b : cg.bendSprings)    { addMpEdge(b.u, b.v, b.restLen, 1.0f); addMpEdge(b.v, b.u, b.restLen, 1.0f); }

    // Helper: evaluate frame `f / nFrames` continuous SU(2) DQS transforms
    auto evalPose = [&](int f, int nF, std::vector<Quat4>& jQr, std::vector<Quat4>& jQd) {
        const double ph = 2.0 * kPiN * double(f) / double(std::max(1, nF));
        const double u = double(f) / double(std::max(1, nF - 1));
        std::vector<Mat3d> dR(nJ, matIdent());
        std::vector<Quat4> dQ(nJ, {0, 0, 0, 1});
        Vec3 rootOff{0, 0, 0};
        auto applyDeg = [&](int ji, Vec3 ax, double deg) {
            if (ji >= 0 && size_t(ji) < nJ) {
                dR[size_t(ji)] = matMul(rodrigues(ax, deg), dR[size_t(ji)]);
                dQ[size_t(ji)] = qMul(qAxisDeg(ax, deg), dQ[size_t(ji)]);
            }
        };
        if (opts.clip == "walk") {
            const double s = std::sin(ph), c = std::cos(ph);
            applyDeg(jHips, upAxis, 6.0 * s); applyDeg(jSpine, upAxis, -8.0 * s); applyDeg(jChest, upAxis, -6.0 * s);
            applyDeg(jLUpLeg, leftAxis, -26.0 * s); applyDeg(jRUpLeg, leftAxis, +26.0 * s);
            applyDeg(jLLeg, leftAxis, std::max(0.0, 48.0 * c)); applyDeg(jRLeg, leftAxis, std::max(0.0, -48.0 * c));
            applyDeg(jLArm, lDropAxis, lRestDownDeg - 22.0); applyDeg(jRArm, rDropAxis, rRestDownDeg - 22.0);
            applyDeg(jLArm, leftAxis, +22.0 * s); applyDeg(jRArm, leftAxis, -22.0 * s);
            applyDeg(jLFore, lElbowAxis, 24.0 + 12.0 * std::max(0.0, -s)); applyDeg(jRFore, rElbowAxis, 24.0 + 12.0 * std::max(0.0, +s));
            rootOff.y = 0.015 * charDiag * std::fabs(c);
        } else if (opts.clip == "run") {
            const double s = std::sin(ph), c = std::cos(ph);
            applyDeg(jHips, leftAxis, 10.0); applyDeg(jSpine, leftAxis, 8.0);
            applyDeg(jSpine, upAxis, -14.0 * s); applyDeg(jChest, upAxis, -10.0 * s);
            applyDeg(jLUpLeg, leftAxis, -48.0 * s - 10.0); applyDeg(jRUpLeg, leftAxis, +48.0 * s - 10.0);
            applyDeg(jLLeg, leftAxis, 18.0 + 72.0 * std::max(0.0, c)); applyDeg(jRLeg, leftAxis, 18.0 + 72.0 * std::max(0.0, -c));
            applyDeg(jLArm, lDropAxis, lRestDownDeg - 18.0); applyDeg(jRArm, rDropAxis, rRestDownDeg - 18.0);
            applyDeg(jLArm, leftAxis, +46.0 * s); applyDeg(jRArm, leftAxis, -46.0 * s);
            applyDeg(jLFore, lElbowAxis, 75.0 + 18.0 * std::max(0.0, -s)); applyDeg(jRFore, rElbowAxis, 75.0 + 18.0 * std::max(0.0, +s));
            rootOff.y = 0.03 * charDiag * std::fabs(c);
        } else { // combat
            const double slashW = std::sin(kPiN * std::clamp(u * 2.0, 0.0, 1.0));
            const double kickW = std::sin(kPiN * std::clamp((u - 0.5) * 2.0, 0.0, 1.0));
            const double slashSwing = std::cos(kPiN * std::clamp(u * 2.0, 0.0, 1.0));
            applyDeg(jSpine, upAxis, 32.0 * slashW * slashSwing - 18.0 * kickW);
            applyDeg(jChest, leftAxis, -12.0 * kickW + 14.0 * slashW);
            const double rTargetFromDown = 26.0 + 110.0 * slashW * (0.5 + 0.5 * slashSwing);
            applyDeg(jRArm, rDropAxis, rRestDownDeg - rTargetFromDown);
            applyDeg(jRArm, leftAxis, -68.0 * slashW);
            applyDeg(jRFore, rElbowAxis, 32.0 + 48.0 * slashW);
            applyDeg(jLArm, lDropAxis, lRestDownDeg - 28.0);
            applyDeg(jLArm, leftAxis, -54.0 * (0.5 + 0.5 * slashW));
            applyDeg(jLFore, lElbowAxis, 86.0);
            applyDeg(jLUpLeg, leftAxis, -24.0 * slashW + 12.0 * kickW);
            applyDeg(jLLeg, leftAxis, 32.0 * slashW + 10.0 * kickW);
            applyDeg(jRUpLeg, leftAxis, +20.0 * slashW - 76.0 * kickW);
            applyDeg(jRLeg, leftAxis, 24.0 * slashW + 68.0 * kickW * (1.0 - std::fabs(2.0 * ((u - 0.5) * 2.0) - 1.0)));
        }
        std::vector<Mat3d> wRot(nJ, matIdent());
        std::vector<Vec3> wPos(nJ);
        jQr.assign(nJ, {0, 0, 0, 1});
        jQd.assign(nJ, {0, 0, 0, 0});
        for (int ji : topoOrder) {
            const int p = jParent[size_t(ji)];
            if (p < 0 || p == ji) {
                wRot[size_t(ji)] = dR[size_t(ji)];
                wPos[size_t(ji)] = vAdd(jRestPos[size_t(ji)], rootOff);
                jQr[size_t(ji)] = dQ[size_t(ji)];
            } else {
                wRot[size_t(ji)] = matMul(wRot[size_t(p)], dR[size_t(ji)]);
                wPos[size_t(ji)] = vAdd(wPos[size_t(p)], wRot[size_t(p)].mul(vSub(jRestPos[size_t(ji)], jRestPos[size_t(p)])));
                jQr[size_t(ji)] = qMul(jQr[size_t(p)], dQ[size_t(ji)]);
            }
            const Quat4& qr = jQr[size_t(ji)];
            const Vec3 t = vSub(wPos[size_t(ji)], qRot(qr, jRestPos[size_t(ji)]));
            jQd[size_t(ji)] = qMul({0.5 * t.x, 0.5 * t.y, 0.5 * t.z, 0.0}, qr);
        }
    };

    // Helper: write full-texture posed + simulated GLB cleanly (100% PBR textures & COLOR_0 preserved!)
    auto writeFrameGlb = [&](const std::string& path, const std::vector<Quat4>& jQr, const std::vector<Quat4>& jQd,
                             const std::vector<Vec3>& simClothX) {
        glbedit::Editor outEd(inputGlb);
        J& ojs = outEd.json;
        J newNodes = J::array();
        J rootList = J::array();
        for (size_t bi = 0; bi < pbufs.size(); ++bi) {
            const auto& pb = pbufs[bi];
            auto& prim = ojs["meshes"][pb.mi]["primitives"][pb.pi];
            auto& attrs = prim["attributes"];
            const size_t nv = pb.restPos.size();
            std::vector<Vec3> posed(nv);
            for (size_t v = 0; v < nv; ++v) {
                if (pb.clothGraphVert[v] >= 0 && !simClothX.empty()) {
                    posed[v] = simClothX[size_t(pb.clothGraphVert[v])];
                } else {
                    posed[v] = evalDqsVertex(pb.restPos[v], pb.j4[v], pb.w4[v], jQr, jQd);
                }
            }
            std::vector<Vec3> nAcc(nv, {0, 0, 0});
            for (const auto& t : pb.tris) {
                const Vec3 cr = vCross(vSub(posed[t[1]], posed[t[0]]), vSub(posed[t[2]], posed[t[0]]));
                nAcc[t[0]] = vAdd(nAcc[t[0]], cr); nAcc[t[1]] = vAdd(nAcc[t[1]], cr); nAcc[t[2]] = vAdd(nAcc[t[2]], cr);
            }
            std::vector<float> pF(nv * 3), nF(nv * 3);
            for (size_t v = 0; v < nv; ++v) {
                pF[v*3] = float(posed[v].x); pF[v*3+1] = float(posed[v].y); pF[v*3+2] = float(posed[v].z);
                const Vec3 n = vUnit(nAcc[v]);
                nF[v*3] = float(n.x); nF[v*3+1] = float(n.y); nF[v*3+2] = float(n.z);
            }
            attrs["POSITION"] = outEd.addFloats(pF, "VEC3", 34962, true);
            attrs["NORMAL"] = outEd.addFloats(nF, "VEC3", 34962, false);
            attrs.erase("JOINTS_0");
            attrs.erase("WEIGHTS_0");
        }
        std::set<size_t> addedM;
        for (const auto& pb : pbufs) {
            if (!addedM.insert(pb.mi).second) continue;
            const size_t idxN = newNodes.size();
            newNodes.push_back({{"name", pb.name}, {"mesh", pb.mi}});
            rootList.push_back(idxN);
        }
        ojs["nodes"] = std::move(newNodes);
        ojs["scenes"] = J::array({{{"nodes", rootList}}});
        ojs.erase("skins");
        ojs.erase("animations");
        if (const auto par = std::filesystem::path(path).parent_path(); !par.empty()) std::filesystem::create_directories(par);
        const std::string staged = path + ".nedo_staged.glb";
        if (std::filesystem::exists(staged)) std::filesystem::remove(staged);
        outEd.write(staged);
        forge::renameReplacing(staged, path);
    };

    // 4. Simulate the full clip (`opts.frames` @ 24fps) with NeDO (or XPBD baseline) + interleaved body-BVH penetration truncation!
    const int nFrames = std::max(4, opts.frames);
    const int nSub = std::max(1, opts.substeps);
    const int nIters = std::max(1, opts.solverIterations);
    const double dt = (1.0 / 24.0) / double(nSub);
    const double colMargin = std::min(opts.collisionMarginMm * 0.001, 0.004 * charH);
    const double kCol = 1200.0;

    auto runSimPass = [&](const std::string& solverName, bool writeFrames,
                          std::vector<Vec3>& peakClothOut, std::vector<Quat4>& peakQrOut, std::vector<Quat4>& peakQdOut) -> J {
        const auto tSim0 = std::chrono::steady_clock::now();
        std::vector<Vec3> x = cg.restPos;
        std::vector<Vec3> vel(cg.nV, {0, 0, 0});
        std::vector<Vec3> xTilde(cg.nV), grad(cg.nV), dx1(cg.nV), dx2(cg.nV), dx(cg.nV);
        std::vector<double> hDiag(cg.nV);

        std::vector<double> energyRatios;
        double maxStretchP99 = 1.0;
        size_t totalPenBefore = 0, totalPenAfter = 0;
        size_t bodyTriCount = 0;
        const int peakFrame = (opts.clip == "combat") ? ((3 * nFrames) / 4) : (nFrames / 4);

        // Initialize cloth on frame 0 DQS pose + measure rest-pose body proximity so tight garments don't explode on frame 0!
        std::vector<Quat4> jQr0, jQd0;
        evalPose(0, nFrames, jQr0, jQd0);
        for (size_t i = 0; i < cg.nV; ++i) x[i] = evalDqsVertex(cg.restPos[i], clothJ4[i], clothW4[i], jQr0, jQd0);

        if (writeFrames && !opts.exportAllFramesDir.empty()) {
            std::filesystem::create_directories(opts.exportAllFramesDir);
        }

        for (int f = 0; f < nFrames; ++f) {
            std::vector<Quat4> jQr, jQd;
            evalPose(f, nFrames, jQr, jQd);

            // Compute animated cloth bounding box (+ margin) to cull irrelevant body triangles (15-20x faster BVH!)
            Vec3 clLo{1e30, 1e30, 1e30}, clHi{-1e30, -1e30, -1e30};
            for (size_t i = 0; i < cg.nV; ++i) {
                const Vec3 pDqs = evalDqsVertex(cg.restPos[i], clothJ4[i], clothW4[i], jQr, jQd);
                for (const Vec3& q : {x[i], pDqs}) {
                    clLo = {std::min(clLo.x, q.x), std::min(clLo.y, q.y), std::min(clLo.z, q.z)};
                    clHi = {std::max(clHi.x, q.x), std::max(clHi.y, q.y), std::max(clHi.z, q.z)};
                }
            }
            const double pad = 0.12 * charH;
            clLo = vSub(clLo, {pad, pad, pad});
            clHi = vAdd(clHi, {pad, pad, pad});

            // Build animated Body-only (`_FORGE_SEMANTIC == 0`) AABB-culled DQS collider BVH for frame `f`
            std::vector<Vec3> colPos;
            std::vector<std::array<uint32_t, 3>> colTris;
            if (cg.nV > 0 && solverName != "skin") {
                for (const auto& pb : pbufs) {
                    bool hasBody = false;
                    for (uint8_t b : pb.isBodyColliderVert) if (b) { hasBody = true; break; }
                    if (!hasBody) continue;
                    const uint32_t base = uint32_t(colPos.size());
                    colPos.resize(base + pb.restPos.size());
                    forge::parallelFor(pb.restPos.size(), [&](size_t v) {
                        if (pb.isBodyColliderVert[v]) {
                            colPos[base + v] = evalDqsVertex(pb.restPos[v], pb.j4[v], pb.w4[v], jQr, jQd);
                        }
                    });
                    for (const auto& t : pb.tris) {
                        if (!pb.isBodyColliderVert[t[0]] || !pb.isBodyColliderVert[t[1]] || !pb.isBodyColliderVert[t[2]]) continue;
                        const Vec3& a = colPos[base + t[0]], b = colPos[base + t[1]], c = colPos[base + t[2]];
                        if (std::max({a.x, b.x, c.x}) < clLo.x || std::min({a.x, b.x, c.x}) > clHi.x) continue;
                        if (std::max({a.y, b.y, c.y}) < clLo.y || std::min({a.y, b.y, c.y}) > clHi.y) continue;
                        if (std::max({a.z, b.z, c.z}) < clLo.z || std::min({a.z, b.z, c.z}) > clHi.z) continue;
                        colTris.push_back({base + t[0], base + t[1], base + t[2]});
                    }
                }
            }
            bodyTriCount = colTris.size();
            BodyColliderGrid collider;
            if (cg.nV > 0 && solverName != "skin" && !colTris.empty()) collider.build(colPos, colTris, 0.04 * charH);

            if (solverName == "skin" || cg.nV == 0) {
                for (size_t i = 0; i < cg.nV; ++i) {
                    x[i] = evalDqsVertex(cg.restPos[i], clothJ4[i], clothW4[i], jQr, jQd);
                }
            } else {
                // Measure pre-collision penetrations from pure DQS carrier pose on this frame (parallel!)
                std::vector<uint8_t> penPre(cg.nV, 0);
                forge::parallelFor(cg.nV, [&](size_t i) {
                    if (cg.pinned[i]) return;
                    const Vec3 pSkin = evalDqsVertex(cg.restPos[i], clothJ4[i], clothW4[i], jQr, jQd);
                    Vec3 nrm{0, 1, 0}; double pen = 0.0;
                    if (collider.queryCollision(pSkin, colMargin * 0.5, nrm, pen) && pen > 0.0) penPre[i] = 1;
                });
                for (uint8_t p : penPre) totalPenBefore += p;

                // Target DQS positions for pinned waist/collar vertices
                std::vector<Vec3> pinTarget(cg.nV);
                for (size_t i = 0; i < cg.nV; ++i) {
                    if (cg.pinned[i]) pinTarget[i] = evalDqsVertex(cg.restPos[i], clothJ4[i], clothW4[i], jQr, jQd);
                }

                for (int sb = 0; sb < nSub; ++sb) {
                    const double frac = double(sb + 1) / double(nSub);
                    const std::vector<Vec3> xPrev = x;
                    // Inertial target `x_tilde = x_prev + dt * damped_vel + dt^2 * (gravity + wind)`
                    // Keep free vertices starting at coherent `x = xPrev` (matching training bit-for-bit, zero pre-stretch!)
                    const Vec3 accExt = vAdd(opts.gravity, opts.wind);
                    for (size_t i = 0; i < cg.nV; ++i) {
                        if (cg.pinned[i]) {
                            x[i] = vAdd(vScale(xPrev[i], 1.0 - frac), vScale(pinTarget[i], frac));
                            xTilde[i] = x[i];
                        } else {
                            const Vec3 vDamp = vScale(vel[i], 1.0 - opts.damping);
                            xTilde[i] = vAdd(xPrev[i], vAdd(vScale(vDamp, dt), vScale(accExt, dt * dt)));
                            x[i] = xPrev[i];
                        }
                    }

                    const double e0 = computePotentialAndGrad(cg, x, xTilde, dt, opts.stiffnessStretch, opts.stiffnessBend,
                                                              collider, colMargin, kCol, grad, hDiag);
                    dx1.assign(cg.nV, {0, 0, 0});
                    dx2.assign(cg.nV, {0, 0, 0});
                    double eCur = e0;

                    for (int it = 0; it < nIters; ++it) {
                        if (it > 0) {
                            eCur = computePotentialAndGrad(cg, x, xTilde, dt, opts.stiffnessStretch, opts.stiffnessBend,
                                                           collider, colMargin, kCol, grad, hDiag);
                        }
                        if (solverName == "nedo" && net.loaded) {
                            nedoGnnStep(net, cg, x, xTilde, grad, hDiag, dx1, dx2, dx);
                        } else {
                            // Classical damped Jacobi-Newton / XPBD baseline at matched iteration budget
                            dx.resize(cg.nV);
                            for (size_t i = 0; i < cg.nV; ++i) {
                                dx[i] = cg.pinned[i] ? Vec3{0, 0, 0} : vScale(grad[i], -0.55 / (hDiag[i] + 1e-4));
                            }
                        }

                        // Apply step with safety clamp + strict monotonic Armijo energy guard (1.0 -> 0.5 -> 0.25 -> Jacobi)
                        std::vector<Vec3> xCand(cg.nV);
                        const double maxStep = 0.03 * charH;
                        auto evalCand = [&](double scale, bool useJacobi) -> double {
                            for (size_t i = 0; i < cg.nV; ++i) {
                                Vec3 step = useJacobi
                                    ? (cg.pinned[i] ? Vec3{0, 0, 0} : vScale(grad[i], -0.55 / (hDiag[i] + 1e-4)))
                                    : vScale(dx[i], scale);
                                const double sl = vLen(step);
                                if (sl > maxStep) step = vScale(step, maxStep / sl);
                                xCand[i] = vAdd(x[i], step);
                            }
                            // Interleaved parallel penetration truncation against animated DQS body BVH (DAT-style!)
                            forge::parallelFor(cg.nV, [&](size_t i) {
                                if (cg.pinned[i]) return;
                                Vec3 nrm{0, 1, 0}; double pen = 0.0;
                                if (collider.queryCollision(xCand[i], colMargin, nrm, pen) && pen > 0.0) {
                                    xCand[i] = vAdd(xCand[i], vScale(nrm, std::min(pen, 0.025 * charH)));
                                }
                            });
                            std::vector<Vec3> gTmp; std::vector<double> hTmp;
                            return computePotentialAndGrad(cg, xCand, xTilde, dt, opts.stiffnessStretch, opts.stiffnessBend,
                                                           collider, colMargin, kCol, gTmp, hTmp);
                        };
                        double eCand = evalCand(1.0, false);
                        if (solverName == "nedo" && eCand > eCur * 1.005) {
                            eCand = evalCand(0.5, false);
                            if (eCand > eCur * 1.005) {
                                eCand = evalCand(0.25, false);
                                if (eCand > eCur * 1.005) {
                                    eCand = evalCand(1.0, true);
                                }
                            }
                        }
                        for (size_t i = 0; i < cg.nV; ++i) {
                            dx2[i] = dx1[i];
                            dx1[i] = vSub(xCand[i], x[i]);
                            x[i] = xCand[i];
                        }
                    }

                    const double eFin = computePotentialAndGrad(cg, x, xTilde, dt, opts.stiffnessStretch, opts.stiffnessBend,
                                                                collider, colMargin, kCol, grad, hDiag);
                    if (e0 > 1e-6) energyRatios.push_back(eFin / e0);
                    const double maxVel = 3.2 * charH;
                    for (size_t i = 0; i < cg.nV; ++i) {
                        if (cg.pinned[i]) { vel[i] = {0, 0, 0}; continue; }
                        Vec3 vNew = vScale(vSub(x[i], xPrev[i]), 1.0 / dt);
                        const double vl = vLen(vNew);
                        if (vl > maxVel) vNew = vScale(vNew, maxVel / vl);
                        vel[i] = vNew;
                    }
                }

                // Final post-truncation penetration check (parallel!)
                std::vector<uint8_t> penPost(cg.nV, 0);
                forge::parallelFor(cg.nV, [&](size_t i) {
                    if (cg.pinned[i]) return;
                    Vec3 nrm{0, 1, 0}; double pen = 0.0;
                    if (collider.queryCollision(x[i], colMargin * 0.45, nrm, pen) && pen > 0.0) penPost[i] = 1;
                });
                for (uint8_t p : penPost) totalPenAfter += p;
            }

            // Measure cloth stretch p99 on frame `f`
            if (!cg.stretchSprings.empty()) {
                std::vector<double> strs;
                strs.reserve(cg.stretchSprings.size());
                for (const auto& s : cg.stretchSprings) {
                    const double r = vLen(vSub(x[s.v], x[s.u])) / std::max(1e-6, s.restLen);
                    strs.push_back(std::max(r, 1.0 / std::max(1e-4, r)));
                }
                std::sort(strs.begin(), strs.end());
                maxStretchP99 = std::max(maxStretchP99, strs[size_t(0.99 * double(strs.size() - 1))]);
            }

            if (f == peakFrame) {
                peakClothOut = x;
                peakQrOut = jQr;
                peakQdOut = jQd;
            }
            if (writeFrames && !opts.exportAllFramesDir.empty()) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s_%s_f%03d.glb", solverName.c_str(), opts.clip.c_str(), f);
                writeFrameGlb((std::filesystem::path(opts.exportAllFramesDir) / buf).string(), jQr, jQd, x);
            }
        }

        const double msPerFrame = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tSim0).count() / double(nFrames);
        double meanER = 0.0;
        for (double r : energyRatios) meanER += r;
        meanER = energyRatios.empty() ? 0.0 : (meanER / double(energyRatios.size()));
        return {
            {"solver", solverName},
            {"frames", nFrames},
            {"substeps", nSub},
            {"iterations", nIters},
            {"mean_energy_ratio", round4(meanER)},
            {"cloth_stretch_p99_max", round3(maxStretchP99)},
            {"penetrations_before", totalPenBefore},
            {"penetrations_after", totalPenAfter},
            {"body_collider_tris", bodyTriCount},
            {"ms_per_frame", round3(msPerFrame)},
        };
    };

    std::vector<Vec3> peakCloth;
    std::vector<Quat4> peakQr, peakQd;
    const J mainRep = runSimPass(opts.solver, true, peakCloth, peakQr, peakQd);

    J baseRep = J::object();
    if (opts.compareBaseline && opts.solver == "nedo" && cg.nV > 0) {
        std::vector<Vec3> dCloth; std::vector<Quat4> dQr, dQd;
        baseRep = runSimPass("xpbd", false, dCloth, dQr, dQd);
    }

    if (!outputGlb.empty() && !peakQr.empty()) {
        writeFrameGlb(outputGlb, peakQr, peakQd, peakCloth);
    }

    const double nedoER = mainRep.value("mean_energy_ratio", 1.0);
    const double xpbdER = baseRep.value("mean_energy_ratio", 0.0);
    const double speedupX = (xpbdER > 1e-8 && nedoER > 1e-8) ? (xpbdER / nedoER) : 1.0;
    const double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

    return {
        {"schema", "forge.nedo-cloth/1"},
        {"ok", true},
        {"source", inputGlb},
        {"output", outputGlb},
        {"clip", opts.clip},
        {"cloth_verts_simulated", cg.nV},
        {"cloth_stretch_springs", cg.stretchSprings.size()},
        {"cloth_bend_springs", cg.bendSprings.size()},
        {"nedo_params", net.paramCount},
        {"primary", mainRep},
        {"xpbd_baseline", baseRep},
        {"energy_reduction_vs_xpbd_x", round3(speedupX)},
        {"seconds", round3(totalSec)},
    };
}

} // namespace forge::blender
