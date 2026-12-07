// Forge Stage 3 — Native C++20/Metal/CUDA Runtime for Kiln Spatially Addressable Mesh VAE v4
// (`44.4M` params = `85 MiB` fp16) & Proxy-Geometry Asynchronous Flow DiT v5 (`216.3M` params = `413 MiB` fp16).
// Written once over Forge's shared GPU layer (`Device.hpp`); runs identically on macOS Metal and Windows CUDA
// with zero Python at runtime.
#include "forge/ai/Engine.hpp"
#include "Device.hpp"
#include "forge/Parallel.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace forge::ai {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kEps = 1e-6f;

struct SafeReader {
    nlohmann::json header;
    std::ifstream file;
    uint64_t dataStart{};
    std::string path;

    explicit SafeReader(const std::string& p) : path(p) {
        file.open(p, std::ios::binary);
        if (!file) throw std::runtime_error("Stage3Kiln: cannot open " + p);
        uint64_t n = 0;
        file.read(reinterpret_cast<char*>(&n), 8);
        if (!file || n == 0 || n > (64u << 20))
            throw std::runtime_error("Stage3Kiln: invalid safetensors header in " + p);
        std::string h(size_t(n), '\0');
        file.read(h.data(), std::streamsize(n));
        header = nlohmann::json::parse(h);
        dataStart = 8 + n;
    }

    bool has(const std::string& name) const { return header.contains(name); }

    std::vector<int64_t> shape(const std::string& name) const {
        return header.at(name).at("shape").get<std::vector<int64_t>>();
    }

    std::vector<float> readFloat(const std::string& name) {
        const auto& t = header.at(name);
        const std::string dt = t.at("dtype").get<std::string>();
        const auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
        const size_t bytes = size_t(off[1] - off[0]);
        std::vector<char> raw(bytes);
        file.seekg(std::streamoff(dataStart + off[0]));
        file.read(raw.data(), std::streamsize(bytes));
        if (!file) throw std::runtime_error("Stage3Kiln: short read on " + name);
        if (dt == "F32") {
            std::vector<float> out(bytes / 4);
            std::memcpy(out.data(), raw.data(), bytes);
            return out;
        }
        if (dt == "F16") {
            std::vector<float> out(bytes / 2);
            const auto* src = reinterpret_cast<const half_t*>(raw.data());
            for (size_t i = 0; i < out.size(); ++i) out[i] = halfToFloat(src[i]);
            return out;
        }
        if (dt == "BF16") {
            std::vector<float> out(bytes / 2);
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < out.size(); ++i) {
                const uint32_t bits = uint32_t(src[i]) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
            return out;
        }
        throw std::runtime_error("Stage3Kiln: unsupported dtype " + dt + " for " + name);
    }

    std::vector<half_t> readHalf(const std::string& name) {
        const auto& t = header.at(name);
        const std::string dt = t.at("dtype").get<std::string>();
        if (dt == "F16") {
            const auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
            const size_t bytes = size_t(off[1] - off[0]);
            std::vector<half_t> out(bytes / 2);
            file.seekg(std::streamoff(dataStart + off[0]));
            file.read(reinterpret_cast<char*>(out.data()), std::streamsize(bytes));
            if (!file) throw std::runtime_error("Stage3Kiln: short read on " + name);
            return out;
        }
        const auto f = readFloat(name);
        std::vector<half_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = floatToHalf(f[i]);
        return out;
    }
};

// `fourier_3d(xyz, 6)` -> [N, 39]: [x, y, z, sin(pi*xyz), cos(pi*xyz), ..., sin(32*pi*xyz), cos(32*pi*xyz)]
void writeFourier3D(const float* xyz, float* dst39) {
    dst39[0] = xyz[0];
    dst39[1] = xyz[1];
    dst39[2] = xyz[2];
    int off = 3;
    for (int k = 0; k < 6; ++k) {
        const float f = float((1 << k) * kPi);
        for (int c = 0; c < 3; ++c) dst39[off++] = std::sin(f * xyz[c]);
        for (int c = 0; c < 3; ++c) dst39[off++] = std::cos(f * xyz[c]);
    }
}

inline uint64_t edgeKey64(int32_t u, int32_t v) {
    return (uint64_t(uint32_t(u)) << 32) | uint64_t(uint32_t(v));
}

inline uint64_t undirEdgeKey64(int32_t u, int32_t v) {
    if (u > v) std::swap(u, v);
    return edgeKey64(u, v);
}

// -----------------------------------------------------------------------------------------------------------------
// Deterministic Kiln Sec. B.2 Anchoring & Vertex Matching Helpers
// -----------------------------------------------------------------------------------------------------------------

// Standard 3D Sobol direction numbers (Joe & Kuo 2008: dim 0 = van der Corput, dim 1 = m=[1,3], dim 2 = m=[1,3,1])
void buildSobolDirs3D(uint32_t dirs[3][32]) {
    // Dim 0: v_k = 1 << (31 - k)
    for (int k = 0; k < 32; ++k) dirs[0][k] = 1u << (31 - k);
    // Dim 1: primitive poly x + 1 (s=1, a=0, m1=1)
    uint32_t m1[32]{};
    m1[0] = 1;
    for (int k = 1; k < 32; ++k) m1[k] = m1[k - 1] ^ (m1[k - 1] << 1);
    for (int k = 0; k < 32; ++k) dirs[1][k] = m1[k] << (31 - k);
    // Dim 2: primitive poly x^2 + x + 1 (s=2, a=1, m=[1, 3])
    uint32_t m2[32]{};
    m2[0] = 1;
    m2[1] = 3;
    for (int k = 2; k < 32; ++k) m2[k] = (2u * m2[k - 1]) ^ (4u * m2[k - 2]) ^ m2[k - 2];
    for (int k = 0; k < 32; ++k) dirs[2][k] = m2[k] << (31 - k);
}

} // namespace

std::vector<int32_t> stage3VoxelizePoints64(const std::vector<float>& ptsNorm, int P) {
    std::set<std::array<int32_t, 3>> uniq;
    for (int i = 0; i < P; ++i) {
        const float x = ptsNorm[size_t(i) * 3 + 0];
        const float y = ptsNorm[size_t(i) * 3 + 1];
        const float z = ptsNorm[size_t(i) * 3 + 2];
        const int32_t vx = std::clamp(int32_t(std::floor((x + 1.0f) * 32.0f)), 0, 63);
        const int32_t vy = std::clamp(int32_t(std::floor((y + 1.0f) * 32.0f)), 0, 63);
        const int32_t vz = std::clamp(int32_t(std::floor((z + 1.0f) * 32.0f)), 0, 63);
        uniq.insert({vx, vy, vz});
    }
    std::vector<int32_t> out;
    out.reserve(uniq.size() * 3);
    for (const auto& v : uniq) {
        out.push_back(v[0]);
        out.push_back(v[1]);
        out.push_back(v[2]);
    }
    return out;
}

std::vector<float> stage3SampleVoxelSobolAnchors(const std::vector<int32_t>& occVox64, int L, uint64_t seed) {
    const int M = int(occVox64.size() / 3);
    if (M <= 0 || L <= 0) throw std::invalid_argument("stage3SampleVoxelSobolAnchors: empty voxel grid or L <= 0");
    std::vector<int> counts(size_t(M), L / M);
    const int rem = L % M;
    std::mt19937_64 rng(seed);
    if (rem > 0) {
        std::vector<int> perm(static_cast<size_t>(M));
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < rem; ++i) counts[size_t(perm[size_t(i)])] += 1;
    }

    uint32_t dirs[3][32]{};
    buildSobolDirs3D(dirs);
    const uint32_t scramble[3] = {uint32_t(rng()), uint32_t(rng()), uint32_t(rng())};
    uint32_t cur[3] = {scramble[0], scramble[1], scramble[2]};

    std::vector<float> anchors(size_t(L) * 3);
    int idx = 0;
    for (int m = 0; m < M; ++m) {
        const float vx = float(occVox64[size_t(m) * 3 + 0]);
        const float vy = float(occVox64[size_t(m) * 3 + 1]);
        const float vz = float(occVox64[size_t(m) * 3 + 2]);
        for (int k = 0; k < counts[size_t(m)]; ++k) {
            if (idx > 0) {
                // Gray-code Sobol step (trailing zeros of idx)
                int tz = 0;
                uint32_t v = uint32_t(idx);
                while ((v & 1u) == 0u) { v >>= 1; ++tz; }
                for (int c = 0; c < 3; ++c) cur[c] ^= dirs[c][tz];
            }
            const float ox = float(double(cur[0]) / 4294967296.0);
            const float oy = float(double(cur[1]) / 4294967296.0);
            const float oz = float(double(cur[2]) / 4294967296.0);
            anchors[size_t(idx) * 3 + 0] = ((vx + ox) / 64.0f) * 2.0f - 1.0f;
            anchors[size_t(idx) * 3 + 1] = ((vy + oy) / 64.0f) * 2.0f - 1.0f;
            anchors[size_t(idx) * 3 + 2] = ((vz + oz) / 64.0f) * 2.0f - 1.0f;
            ++idx;
        }
    }
    return anchors;
}

std::vector<int32_t> stage3MatchVerticesToAnchors(const std::vector<float>& verts, int N,
                                                  const std::vector<float>& anchors, int L,
                                                  int Kc, int rounds) {
    if (L < N) throw std::invalid_argument("stage3MatchVerticesToAnchors: L must be >= N");
    const int kEff = std::min(Kc, L);
    std::vector<std::vector<std::pair<float, int32_t>>> cands(static_cast<size_t>(N));
    forge::parallelFor(size_t(N), [&](size_t vi) {
        const float vx = verts[vi * 3 + 0], vy = verts[vi * 3 + 1], vz = verts[vi * 3 + 2];
        std::vector<std::pair<float, int32_t>> dists(static_cast<size_t>(L));
        for (int a = 0; a < L; ++a) {
            const float dx = vx - anchors[size_t(a) * 3 + 0];
            const float dy = vy - anchors[size_t(a) * 3 + 1];
            const float dz = vz - anchors[size_t(a) * 3 + 2];
            dists[size_t(a)] = {dx * dx + dy * dy + dz * dz, int32_t(a)};
        }
        std::nth_element(dists.begin(), dists.begin() + kEff, dists.end());
        dists.resize(size_t(kEff));
        std::sort(dists.begin(), dists.end());
        cands[vi] = std::move(dists);
    });

    std::vector<int32_t> vToA(size_t(N), -1);
    std::vector<uint8_t> claimed(size_t(L), 0);
    std::vector<int> cursor(size_t(N), 0);

    for (int r = 0; r < rounds; ++r) {
        bool anyUnmatched = false;
        std::vector<int32_t> bestV(size_t(L), -1);
        std::vector<float> bestD(size_t(L), std::numeric_limits<float>::infinity());
        std::vector<int32_t> proposers;
        for (int vi = 0; vi < N; ++vi) {
            if (vToA[size_t(vi)] >= 0 || cursor[size_t(vi)] >= kEff) continue;
            anyUnmatched = true;
            while (cursor[size_t(vi)] < kEff && claimed[size_t(cands[size_t(vi)][size_t(cursor[size_t(vi)])].second)]) {
                cursor[size_t(vi)]++;
            }
            if (cursor[size_t(vi)] >= kEff) continue;
            const auto [d2, a] = cands[size_t(vi)][size_t(cursor[size_t(vi)])];
            proposers.push_back(vi);
            if (d2 < bestD[size_t(a)] || (d2 == bestD[size_t(a)] && (bestV[size_t(a)] < 0 || vi < bestV[size_t(a)]))) {
                bestD[size_t(a)] = d2;
                bestV[size_t(a)] = vi;
            }
        }
        if (!anyUnmatched || proposers.empty()) break;
        for (int32_t vi : proposers) {
            const int32_t a = cands[size_t(vi)][size_t(cursor[size_t(vi)])].second;
            if (bestV[size_t(a)] == vi) {
                vToA[size_t(vi)] = a;
                claimed[size_t(a)] = 1;
            } else {
                cursor[size_t(vi)]++;
            }
        }
    }

    // Guaranteed injective fallback for any stragglers
    for (int vi = 0; vi < N; ++vi) {
        if (vToA[size_t(vi)] >= 0) continue;
        const float vx = verts[size_t(vi) * 3 + 0], vy = verts[size_t(vi) * 3 + 1], vz = verts[size_t(vi) * 3 + 2];
        int32_t bestA = -1;
        float bestD = std::numeric_limits<float>::infinity();
        for (int a = 0; a < L; ++a) {
            if (claimed[size_t(a)]) continue;
            const float dx = vx - anchors[size_t(a) * 3 + 0];
            const float dy = vy - anchors[size_t(a) * 3 + 1];
            const float dz = vz - anchors[size_t(a) * 3 + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestD) { bestD = d2; bestA = a; }
        }
        vToA[size_t(vi)] = bestA;
        claimed[size_t(bestA)] = 1;
    }
    return vToA;
}

// =================================================================================================================
// PART 1: ForgeStage3VAE (`Forge-S3-VAE v4`, 44.4M params = 85 MiB fp16)
// =================================================================================================================

namespace {

struct VaeGraphBlockW {
    DArr<float> normW;
    DArr<half_t> msgW0, msgW2;
    DArr<float> ffnNormW;
    DArr<half_t> ffnW0, ffnW2;
};

struct VaeTransBlockW {
    DArr<float> n1W, qNormW, kNormW, n2W;
    DArr<half_t> qW, kW, vW, outW;
    DArr<half_t> w12W, w3W;
    int hid{0};
};

void uploadSplitQKV(Device& d, SafeReader& sf, const std::string& name, int dim,
                    DArr<half_t>& qW, DArr<half_t>& kW, DArr<half_t>& vW) {
    const auto all = sf.readHalf(name);
    const size_t chunk = size_t(dim) * size_t(dim);
    if (all.size() != chunk * 3) throw std::runtime_error("Stage3Kiln: unexpected qkv size for " + name);
    qW.bind(d), qW.upload({all.begin(), all.begin() + std::ptrdiff_t(chunk)});
    kW.bind(d), kW.upload({all.begin() + std::ptrdiff_t(chunk), all.begin() + std::ptrdiff_t(chunk * 2)});
    vW.bind(d), vW.upload({all.begin() + std::ptrdiff_t(chunk * 2), all.end()});
}

void loadVaeTransBlock(Device& d, SafeReader& sf, const std::string& pfx, int dim, VaeTransBlockW& b) {
    b.n1W.bind(d), b.n1W.upload(sf.readFloat(pfx + ".n1.weight"));
    b.qNormW.bind(d), b.qNormW.upload(sf.readFloat(pfx + ".q_norm.weight"));
    b.kNormW.bind(d), b.kNormW.upload(sf.readFloat(pfx + ".k_norm.weight"));
    b.n2W.bind(d), b.n2W.upload(sf.readFloat(pfx + ".n2.weight"));
    uploadSplitQKV(d, sf, pfx + ".qkv.weight", dim, b.qW, b.kW, b.vW);
    b.outW.bind(d), b.outW.upload(sf.readHalf(pfx + ".out.weight"));
    const auto s3 = sf.shape(pfx + ".w3.weight");
    b.hid = int(s3[1]);
    b.w12W.bind(d), b.w12W.upload(sf.readHalf(pfx + ".w12.weight"));
    b.w3W.bind(d), b.w3W.upload(sf.readHalf(pfx + ".w3.weight"));
}

// Manifold half-edge cycle extractor matching `stage3_topology_eval.py::extract_faces_from_halfedge_successors`
std::vector<uint32_t> extractFacesFromNextMap(
    const std::vector<float>& V,
    const std::vector<std::pair<int32_t, int32_t>>& predEdges,
    const std::unordered_map<uint64_t, int32_t>& nextMap,
    bool allowPlanarLoopClose,
    int& quadCountOut) {
    quadCountOut = 0;
    std::unordered_set<uint64_t> usedHe;
    std::set<std::array<int32_t, 3>> seenTris;
    std::vector<uint32_t> tris;

    std::vector<std::pair<int32_t, int32_t>> allHe;
    allHe.reserve(predEdges.size() * 2);
    for (const auto& [u, v] : predEdges) {
        allHe.emplace_back(u, v);
        allHe.emplace_back(v, u);
    }

    auto tryEmitTri = [&](int32_t a, int32_t b, int32_t c) -> bool {
        if (a == b || b == c || c == a) return false;
        std::array<int32_t, 3> key{a, b, c};
        std::sort(key.begin(), key.end());
        if (seenTris.count(key)) return false;
        if (usedHe.count(edgeKey64(a, b)) || usedHe.count(edgeKey64(b, c)) || usedHe.count(edgeKey64(c, a))) return false;
        usedHe.insert(edgeKey64(a, b));
        usedHe.insert(edgeKey64(b, c));
        usedHe.insert(edgeKey64(c, a));
        seenTris.insert(key);
        tris.push_back(uint32_t(a));
        tris.push_back(uint32_t(b));
        tris.push_back(uint32_t(c));
        return true;
    };

    auto diagBend = [&](int32_t p0, int32_t p1, int32_t p2, int32_t p3) -> double {
        auto pt = [&](int32_t idx) {
            return std::array<double, 3>{V[size_t(idx) * 3 + 0], V[size_t(idx) * 3 + 1], V[size_t(idx) * 3 + 2]};
        };
        auto cross3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
            return std::array<double, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        };
        const auto a = pt(p0), b = pt(p1), c = pt(p2), d = pt(p3);
        const std::array<double, 3> ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const std::array<double, 3> ac{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const std::array<double, 3> ad{d[0] - a[0], d[1] - a[1], d[2] - a[2]};
        const auto n1 = cross3(ab, ac);
        const auto n2 = cross3(ac, ad);
        const double l1 = std::sqrt(n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]);
        const double l2 = std::sqrt(n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2]);
        if (l1 < 1e-12 || l2 < 1e-12) return -2.0;
        return (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) / (l1 * l2);
    };

    // Pass 1: Trace exact 3-cycles and 4-cycles from predicted Sinkhorn successor map
    for (const auto& h0 : allHe) {
        if (usedHe.count(edgeKey64(h0.first, h0.second))) continue;
        std::vector<std::pair<int32_t, int32_t>> cyc{h0};
        auto cur = h0;
        bool ok = false;
        for (int step = 0; step < 4; ++step) {
            const auto it = nextMap.find(edgeKey64(cur.first, cur.second));
            if (it == nextMap.end() || it->second < 0) break;
            const int32_t w = it->second;
            if (w == cur.first || w == cur.second) break;
            const std::pair<int32_t, int32_t> nxt{cur.second, w};
            if (nxt == h0) { ok = true; break; }
            if (usedHe.count(edgeKey64(nxt.first, nxt.second))) break;
            bool inCyc = false;
            for (const auto& p : cyc) if (p == nxt) { inCyc = true; break; }
            if (inCyc) break;
            cyc.push_back(nxt);
            cur = nxt;
        }
        if (!ok) continue;
        if (cyc.size() == 3) {
            tryEmitTri(cyc[0].first, cyc[1].first, cyc[2].first);
        } else if (cyc.size() == 4) {
            const int32_t a = cyc[0].first, b = cyc[1].first, c = cyc[2].first, d = cyc[3].first;
            if (a != b && a != c && a != d && b != c && b != d && c != d) {
                if (diagBend(a, b, c, d) >= diagBend(b, c, d, a)) {
                    if (tryEmitTri(a, b, c)) { tryEmitTri(a, c, d); ++quadCountOut; }
                } else {
                    if (tryEmitTri(b, c, d)) { tryEmitTri(b, d, a); ++quadCountOut; }
                }
            }
        }
    }

    // Pass 2: Planarity-aware residual boundary-loop closure
    if (allowPlanarLoopClose) {
        std::unordered_map<int32_t, std::unordered_set<int32_t>> nbrs;
        for (const auto& [u, v] : predEdges) {
            nbrs[u].insert(v);
            nbrs[v].insert(u);
        }
        for (const auto& [u, v] : allHe) {
            if (usedHe.count(edgeKey64(u, v))) continue;
            const auto itU = nbrs.find(u), itV = nbrs.find(v);
            if (itU == nbrs.end() || itV == nbrs.end()) continue;
            int32_t bestW = -1;
            double bestScore = -1e9;
            for (int32_t w : itU->second) {
                if (w == u || w == v || !itV->second.count(w)) continue;
                if (usedHe.count(edgeKey64(v, w)) || usedHe.count(edgeKey64(w, u))) continue;
                std::array<int32_t, 3> key{u, v, w};
                std::sort(key.begin(), key.end());
                if (seenTris.count(key)) continue;
                const double ux = V[size_t(u) * 3 + 0], uy = V[size_t(u) * 3 + 1], uz = V[size_t(u) * 3 + 2];
                const double vx = V[size_t(v) * 3 + 0] - ux, vy = V[size_t(v) * 3 + 1] - uy, vz = V[size_t(v) * 3 + 2] - uz;
                const double wx = V[size_t(w) * 3 + 0] - ux, wy = V[size_t(w) * 3 + 1] - uy, wz = V[size_t(w) * 3 + 2] - uz;
                const double cx = vy * wz - vz * wy, cy = vz * wx - vx * wz, cz = vx * wy - vy * wx;
                const double area2 = std::sqrt(cx * cx + cy * cy + cz * cz);
                if (area2 < 1e-10) continue;
                double sc = area2;
                auto checkNext = [&](int32_t a, int32_t b, int32_t c) {
                    const auto it = nextMap.find(edgeKey64(a, b));
                    if (it != nextMap.end() && it->second == c) sc += 1.0;
                };
                checkNext(u, v, w);
                checkNext(v, w, u);
                checkNext(w, u, v);
                if (sc > bestScore) { bestScore = sc; bestW = w; }
            }
            if (bestW >= 0) tryEmitTri(u, v, bestW);
        }
    }
    return tris;
}

} // namespace

struct ForgeStage3VAE::Impl {
    Device& dev;
    int dim{512}, heads{8}, hd{64}, zDim{24}, stDim{48}, heDim{128};
    int gnnLayers{3}, encLayers{4}, decLayers{8};

    // Encoder weights
    DArr<half_t> vInW, vInB;
    std::vector<VaeGraphBlockW> gnn;
    std::vector<float> emptyAnchorEmb; // [512]
    DArr<half_t> anchorPeW, anchorPeB;
    std::vector<VaeTransBlockW> enc;
    DArr<float> encNormW;
    DArr<half_t> toMuLogvarW, toMuLogvarB;

    // Decoder weights
    DArr<half_t> decInW, decInB;
    std::vector<VaeTransBlockW> dec;
    DArr<float> decNormW;
    DArr<half_t> occW, occB;
    DArr<half_t> coordW, coordB;
    DArr<half_t> sW, sB, tW, tB;
    float edgeBias{-2.0f};

    // HalfEdgeSuccessorHead weights
    DArr<half_t> heInW0, heInW2, heOutW0, heOutW2;
    std::vector<float> heNullIn, heNullOut; // [128]

    explicit Impl(const std::string& path) : dev(sharedDeviceRef()) {
        SafeReader sf(path);
        const auto sVin = sf.shape("v_in.weight");
        dim = int(sVin[0]);
        heads = 8;
        hd = dim / heads;
        zDim = int(sf.shape("to_mu_logvar.weight")[0]) / 2;
        stDim = int(sf.shape("s_head.weight")[0]);
        heDim = int(sf.shape("he_head.in_mlp.2.weight")[0]);

        gnnLayers = 0;
        while (sf.has("gnn_blocks." + std::to_string(gnnLayers) + ".norm.weight")) ++gnnLayers;
        encLayers = 0;
        while (sf.has("enc_blocks." + std::to_string(encLayers) + ".n1.weight")) ++encLayers;
        decLayers = 0;
        while (sf.has("dec_blocks." + std::to_string(decLayers) + ".n1.weight")) ++decLayers;

        vInW.bind(dev), vInW.upload(sf.readHalf("v_in.weight"));
        vInB.bind(dev), vInB.upload(sf.readHalf("v_in.bias"));
        gnn.resize(size_t(gnnLayers));
        for (int i = 0; i < gnnLayers; ++i) {
            const std::string p = "gnn_blocks." + std::to_string(i);
            auto& g = gnn[size_t(i)];
            g.normW.bind(dev), g.normW.upload(sf.readFloat(p + ".norm.weight"));
            g.msgW0.bind(dev), g.msgW0.upload(sf.readHalf(p + ".msg.0.weight"));
            g.msgW2.bind(dev), g.msgW2.upload(sf.readHalf(p + ".msg.2.weight"));
            g.ffnNormW.bind(dev), g.ffnNormW.upload(sf.readFloat(p + ".ffn_n.weight"));
            g.ffnW0.bind(dev), g.ffnW0.upload(sf.readHalf(p + ".ffn.0.weight"));
            g.ffnW2.bind(dev), g.ffnW2.upload(sf.readHalf(p + ".ffn.2.weight"));
        }
        emptyAnchorEmb = sf.readFloat("empty_anchor_emb");
        anchorPeW.bind(dev), anchorPeW.upload(sf.readHalf("anchor_pe_proj.weight"));
        anchorPeB.bind(dev), anchorPeB.upload(sf.readHalf("anchor_pe_proj.bias"));

        enc.resize(size_t(encLayers));
        for (int i = 0; i < encLayers; ++i) loadVaeTransBlock(dev, sf, "enc_blocks." + std::to_string(i), dim, enc[size_t(i)]);
        encNormW.bind(dev), encNormW.upload(sf.readFloat("enc_norm.weight"));
        toMuLogvarW.bind(dev), toMuLogvarW.upload(sf.readHalf("to_mu_logvar.weight"));
        toMuLogvarB.bind(dev), toMuLogvarB.upload(sf.readHalf("to_mu_logvar.bias"));

        decInW.bind(dev), decInW.upload(sf.readHalf("dec_in.weight"));
        decInB.bind(dev), decInB.upload(sf.readHalf("dec_in.bias"));
        dec.resize(size_t(decLayers));
        for (int i = 0; i < decLayers; ++i) loadVaeTransBlock(dev, sf, "dec_blocks." + std::to_string(i), dim, dec[size_t(i)]);
        decNormW.bind(dev), decNormW.upload(sf.readFloat("dec_norm.weight"));

        occW.bind(dev), occW.upload(sf.readHalf("occ_head.weight"));
        occB.bind(dev), occB.upload(sf.readHalf("occ_head.bias"));
        coordW.bind(dev), coordW.upload(sf.readHalf("coord_head.weight"));
        coordB.bind(dev), coordB.upload(sf.readHalf("coord_head.bias"));
        sW.bind(dev), sW.upload(sf.readHalf("s_head.weight"));
        sB.bind(dev), sB.upload(sf.readHalf("s_head.bias"));
        tW.bind(dev), tW.upload(sf.readHalf("t_head.weight"));
        tB.bind(dev), tB.upload(sf.readHalf("t_head.bias"));
        edgeBias = sf.readFloat("edge_bias")[0];

        heInW0.bind(dev), heInW0.upload(sf.readHalf("he_head.in_mlp.0.weight"));
        heInW2.bind(dev), heInW2.upload(sf.readHalf("he_head.in_mlp.2.weight"));
        heOutW0.bind(dev), heOutW0.upload(sf.readHalf("he_head.out_mlp.0.weight"));
        heOutW2.bind(dev), heOutW2.upload(sf.readHalf("he_head.out_mlp.2.weight"));
        heNullIn = sf.readFloat("he_head.null_in");
        heNullOut = sf.readFloat("he_head.null_out");
    }

    void runTransBlocks(DArr<float>& xF, const std::vector<VaeTransBlockW>& blocks, int L) {
        const size_t nLD = size_t(L) * size_t(dim);
        int maxHid = dim * 3;
        for (const auto& b : blocks) maxHid = std::max(maxHid, b.hid);
        DArr<half_t> xH(dev, nLD), qBuf(dev, nLD), kBuf(dev, nLD), vBuf(dev, nLD);
        DArr<half_t> qH(dev, nLD), kH(dev, nLD), vH(dev, nLD), aH(dev, nLD), aM(dev, nLD), outBuf(dev, nLD);
        DArr<half_t> ffn12(dev, size_t(L) * size_t(maxHid) * 2), ffnAct(dev, size_t(L) * size_t(maxHid));

        for (const auto& b : blocks) {
            dev.toH(xF, xH, nLD);
            dev.rmsNorm(xH, b.n1W, L, dim, kEps);
            dev.linear(xH, b.qW, HV{}, qBuf, L, dim, dim);
            dev.linear(xH, b.kW, HV{}, kBuf, L, dim, dim);
            dev.linear(xH, b.vW, HV{}, vBuf, L, dim, dim);
            dev.splitHeads(qBuf, qH, L, heads, hd);
            dev.splitHeads(kBuf, kH, L, heads, hd);
            dev.splitHeads(vBuf, vH, L, heads, hd);
            dev.rmsNorm(qH, b.qNormW, heads * L, hd, kEps);
            dev.rmsNorm(kH, b.kNormW, heads * L, hd, kEps);
            dev.attention(qH, kH, vH, aH, heads, L, L, hd);
            dev.mergeHeads(aH, aM, L, heads, hd);
            dev.linear(aM, b.outW, HV{}, outBuf, L, dim, dim);
            dev.addToF(xF, outBuf, nLD);

            dev.toH(xF, xH, nLD);
            dev.rmsNorm(xH, b.n2W, L, dim, kEps);
            dev.linear(xH, b.w12W, HV{}, ffn12, L, dim, b.hid * 2);
            dev.swiglu(ffn12, ffnAct, L, b.hid);
            dev.linear(ffnAct, b.w3W, HV{}, outBuf, L, b.hid, dim);
            dev.addToF(xF, outBuf, nLD);
        }
    }
};

ForgeStage3VAE::ForgeStage3VAE(const std::string& safetensorsPath) : impl(std::make_unique<Impl>(safetensorsPath)) {}
ForgeStage3VAE::~ForgeStage3VAE() = default;

std::vector<float> ForgeStage3VAE::encodeGraph(const std::vector<float>& anchors, int L,
                                               const std::vector<float>& verts, int N,
                                               const std::vector<uint32_t>& tris,
                                               const std::vector<int32_t>& vToA) {
    auto& m = *impl;
    Device& dev = m.dev;
    const int D = m.dim;

    // 1. Compute vertex normals, local vertex planarity, degree, and undirected/directed edge CSR (exact match to `build_gt_halfedge_structure`)
    const size_t nT = tris.size() / 3;
    std::vector<float> faceNrm(nT * 3, 0.0f);
    std::vector<double> vn(size_t(N) * 3, 0.0);
    std::set<std::pair<int32_t, int32_t>> undirSet;
    for (size_t fi = 0; fi < nT; ++fi) {
        const int32_t a = int32_t(tris[fi * 3 + 0]), b = int32_t(tris[fi * 3 + 1]), c = int32_t(tris[fi * 3 + 2]);
        const double ax = verts[size_t(a) * 3 + 0], ay = verts[size_t(a) * 3 + 1], az = verts[size_t(a) * 3 + 2];
        const double e1x = verts[size_t(b) * 3 + 0] - ax, e1y = verts[size_t(b) * 3 + 1] - ay, e1z = verts[size_t(b) * 3 + 2] - az;
        const double e2x = verts[size_t(c) * 3 + 0] - ax, e2y = verts[size_t(c) * 3 + 1] - ay, e2z = verts[size_t(c) * 3 + 2] - az;
        const double cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
        const double len = std::max(std::sqrt(cx * cx + cy * cy + cz * cz), 1e-12);
        faceNrm[fi * 3 + 0] = float(cx / len);
        faceNrm[fi * 3 + 1] = float(cy / len);
        faceNrm[fi * 3 + 2] = float(cz / len);
        for (int32_t vk : {a, b, c}) {
            vn[size_t(vk) * 3 + 0] += cx;
            vn[size_t(vk) * 3 + 1] += cy;
            vn[size_t(vk) * 3 + 2] += cz;
        }
        auto addE = [&](int32_t u, int32_t v) { if (u > v) std::swap(u, v); if (u != v) undirSet.insert({u, v}); };
        addE(a, b); addE(b, c); addE(c, a);
    }
    std::vector<float> vnF(size_t(N) * 3, 0.0f);
    for (int i = 0; i < N; ++i) {
        const double x = vn[size_t(i) * 3 + 0], y = vn[size_t(i) * 3 + 1], z = vn[size_t(i) * 3 + 2];
        const double l = std::max(std::sqrt(x * x + y * y + z * z), 1e-12);
        vnF[size_t(i) * 3 + 0] = float(x / l);
        vnF[size_t(i) * 3 + 1] = float(y / l);
        vnF[size_t(i) * 3 + 2] = float(z / l);
    }
    std::vector<double> dotSum(size_t(N), 0.0), fCnt(size_t(N), 0.0);
    for (size_t fi = 0; fi < nT; ++fi) {
        const float fx = faceNrm[fi * 3 + 0], fy = faceNrm[fi * 3 + 1], fz = faceNrm[fi * 3 + 2];
        for (int k = 0; k < 3; ++k) {
            const size_t vk = tris[fi * 3 + size_t(k)];
            dotSum[vk] += double(fx * vnF[vk * 3 + 0] + fy * vnF[vk * 3 + 1] + fz * vnF[vk * 3 + 2]);
            fCnt[vk] += 1.0;
        }
    }
    std::vector<float> vPlanar(size_t(N), 0.0f);
    for (int i = 0; i < N; ++i) vPlanar[size_t(i)] = float(dotSum[size_t(i)] / std::max(fCnt[size_t(i)], 1.0));

    // Directed edges + CSR grouping by `src`
    const int E = int(undirSet.size() * 2);
    std::vector<int32_t> edgeSrc, edgeDst;
    edgeSrc.reserve(size_t(E));
    edgeDst.reserve(size_t(E));
    std::vector<int32_t> degCnt(size_t(N), 0);
    for (const auto& [u, v] : undirSet) {
        edgeSrc.push_back(u); edgeDst.push_back(v); degCnt[size_t(u)]++;
        edgeSrc.push_back(v); edgeDst.push_back(u); degCnt[size_t(v)]++;
    }
    std::vector<int32_t> csrOff(size_t(N) + 1, 0);
    for (int i = 0; i < N; ++i) csrOff[size_t(i) + 1] = csrOff[size_t(i)] + degCnt[size_t(i)];
    std::vector<int32_t> csrIdx(size_t(E), 0), csrCur = csrOff;
    for (int e = 0; e < E; ++e) {
        const int32_t u = edgeSrc[size_t(e)];
        csrIdx[size_t(csrCur[size_t(u)]++)] = e;
    }

    // 2. Pack vertex input [N, 47] = [fourier_3d(V, 6) 39, V - anchors[vToA] 3, clip(deg/12, 0, 4) 1, vn 3, planarity 1]
    std::vector<half_t> vInHost(size_t(N) * 47);
    for (int i = 0; i < N; ++i) {
        float row[47]{};
        writeFourier3D(&verts[size_t(i) * 3], row);
        const int32_t a = vToA[size_t(i)];
        row[39] = verts[size_t(i) * 3 + 0] - anchors[size_t(a) * 3 + 0];
        row[40] = verts[size_t(i) * 3 + 1] - anchors[size_t(a) * 3 + 1];
        row[41] = verts[size_t(i) * 3 + 2] - anchors[size_t(a) * 3 + 2];
        row[42] = std::clamp(float(degCnt[size_t(i)]) / 12.0f, 0.0f, 4.0f);
        row[43] = vnF[size_t(i) * 3 + 0];
        row[44] = vnF[size_t(i) * 3 + 1];
        row[45] = vnF[size_t(i) * 3 + 2];
        row[46] = vPlanar[size_t(i)];
        for (int c = 0; c < 47; ++c) vInHost[size_t(i) * 47 + size_t(c)] = floatToHalf(row[c]);
    }

    DArr<half_t> vInD(dev, vInHost.size()), hvH(dev, size_t(N) * size_t(D));
    DArr<float> hvF(dev, size_t(N) * size_t(D)), xyzD(dev, size_t(N) * 3);
    vInD.upload(vInHost);
    xyzD.upload(verts);
    dev.linear(vInD, m.vInW, m.vInB, hvH, N, 47, D);
    dev.toF(hvH, hvF, size_t(N) * size_t(D), 1.0f);

    // 3. Run 3x GraphEdgeBlock on GPU (zero-race CSR mean-pool!)
    if (E > 0 && !m.gnn.empty()) {
        DArr<int32_t> srcD(dev, size_t(E)), dstD(dev, size_t(E)), offD(dev, size_t(N) + 1), idxD(dev, size_t(E));
        srcD.upload(edgeSrc); dstD.upload(edgeDst); offD.upload(csrOff); idxD.upload(csrIdx);
        DArr<half_t> eFeat(dev, size_t(E) * size_t(2 * D + 4)), eMsg0(dev, size_t(E) * size_t(D)), eMsg2(dev, size_t(E) * size_t(D));
        DArr<half_t> ffn0(dev, size_t(N) * size_t(D) * 2), ffn2(dev, size_t(N) * size_t(D));
        for (const auto& gb : m.gnn) {
            dev.toH(hvF, hvH, size_t(N) * size_t(D));
            dev.rmsNorm(hvH, gb.normW, N, D, kEps);
            dev.graphEdgeGather(hvH, xyzD, srcD, dstD, eFeat, E, D, true);
            dev.linear(eFeat, gb.msgW0, HV{}, eMsg0, E, 2 * D + 4, D);
            dev.silu(eMsg0, size_t(E) * size_t(D));
            dev.linear(eMsg0, gb.msgW2, HV{}, eMsg2, E, D, D);
            dev.graphEdgeMeanPool(eMsg2, offD, idxD, hvF, N, D);

            dev.toH(hvF, hvH, size_t(N) * size_t(D));
            dev.rmsNorm(hvH, gb.ffnNormW, N, D, kEps);
            dev.linear(hvH, gb.ffnW0, HV{}, ffn0, N, D, D * 2);
            dev.silu(ffn0, size_t(N) * size_t(D) * 2);
            dev.linear(ffn0, gb.ffnW2, HV{}, ffn2, N, D * 2, D);
            dev.addToF(hvF, ffn2, size_t(N) * size_t(D));
        }
    }

    // 4. Scatter `hv` into `h_a[vToA]` over `empty_anchor_emb`, add `anchor_pe_proj(fourier_3d(anchors, 6))`
    const std::vector<float> hvCpu = hvF.download(size_t(N) * size_t(D));
    std::vector<float> haCpu(size_t(L) * size_t(D));
    for (int a = 0; a < L; ++a) std::memcpy(&haCpu[size_t(a) * size_t(D)], m.emptyAnchorEmb.data(), size_t(D) * sizeof(float));
    for (int i = 0; i < N; ++i) {
        const int32_t a = vToA[size_t(i)];
        std::memcpy(&haCpu[size_t(a) * size_t(D)], &hvCpu[size_t(i) * size_t(D)], size_t(D) * sizeof(float));
    }

    std::vector<half_t> ancPeHost(size_t(L) * 39);
    for (int a = 0; a < L; ++a) {
        float row[39]{};
        writeFourier3D(&anchors[size_t(a) * 3], row);
        for (int c = 0; c < 39; ++c) ancPeHost[size_t(a) * 39 + size_t(c)] = floatToHalf(row[c]);
    }
    DArr<float> haF(dev, size_t(L) * size_t(D));
    DArr<half_t> ancPeD(dev, ancPeHost.size()), ancProjH(dev, size_t(L) * size_t(D));
    haF.upload(haCpu);
    ancPeD.upload(ancPeHost);
    dev.linear(ancPeD, m.anchorPeW, m.anchorPeB, ancProjH, L, 39, D);
    dev.addToF(haF, ancProjH, size_t(L) * size_t(D));

    // 5. Run 4x Encoder TransformerBlock + enc_norm + to_mu_logvar -> return first 24 dims (mu)
    m.runTransBlocks(haF, m.enc, L);
    DArr<half_t> encOutH(dev, size_t(L) * size_t(D)), muLvH(dev, size_t(L) * size_t(m.zDim * 2));
    dev.toH(haF, encOutH, size_t(L) * size_t(D));
    dev.rmsNorm(encOutH, m.encNormW, L, D, kEps);
    dev.linear(encOutH, m.toMuLogvarW, m.toMuLogvarB, muLvH, L, D, m.zDim * 2);

    const std::vector<half_t> muLvCpu = muLvH.download(size_t(L) * size_t(m.zDim * 2));
    std::vector<float> mu(size_t(L) * size_t(m.zDim));
    for (int a = 0; a < L; ++a) {
        for (int c = 0; c < m.zDim; ++c) {
            mu[size_t(a) * size_t(m.zDim) + size_t(c)] = halfToFloat(muLvCpu[size_t(a) * size_t(m.zDim * 2) + size_t(c)]);
        }
    }
    return mu;
}

Stage3KilnMesh ForgeStage3VAE::decode(const std::vector<float>& z, const std::vector<float>& anchors, int L,
                                      const std::vector<float>& proxyPts, const std::vector<float>& proxyNrm,
                                      const Stage3KilnDecodeOptions& opts) {
    auto& m = *impl;
    Device& dev = m.dev;
    const int D = m.dim;
    const int inDim = m.zDim + 39;

    // 1. Pack [z (24), fourier_3d(anchors, 6) (39)] -> dec_in -> 8x Decoder TransformerBlock -> dec_norm
    std::vector<half_t> decInHost(size_t(L) * size_t(inDim));
    for (int a = 0; a < L; ++a) {
        for (int c = 0; c < m.zDim; ++c) decInHost[size_t(a) * size_t(inDim) + size_t(c)] = floatToHalf(z[size_t(a) * size_t(m.zDim) + size_t(c)]);
        float pe[39]{};
        writeFourier3D(&anchors[size_t(a) * 3], pe);
        for (int c = 0; c < 39; ++c) decInHost[size_t(a) * size_t(inDim) + size_t(m.zDim + c)] = floatToHalf(pe[c]);
    }
    DArr<half_t> decInD(dev, decInHost.size()), hH(dev, size_t(L) * size_t(D));
    DArr<float> hF(dev, size_t(L) * size_t(D));
    decInD.upload(decInHost);
    dev.linear(decInD, m.decInW, m.decInB, hH, L, inDim, D);
    dev.toF(hH, hF, size_t(L) * size_t(D), 1.0f);
    m.runTransBlocks(hF, m.dec, L);
    dev.toH(hF, hH, size_t(L) * size_t(D));
    dev.rmsNorm(hH, m.decNormW, L, D, kEps);

    // 2. Parallel Heads: occ_head, coord_head (all L for parity + active selection), s_head, t_head
    DArr<half_t> occH(dev, size_t(L)), coordH(dev, size_t(L) * 1536);
    DArr<half_t> sH(dev, size_t(L) * size_t(m.stDim)), tH(dev, size_t(L) * size_t(m.stDim));
    dev.linear(hH, m.occW, m.occB, occH, L, D, 1);
    dev.linear(hH, m.coordW, m.coordB, coordH, L, D, 1536);
    dev.linear(hH, m.sW, m.sB, sH, L, D, m.stDim);
    dev.linear(hH, m.tW, m.tB, tH, L, D, m.stDim);

    const auto occRaw = occH.download(size_t(L));
    const auto coordRaw = coordH.download(size_t(L) * 1536);
    const auto sRaw = sH.download(size_t(L) * size_t(m.stDim));
    const auto tRaw = tH.download(size_t(L) * size_t(m.stDim));

    Stage3KilnMesh out;
    out.occLogits.resize(size_t(L));
    out.allCoords.resize(size_t(L) * 3);

    // 512-bin continuous expectation centers spanning [-1 + 1/512, 1 - 1/512]
    std::array<float, 512> bins{};
    for (int k = 0; k < 512; ++k) bins[size_t(k)] = (-1.0f + 1.0f / 512.0f) + (2.0f - 2.0f / 512.0f) * (float(k) / 511.0f);

    std::vector<float> occProb(static_cast<size_t>(L));
    forge::parallelFor(size_t(L), [&](size_t a) {
        const float ol = halfToFloat(occRaw[a]);
        out.occLogits[a] = ol;
        occProb[a] = 1.0f / (1.0f + std::exp(-ol));
        for (int ax = 0; ax < 3; ++ax) {
            const size_t base = a * 1536 + size_t(ax) * 512;
            float maxL = -1e30f;
            float vals[512];
            for (int k = 0; k < 512; ++k) {
                vals[k] = halfToFloat(coordRaw[base + size_t(k)]);
                if (vals[k] > maxL) maxL = vals[k];
            }
            double sumE = 0.0, sumB = 0.0;
            for (int k = 0; k < 512; ++k) {
                const double e = std::exp(double(vals[k] - maxL));
                sumE += e;
                sumB += e * double(bins[size_t(k)]);
            }
            out.allCoords[a * 3 + size_t(ax)] = float(sumB / std::max(sumE, 1e-12));
        }
    });

    // Select active anchors
    std::vector<int32_t> activeIdx;
    for (int a = 0; a < L; ++a) if (occProb[size_t(a)] > opts.occThresh) activeIdx.push_back(a);
    if (int(activeIdx.size()) < 24) {
        const int k = std::min(L, std::max(64, opts.targetBudget > 0 ? opts.targetBudget : 256));
        std::vector<int32_t> ord(static_cast<size_t>(L));
        std::iota(ord.begin(), ord.end(), 0);
        std::nth_element(ord.begin(), ord.begin() + k, ord.end(), [&](int32_t a, int32_t b) { return occProb[size_t(a)] > occProb[size_t(b)]; });
        ord.resize(size_t(k));
        std::sort(ord.begin(), ord.end());
        activeIdx = std::move(ord);
    } else if (int(activeIdx.size()) > opts.maxVerts) {
        std::nth_element(activeIdx.begin(), activeIdx.begin() + opts.maxVerts, activeIdx.end(),
                         [&](int32_t a, int32_t b) { return occProb[size_t(a)] > occProb[size_t(b)]; });
        activeIdx.resize(size_t(opts.maxVerts));
        std::sort(activeIdx.begin(), activeIdx.end());
    }

    const int M = int(activeIdx.size());
    out.activeAnchors = activeIdx;
    out.verts.resize(size_t(M) * 3);
    std::vector<float> sSub(size_t(M) * size_t(m.stDim)), tSub(size_t(M) * size_t(m.stDim));
    for (int i = 0; i < M; ++i) {
        const size_t a = size_t(activeIdx[size_t(i)]);
        for (int c = 0; c < 3; ++c) out.verts[size_t(i) * 3 + size_t(c)] = out.allCoords[a * 3 + size_t(c)];
        for (int c = 0; c < m.stDim; ++c) {
            sSub[size_t(i) * size_t(m.stDim) + size_t(c)] = halfToFloat(sRaw[a * size_t(m.stDim) + size_t(c)]);
            tSub[size_t(i) * size_t(m.stDim) + size_t(c)] = halfToFloat(tRaw[a * size_t(m.stDim) + size_t(c)]);
        }
    }

    // 3. Pairwise spacetime edge logits `(||t_i - t_j||^2 - ||s_i - s_j||^2) + edge_bias > edgeThresh`
    std::vector<std::vector<std::tuple<float, int32_t, int32_t>>> rowEdges(static_cast<size_t>(M));
    forge::parallelFor(size_t(M), [&](size_t i) {
        const float* si = &sSub[i * size_t(m.stDim)];
        const float* ti = &tSub[i * size_t(m.stDim)];
        for (int j = int(i) + 1; j < M; ++j) {
            const float* sj = &sSub[size_t(j) * size_t(m.stDim)];
            const float* tj = &tSub[size_t(j) * size_t(m.stDim)];
            float ds = 0.0f, dt = 0.0f;
            for (int c = 0; c < m.stDim; ++c) {
                const float a = si[c] - sj[c], b = ti[c] - tj[c];
                ds += a * a;
                dt += b * b;
            }
            const float logit = (dt - ds) + m.edgeBias;
            if (logit > opts.edgeThresh) rowEdges[i].emplace_back(logit, int32_t(i), int32_t(j));
        }
    });
    std::vector<std::tuple<float, int32_t, int32_t>> candEdges;
    for (auto& re : rowEdges) candEdges.insert(candEdges.end(), re.begin(), re.end());

    // 4. Optional zero-leakage smooth-proxy air-bridge filter (3 interior samples alpha=0.25, 0.50, 0.75)
    const int P = int(proxyPts.size() / 3);
    if (P > 0 && opts.airTol < 5.0f && !candEdges.empty()) {
        const float tol2 = opts.airTol * opts.airTol;
        std::vector<uint8_t> keep(candEdges.size(), 1);
        forge::parallelFor(candEdges.size(), [&](size_t ei) {
            const int32_t u = std::get<1>(candEdges[ei]), v = std::get<2>(candEdges[ei]);
            const float ux = out.verts[size_t(u) * 3 + 0], uy = out.verts[size_t(u) * 3 + 1], uz = out.verts[size_t(u) * 3 + 2];
            const float vx = out.verts[size_t(v) * 3 + 0], vy = out.verts[size_t(v) * 3 + 1], vz = out.verts[size_t(v) * 3 + 2];
            static constexpr float kAlphas[3] = {0.25f, 0.50f, 0.75f};
            for (float al : kAlphas) {
                const float mx = (1.0f - al) * ux + al * vx;
                const float my = (1.0f - al) * uy + al * vy;
                const float mz = (1.0f - al) * uz + al * vz;
                float best2 = 1e30f;
                for (int p = 0; p < P; ++p) {
                    const float dx = mx - proxyPts[size_t(p) * 3 + 0];
                    const float dy = my - proxyPts[size_t(p) * 3 + 1];
                    const float dz = mz - proxyPts[size_t(p) * 3 + 2];
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best2) { best2 = d2; if (best2 <= tol2) break; }
                }
                if (best2 > tol2) { keep[ei] = 0; return; }
            }
        });
        std::vector<std::tuple<float, int32_t, int32_t>> filt;
        filt.reserve(candEdges.size());
        for (size_t i = 0; i < candEdges.size(); ++i) if (keep[i]) filt.push_back(candEdges[i]);
        candEdges.swap(filt);
    }

    // 5. Euler-guided edge budget cap
    const size_t maxEdges = size_t(std::max(1.0f, float(M) * opts.maxEdgeRatio));
    if (candEdges.size() > maxEdges) {
        std::nth_element(candEdges.begin(), candEdges.begin() + std::ptrdiff_t(maxEdges), candEdges.end(),
                         [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        candEdges.resize(maxEdges);
    }
    std::vector<std::pair<int32_t, int32_t>> predEdges;
    predEdges.reserve(candEdges.size());
    for (const auto& [sc, u, v] : candEdges) predEdges.emplace_back(u, v);
    if (predEdges.empty()) return out;

    // 6. Batched GPU HalfEdgeSuccessorHead + 6-iteration log-Sinkhorn + greedy bijection `next_map`
    std::vector<std::vector<int32_t>> nbrs(static_cast<size_t>(M));
    for (const auto& [u, v] : predEdges) {
        nbrs[size_t(u)].push_back(v);
        nbrs[size_t(v)].push_back(u);
    }
    std::vector<int32_t> heSrc, heDst; // directed edges (u -> v) for all valid vertices (2 <= K <= 64)
    struct VertexSlice { int32_t v; int32_t startE; int32_t K; };
    std::vector<VertexSlice> vSlices;
    for (int v = 0; v < M; ++v) {
        auto& nl = nbrs[size_t(v)];
        std::sort(nl.begin(), nl.end());
        nl.erase(std::unique(nl.begin(), nl.end()), nl.end());
        const int K = int(nl.size());
        if (K < 2 || K > 64) continue;
        vSlices.push_back({v, int32_t(heSrc.size()), K});
        for (int32_t u : nl) {
            heSrc.push_back(u);
            heDst.push_back(v);
        }
    }

    std::unordered_map<uint64_t, int32_t> nextMap;
    const int nHe = int(heSrc.size());
    if (nHe > 0) {
        // Gather active rows of `hH` [M, D] on GPU or CPU
        const auto hDecAll = hH.download(size_t(L) * size_t(D));
        std::vector<half_t> hSubHost(size_t(M) * size_t(D));
        for (int i = 0; i < M; ++i) {
            std::memcpy(&hSubHost[size_t(i) * size_t(D)], &hDecAll[size_t(activeIdx[size_t(i)]) * size_t(D)], size_t(D) * sizeof(half_t));
        }
        DArr<half_t> hSubD(dev, hSubHost.size());
        DArr<float> vSubD(dev, out.verts.size());
        DArr<int32_t> srcD(dev, size_t(nHe)), dstD(dev, size_t(nHe));
        hSubD.upload(hSubHost);
        vSubD.upload(out.verts);
        srcD.upload(heSrc);
        dstD.upload(heDst);

        // e_in: [hu, hv, pv - pu, len] -> heInW0 -> SiLU -> heInW2
        // e_out: [hv, hu, pu - pv, len] -> heOutW0 -> SiLU -> heOutW2 (exact same gather with src/dst swapped!)
        DArr<half_t> gBuf(dev, size_t(nHe) * size_t(2 * D + 4));
        DArr<half_t> midBuf(dev, size_t(nHe) * size_t(m.heDim * 2));
        DArr<half_t> eInD(dev, size_t(nHe) * size_t(m.heDim)), eOutD(dev, size_t(nHe) * size_t(m.heDim));

        dev.graphEdgeGather(hSubD, vSubD, srcD, dstD, gBuf, nHe, D, false);
        dev.linear(gBuf, m.heInW0, HV{}, midBuf, nHe, 2 * D + 4, m.heDim * 2);
        dev.silu(midBuf, size_t(nHe) * size_t(m.heDim * 2));
        dev.linear(midBuf, m.heInW2, HV{}, eInD, nHe, m.heDim * 2, m.heDim);

        dev.graphEdgeGather(hSubD, vSubD, dstD, srcD, gBuf, nHe, D, false);
        dev.linear(gBuf, m.heOutW0, HV{}, midBuf, nHe, 2 * D + 4, m.heDim * 2);
        dev.silu(midBuf, size_t(nHe) * size_t(m.heDim * 2));
        dev.linear(midBuf, m.heOutW2, HV{}, eOutD, nHe, m.heDim * 2, m.heDim);

        const auto eInCpu = eInD.download(size_t(nHe) * size_t(m.heDim));
        const auto eOutCpu = eOutD.download(size_t(nHe) * size_t(m.heDim));
        const float invSqrtHe = 1.0f / std::sqrt(float(m.heDim));

        // Per-vertex 6-iteration log-Sinkhorn + greedy bijection (exact match to `HalfEdgeSuccessorHead::predict_next_map`)
        std::vector<std::vector<std::pair<uint64_t, int32_t>>> perVertNext(vSlices.size());
        forge::parallelFor(vSlices.size(), [&](size_t si) {
            const auto& sl = vSlices[si];
            const int K = sl.K;
            const int S = K + 1;
            const auto& nuniq = nbrs[size_t(sl.v)];
            std::vector<float> eInF(size_t(S) * size_t(m.heDim)), eOutF(size_t(S) * size_t(m.heDim));
            for (int i = 0; i < K; ++i) {
                const size_t eIdx = size_t(sl.startE + i);
                for (int c = 0; c < m.heDim; ++c) {
                    eInF[size_t(i) * size_t(m.heDim) + size_t(c)] = halfToFloat(eInCpu[eIdx * size_t(m.heDim) + size_t(c)]);
                    eOutF[size_t(i) * size_t(m.heDim) + size_t(c)] = halfToFloat(eOutCpu[eIdx * size_t(m.heDim) + size_t(c)]);
                }
            }
            std::memcpy(&eInF[size_t(K) * size_t(m.heDim)], m.heNullIn.data(), size_t(m.heDim) * sizeof(float));
            std::memcpy(&eOutF[size_t(K) * size_t(m.heDim)], m.heNullOut.data(), size_t(m.heDim) * sizeof(float));

            std::vector<float> logP(size_t(S) * size_t(S));
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < S; ++j) {
                    if (i < K && i == j) {
                        logP[size_t(i * S + j)] = -20.0f;
                    } else {
                        float acc = 0.0f;
                        for (int c = 0; c < m.heDim; ++c) acc += eInF[size_t(i) * size_t(m.heDim) + size_t(c)] * eOutF[size_t(j) * size_t(m.heDim) + size_t(c)];
                        logP[size_t(i * S + j)] = acc * invSqrtHe;
                    }
                }
            }
            for (int it = 0; it < 6; ++it) {
                // Row log-softmax
                for (int i = 0; i < S; ++i) {
                    float mx = -1e30f;
                    for (int j = 0; j < S; ++j) mx = std::max(mx, logP[size_t(i * S + j)]);
                    float se = 0.0f;
                    for (int j = 0; j < S; ++j) se += std::exp(logP[size_t(i * S + j)] - mx);
                    const float lse = mx + std::log(std::max(se, 1e-30f));
                    for (int j = 0; j < S; ++j) logP[size_t(i * S + j)] -= lse;
                }
                // Col log-softmax
                for (int j = 0; j < S; ++j) {
                    float mx = -1e30f;
                    for (int i = 0; i < S; ++i) mx = std::max(mx, logP[size_t(i * S + j)]);
                    float se = 0.0f;
                    for (int i = 0; i < S; ++i) se += std::exp(logP[size_t(i * S + j)] - mx);
                    const float lse = mx + std::log(std::max(se, 1e-30f));
                    for (int i = 0; i < S; ++i) logP[size_t(i * S + j)] -= lse;
                }
            }

            std::vector<int> order(static_cast<size_t>(K));
            std::iota(order.begin(), order.end(), 0);
            std::vector<float> rowMax(size_t(K), -1e30f);
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < S; ++j) rowMax[size_t(i)] = std::max(rowMax[size_t(i)], logP[size_t(i * S + j)]);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rowMax[size_t(a)] > rowMax[size_t(b)]; });

            std::vector<uint8_t> usedOut(size_t(K), 0);
            for (int i : order) {
                std::vector<int> cj(static_cast<size_t>(S));
                std::iota(cj.begin(), cj.end(), 0);
                std::stable_sort(cj.begin(), cj.end(), [&](int a, int b) { return logP[size_t(i * S + a)] > logP[size_t(i * S + b)]; });
                int32_t chosen = -1;
                for (int j : cj) {
                    if (j == K) { chosen = -1; break; }
                    if (j != i && !usedOut[size_t(j)]) {
                        usedOut[size_t(j)] = 1;
                        chosen = nuniq[size_t(j)];
                        break;
                    }
                }
                perVertNext[si].emplace_back(edgeKey64(nuniq[size_t(i)], sl.v), chosen);
            }
        });
        for (const auto& pv : perVertNext)
            for (const auto& [k, w] : pv) nextMap[k] = w;
    }

    // 7. Reconstruct strictly manifold triangles & quads
    out.tris = extractFacesFromNextMap(out.verts, predEdges, nextMap, opts.allowPlanarLoopClose, out.quadCycles);

    // 8. Optional zero-leakage face centroid proxy filter + component-consistent outward winding alignment
    // (Preserves 100% orientable manifold half-edge consistency from `extractFacesFromNextMap` — zero Möbius edges!)
    if (P > 0 && int(proxyNrm.size()) >= P * 3 && opts.airTol < 5.0f && !out.tris.empty()) {
        const size_t nF = out.tris.size() / 3;
        const float tol2 = opts.airTol * opts.airTol;
        std::vector<uint8_t> keepF(nF, 0);
        std::vector<float> voteF(nF, 0.0f);
        forge::parallelFor(nF, [&](size_t fi) {
            const uint32_t a = out.tris[fi * 3 + 0], b = out.tris[fi * 3 + 1], c = out.tris[fi * 3 + 2];
            const float cx = (out.verts[a * 3 + 0] + out.verts[b * 3 + 0] + out.verts[c * 3 + 0]) / 3.0f;
            const float cy = (out.verts[a * 3 + 1] + out.verts[b * 3 + 1] + out.verts[c * 3 + 1]) / 3.0f;
            const float cz = (out.verts[a * 3 + 2] + out.verts[b * 3 + 2] + out.verts[c * 3 + 2]) / 3.0f;
            int bestP = 0;
            float best2 = 1e30f;
            for (int p = 0; p < P; ++p) {
                const float dx = cx - proxyPts[size_t(p) * 3 + 0];
                const float dy = cy - proxyPts[size_t(p) * 3 + 1];
                const float dz = cz - proxyPts[size_t(p) * 3 + 2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best2) { best2 = d2; bestP = p; }
            }
            if (best2 > tol2) return;
            keepF[fi] = 1;
            const float e1x = out.verts[b * 3 + 0] - out.verts[a * 3 + 0], e1y = out.verts[b * 3 + 1] - out.verts[a * 3 + 1], e1z = out.verts[b * 3 + 2] - out.verts[a * 3 + 2];
            const float e2x = out.verts[c * 3 + 0] - out.verts[a * 3 + 0], e2y = out.verts[c * 3 + 1] - out.verts[a * 3 + 1], e2z = out.verts[c * 3 + 2] - out.verts[a * 3 + 2];
            const float fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
            voteF[fi] = fnx * proxyNrm[size_t(bestP) * 3 + 0] + fny * proxyNrm[size_t(bestP) * 3 + 1] + fnz * proxyNrm[size_t(bestP) * 3 + 2];
        });

        // Build filtered faces first, then orient each connected component uniformly by area-weighted proxy vote
        std::vector<std::array<uint32_t, 3>> kept;
        std::vector<float> keptVote;
        kept.reserve(nF);
        keptVote.reserve(nF);
        for (size_t fi = 0; fi < nF; ++fi) {
            if (!keepF[fi]) continue;
            kept.push_back({out.tris[fi * 3 + 0], out.tris[fi * 3 + 1], out.tris[fi * 3 + 2]});
            keptVote.push_back(voteF[fi]);
        }

        const size_t nK = kept.size();
        std::unordered_map<uint64_t, std::vector<size_t>> edgeAdj;
        edgeAdj.reserve(nK * 2);
        for (size_t i = 0; i < nK; ++i) {
            edgeAdj[undirEdgeKey64(int32_t(kept[i][0]), int32_t(kept[i][1]))].push_back(i);
            edgeAdj[undirEdgeKey64(int32_t(kept[i][1]), int32_t(kept[i][2]))].push_back(i);
            edgeAdj[undirEdgeKey64(int32_t(kept[i][2]), int32_t(kept[i][0]))].push_back(i);
        }
        std::vector<uint8_t> vis(nK, 0);
        std::vector<size_t> comp;
        for (size_t i = 0; i < nK; ++i) {
            if (vis[i]) continue;
            comp.clear();
            vis[i] = 1;
            comp.push_back(i);
            double sumVote = 0.0;
            for (size_t q = 0; q < comp.size(); ++q) {
                const size_t f0 = comp[q];
                sumVote += double(keptVote[f0]);
                const uint64_t eks[3] = {
                    undirEdgeKey64(int32_t(kept[f0][0]), int32_t(kept[f0][1])),
                    undirEdgeKey64(int32_t(kept[f0][1]), int32_t(kept[f0][2])),
                    undirEdgeKey64(int32_t(kept[f0][2]), int32_t(kept[f0][0])),
                };
                for (uint64_t ek : eks) {
                    const auto it = edgeAdj.find(ek);
                    if (it == edgeAdj.end()) continue;
                    for (size_t nb : it->second) {
                        if (!vis[nb]) { vis[nb] = 1; comp.push_back(nb); }
                    }
                }
            }
            if (sumVote < 0.0) {
                for (size_t fi : comp) std::swap(kept[fi][1], kept[fi][2]);
            }
        }

        out.tris.clear();
        out.tris.reserve(nK * 3);
        for (const auto& t : kept) {
            out.tris.push_back(t[0]);
            out.tris.push_back(t[1]);
            out.tris.push_back(t[2]);
        }
    }

    return out;
}

// =================================================================================================================
// PART 2: ForgeStage3Flow (`ForgeS3AsyncFlowV5`, 216.3M params = 413 MiB fp16)
// =================================================================================================================

namespace {

struct FlowBlockW {
    DArr<half_t> adalnW, adalnB;   // [6*D, D], [6*D]
    DArr<half_t> qW, kW, vW, outW; // [D, D] each
    DArr<float> qNormW, kNormW;    // [hd]
    DArr<float> normCW, normCB;    // [D]
    DArr<half_t> cQW, cKW, cVW, cOutW;
    DArr<half_t> ffnW0, ffnB0, ffnW2, ffnB2;
};

} // namespace

struct ForgeStage3Flow::Impl {
    Device& dev;
    int zDim{24}, dim{768}, depth{18}, heads{12}, hd{64}, condDim{64}, skelDim{12};
    bool hasGeomEnc{false};
    std::array<float, 24> zm{}, zsd{};

    DArr<half_t> inProjW, inProjB;
    DArr<half_t> geomW0, geomB0, geomW2, geomB2;
    DArr<half_t> tMlpW0, tMlpB0, tMlpW2, tMlpB2;
    DArr<half_t> bMlpW0, bMlpB0, bMlpW2, bMlpB2;
    std::vector<FlowBlockW> blocks;
    DArr<float> outNormW, outNormB;
    DArr<half_t> outProjW, outProjB;

    Impl(const std::string& path, const std::string& zStatsJsonPath) : dev(sharedDeviceRef()) {
        SafeReader sf(path);
        const auto sIn = sf.shape("in_proj.weight");
        dim = int(sIn[0]);
        heads = 12;
        hd = dim / heads;
        zDim = int(sf.shape("out_proj.weight")[0]);
        condDim = int(sf.shape("blocks.0.c_kv.weight")[1]);
        skelDim = int(sIn[1]) - zDim - 3;

        depth = 0;
        while (sf.has("blocks." + std::to_string(depth) + ".to_qkv.weight")) ++depth;

        // Load z_mean / z_std from safetensors __metadata__["z_stats"] or external JSON
        zm.fill(0.0f);
        zsd.fill(1.0f);
        bool loadedStats = false;
        if (!zStatsJsonPath.empty()) {
            std::ifstream jf(zStatsJsonPath);
            if (!jf) throw std::runtime_error("ForgeStage3Flow: cannot open z_stats JSON: " + zStatsJsonPath);
            const auto js = nlohmann::json::parse(jf);
            for (int i = 0; i < 24; ++i) {
                zm[size_t(i)] = js.at("z_mean").at(size_t(i)).get<float>();
                zsd[size_t(i)] = js.at("z_std").at(size_t(i)).get<float>();
            }
            loadedStats = true;
        } else if (sf.header.contains("__metadata__") && sf.header["__metadata__"].contains("z_stats")) {
            const auto js = nlohmann::json::parse(sf.header["__metadata__"]["z_stats"].get<std::string>());
            for (int i = 0; i < 24; ++i) {
                zm[size_t(i)] = js.at("z_mean").at(size_t(i)).get<float>();
                zsd[size_t(i)] = js.at("z_std").at(size_t(i)).get<float>();
            }
            loadedStats = true;
        }
        (void)loadedStats;

        inProjW.bind(dev), inProjW.upload(sf.readHalf("in_proj.weight"));
        inProjB.bind(dev), inProjB.upload(sf.readHalf("in_proj.bias"));
        hasGeomEnc = sf.has("geom_enc.0.weight");
        if (hasGeomEnc) {
            geomW0.bind(dev), geomW0.upload(sf.readHalf("geom_enc.0.weight"));
            geomB0.bind(dev), geomB0.upload(sf.readHalf("geom_enc.0.bias"));
            geomW2.bind(dev), geomW2.upload(sf.readHalf("geom_enc.2.weight"));
            geomB2.bind(dev), geomB2.upload(sf.readHalf("geom_enc.2.bias"));
        }
        tMlpW0.bind(dev), tMlpW0.upload(sf.readHalf("t_mlp.0.weight"));
        tMlpB0.bind(dev), tMlpB0.upload(sf.readHalf("t_mlp.0.bias"));
        tMlpW2.bind(dev), tMlpW2.upload(sf.readHalf("t_mlp.2.weight"));
        tMlpB2.bind(dev), tMlpB2.upload(sf.readHalf("t_mlp.2.bias"));
        bMlpW0.bind(dev), bMlpW0.upload(sf.readHalf("budget_mlp.0.weight"));
        bMlpB0.bind(dev), bMlpB0.upload(sf.readHalf("budget_mlp.0.bias"));
        bMlpW2.bind(dev), bMlpW2.upload(sf.readHalf("budget_mlp.2.weight"));
        bMlpB2.bind(dev), bMlpB2.upload(sf.readHalf("budget_mlp.2.bias"));

        blocks.resize(size_t(depth));
        for (int i = 0; i < depth; ++i) {
            const std::string p = "blocks." + std::to_string(i);
            auto& b = blocks[size_t(i)];
            b.adalnW.bind(dev), b.adalnW.upload(sf.readHalf(p + ".adaln.1.weight"));
            b.adalnB.bind(dev), b.adalnB.upload(sf.readHalf(p + ".adaln.1.bias"));
            uploadSplitQKV(dev, sf, p + ".to_qkv.weight", dim, b.qW, b.kW, b.vW);
            b.outW.bind(dev), b.outW.upload(sf.readHalf(p + ".to_out.weight"));
            b.qNormW.bind(dev), b.qNormW.upload(sf.readFloat(p + ".q_norm.weight"));
            b.kNormW.bind(dev), b.kNormW.upload(sf.readFloat(p + ".k_norm.weight"));
            b.normCW.bind(dev), b.normCW.upload(sf.readFloat(p + ".norm_c.weight"));
            b.normCB.bind(dev), b.normCB.upload(sf.readFloat(p + ".norm_c.bias"));
            b.cQW.bind(dev), b.cQW.upload(sf.readHalf(p + ".c_q.weight"));
            const auto ckv = sf.readHalf(p + ".c_kv.weight");
            const size_t cChunk = size_t(dim) * size_t(condDim);
            b.cKW.bind(dev), b.cKW.upload({ckv.begin(), ckv.begin() + std::ptrdiff_t(cChunk)});
            b.cVW.bind(dev), b.cVW.upload({ckv.begin() + std::ptrdiff_t(cChunk), ckv.end()});
            b.cOutW.bind(dev), b.cOutW.upload(sf.readHalf(p + ".c_out.weight"));
            b.ffnW0.bind(dev), b.ffnW0.upload(sf.readHalf(p + ".ffn.0.weight"));
            b.ffnB0.bind(dev), b.ffnB0.upload(sf.readHalf(p + ".ffn.0.bias"));
            b.ffnW2.bind(dev), b.ffnW2.upload(sf.readHalf(p + ".ffn.2.weight"));
            b.ffnB2.bind(dev), b.ffnB2.upload(sf.readHalf(p + ".ffn.2.bias"));
        }

        outNormW.bind(dev), outNormW.upload(sf.readFloat("out_norm.weight"));
        outNormB.bind(dev), outNormB.upload(sf.readFloat("out_norm.bias"));
        outProjW.bind(dev), outProjW.upload(sf.readHalf("out_proj.weight"));
        outProjB.bind(dev), outProjB.upload(sf.readHalf("out_proj.bias"));
    }

    // Precompute per-mesh invariant tensors: geom_enc [L, D], b_emb [D], and per-block cross-attn KV [depth][heads, Nc, hd]
    struct MeshCache {
        int L{0}, Nc{0};
        DArr<half_t> geomResH; // [L, D]
        DArr<half_t> bEmbH;    // [D]
        std::vector<DArr<half_t>> cKH, cVH;
    };

    MeshCache buildCache(const std::vector<float>& anchors, int L, const std::vector<float>& proxyGeom,
                         float budget, const std::vector<float>& cond, int Nc) {
        MeshCache mc;
        mc.L = L;
        mc.Nc = Nc;
        if (hasGeomEnc) {
            std::vector<half_t> gIn(size_t(L) * 49);
            for (int a = 0; a < L; ++a) {
                float pe[39]{};
                writeFourier3D(&anchors[size_t(a) * 3], pe);
                for (int c = 0; c < 39; ++c) gIn[size_t(a) * 49 + size_t(c)] = floatToHalf(pe[c]);
                for (int c = 0; c < 10; ++c) {
                    const float pv = (int(proxyGeom.size()) >= L * 10) ? proxyGeom[size_t(a) * 10 + size_t(c)] : 0.0f;
                    gIn[size_t(a) * 49 + size_t(39 + c)] = floatToHalf(pv);
                }
            }
            DArr<half_t> gInD(dev, gIn.size()), gMid(dev, size_t(L) * size_t(dim));
            gInD.upload(gIn);
            mc.geomResH.bind(dev);
            mc.geomResH.resize(size_t(L) * size_t(dim));
            dev.linear(gInD, geomW0, geomB0, gMid, L, 49, dim);
            dev.silu(gMid, size_t(L) * size_t(dim));
            dev.linear(gMid, geomW2, geomB2, mc.geomResH, L, dim, dim);
        }
        {
            const half_t bVal = floatToHalf(std::log1p(std::max(0.0f, budget)));
            DArr<half_t> bInD(dev, 1), bMid(dev, size_t(dim));
            bInD.upload({bVal});
            mc.bEmbH.bind(dev);
            mc.bEmbH.resize(size_t(dim));
            dev.linear(bInD, bMlpW0, bMlpB0, bMid, 1, 1, dim);
            dev.silu(bMid, size_t(dim));
            dev.linear(bMid, bMlpW2, bMlpB2, mc.bEmbH, 1, dim, dim);
        }
        if (Nc > 0 && int(cond.size()) >= Nc * condDim) {
            std::vector<half_t> cHost(size_t(Nc) * size_t(condDim));
            for (size_t i = 0; i < cHost.size(); ++i) cHost[i] = floatToHalf(cond[i]);
            DArr<half_t> cD(dev, cHost.size()), tmp(dev, size_t(Nc) * size_t(dim));
            cD.upload(cHost);
            mc.cKH.resize(size_t(depth));
            mc.cVH.resize(size_t(depth));
            for (int bi = 0; bi < depth; ++bi) {
                mc.cKH[size_t(bi)].bind(dev);
                mc.cKH[size_t(bi)].resize(size_t(Nc) * size_t(dim));
                mc.cVH[size_t(bi)].bind(dev);
                mc.cVH[size_t(bi)].resize(size_t(Nc) * size_t(dim));
                dev.linear(cD, blocks[size_t(bi)].cKW, HV{}, tmp, Nc, condDim, dim);
                dev.splitHeads(tmp, mc.cKH[size_t(bi)], Nc, heads, hd);
                dev.linear(cD, blocks[size_t(bi)].cVW, HV{}, tmp, Nc, condDim, dim);
                dev.splitHeads(tmp, mc.cVH[size_t(bi)], Nc, heads, hd);
            }
        }
        return mc;
    }

    // Core GPU velocity pass (reuses `MeshCache`; set `useCond = false` for exact zero-cond CFG pass!)
    std::vector<float> forwardCached(const std::vector<float>& yT, const std::vector<float>& tField,
                                     const std::vector<float>& anchors, const std::vector<float>& skelDesc,
                                     const MeshCache& mc, bool useCond) {
        const int L = mc.L;
        const int D = dim;
        const size_t nLD = size_t(L) * size_t(D);
        const int inW = zDim + 3 + skelDim;

        // 1. Pack in_proj input [L, 39] and per-token sinusoidal t_sin [L, 256]
        std::vector<half_t> inHost(size_t(L) * size_t(inW));
        const bool hasSkel = int(skelDesc.size()) >= L * skelDim;
        for (int a = 0; a < L; ++a) {
            const size_t base = size_t(a) * size_t(inW);
            for (int c = 0; c < zDim; ++c) inHost[base + size_t(c)] = floatToHalf(yT[size_t(a) * size_t(zDim) + size_t(c)]);
            for (int c = 0; c < 3; ++c) inHost[base + size_t(zDim + c)] = floatToHalf(anchors[size_t(a) * 3 + size_t(c)]);
            for (int c = 0; c < skelDim; ++c) inHost[base + size_t(zDim + 3 + c)] = hasSkel ? floatToHalf(skelDesc[size_t(a) * size_t(skelDim) + size_t(c)]) : half_t(0);
        }

        // PerTokenSinusoidalEmbed(256): freqs[k] = exp(-log(10000) * k / 127.0) * 1000.0
        static const std::array<float, 128> kFreqs = [] {
            std::array<float, 128> f{};
            for (int k = 0; k < 128; ++k) f[size_t(k)] = std::exp(-std::log(10000.0f) * float(k) / 127.0f) * 1000.0f;
            return f;
        }();
        std::vector<half_t> tSinHost(size_t(L) * 256);
        for (int a = 0; a < L; ++a) {
            const float tv = tField[size_t(a)];
            const size_t base = size_t(a) * 256;
            for (int k = 0; k < 128; ++k) {
                const float ang = tv * kFreqs[size_t(k)];
                tSinHost[base + size_t(k)] = floatToHalf(std::sin(ang));
                tSinHost[base + size_t(128 + k)] = floatToHalf(std::cos(ang));
            }
        }

        DArr<half_t> inD(dev, inHost.size()), xH(dev, nLD);
        DArr<float> xF(dev, nLD);
        inD.upload(inHost);
        dev.linear(inD, inProjW, inProjB, xH, L, inW, D);
        dev.toF(xH, xF, nLD, 1.0f);
        if (hasGeomEnc) dev.addToF(xF, mc.geomResH, nLD);

        // modSilu = silu(t_mlp(t_sin) + b_emb)
        DArr<half_t> tSinD(dev, tSinHost.size()), tMid(dev, nLD), modH(dev, nLD);
        tSinD.upload(tSinHost);
        dev.linear(tSinD, tMlpW0, tMlpB0, tMid, L, 256, D);
        dev.silu(tMid, nLD);
        dev.linear(tMid, tMlpW2, tMlpB2, modH, L, D, D);
        dev.addBroadcastH(modH, mc.bEmbH, L, D);
        dev.silu(modH, nLD);

        // Scratch buffers reused across all 18 blocks
        DArr<half_t> adaln6(dev, size_t(L) * size_t(D) * 6);
        DArr<half_t> qBuf(dev, nLD), kBuf(dev, nLD), vBuf(dev, nLD);
        DArr<half_t> qH(dev, nLD), kH(dev, nLD), vH(dev, nLD), aH(dev, nLD), aM(dev, nLD), outBuf(dev, nLD);
        DArr<half_t> ffnMid(dev, size_t(L) * size_t(D) * 4);
        const bool doCross = useCond && mc.Nc > 0 && !mc.cKH.empty();

        for (int bi = 0; bi < depth; ++bi) {
            const auto& b = blocks[size_t(bi)];
            dev.linear(modH, b.adalnW, b.adalnB, adaln6, L, D, D * 6);

            // 1. Self-Attention with per-token AdaLN-Zero (sh1=0, sc1=1, g1=2)
            dev.layerNormF(xF, xH, FV{}, FV{}, L, D, kEps);
            dev.modulateRow(xH, adaln6, L, D, 0, 1);
            dev.linear(xH, b.qW, HV{}, qBuf, L, D, D);
            dev.linear(xH, b.kW, HV{}, kBuf, L, D, D);
            dev.linear(xH, b.vW, HV{}, vBuf, L, D, D);
            dev.splitHeads(qBuf, qH, L, heads, hd);
            dev.splitHeads(kBuf, kH, L, heads, hd);
            dev.splitHeads(vBuf, vH, L, heads, hd);
            dev.rmsNorm(qH, b.qNormW, heads * L, hd, kEps);
            dev.rmsNorm(kH, b.kNormW, heads * L, hd, kEps);
            dev.attention(qH, kH, vH, aH, heads, L, L, hd);
            dev.mergeHeads(aH, aM, L, heads, hd);
            dev.linear(aM, b.outW, HV{}, outBuf, L, D, D);
            dev.addGatedRowF(xF, outBuf, adaln6, L, D, 2);

            // 2. Cross-Attention to MIT TripoSG condition tokens (mathematically zero when cond==0 since c_kv/c_out have no bias!)
            if (doCross) {
                dev.layerNormF(xF, xH, b.normCW, b.normCB, L, D, kEps);
                dev.linear(xH, b.cQW, HV{}, qBuf, L, D, D);
                dev.splitHeads(qBuf, qH, L, heads, hd);
                dev.attention(qH, mc.cKH[size_t(bi)], mc.cVH[size_t(bi)], aH, heads, L, mc.Nc, hd);
                dev.mergeHeads(aH, aM, L, heads, hd);
                dev.linear(aM, b.cOutW, HV{}, outBuf, L, D, D);
                dev.addToF(xF, outBuf, nLD);
            }

            // 3. FFN with per-token AdaLN-Zero (sh2=3, sc2=4, g2=5)
            dev.layerNormF(xF, xH, FV{}, FV{}, L, D, kEps);
            dev.modulateRow(xH, adaln6, L, D, 3, 4);
            dev.linear(xH, b.ffnW0, b.ffnB0, ffnMid, L, D, D * 4);
            dev.geluTanh(ffnMid, size_t(L) * size_t(D) * 4);
            dev.linear(ffnMid, b.ffnW2, b.ffnB2, outBuf, L, D * 4, D);
            dev.addGatedRowF(xF, outBuf, adaln6, L, D, 5);
        }

        // Output head
        DArr<half_t> vOutH(dev, size_t(L) * size_t(zDim));
        dev.layerNormF(xF, xH, outNormW, outNormB, L, D, kEps);
        dev.linear(xH, outProjW, outProjB, vOutH, L, D, zDim);
        const auto vRaw = vOutH.download(size_t(L) * size_t(zDim));
        std::vector<float> vel(size_t(L) * size_t(zDim));
        for (size_t i = 0; i < vel.size(); ++i) vel[i] = halfToFloat(vRaw[i]);
        return vel;
    }
};

ForgeStage3Flow::ForgeStage3Flow(const std::string& safetensorsPath, const std::string& zStatsJsonPath)
    : impl(std::make_unique<Impl>(safetensorsPath, zStatsJsonPath)) {}
ForgeStage3Flow::~ForgeStage3Flow() = default;

std::array<float, 24> ForgeStage3Flow::zMean() const { return impl->zm; }
std::array<float, 24> ForgeStage3Flow::zStd() const { return impl->zsd; }

std::vector<float> ForgeStage3Flow::computeAnchorProxyFeatures(const std::vector<float>& anchors, int L,
                                                               const std::vector<float>& proxyPts,
                                                               const std::vector<float>& proxyNrm, int P) {
    std::vector<float> out(size_t(L) * 10, 0.0f);
    if (L <= 0 || P <= 0) return out;
    const int k = std::min(8, P);

    // Pre-normalize proxy normals
    std::vector<float> nrm(size_t(P) * 3);
    for (int p = 0; p < P; ++p) {
        const float x = proxyNrm[size_t(p) * 3 + 0], y = proxyNrm[size_t(p) * 3 + 1], z = proxyNrm[size_t(p) * 3 + 2];
        const float inv = 1.0f / std::max(std::sqrt(x * x + y * y + z * z), 1e-12f);
        nrm[size_t(p) * 3 + 0] = x * inv;
        nrm[size_t(p) * 3 + 1] = y * inv;
        nrm[size_t(p) * 3 + 2] = z * inv;
    }

    forge::parallelFor(size_t(L), [&](size_t a) {
        const float ax = anchors[a * 3 + 0], ay = anchors[a * 3 + 1], az = anchors[a * 3 + 2];
        std::array<float, 8> bestD{};
        std::array<int, 8> bestI{};
        bestD.fill(1e30f);
        bestI.fill(0);
        for (int p = 0; p < P; ++p) {
            const float dx = ax - proxyPts[size_t(p) * 3 + 0];
            const float dy = ay - proxyPts[size_t(p) * 3 + 1];
            const float dz = az - proxyPts[size_t(p) * 3 + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= bestD[size_t(k - 1)]) continue;
            int pos = k - 1;
            while (pos > 0 && d2 < bestD[size_t(pos - 1)]) {
                bestD[size_t(pos)] = bestD[size_t(pos - 1)];
                bestI[size_t(pos)] = bestI[size_t(pos - 1)];
                --pos;
            }
            bestD[size_t(pos)] = d2;
            bestI[size_t(pos)] = p;
        }
        const int i0 = bestI[0];
        const float p0x = proxyPts[size_t(i0) * 3 + 0], p0y = proxyPts[size_t(i0) * 3 + 1], p0z = proxyPts[size_t(i0) * 3 + 2];
        const float n0x = nrm[size_t(i0) * 3 + 0], n0y = nrm[size_t(i0) * 3 + 1], n0z = nrm[size_t(i0) * 3 + 2];

        float meanNx = 0.0f, meanNy = 0.0f, meanNz = 0.0f;
        float sumH = 0.0f, minDot = 1.0f;
        for (int j = 0; j < k; ++j) {
            const int ij = bestI[size_t(j)];
            const float nx = nrm[size_t(ij) * 3 + 0], ny = nrm[size_t(ij) * 3 + 1], nz = nrm[size_t(ij) * 3 + 2];
            meanNx += nx; meanNy += ny; meanNz += nz;
            const float dpx = proxyPts[size_t(ij) * 3 + 0] - p0x;
            const float dpy = proxyPts[size_t(ij) * 3 + 1] - p0y;
            const float dpz = proxyPts[size_t(ij) * 3 + 2] - p0z;
            sumH += dpx * n0x + dpy * n0y + dpz * n0z;
            minDot = std::min(minDot, nx * n0x + ny * n0y + nz * n0z);
        }
        meanNx /= float(k); meanNy /= float(k); meanNz /= float(k);
        const float planar = std::clamp(std::sqrt(meanNx * meanNx + meanNy * meanNy + meanNz * meanNz), 0.0f, 1.0f);
        const float signedH = std::clamp((sumH / float(k)) * 10.0f, -2.0f, 2.0f);

        float* row = &out[a * 10];
        row[0] = std::clamp(p0x - ax, -0.5f, 0.5f);
        row[1] = std::clamp(p0y - ay, -0.5f, 0.5f);
        row[2] = std::clamp(p0z - az, -0.5f, 0.5f);
        row[3] = std::clamp(std::sqrt(std::max(0.0f, bestD[0])), 0.0f, 0.5f);
        row[4] = n0x;
        row[5] = n0y;
        row[6] = n0z;
        row[7] = planar;
        row[8] = signedH;
        row[9] = std::clamp(minDot, -1.0f, 1.0f);
    });
    return out;
}

std::vector<float> ForgeStage3Flow::computeAnchorSkelDesc12(
    const std::vector<float>& anchors, int L,
    const std::vector<float>& bonesP, const std::vector<float>& bonesC,
    const std::vector<float>& hingePos, const std::vector<float>& hingeAxis,
    const std::vector<float>& hingeBend, const std::vector<float>& hingeRad,
    const std::vector<float>& surfVerts, const std::vector<float>& surfEnt) {
    std::vector<float> out(static_cast<size_t>(L) * 12, 0.0f);
    const size_t nB = std::min(bonesP.size(), bonesC.size()) / 3;
    const size_t nH = std::min({hingePos.size() / 3, hingeAxis.size() / 3, hingeBend.size() / 3, hingeRad.size()});
    if (L <= 0 || nB == 0 || nH == 0) return out;

    const size_t nS = std::min(surfVerts.size() / 3, surfEnt.size());
    std::vector<float> segX(nB), segY(nB), segZ(nB), segLen2(nB), bHatX(nB), bHatY(nB), bHatZ(nB);
    for (size_t b = 0; b < nB; ++b) {
        const float sx = bonesC[b * 3 + 0] - bonesP[b * 3 + 0];
        const float sy = bonesC[b * 3 + 1] - bonesP[b * 3 + 1];
        const float sz = bonesC[b * 3 + 2] - bonesP[b * 3 + 2];
        const float l2 = std::max(sx * sx + sy * sy + sz * sz, 1e-10f);
        const float invL = 1.0f / std::sqrt(l2);
        segX[b] = sx; segY[b] = sy; segZ[b] = sz;
        segLen2[b] = l2;
        bHatX[b] = sx * invL; bHatY[b] = sy * invL; bHatZ[b] = sz * invL;
    }

    forge::parallelFor(static_cast<size_t>(L), [&](size_t a) {
        const float ax = anchors[a * 3 + 0], ay = anchors[a * 3 + 1], az = anchors[a * 3 + 2];

        // 1. Nearest bone segment per anchor
        size_t bestB = 0;
        float bestD2 = 1e30f;
        float bestU = 0.0f;
        for (size_t b = 0; b < nB; ++b) {
            const float dx = ax - bonesP[b * 3 + 0];
            const float dy = ay - bonesP[b * 3 + 1];
            const float dz = az - bonesP[b * 3 + 2];
            const float u = std::clamp((dx * segX[b] + dy * segY[b] + dz * segZ[b]) / segLen2[b], 0.0f, 1.0f);
            const float rx = dx - u * segX[b];
            const float ry = dy - u * segY[b];
            const float rz = dz - u * segZ[b];
            const float d2 = rx * rx + ry * ry + rz * rz;
            if (d2 < bestD2) {
                bestD2 = d2;
                bestB = b;
                bestU = u;
            }
        }
        const float bestD = std::sqrt(std::max(bestD2, 0.0f));

        // 2. Nearest interior hinge frame normalized by local joint radius r_h
        size_t bestH = 0;
        float bestNd = 1e30f;
        float bestRelX = 0.0f, bestRelY = 0.0f, bestRelZ = 0.0f;
        for (size_t h = 0; h < nH; ++h) {
            const float rx = ax - hingePos[h * 3 + 0];
            const float ry = ay - hingePos[h * 3 + 1];
            const float rz = az - hingePos[h * 3 + 2];
            const float rh = std::max(hingeRad[h], 1e-4f);
            const float nd = std::sqrt(std::max(rx * rx + ry * ry + rz * rz, 0.0f)) / rh;
            if (nd < bestNd) {
                bestNd = nd;
                bestH = h;
                bestRelX = rx; bestRelY = ry; bestRelZ = rz;
            }
        }
        const float rh = std::max(hingeRad[bestH], 1e-4f);
        const float hax = hingeAxis[bestH * 3 + 0], hay = hingeAxis[bestH * 3 + 1], haz = hingeAxis[bestH * 3 + 2];
        const float hbx = hingeBend[bestH * 3 + 0], hby = hingeBend[bestH * 3 + 1], hbz = hingeBend[bestH * 3 + 2];

        // Circumferential ring tangent: normalize(a_hat x rel)
        float tx = hay * bestRelZ - haz * bestRelY;
        float ty = haz * bestRelX - hax * bestRelZ;
        float tz = hax * bestRelY - hay * bestRelX;
        const float tLen = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tLen > 1e-6f) { tx /= tLen; ty /= tLen; tz /= tLen; }
        else { tx = ty = tz = 0.0f; }

        const float axialS = std::clamp((bestRelX * hax + bestRelY * hay + bestRelZ * haz) / rh, -2.0f, 2.0f);
        const float prox = std::exp(-0.5f * bestNd * bestNd);
        const float rLen = std::sqrt(bestRelX * bestRelX + bestRelY * bestRelY + bestRelZ * bestRelZ);
        float bendAlign = 0.0f;
        if (rLen > 1e-6f) {
            bendAlign = std::clamp((hbx * bestRelX + hby * bestRelY + hbz * bestRelZ) / rLen, -1.0f, 1.0f);
        }

        // 3. Skin blend activity / rig gate (dim 11)
        float act = 0.15f + 0.85f * prox;
        if (nS > 0) {
            size_t bestS = 0;
            float sD2 = 1e30f;
            for (size_t s = 0; s < nS; ++s) {
                const float dx = ax - surfVerts[s * 3 + 0];
                const float dy = ay - surfVerts[s * 3 + 1];
                const float dz = az - surfVerts[s * 3 + 2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < sD2) { sD2 = d2; bestS = s; }
            }
            act = 0.15f + 0.85f * std::clamp(surfEnt[bestS], 0.0f, 1.0f);
        }

        float* row = &out[a * 12];
        row[0] = bHatX[bestB];
        row[1] = bHatY[bestB];
        row[2] = bHatZ[bestB];
        row[3] = 2.0f * bestU - 1.0f;
        row[4] = std::clamp(bestD / 0.5f, 0.0f, 2.0f);
        row[5] = tx;
        row[6] = ty;
        row[7] = tz;
        row[8] = axialS;
        row[9] = prox;
        row[10] = bendAlign;
        row[11] = act;
    });
    return out;
}

std::vector<float> ForgeStage3Flow::velocity(const std::vector<float>& yT, const std::vector<float>& tField,
                                             const std::vector<float>& anchors, int L, float budget,
                                             const std::vector<float>& cond, int condTokens,
                                             const std::vector<float>& proxyGeom,
                                             const std::vector<float>& skelDesc) {
    const auto mc = impl->buildCache(anchors, L, proxyGeom, budget, cond, condTokens);
    return impl->forwardCached(yT, tField, anchors, skelDesc, mc, condTokens > 0);
}

std::vector<float> ForgeStage3Flow::sampleWhole(const std::vector<float>& anchors, int L,
                                                const std::vector<float>& proxyGeom, float budget,
                                                const std::vector<float>& cond, int condTokens,
                                                int steps, float cfg, uint64_t seed,
                                                const std::vector<float>& skelDesc) {
    const auto mc = impl->buildCache(anchors, L, proxyGeom, budget, cond, condTokens);
    const size_t nZ = size_t(L) * size_t(impl->zDim);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> y(nZ);
    for (size_t i = 0; i < nZ; ++i) y[i] = nd(rng);

    const bool doCfg = (condTokens > 0) && (std::fabs(cfg - 1.0f) > 1e-4f);
    const float tStart = 0.002f, tEnd = 0.998f;
    std::vector<float> tf(static_cast<size_t>(L)), yMid(nZ);

    auto evalVel = [&](const std::vector<float>& yCur, float tVal) -> std::vector<float> {
        std::fill(tf.begin(), tf.end(), tVal);
        std::vector<float> vc = impl->forwardCached(yCur, tf, anchors, skelDesc, mc, condTokens > 0);
        if (!doCfg) return vc;
        const std::vector<float> vu = impl->forwardCached(yCur, tf, anchors, skelDesc, mc, false);
        for (size_t i = 0; i < nZ; ++i) vc[i] = vu[i] + cfg * (vc[i] - vu[i]);
        return vc;
    };

    for (int st = 0; st < steps; ++st) {
        const float t0 = tStart + (tEnd - tStart) * float(st) / float(steps);
        const float t1 = tStart + (tEnd - tStart) * float(st + 1) / float(steps);
        const float dt = t1 - t0;
        const auto v1 = evalVel(y, t0);
        for (size_t i = 0; i < nZ; ++i) yMid[i] = y[i] + 0.5f * dt * v1[i];
        const auto vMid = evalVel(yMid, 0.5f * (t0 + t1));
        for (size_t i = 0; i < nZ; ++i) y[i] += dt * vMid[i];
    }

    // Denormalize to raw VAE latent space
    for (int a = 0; a < L; ++a)
        for (int c = 0; c < impl->zDim; ++c)
            y[size_t(a) * size_t(impl->zDim) + size_t(c)] =
                y[size_t(a) * size_t(impl->zDim) + size_t(c)] * impl->zsd[size_t(c)] + impl->zm[size_t(c)];
    return y;
}

std::vector<float> ForgeStage3Flow::sampleRegional(const std::vector<float>& z0Raw,
                                                   const std::vector<uint8_t>& editAnchorMask,
                                                   const std::vector<float>& anchors, int L,
                                                   const std::vector<float>& proxyGeom, float budget,
                                                   const std::vector<float>& cond, int condTokens,
                                                   float bandFrac, int steps, float cfg, uint64_t seed,
                                                   std::vector<uint8_t>* regionCodesOut,
                                                   const std::vector<float>& skelDesc) {
    const int Z = impl->zDim;
    const size_t nZ = size_t(L) * size_t(Z);

    // 1. Standardize clean z0
    std::vector<float> z0Norm(nZ);
    for (int a = 0; a < L; ++a)
        for (int c = 0; c < Z; ++c)
            z0Norm[size_t(a) * size_t(Z) + size_t(c)] =
                (z0Raw[size_t(a) * size_t(Z) + size_t(c)] - impl->zm[size_t(c)]) / std::max(impl->zsd[size_t(c)], 1e-6f);

    // 2. Partition anchors into U\R (0), R transitional 15% boundary band (1), and K protected (2) per Kiln Sec. D.3
    std::vector<int32_t> uIdx, kIdx;
    for (int a = 0; a < L; ++a) {
        if (editAnchorMask[size_t(a)]) uIdx.push_back(a);
        else kIdx.push_back(a);
    }
    if (uIdx.empty()) {
        if (regionCodesOut) regionCodesOut->assign(size_t(L), 2);
        return z0Raw;
    }
    if (kIdx.empty()) {
        if (regionCodesOut) regionCodesOut->assign(size_t(L), 0);
        return sampleWhole(anchors, L, proxyGeom, budget, cond, condTokens, steps, cfg, seed, skelDesc);
    }

    std::vector<std::pair<float, int32_t>> uDist(uIdx.size());
    forge::parallelFor(uIdx.size(), [&](size_t ui) {
        const int32_t ua = uIdx[ui];
        const float ux = anchors[size_t(ua) * 3 + 0], uy = anchors[size_t(ua) * 3 + 1], uz = anchors[size_t(ua) * 3 + 2];
        float best2 = 1e30f;
        for (int32_t ka : kIdx) {
            const float dx = ux - anchors[size_t(ka) * 3 + 0];
            const float dy = uy - anchors[size_t(ka) * 3 + 1];
            const float dz = uz - anchors[size_t(ka) * 3 + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best2) best2 = d2;
        }
        uDist[ui] = {best2, ua};
    });
    const int kR = std::max(1, std::min(int(uIdx.size()) - 1, int(std::lround(double(uIdx.size()) * double(bandFrac)))));
    std::nth_element(uDist.begin(), uDist.begin() + kR, uDist.end());

    std::vector<uint8_t> region(size_t(L), 2); // 2 = K (protected)
    for (int32_t ua : uIdx) region[size_t(ua)] = 0; // 0 = U \ R
    for (int i = 0; i < kR; ++i) region[size_t(uDist[size_t(i)].second)] = 1; // 1 = R (15% band)
    if (regionCodesOut) *regionCodesOut = region;

    // 3. Initialize asynchronous noisy latents at s0 = 0.002
    const auto mc = impl->buildCache(anchors, L, proxyGeom, budget, cond, condTokens);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float s0 = 0.002f, s1 = 0.998f;
    std::vector<float> y(nZ), yMid(nZ), tf(static_cast<size_t>(L)), dtRate(static_cast<size_t>(L), 0.0f);
    for (int a = 0; a < L; ++a) {
        const float tInit = (region[size_t(a)] == 0) ? s0 : (region[size_t(a)] == 1 ? 0.5f * (1.0f + s0) : 1.0f);
        dtRate[size_t(a)] = (region[size_t(a)] == 0) ? 1.0f : (region[size_t(a)] == 1 ? 0.5f : 0.0f);
        for (int c = 0; c < Z; ++c) {
            const size_t idx = size_t(a) * size_t(Z) + size_t(c);
            const float eps = nd(rng);
            y[idx] = tInit * z0Norm[idx] + (1.0f - tInit) * eps;
        }
    }

    const bool doCfg = (condTokens > 0) && (std::fabs(cfg - 1.0f) > 1e-4f);
    auto evalVel = [&](const std::vector<float>& yCur, float sVal) -> std::vector<float> {
        for (int a = 0; a < L; ++a) {
            tf[size_t(a)] = (region[size_t(a)] == 0) ? sVal : (region[size_t(a)] == 1 ? 0.5f * (1.0f + sVal) : 1.0f);
        }
        std::vector<float> vc = impl->forwardCached(yCur, tf, anchors, skelDesc, mc, condTokens > 0);
        if (!doCfg) return vc;
        const std::vector<float> vu = impl->forwardCached(yCur, tf, anchors, skelDesc, mc, false);
        for (size_t i = 0; i < nZ; ++i) vc[i] = vu[i] + cfg * (vc[i] - vu[i]);
        return vc;
    };

    for (int st = 0; st < steps; ++st) {
        const float sa = s0 + (s1 - s0) * float(st) / float(steps);
        const float sb = s0 + (s1 - s0) * float(st + 1) / float(steps);
        const float ds = sb - sa;
        const auto v1 = evalVel(y, sa);
        for (int a = 0; a < L; ++a) {
            const float rate = dtRate[size_t(a)];
            for (int c = 0; c < Z; ++c) {
                const size_t idx = size_t(a) * size_t(Z) + size_t(c);
                yMid[idx] = (region[size_t(a)] == 2) ? z0Norm[idx] : (y[idx] + 0.5f * ds * rate * v1[idx]);
            }
        }
        const auto vMid = evalVel(yMid, 0.5f * (sa + sb));
        for (int a = 0; a < L; ++a) {
            const float rate = dtRate[size_t(a)];
            for (int c = 0; c < Z; ++c) {
                const size_t idx = size_t(a) * size_t(Z) + size_t(c);
                y[idx] = (region[size_t(a)] == 2) ? z0Norm[idx] : (y[idx] + ds * rate * vMid[idx]);
            }
        }
    }

    // Denormalize to raw VAE latent space
    for (int a = 0; a < L; ++a)
        for (int c = 0; c < Z; ++c)
            y[size_t(a) * size_t(Z) + size_t(c)] =
                y[size_t(a) * size_t(Z) + size_t(c)] * impl->zsd[size_t(c)] + impl->zm[size_t(c)];
    return y;
}

} // namespace forge::ai
