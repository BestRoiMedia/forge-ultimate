#include <unordered_set>
#include "forge/blender/ForgeMesh.hpp"
#include "GlbEdit.hpp"
#include "forge/blender/ForgeMeshFile.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace forge::blender {
namespace {

using J = nlohmann::json;

Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vCross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
Vec3 vUnit(Vec3 a) {
    const double n = vLen(a);
    return n > 1e-18 ? vScale(a, 1.0 / n) : Vec3{0, 1, 0};
}

// Pure C++20 FIPS 180-4 SHA-256 for deterministic cross-platform round-trip hash verification.
std::string sha256Hex(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t H[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    const uint64_t bitLen = uint64_t(len) * 8ull;
    const size_t padLen = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> buf(padLen, 0);
    if (len > 0) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80u;
    for (int i = 0; i < 8; ++i) buf[padLen - 1 - size_t(i)] = uint8_t((bitLen >> (i * 8)) & 0xffu);
    for (size_t off = 0; off < padLen; off += 64) {
        uint32_t W[64]{};
        for (int i = 0; i < 16; ++i)
            W[i] = (uint32_t(buf[off + size_t(i * 4)]) << 24) | (uint32_t(buf[off + size_t(i * 4 + 1)]) << 16) |
                   (uint32_t(buf[off + size_t(i * 4 + 2)]) << 8) | uint32_t(buf[off + size_t(i * 4 + 3)]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >> 3);
            const uint32_t s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >> 10);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + W[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t v : H) oss << std::setw(8) << v;
    return oss.str();
}

} // namespace

int attrComponents(AttrType type) {
    switch (type) {
        case AttrType::Float:
        case AttrType::Int:
        case AttrType::Bool:
        case AttrType::String: return 1;
        case AttrType::Vec2: return 2;
        case AttrType::Vec3: return 3;
        case AttrType::Vec4: return 4;
    }
    return 1;
}

std::string domainName(AttrDomain d) {
    switch (d) {
        case AttrDomain::Point: return "point";
        case AttrDomain::Edge: return "edge";
        case AttrDomain::Face: return "face";
        case AttrDomain::Corner: return "corner";
    }
    return "point";
}

AttrDomain parseDomain(const std::string& s) {
    if (s == "point" || s == "vertex" || s == "vert") return AttrDomain::Point;
    if (s == "edge") return AttrDomain::Edge;
    if (s == "face" || s == "polygon") return AttrDomain::Face;
    if (s == "corner" || s == "loop") return AttrDomain::Corner;
    throw std::invalid_argument("Unknown attribute domain '" + s + "': use point, edge, face or corner");
}

void AttributeLayer::resize(size_t n) {
    if (type == AttrType::Int || type == AttrType::Bool) {
        idata.resize(n, 0);
    } else if (type == AttrType::String) {
        sdata.resize(n);
    } else {
        fdata.resize(n * size_t(attrComponents(type)), 0.0);
    }
}

size_t AttributeLayer::count() const {
    if (type == AttrType::Int || type == AttrType::Bool) return idata.size();
    if (type == AttrType::String) return sdata.size();
    return fdata.size() / size_t(std::max(1, attrComponents(type)));
}

nlohmann::json TopologySummary::toJson() const {
    return {
        {"points", points},
        {"edges", edges},
        {"faces", faces},
        {"corners", corners},
        {"triangles", triangles},
        {"quads", quads},
        {"ngons", ngons},
        {"boundary_edges", boundaryEdges},
        {"non_manifold_edges", nonManifoldEdges},
        {"loose_points", loosePoints},
        {"manifold", manifold},
        {"watertight", watertight},
    };
}

size_t ForgeMesh::domainSize(AttrDomain d) const {
    switch (d) {
        case AttrDomain::Point: return numPoints();
        case AttrDomain::Edge: return numEdges();
        case AttrDomain::Face: return numFaces();
        case AttrDomain::Corner: return numCorners();
    }
    return 0;
}

Vec3 ForgeMesh::faceCentroid(uint32_t f) const {
    const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
    if (e <= s) return {};
    Vec3 sum{};
    for (uint32_t c = s; c < e; ++c) sum = vAdd(sum, positions[cornerVerts[c]]);
    return vScale(sum, 1.0 / double(e - s));
}

Vec3 ForgeMesh::faceNormal(uint32_t f) const {
    const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
    if (e - s < 3) return {0, 1, 0};
    // Newell's polygon normal formula (exact for planar and non-planar n-gons!).
    Vec3 n{};
    for (uint32_t c = s; c < e; ++c) {
        const Vec3& a = positions[cornerVerts[c]];
        const Vec3& b = positions[cornerVerts[(c + 1 < e) ? (c + 1) : s]];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    return vUnit(n);
}

double ForgeMesh::faceArea(uint32_t f) const {
    const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
    if (e - s < 3) return 0.0;
    const Vec3 p0 = positions[cornerVerts[s]];
    double area = 0.0;
    for (uint32_t c = s + 1; c + 1 < e; ++c) {
        const Vec3 ab = vSub(positions[cornerVerts[c]], p0);
        const Vec3 ac = vSub(positions[cornerVerts[c + 1]], p0);
        area += 0.5 * vLen(vCross(ab, ac));
    }
    return area;
}

std::vector<Vec3> ForgeMesh::computePointNormals() const {
    std::vector<Vec3> out(numPoints(), Vec3{0, 0, 0});
    const size_t nf = numFaces();
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
        if (e - s < 3) continue;
        const Vec3 fn = faceNormal(uint32_t(f));
        const double wArea = std::max(1e-14, faceArea(uint32_t(f)));
        for (uint32_t c = s; c < e; ++c) {
            const uint32_t vp = cornerVerts[cornerPrevInFace(uint32_t(f), c)];
            const uint32_t vc = cornerVerts[c];
            const uint32_t vn = cornerVerts[cornerNextInFace(uint32_t(f), c)];
            const Vec3 e1 = vUnit(vSub(positions[vp], positions[vc]));
            const Vec3 e2 = vUnit(vSub(positions[vn], positions[vc]));
            const double angle = std::acos(std::clamp(vDot(e1, e2), -1.0, 1.0));
            out[vc] = vAdd(out[vc], vScale(fn, wArea * std::max(1e-4, angle)));
        }
    }
    for (Vec3& n : out) n = vUnit(n);
    return out;
}

void ForgeMesh::buildTopology() {
    edges.clear();
    const size_t np = numPoints(), nf = numFaces(), nc = numCorners();
    cornerEdges.assign(nc, 0);
    cornerRadialNext.assign(nc, -1);
    pointEdges.assign(np, {});
    pointFaces.assign(np, {});

    // Map canonical undirected vertex pair `(min(u,v), max(u,v))` -> edge index.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> adj(np);
    auto getOrAddEdge = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint32_t lo = std::min(a, b), hi = std::max(a, b);
        for (const auto& kv : adj[lo])
            if (kv.first == hi) return kv.second;
        const uint32_t eid = uint32_t(edges.size());
        edges.push_back({lo, hi, -1, 0});
        adj[lo].push_back({hi, eid});
        return eid;
    };

    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
        for (uint32_t c = s; c < e; ++c) {
            const uint32_t va = cornerVerts[c];
            const uint32_t vb = cornerVerts[(c + 1 < e) ? (c + 1) : s];
            pointFaces[va].push_back(uint32_t(f));
            const uint32_t eid = getOrAddEdge(va, vb);
            cornerEdges[c] = eid;
            MeshEdge& me = edges[eid];
            me.valence += 1;
            if (me.firstCorner < 0) {
                me.firstCorner = int32_t(c);
                cornerRadialNext[c] = int32_t(c);
            } else {
                const int32_t head = me.firstCorner;
                cornerRadialNext[c] = cornerRadialNext[size_t(head)];
                cornerRadialNext[size_t(head)] = int32_t(c);
            }
        }
    }
    for (uint32_t eid = 0; eid < uint32_t(edges.size()); ++eid) {
        pointEdges[edges[eid].v0].push_back(eid);
        if (edges[eid].v1 != edges[eid].v0) pointEdges[edges[eid].v1].push_back(eid);
    }
    // Resize any existing Edge-domain attributes to match the new edge table size.
    for (auto& [k, layer] : attributes) {
        if (layer.domain == AttrDomain::Edge && layer.count() != edges.size())
            layer.resize(edges.size());
    }
}

int32_t ForgeMesh::findEdge(uint32_t va, uint32_t vb) const {
    if (va >= pointEdges.size() || vb >= pointEdges.size()) return -1;
    const uint32_t lo = std::min(va, vb), hi = std::max(va, vb);
    for (uint32_t eid : pointEdges[lo])
        if (edges[eid].v0 == lo && edges[eid].v1 == hi) return int32_t(eid);
    return -1;
}

double ForgeMesh::edgeDihedralAngleRad(uint32_t eid) const {
    if (eid >= edges.size() || edges[eid].valence < 2 || edges[eid].firstCorner < 0) return 0.0;
    // Map corner -> face via binary search on `faceOffsets`.
    auto faceOfCorner = [&](uint32_t c) -> uint32_t {
        auto it = std::upper_bound(faceOffsets.begin(), faceOffsets.end(), c);
        return uint32_t(std::max<std::ptrdiff_t>(0, (it - faceOffsets.begin()) - 1));
    };
    const int32_t c0 = edges[eid].firstCorner;
    const int32_t c1 = cornerRadialNext[size_t(c0)];
    if (c1 < 0 || c1 == c0) return 0.0;
    const Vec3 n0 = faceNormal(faceOfCorner(uint32_t(c0)));
    const Vec3 n1 = faceNormal(faceOfCorner(uint32_t(c1)));
    return std::acos(std::clamp(vDot(n0, n1), -1.0, 1.0));
}

TopologySummary ForgeMesh::summarizeTopology() const {
    TopologySummary s;
    s.points = numPoints();
    s.edges = numEdges();
    s.faces = numFaces();
    s.corners = numCorners();
    for (size_t f = 0; f < s.faces; ++f) {
        const uint32_t deg = faceDegree(uint32_t(f));
        if (deg == 3) ++s.triangles;
        else if (deg == 4) ++s.quads;
        else if (deg > 4) ++s.ngons;
    }
    for (const auto& e : edges) {
        if (e.valence == 1) ++s.boundaryEdges;
        else if (e.valence != 2) ++s.nonManifoldEdges;
    }
    for (size_t p = 0; p < s.points; ++p)
        if (p >= pointFaces.size() || pointFaces[p].empty()) ++s.loosePoints;
    // Also check oriented half-edge consistency: on an orientable manifold, two corners sharing an edge
    // traverse `(v0, v1)` in opposite directions!
    size_t moebiusEdges = 0;
    for (const auto& e : edges) {
        if (e.valence != 2 || e.firstCorner < 0) continue;
        const uint32_t c0 = uint32_t(e.firstCorner);
        const uint32_t c1 = uint32_t(cornerRadialNext[c0]);
        auto nextVert = [&](uint32_t c) {
            auto it = std::upper_bound(faceOffsets.begin(), faceOffsets.end(), c);
            const uint32_t f = uint32_t(std::max<std::ptrdiff_t>(0, (it - faceOffsets.begin()) - 1));
            return cornerVerts[cornerNextInFace(f, c)];
        };
        if (cornerVerts[c0] == cornerVerts[c1] && nextVert(c0) == nextVert(c1)) ++moebiusEdges;
    }
    s.nonManifoldEdges += moebiusEdges;
    s.manifold = (s.nonManifoldEdges == 0 && s.loosePoints == 0);
    s.watertight = (s.manifold && s.boundaryEdges == 0 && s.faces > 0);
    return s;
}

std::string ForgeMesh::attrKey(AttrDomain d, const std::string& attrName) {
    return domainName(d) + ":" + attrName;
}

AttributeLayer& ForgeMesh::ensureAttribute(AttrDomain d, const std::string& attrName, AttrType type) {
    const std::string key = attrKey(d, attrName);
    auto it = attributes.find(key);
    if (it == attributes.end()) {
        AttributeLayer layer;
        layer.name = attrName;
        layer.domain = d;
        layer.type = type;
        layer.resize(domainSize(d));
        it = attributes.emplace(key, std::move(layer)).first;
    } else if (it->second.count() != domainSize(d)) {
        it->second.resize(domainSize(d));
    }
    return it->second;
}

const AttributeLayer* ForgeMesh::findAttribute(AttrDomain d, const std::string& attrName) const {
    const auto it = attributes.find(attrKey(d, attrName));
    return it == attributes.end() ? nullptr : &it->second;
}

AttributeLayer* ForgeMesh::findAttribute(AttrDomain d, const std::string& attrName) {
    const auto it = attributes.find(attrKey(d, attrName));
    return it == attributes.end() ? nullptr : &it->second;
}

bool ForgeMesh::hasAttribute(AttrDomain d, const std::string& attrName) const {
    return findAttribute(d, attrName) != nullptr;
}

AttributeLayer ForgeMesh::convertAttributeDomain(const AttributeLayer& src, AttrDomain targetDomain) const {
    if (src.domain == targetDomain) return src;
    AttributeLayer dst;
    dst.name = src.name;
    dst.domain = targetDomain;
    dst.type = (src.type == AttrType::Bool) ? AttrType::Float : src.type;
    const size_t dstN = domainSize(targetDomain);
    dst.resize(dstN);
    if (src.type == AttrType::String) return dst;

    const int comps = attrComponents(dst.type);
    auto readSrcVal = [&](size_t idx, int c) -> double {
        if (src.type == AttrType::Int || src.type == AttrType::Bool)
            return idx < src.idata.size() ? double(src.idata[idx]) : 0.0;
        const size_t off = idx * size_t(comps) + size_t(c);
        return off < src.fdata.size() ? src.fdata[off] : 0.0;
    };
    auto writeDstVal = [&](size_t idx, int c, double val) {
        if (dst.type == AttrType::Int) dst.idata[idx] = int32_t(std::lround(val));
        else dst.fdata[idx * size_t(comps) + size_t(c)] = val;
    };

    // Convert any domain -> Point first as universal pivot when `src.domain != Point && targetDomain != src.domain`.
    std::vector<double> pointBuf(numPoints() * size_t(comps), 0.0);
    std::vector<double> pointCnt(numPoints(), 0.0);
    if (src.domain == AttrDomain::Point) {
        for (size_t p = 0; p < numPoints(); ++p) {
            for (int c = 0; c < comps; ++c) pointBuf[p * size_t(comps) + size_t(c)] = readSrcVal(p, c);
            pointCnt[p] = 1.0;
        }
    } else if (src.domain == AttrDomain::Corner) {
        for (size_t ci = 0; ci < numCorners(); ++ci) {
            const uint32_t v = cornerVerts[ci];
            for (int c = 0; c < comps; ++c) pointBuf[v * size_t(comps) + size_t(c)] += readSrcVal(ci, c);
            pointCnt[v] += 1.0;
        }
    } else if (src.domain == AttrDomain::Face) {
        for (size_t f = 0; f < numFaces(); ++f) {
            for (uint32_t ci = faceOffsets[f]; ci < faceOffsets[f + 1]; ++ci) {
                const uint32_t v = cornerVerts[ci];
                for (int c = 0; c < comps; ++c) pointBuf[v * size_t(comps) + size_t(c)] += readSrcVal(f, c);
                pointCnt[v] += 1.0;
            }
        }
    } else if (src.domain == AttrDomain::Edge) {
        for (size_t e = 0; e < numEdges(); ++e) {
            for (uint32_t v : {edges[e].v0, edges[e].v1}) {
                for (int c = 0; c < comps; ++c) pointBuf[v * size_t(comps) + size_t(c)] += readSrcVal(e, c);
                pointCnt[v] += 1.0;
            }
        }
    }
    for (size_t p = 0; p < numPoints(); ++p)
        if (pointCnt[p] > 0.0)
            for (int c = 0; c < comps; ++c) pointBuf[p * size_t(comps) + size_t(c)] /= pointCnt[p];

    if (targetDomain == AttrDomain::Point) {
        for (size_t p = 0; p < numPoints(); ++p)
            for (int c = 0; c < comps; ++c) writeDstVal(p, c, pointBuf[p * size_t(comps) + size_t(c)]);
    } else if (targetDomain == AttrDomain::Corner) {
        for (size_t ci = 0; ci < numCorners(); ++ci) {
            const uint32_t v = cornerVerts[ci];
            for (int c = 0; c < comps; ++c) writeDstVal(ci, c, pointBuf[v * size_t(comps) + size_t(c)]);
        }
    } else if (targetDomain == AttrDomain::Face) {
        for (size_t f = 0; f < numFaces(); ++f) {
            const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
            const double inv = e > s ? (1.0 / double(e - s)) : 0.0;
            for (int c = 0; c < comps; ++c) {
                double acc = 0.0;
                for (uint32_t ci = s; ci < e; ++ci) acc += pointBuf[cornerVerts[ci] * size_t(comps) + size_t(c)];
                writeDstVal(f, c, acc * inv);
            }
        }
    } else if (targetDomain == AttrDomain::Edge) {
        for (size_t e = 0; e < numEdges(); ++e) {
            const uint32_t v0 = edges[e].v0, v1 = edges[e].v1;
            for (int c = 0; c < comps; ++c)
                writeDstVal(e, c, 0.5 * (pointBuf[v0 * size_t(comps) + size_t(c)] + pointBuf[v1 * size_t(comps) + size_t(c)]));
        }
    }
    return dst;
}

void ForgeMesh::setRegionMask(AttrDomain d, const std::string& regionName, const std::vector<uint8_t>& mask) {
    AttributeLayer& layer = ensureAttribute(d, "region:" + regionName, AttrType::Bool);
    const size_t n = domainSize(d);
    layer.idata.assign(n, 0);
    for (size_t i = 0; i < std::min(n, mask.size()); ++i) layer.idata[i] = mask[i] ? 1 : 0;
}

std::vector<uint8_t> ForgeMesh::getRegionMask(AttrDomain d, const std::string& regionName) const {
    const size_t n = domainSize(d);
    std::vector<uint8_t> out(n, 0);
    if (const AttributeLayer* exact = findAttribute(d, "region:" + regionName)) {
        for (size_t i = 0; i < std::min(n, exact->idata.size()); ++i) out[i] = exact->idata[i] > 0 ? 1 : 0;
        return out;
    }
    // Automatically convert if the named region lives on a different domain!
    for (AttrDomain other : {AttrDomain::Point, AttrDomain::Edge, AttrDomain::Face, AttrDomain::Corner}) {
        if (other == d) continue;
        if (const AttributeLayer* src = findAttribute(other, "region:" + regionName)) {
            const AttributeLayer conv = convertAttributeDomain(*src, d);
            for (size_t i = 0; i < std::min(n, conv.fdata.size()); ++i) out[i] = conv.fdata[i] >= 0.5 ? 1 : 0;
            return out;
        }
    }
    return out;
}

std::vector<std::string> ForgeMesh::listRegions() const {
    std::vector<std::string> names;
    const std::string prefix = "region:";
    for (const auto& [k, layer] : attributes) {
        if (layer.name.rfind(prefix, 0) == 0) {
            const std::string rn = layer.name.substr(prefix.size());
            if (std::find(names.begin(), names.end(), rn) == names.end()) names.push_back(rn);
        }
    }
    return names;
}

uint32_t ForgeMesh::appendPoint(Vec3 p) {
    const uint32_t idx = uint32_t(positions.size());
    positions.push_back(p);
    if (!skinJoints.empty()) {
        skinJoints.push_back({0, 0, 0, 0});
        skinWeights.push_back({1.f, 0.f, 0.f, 0.f});
    }
    for (auto& [k, layer] : attributes)
        if (layer.domain == AttrDomain::Point) layer.resize(positions.size());
    modified = true;
    return idx;
}

uint32_t ForgeMesh::appendInterpolatedPoint(const std::vector<std::pair<uint32_t, double>>& sources) {
    Vec3 pos{};
    double wSum = 0.0;
    for (const auto& [vi, w] : sources) {
        if (vi < positions.size()) {
            pos = vAdd(pos, vScale(positions[vi], w));
            wSum += w;
        }
    }
    if (std::abs(wSum) > 1e-12) pos = vScale(pos, 1.0 / wSum);
    const uint32_t newIdx = uint32_t(positions.size());
    positions.push_back(pos);

    if (!skinJoints.empty() && skinWeights.size() + 1 == positions.size()) {
        std::map<uint16_t, double> jointAcc;
        for (const auto& [vi, w] : sources) {
            if (vi >= skinJoints.size() || w <= 0.0) continue;
            for (int k = 0; k < 4; ++k)
                if (skinWeights[vi][size_t(k)] > 1e-7f)
                    jointAcc[skinJoints[vi][size_t(k)]] += w * double(skinWeights[vi][size_t(k)]);
        }
        std::vector<std::pair<double, uint16_t>> ranked;
        for (const auto& [j, val] : jointAcc) ranked.push_back({val, j});
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::array<uint16_t, 4> jOut{0, 0, 0, 0};
        std::array<float, 4> wOut{0.f, 0.f, 0.f, 0.f};
        double topSum = 0.0;
        for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) topSum += ranked[k].first;
        if (topSum > 1e-12) {
            for (size_t k = 0; k < std::min<size_t>(4, ranked.size()); ++k) {
                jOut[k] = ranked[k].second;
                wOut[k] = float(ranked[k].first / topSum);
            }
        } else {
            wOut[0] = 1.f;
        }
        skinJoints.push_back(jOut);
        skinWeights.push_back(wOut);
    }

    for (auto& [k, layer] : attributes) {
        if (layer.domain != AttrDomain::Point) continue;
        const size_t prevN = positions.size() - 1;
        layer.resize(positions.size());
        if (layer.type == AttrType::Int || layer.type == AttrType::Bool) {
            double acc = 0.0;
            for (const auto& [vi, w] : sources)
                if (vi < prevN) acc += w * double(layer.idata[vi]);
            layer.idata[newIdx] = (layer.type == AttrType::Bool)
                                      ? ((wSum > 0 && acc / wSum >= 0.5) ? 1 : 0)
                                      : int32_t(std::lround(wSum > 0 ? acc / wSum : 0.0));
        } else if (layer.type != AttrType::String) {
            const int comps = attrComponents(layer.type);
            for (int c = 0; c < comps; ++c) {
                double acc = 0.0;
                for (const auto& [vi, w] : sources)
                    if (vi < prevN) acc += w * layer.fdata[vi * size_t(comps) + size_t(c)];
                layer.fdata[newIdx * size_t(comps) + size_t(c)] = wSum > 0.0 ? (acc / wSum) : 0.0;
            }
        }
    }
    modified = true;
    return newIdx;
}

uint32_t ForgeMesh::appendFace(const std::vector<uint32_t>& verts, const std::string& material) {
    if (verts.size() < 3) throw std::invalid_argument("ForgeMesh::appendFace requires >= 3 vertices");
    const uint32_t fIdx = uint32_t(numFaces());
    for (uint32_t v : verts) cornerVerts.push_back(v);
    faceOffsets.push_back(uint32_t(cornerVerts.size()));
    for (auto& [k, layer] : attributes) {
        if (layer.domain == AttrDomain::Face) layer.resize(numFaces());
        else if (layer.domain == AttrDomain::Corner) layer.resize(numCorners());
    }
    if (!material.empty()) {
        auto& matLayer = ensureAttribute(AttrDomain::Face, "material", AttrType::String);
        matLayer.sdata[fIdx] = material;
    }
    modified = true;
    return fIdx;
}

ForgeMesh ForgeMesh::fromMesh(const Mesh& triMesh, const std::string& meshName) {
    ForgeMesh fm;
    fm.name = meshName;
    fm.positions = triMesh.positions;
    const size_t nTris = triMesh.triangles.size() / 3;
    fm.faceOffsets.resize(nTris + 1);
    fm.cornerVerts = triMesh.triangles;
    for (size_t t = 0; t <= nTris; ++t) fm.faceOffsets[t] = uint32_t(t * 3);

    if (!triMesh.faceMaterials.empty()) {
        auto& mat = fm.ensureAttribute(AttrDomain::Face, "material", AttrType::String);
        for (size_t t = 0; t < std::min(nTris, triMesh.faceMaterials.size()); ++t) mat.sdata[t] = triMesh.faceMaterials[t];
    }
    if (!triMesh.faceIDs.empty()) {
        auto& fid = fm.ensureAttribute(AttrDomain::Face, "face_id", AttrType::Int);
        for (size_t t = 0; t < std::min(nTris, triMesh.faceIDs.size()); ++t) fid.idata[t] = int32_t(triMesh.faceIDs[t]);
    }
    if (!triMesh.cutFaces.empty()) {
        auto& cut = fm.ensureAttribute(AttrDomain::Face, "cut_face", AttrType::Bool);
        for (size_t t = 0; t < std::min(nTris, triMesh.cutFaces.size()); ++t) cut.idata[t] = triMesh.cutFaces[t] ? 1 : 0;
    }
    if (triMesh.vertexColors.size() == triMesh.positions.size()) {
        auto& col = fm.ensureAttribute(AttrDomain::Point, "color", AttrType::Vec3);
        for (size_t i = 0; i < triMesh.positions.size(); ++i) {
            col.fdata[3 * i] = triMesh.vertexColors[i][0];
            col.fdata[3 * i + 1] = triMesh.vertexColors[i][1];
            col.fdata[3 * i + 2] = triMesh.vertexColors[i][2];
        }
    }
    fm.buildTopology();
    fm.modified = false;
    return fm;
}

Mesh ForgeMesh::toMesh() const {
    Mesh out;
    out.positions = positions;
    const size_t nf = numFaces();
    const auto* matAttr = findAttribute(AttrDomain::Face, "material");
    const auto* fidAttr = findAttribute(AttrDomain::Face, "face_id");
    const auto* cutAttr = findAttribute(AttrDomain::Face, "cut_face");
    // A quad's diagonal must not already be an edge of the mesh or another quad's diagonal (two quads sharing two
    // opposite corners would otherwise put four triangles on one edge).
    std::unordered_set<uint64_t> taken;
    auto edgeKey = [](uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); };
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t c = faceOffsets[f]; c < faceOffsets[f + 1]; ++c)
            taken.insert(edgeKey(cornerVerts[c], cornerVerts[c + 1 < faceOffsets[f + 1] ? c + 1 : faceOffsets[f]]));

    for (size_t f = 0; f < nf; ++f) {
        const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
        const uint32_t deg = e - s;
        if (deg < 3) continue;
        auto pushTri = [&](uint32_t a, uint32_t b, uint32_t c) {
            out.triangles.push_back(a);
            out.triangles.push_back(b);
            out.triangles.push_back(c);
            if (matAttr && f < matAttr->sdata.size()) out.faceMaterials.push_back(matAttr->sdata[f]);
            if (fidAttr && f < fidAttr->idata.size()) out.faceIDs.push_back(uint32_t(fidAttr->idata[f]));
            if (cutAttr && f < cutAttr->idata.size()) out.cutFaces.push_back(uint8_t(cutAttr->idata[f] ? 1 : 0));
        };
        if (deg == 3) {
            pushTri(cornerVerts[s], cornerVerts[s + 1], cornerVerts[s + 2]);
        } else if (deg == 4) {
            // Choose shorter quad diagonal for clean planar/curved quad triangulation.
            const uint32_t v0 = cornerVerts[s], v1 = cornerVerts[s + 1], v2 = cornerVerts[s + 2], v3 = cornerVerts[s + 3];
            const double d02 = vLen(vSub(positions[v0], positions[v2]));
            const double d13 = vLen(vSub(positions[v1], positions[v3]));
            bool use02 = d02 <= d13;
            const bool free02 = !taken.count(edgeKey(v0, v2)), free13 = !taken.count(edgeKey(v1, v3));
            if (use02 && !free02 && free13) use02 = false;
            else if (!use02 && !free13 && free02) use02 = true;
            taken.insert(use02 ? edgeKey(v0, v2) : edgeKey(v1, v3));
            if (use02) {
                pushTri(v0, v1, v2);
                pushTri(v0, v2, v3);
            } else {
                pushTri(v0, v1, v3);
                pushTri(v1, v2, v3);
            }
        } else {
            // Ear-clipping / fan fallback projected onto Newell normal plane for n-gons (`deg >= 5`).
            const Vec3 fn = faceNormal(uint32_t(f));
            Vec3 ref = std::abs(fn.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
            const Vec3 uAx = vUnit(vCross(ref, fn));
            const Vec3 vAx = vCross(fn, uAx);
            std::vector<uint32_t> poly(deg);
            for (uint32_t k = 0; k < deg; ++k) poly[k] = cornerVerts[s + k];
            auto proj2D = [&](uint32_t vi) -> std::array<double, 2> {
                return {vDot(positions[vi], uAx), vDot(positions[vi], vAx)};
            };
            int guard = 0;
            while (poly.size() > 3 && guard++ < int(deg * deg + 8)) {
                bool clipped = false;
                const size_t m = poly.size();
                for (size_t i = 0; i < m; ++i) {
                    const uint32_t ia = poly[(i + m - 1) % m], ib = poly[i], ic = poly[(i + 1) % m];
                    const auto A = proj2D(ia), B = proj2D(ib), C = proj2D(ic);
                    const double crossZ = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]);
                    if (crossZ <= 1e-12) continue;
                    bool anyInside = false;
                    for (size_t j = 0; j < m; ++j) {
                        const uint32_t vp = poly[j];
                        if (vp == ia || vp == ib || vp == ic) continue;
                        const auto P = proj2D(vp);
                        const double c1 = (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0]);
                        const double c2 = (C[0] - B[0]) * (P[1] - B[1]) - (C[1] - B[1]) * (P[0] - B[0]);
                        const double c3 = (A[0] - C[0]) * (P[1] - C[1]) - (A[1] - C[1]) * (P[0] - C[0]);
                        if (c1 >= -1e-10 && c2 >= -1e-10 && c3 >= -1e-10) {
                            anyInside = true;
                            break;
                        }
                    }
                    if (!anyInside) {
                        pushTri(ia, ib, ic);
                        poly.erase(poly.begin() + std::ptrdiff_t(i));
                        clipped = true;
                        break;
                    }
                }
                if (!clipped) {
                    pushTri(poly[0], poly[1], poly[2]);
                    poly.erase(poly.begin() + 1);
                }
            }
            if (poly.size() == 3) pushTri(poly[0], poly[1], poly[2]);
        }
    }
    if (const auto* col = findAttribute(AttrDomain::Point, "color")) {
        if (col->count() == positions.size() && attrComponents(col->type) >= 3) {
            const int comps = attrComponents(col->type);
            out.vertexColors.resize(positions.size());
            for (size_t i = 0; i < positions.size(); ++i) {
                out.vertexColors[i] = {float(col->fdata[i * size_t(comps)]),
                                       float(col->fdata[i * size_t(comps) + 1]),
                                       float(col->fdata[i * size_t(comps) + 2])};
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Multi-Layer GLB Bridge (`ForgeScene`)
// ---------------------------------------------------------------------------

ForgeScene ForgeScene::loadGLB(const std::string& path) {
    ForgeScene scene;
    scene.sourcePath = path;
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::invalid_argument("Cannot open GLB " + path);
        scene.originalBytes.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    glbedit::Editor ed(path);
    scene.gltfJson = ed.json;
    const auto& meshes = ed.json.value("meshes", J::array());

    for (size_t mi = 0; mi < meshes.size(); ++mi) {
        const auto& mJson = meshes[mi];
        const std::string mName = mJson.value("name", "mesh_" + std::to_string(mi));
        const auto& prims = mJson.value("primitives", J::array());
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            const auto& prim = prims[pi];
            if (prim.value("mode", 4) != 4 || !prim.contains("attributes") || !prim["attributes"].contains("POSITION"))
                continue;
            ForgeSceneLayer layer;
            layer.meshIndex = int(mi);
            layer.primitiveIndex = int(pi);
            layer.name = prims.size() == 1 ? mName : (mName + "." + std::to_string(pi));
            ForgeMesh& fm = layer.mesh;
            fm.name = layer.name;

            const auto& attrs = prim.at("attributes");
            const auto posS = ed.read(attrs.at("POSITION"));
            fm.positions.resize(posS.count);
            for (size_t i = 0; i < posS.count; ++i)
                fm.positions[i] = {posS.at(i, 0), posS.at(i, 1), posS.at(i, 2)};

            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim.at("indices"));
                const size_t nTris = idxS.count / 3;
                fm.faceOffsets.resize(nTris + 1);
                fm.cornerVerts.resize(nTris * 3);
                for (size_t t = 0; t <= nTris; ++t) fm.faceOffsets[t] = uint32_t(t * 3);
                for (size_t k = 0; k < nTris * 3; ++k) fm.cornerVerts[k] = uint32_t(idxS.at(k, 0));
            } else {
                const size_t nTris = posS.count / 3;
                fm.faceOffsets.resize(nTris + 1);
                fm.cornerVerts.resize(nTris * 3);
                for (size_t t = 0; t <= nTris; ++t) fm.faceOffsets[t] = uint32_t(t * 3);
                for (size_t k = 0; k < nTris * 3; ++k) fm.cornerVerts[k] = uint32_t(k);
            }

            if (attrs.contains("NORMAL")) {
                const auto nrmS = ed.read(attrs.at("NORMAL"));
                auto& nAttr = fm.ensureAttribute(AttrDomain::Point, "normal", AttrType::Vec3);
                for (size_t i = 0; i < std::min(posS.count, nrmS.count); ++i)
                    for (int c = 0; c < 3; ++c) nAttr.fdata[3 * i + size_t(c)] = nrmS.at(i, c);
                layer.origNormalsF = nAttr.fdata;
                layer.hadOrigNormals = true;
            }
            if (attrs.contains("TANGENT")) {
                const auto tanS = ed.read(attrs.at("TANGENT"));
                auto& tAttr = fm.ensureAttribute(AttrDomain::Point, "tangent", AttrType::Vec4);
                for (size_t i = 0; i < std::min(posS.count, tanS.count); ++i)
                    for (int c = 0; c < 4; ++c) tAttr.fdata[4 * i + size_t(c)] = tanS.at(i, c);
                layer.origTangentsF = tAttr.fdata;
                layer.hadOrigTangents = true;
            }
            if (attrs.contains("TEXCOORD_0")) {
                const auto uvS = ed.read(attrs.at("TEXCOORD_0"));
                auto& uAttr = fm.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2);
                for (size_t i = 0; i < std::min(posS.count, uvS.count); ++i)
                    for (int c = 0; c < 2; ++c) uAttr.fdata[2 * i + size_t(c)] = uvS.at(i, c);
                layer.origUvF = uAttr.fdata;
                layer.hadOrigUv = true;
            }
            if (attrs.contains("TEXCOORD_1")) {
                const auto uv1S = ed.read(attrs.at("TEXCOORD_1"));
                auto& u1Attr = fm.ensureAttribute(AttrDomain::Point, "uv1", AttrType::Vec2);
                for (size_t i = 0; i < std::min(posS.count, uv1S.count); ++i)
                    for (int c = 0; c < 2; ++c) u1Attr.fdata[2 * i + size_t(c)] = uv1S.at(i, c);
                layer.origUv1F = u1Attr.fdata;
                layer.hadOrigUv1 = true;
            }
            if (attrs.contains("COLOR_0")) {
                const auto colS = ed.read(attrs.at("COLOR_0"));
                const int comps = std::min(4, colS.components);
                auto& cAttr = fm.ensureAttribute(AttrDomain::Point, "color", comps == 4 ? AttrType::Vec4 : AttrType::Vec3);
                for (size_t i = 0; i < std::min(posS.count, colS.count); ++i)
                    for (int c = 0; c < comps; ++c) cAttr.fdata[size_t(comps) * i + size_t(c)] = colS.at(i, c);
                layer.origColorF = cAttr.fdata;
                layer.hadOrigColor = true;
            }
            if (attrs.contains("JOINTS_0") && attrs.contains("WEIGHTS_0")) {
                const auto jS = ed.read(attrs.at("JOINTS_0"));
                const auto wS = ed.read(attrs.at("WEIGHTS_0"));
                fm.skinJoints.resize(posS.count, {0, 0, 0, 0});
                fm.skinWeights.resize(posS.count, {1.f, 0.f, 0.f, 0.f});
                for (size_t i = 0; i < std::min({posS.count, jS.count, wS.count}); ++i) {
                    for (int k = 0; k < 4; ++k) {
                        fm.skinJoints[i][size_t(k)] = uint16_t(std::lround(jS.at(i, k)));
                        fm.skinWeights[i][size_t(k)] = float(wS.at(i, k));
                    }
                }
                layer.origSkinJoints = fm.skinJoints;
                layer.origSkinWeights = fm.skinWeights;
                layer.hadOrigSkin = true;
            }
            layer.origPositions = fm.positions;
            layer.origFaceOffsets = fm.faceOffsets;
            layer.origCornerVerts = fm.cornerVerts;
            if (mJson.contains("extras") && mJson["extras"].is_object() && mJson["extras"].contains("forge_regions")) {
                const auto& regs = mJson["extras"]["forge_regions"];
                if (regs.is_object()) {
                    for (auto it = regs.begin(); it != regs.end(); ++it) {
                        const AttrDomain dom = parseDomain(it.value().value("domain", std::string("point")));
                        std::vector<uint8_t> mask(fm.domainSize(dom), 0);
                        for (const auto& idxV : it.value().value("indices", J::array())) {
                            const size_t idx = idxV.get<size_t>();
                            if (idx < mask.size()) mask[idx] = 1;
                        }
                        fm.setRegionMask(dom, it.key(), mask);
                    }
                }
            }
            fm.buildTopology();
            fm.modified = false;
            scene.layers.push_back(std::move(layer));
        }
    }
    applyForgeMeshSidecar(scene, path); // quads, creases, masks, levels kept in NAME.forgemesh
    return scene;
}

ForgeSceneLayer* ForgeScene::findLayer(const std::string& name) {
    for (auto& l : layers)
        if (l.name == name) return &l;
    return nullptr;
}

const ForgeSceneLayer* ForgeScene::findLayer(const std::string& name) const {
    for (const auto& l : layers)
        if (l.name == name) return &l;
    return nullptr;
}

void ForgeScene::saveGLB(const std::string& outPath) const {
    const ForgeMeshSidecarOnSave forgeMeshSidecar(*this, outPath); // writes NAME.forgemesh on every normal return
    namespace fs = std::filesystem;
    if (const auto p = fs::path(outPath).parent_path(); !p.empty()) fs::create_directories(p);

    bool anyModified = false;
    for (const auto& l : layers)
        if (l.mesh.modified) anyModified = true;

    // Additive lossless invariant: if no layer was modified, preserve exact source GLB bytes!
    if (!anyModified && !originalBytes.empty()) {
        std::ofstream out(outPath, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write " + outPath);
        out.write(reinterpret_cast<const char*>(originalBytes.data()), std::streamsize(originalBytes.size()));
        return;
    }

    glbedit::Editor ed = sourcePath.empty() ? glbedit::Editor() : glbedit::Editor(sourcePath);
    if (sourcePath.empty()) {
        for (size_t i = 0; i < layers.size(); ++i) {
            const std::string lname = layers[i].name.empty() ? ("mesh_" + std::to_string(i)) : layers[i].name;
            ed.json["meshes"].push_back(J::object({
                {"name", lname},
                {"primitives", J::array({J::object({{"attributes", J::object()}, {"mode", 4}})})},
            }));
            ed.json["nodes"].push_back(J::object({{"name", lname}, {"mesh", i}}));
            ed.json["scenes"][0]["nodes"].push_back(i);
        }
    }
    // Minimal-arc rotation transporting unit vector `from` -> `to` applied to `v`
    auto rotateVecFromTo = [](Vec3 from, Vec3 to, Vec3 v) -> Vec3 {
        const double d = std::clamp(vDot(from, to), -1.0, 1.0);
        if (d > 1.0 - 1e-12) return v;
        if (d < -1.0 + 1e-9) {
            const Vec3 ortho = vUnit(std::abs(from.x) < 0.9 ? vCross(from, Vec3{1, 0, 0}) : vCross(from, Vec3{0, 1, 0}));
            return vSub(vScale(ortho, 2.0 * vDot(ortho, v)), v);
        }
        // Rodrigues / quaternion minimal-arc formula:
        const Vec3 axis = vCross(from, to); // |axis| = sin(theta), d = cos(theta)
        const Vec3 t = vScale(vCross(axis, v), 2.0 / (1.0 + d));
        return vAdd(v, vAdd(vScale(t, 0.5 * (1.0 + d)), vScale(vCross(axis, t), 0.5)));
    };

    // Position-welded geometric normals across coincident UV-seam vertices (respecting intentional hard creases)
    auto computeWeldedGeomNormals = [](const std::vector<Vec3>& pos,
                                       const std::vector<uint32_t>& fOff,
                                       const std::vector<uint32_t>& cVerts,
                                       const std::vector<double>* origNrm) -> std::vector<Vec3> {
        const size_t n = pos.size();
        std::vector<Vec3> rawAcc(n, {0, 0, 0});
        const size_t nf = fOff.empty() ? 0 : (fOff.size() - 1);
        for (size_t f = 0; f < nf; ++f) {
            const uint32_t s = fOff[f], e = fOff[f + 1];
            const uint32_t deg = e - s;
            if (deg < 3) continue;
            Vec3 fn{};
            for (uint32_t i = 0; i < deg; ++i) {
                const Vec3& a = pos[cVerts[s + i]];
                const Vec3& b = pos[cVerts[s + (i + 1) % deg]];
                fn.x += (a.y - b.y) * (a.z + b.z);
                fn.y += (a.z - b.z) * (a.x + b.x);
                fn.z += (a.x - b.x) * (a.y + b.y);
            }
            const double fl = vLen(fn);
            if (fl <= 1e-18) continue;
            const Vec3 ufn = vScale(fn, 1.0 / fl);
            for (uint32_t i = 0; i < deg; ++i) {
                const uint32_t prev = cVerts[s + (i + deg - 1) % deg];
                const uint32_t curr = cVerts[s + i];
                const uint32_t next = cVerts[s + (i + 1) % deg];
                const Vec3 e1 = vUnit(vSub(pos[prev], pos[curr]));
                const Vec3 e2 = vUnit(vSub(pos[next], pos[curr]));
                const double w = std::max(1e-4, std::acos(std::clamp(vDot(e1, e2), -1.0, 1.0)));
                rawAcc[curr] = vAdd(rawAcc[curr], vScale(ufn, w));
            }
        }
        // Group coincident 3D vertices (`1e-6 m` cells) so UV-split vertices share smooth geometric normals
        // unless their authored original normals already formed a sharp split (`dot < 0.5` ~ 60 deg).
        struct QKey {
            int64_t x, y, z;
            bool operator<(const QKey& o) const {
                return std::tie(x, y, z) < std::tie(o.x, o.y, o.z);
            }
        };
        std::map<QKey, std::vector<uint32_t>> buckets;
        for (size_t i = 0; i < n; ++i) {
            buckets[{int64_t(std::llround(pos[i].x * 1e6)),
                     int64_t(std::llround(pos[i].y * 1e6)),
                     int64_t(std::llround(pos[i].z * 1e6))}].push_back(uint32_t(i));
        }
        std::vector<Vec3> out(n, {0, 1, 0});
        for (const auto& [k, grp] : buckets) {
            if (grp.size() == 1) {
                out[grp[0]] = vUnit(rawAcc[grp[0]]);
                continue;
            }
            for (uint32_t vi : grp) {
                Vec3 sum = rawAcc[vi];
                const bool hasViOrig = origNrm && (3 * size_t(vi) + 2 < origNrm->size());
                const Vec3 nVi = hasViOrig ? Vec3{(*origNrm)[3 * vi], (*origNrm)[3 * vi + 1], (*origNrm)[3 * vi + 2]}
                                           : vUnit(rawAcc[vi]);
                for (uint32_t vj : grp) {
                    if (vj == vi) continue;
                    const bool hasVjOrig = origNrm && (3 * size_t(vj) + 2 < origNrm->size());
                    const Vec3 nVj = hasVjOrig ? Vec3{(*origNrm)[3 * vj], (*origNrm)[3 * vj + 1], (*origNrm)[3 * vj + 2]}
                                               : vUnit(rawAcc[vj]);
                    if (vDot(nVi, nVj) > 0.5) sum = vAdd(sum, rawAcc[vj]);
                }
                out[vi] = vUnit(sum);
            }
        }
        return out;
    };

    // New layers (separated parts): a new mesh copying the template mesh's primitive settings, and a node copying the
    // template node (skin, transform), added next to it.
    std::vector<size_t> newMeshIdx(layers.size(), 0);
    if (!sourcePath.empty())
        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& l = layers[li];
            if (l.meshIndex >= 0) continue;
            const int tmpl = l.newFromMeshIndex;
            if (tmpl < 0 || size_t(tmpl) >= ed.json.at("meshes").size())
                throw std::runtime_error("saveGLB: new layer '" + l.name + "' has no template mesh");
            J prim = J::object({{"attributes", J::object()}, {"mode", 4}});
            const J& tp = ed.json["meshes"][size_t(tmpl)]["primitives"][0];
            if (tp.contains("material")) prim["material"] = tp["material"];
            newMeshIdx[li] = ed.json["meshes"].size();
            ed.json["meshes"].push_back(J::object({{"name", l.name}, {"primitives", J::array({prim})}}));
            J node = J::object({{"name", l.name}, {"mesh", newMeshIdx[li]}});
            int parentOfTemplate = -1;
            size_t templateNode = SIZE_MAX;
            auto& nodes = ed.json["nodes"];
            for (size_t ni = 0; ni < nodes.size(); ++ni)
                if (nodes[ni].value("mesh", -1) == tmpl) templateNode = ni;
            if (templateNode != SIZE_MAX) {
                for (const char* k : {"skin", "translation", "rotation", "scale", "matrix"})
                    if (nodes[templateNode].contains(k)) node[k] = nodes[templateNode][k];
                for (size_t ni = 0; ni < nodes.size(); ++ni)
                    for (const auto& ch : nodes[ni].value("children", J::array()))
                        if (ch.get<size_t>() == templateNode) parentOfTemplate = int(ni);
            }
            const size_t nodeIdx = nodes.size();
            nodes.push_back(node);
            if (parentOfTemplate >= 0) nodes[size_t(parentOfTemplate)]["children"].push_back(nodeIdx);
            else ed.json["scenes"][size_t(ed.json.value("scene", 0))]["nodes"].push_back(nodeIdx);
        }

    for (size_t li = 0; li < layers.size(); ++li) {
        const auto& l = layers[li];
        if (!sourcePath.empty() && !l.mesh.modified && l.meshIndex >= 0) continue;
        const size_t useMeshIdx = sourcePath.empty() ? li : (l.meshIndex >= 0 ? size_t(l.meshIndex) : newMeshIdx[li]);
        const size_t usePrimIdx = sourcePath.empty() || l.meshIndex < 0 ? 0 : size_t(l.primitiveIndex);
        auto& mJson = ed.json.at("meshes").at(useMeshIdx);
        auto& prim = mJson.at("primitives").at(usePrimIdx);
        auto& attrs = prim["attributes"];
        const size_t np = l.mesh.numPoints();

        const bool hasBaseline = !sourcePath.empty() && !l.origPositions.empty();
        const bool sameTopology = hasBaseline &&
                                  l.mesh.numPoints() == l.origPositions.size() &&
                                  l.mesh.faceOffsets == l.origFaceOffsets &&
                                  l.mesh.cornerVerts == l.origCornerVerts;
        bool samePositions = sameTopology;
        if (sameTopology) {
            for (size_t i = 0; i < np; ++i) {
                if (l.mesh.positions[i].x != l.origPositions[i].x ||
                    l.mesh.positions[i].y != l.origPositions[i].y ||
                    l.mesh.positions[i].z != l.origPositions[i].z) {
                    samePositions = false;
                    break;
                }
            }
        }

        const auto* customN = l.mesh.findAttribute(AttrDomain::Point, "normal");
        const bool hasLockedCustomN = customN && customN->count() == np && l.mesh.hasAttribute(AttrDomain::Point, "custom_normals_locked");
        const bool normalExplicitlyEdited = hasLockedCustomN ||
                                            (sameTopology && l.hadOrigNormals && customN && customN->fdata != l.origNormalsF);

        const auto* uvAttr = l.mesh.findAttribute(AttrDomain::Point, "uv");
        const bool uvChanged = !sameTopology || (uvAttr ? (!l.hadOrigUv || uvAttr->fdata != l.origUvF) : l.hadOrigUv);

        const auto* uv1Attr = l.mesh.findAttribute(AttrDomain::Point, "uv1");
        const bool uv1Changed = !sameTopology || (uv1Attr ? (!l.hadOrigUv1 || uv1Attr->fdata != l.origUv1F) : l.hadOrigUv1);

        const auto* tanAttr = l.mesh.findAttribute(AttrDomain::Point, "tangent");
        const bool tanExplicitlyEdited = !sameTopology || (tanAttr && l.hadOrigTangents && tanAttr->fdata != l.origTangentsF);

        const auto* colAttr = l.mesh.findAttribute(AttrDomain::Point, "color");
        const bool colChanged = !sameTopology || (colAttr ? (!l.hadOrigColor || colAttr->fdata != l.origColorF) : l.hadOrigColor);

        const bool hasSkinNow = (l.mesh.skinJoints.size() == np && l.mesh.skinWeights.size() == np);
        const bool skinChanged = !sameTopology || (hasSkinNow != l.hadOrigSkin) ||
                                 (hasSkinNow && (l.mesh.skinJoints != l.origSkinJoints || l.mesh.skinWeights != l.origSkinWeights));

        // 1. POSITION & indices: leave untouched if positions/topology did not change!
        if (!samePositions) {
            std::vector<float> posF(np * 3);
            for (size_t i = 0; i < np; ++i) {
                posF[3 * i] = float(l.mesh.positions[i].x);
                posF[3 * i + 1] = float(l.mesh.positions[i].y);
                posF[3 * i + 2] = float(l.mesh.positions[i].z);
            }
            attrs["POSITION"] = ed.addFloats(posF, "VEC3", 34962, true);
        }
        if (!sameTopology) {
            const Mesh tri = l.mesh.toMesh();
            prim["indices"] = ed.addIndices(tri.triangles, np);
        }

        // 2. NORMAL & TANGENT: protect approved shading on unedited meshes & unedited regions!
        const bool needNormalWrite = sourcePath.empty() || !samePositions || !sameTopology || normalExplicitlyEdited || !attrs.contains("NORMAL");
        std::vector<float> nrmF;
        std::vector<uint8_t> vertShadingTouched(np, 0);
        if (needNormalWrite) {
            nrmF.resize(np * 3);
            if (normalExplicitlyEdited && customN && customN->count() == np) {
                for (size_t i = 0; i < np; ++i) {
                    nrmF[3 * i] = float(customN->fdata[3 * i]);
                    nrmF[3 * i + 1] = float(customN->fdata[3 * i + 1]);
                    nrmF[3 * i + 2] = float(customN->fdata[3 * i + 2]);
                    vertShadingTouched[i] = 1;
                }
            } else if (sameTopology && l.hadOrigNormals && l.origNormalsF.size() == np * 3) {
                // Regional deformation (`sculpt`, `smooth`, `deform`, `shrinkwrap`):
                // Preserve exact original normals on all vertices whose incident faces did not move,
                // and parallel-transport original normals on moved faces across UV-seam-welded geometric normals!
                const size_t nf = l.mesh.numFaces();
                for (size_t f = 0; f < nf; ++f) {
                    const uint32_t s = l.mesh.faceOffsets[f], e = l.mesh.faceOffsets[f + 1];
                    bool moved = false;
                    for (uint32_t c = s; c < e; ++c) {
                        const uint32_t v = l.mesh.cornerVerts[c];
                        if (vLen(vSub(l.mesh.positions[v], l.origPositions[v])) > 1e-12) {
                            moved = true;
                            break;
                        }
                    }
                    if (moved) {
                        for (uint32_t c = s; c < e; ++c) vertShadingTouched[l.mesh.cornerVerts[c]] = 1;
                    }
                }
                const std::vector<Vec3> oldGeomN = computeWeldedGeomNormals(l.origPositions, l.origFaceOffsets, l.origCornerVerts, &l.origNormalsF);
                const std::vector<Vec3> newGeomN = computeWeldedGeomNormals(l.mesh.positions, l.mesh.faceOffsets, l.mesh.cornerVerts, &l.origNormalsF);
                for (size_t i = 0; i < np; ++i) {
                    const Vec3 origN{l.origNormalsF[3 * i], l.origNormalsF[3 * i + 1], l.origNormalsF[3 * i + 2]};
                    if (!vertShadingTouched[i]) {
                        nrmF[3 * i] = float(origN.x);
                        nrmF[3 * i + 1] = float(origN.y);
                        nrmF[3 * i + 2] = float(origN.z);
                    } else {
                        const Vec3 rotN = vUnit(rotateVecFromTo(oldGeomN[i], newGeomN[i], origN));
                        nrmF[3 * i] = float(rotN.x);
                        nrmF[3 * i + 1] = float(rotN.y);
                        nrmF[3 * i + 2] = float(rotN.z);
                    }
                }
            } else if (!sameTopology && l.hadOrigNormals) {
                // Topological edit (`extrude_faces`, `loop_cut`, `subdivide`, etc.):
                // Preserve original normals verbatim on surviving vertices whose incident face ring is unchanged!
                const size_t origNp = l.origPositions.size();
                std::vector<std::vector<std::vector<uint32_t>>> origRings(origNp), curRings(std::min(np, origNp));
                for (size_t f = 0; f + 1 < l.origFaceOffsets.size(); ++f) {
                    std::vector<uint32_t> fv(l.origCornerVerts.begin() + l.origFaceOffsets[f],
                                             l.origCornerVerts.begin() + l.origFaceOffsets[f + 1]);
                    for (uint32_t v : fv) if (v < origNp) origRings[v].push_back(fv);
                }
                for (size_t f = 0; f < l.mesh.numFaces(); ++f) {
                    std::vector<uint32_t> fv(l.mesh.cornerVerts.begin() + l.mesh.faceOffsets[f],
                                             l.mesh.cornerVerts.begin() + l.mesh.faceOffsets[f + 1]);
                    for (uint32_t v : fv) if (v < curRings.size()) curRings[v].push_back(fv);
                }
                const std::vector<Vec3> weldN = computeWeldedGeomNormals(l.mesh.positions, l.mesh.faceOffsets, l.mesh.cornerVerts,
                                                                         np == origNp ? &l.origNormalsF : nullptr);
                for (size_t i = 0; i < np; ++i) {
                    bool ringUnchanged = false;
                    if (i < curRings.size() && !origRings[i].empty() &&
                        vLen(vSub(l.mesh.positions[i], l.origPositions[i])) <= 1e-12 &&
                        curRings[i].size() == origRings[i].size()) {
                        auto a = origRings[i], b = curRings[i];
                        std::sort(a.begin(), a.end());
                        std::sort(b.begin(), b.end());
                        if (a == b) {
                            ringUnchanged = true;
                            for (const auto& fv : b) {
                                for (uint32_t u : fv) {
                                    if (u >= origNp || vLen(vSub(l.mesh.positions[u], l.origPositions[u])) > 1e-12) {
                                        ringUnchanged = false;
                                        break;
                                    }
                                }
                                if (!ringUnchanged) break;
                            }
                        }
                    }
                    if (ringUnchanged && 3 * i + 2 < l.origNormalsF.size()) {
                        nrmF[3 * i] = float(l.origNormalsF[3 * i]);
                        nrmF[3 * i + 1] = float(l.origNormalsF[3 * i + 1]);
                        nrmF[3 * i + 2] = float(l.origNormalsF[3 * i + 2]);
                    } else {
                        vertShadingTouched[i] = 1;
                        nrmF[3 * i] = float(weldN[i].x);
                        nrmF[3 * i + 1] = float(weldN[i].y);
                        nrmF[3 * i + 2] = float(weldN[i].z);
                    }
                }
            } else {
                const std::vector<Vec3> calcN = l.mesh.computePointNormals();
                for (size_t i = 0; i < np; ++i) {
                    vertShadingTouched[i] = 1;
                    nrmF[3 * i] = float(calcN[i].x);
                    nrmF[3 * i + 1] = float(calcN[i].y);
                    nrmF[3 * i + 2] = float(calcN[i].z);
                }
            }
            attrs["NORMAL"] = ed.addFloats(nrmF, "VEC3", 34962);
        }

        // 3. UV0 / UV1 / TANGENT: only update when modified!
        if (uvChanged) {
            if (uvAttr && uvAttr->count() == np) {
                std::vector<float> uvF(np * 2);
                for (size_t i = 0; i < np * 2; ++i) uvF[i] = float(uvAttr->fdata[i]);
                attrs["TEXCOORD_0"] = ed.addFloats(uvF, "VEC2", 34962);
            } else {
                attrs.erase("TEXCOORD_0");
                attrs.erase("TANGENT");
            }
        }
        if (uv1Changed) {
            if (uv1Attr && uv1Attr->count() == np) {
                std::vector<float> uv1F(np * 2);
                for (size_t i = 0; i < np * 2; ++i) uv1F[i] = float(uv1Attr->fdata[i]);
                attrs["TEXCOORD_1"] = ed.addFloats(uv1F, "VEC2", 34962);
            } else {
                attrs.erase("TEXCOORD_1");
            }
        }
        if (attrs.contains("TANGENT") && (needNormalWrite || tanExplicitlyEdited || uvChanged)) {
            if (tanAttr && tanAttr->count() == np) {
                std::vector<float> tanF(np * 4);
                for (size_t i = 0; i < np; ++i) {
                    if (!vertShadingTouched[i] && !tanExplicitlyEdited && !uvChanged && 4 * i + 3 < l.origTangentsF.size()) {
                        for (int c = 0; c < 4; ++c) tanF[4 * i + size_t(c)] = float(l.origTangentsF[4 * i + size_t(c)]);
                    } else {
                        const Vec3 nn = !nrmF.empty() ? Vec3{nrmF[3 * i], nrmF[3 * i + 1], nrmF[3 * i + 2]}
                                                      : Vec3{l.origNormalsF[3 * i], l.origNormalsF[3 * i + 1], l.origNormalsF[3 * i + 2]};
                        Vec3 tt = {tanAttr->fdata[4 * i], tanAttr->fdata[4 * i + 1], tanAttr->fdata[4 * i + 2]};
                        tt = vUnit(vSub(tt, vScale(nn, vDot(nn, tt))));
                        tanF[4 * i] = float(tt.x);
                        tanF[4 * i + 1] = float(tt.y);
                        tanF[4 * i + 2] = float(tt.z);
                        tanF[4 * i + 3] = float(tanAttr->fdata[4 * i + 3] >= 0.0 ? 1.0 : -1.0);
                    }
                }
                attrs["TANGENT"] = ed.addFloats(tanF, "VEC4", 34962);
            } else {
                attrs.erase("TANGENT");
            }
        }

        // 4. COLOR_0 & Skinning: only update when modified!
        if (colChanged) {
            if (colAttr && colAttr->count() == np) {
                const int comps = attrComponents(colAttr->type);
                std::vector<float> colF(np * size_t(comps));
                for (size_t i = 0; i < np * size_t(comps); ++i) colF[i] = float(colAttr->fdata[i]);
                attrs["COLOR_0"] = ed.addFloats(colF, comps == 4 ? "VEC4" : "VEC3", 34962);
            } else {
                attrs.erase("COLOR_0");
            }
        }
        if (skinChanged) {
            if (hasSkinNow) {
                glbedit::Stream js;
                js.componentType = 5123; // UNSIGNED_SHORT
                js.components = 4;
                js.type = "VEC4";
                js.count = np;
                js.values.resize(np * 4);
                std::vector<float> ws(np * 4);
                for (size_t i = 0; i < np; ++i) {
                    for (int k = 0; k < 4; ++k) {
                        js.values[i * 4 + size_t(k)] = double(l.mesh.skinJoints[i][size_t(k)]);
                        ws[i * 4 + size_t(k)] = l.mesh.skinWeights[i][size_t(k)];
                    }
                }
                attrs["JOINTS_0"] = ed.add(js, 34962);
                attrs["WEIGHTS_0"] = ed.addFloats(ws, "VEC4", 34962);
            } else {
                attrs.erase("JOINTS_0");
                attrs.erase("WEIGHTS_0");
            }
        }

        // Persist named selection regions (`region:*`) into `mesh.extras.forge_regions` so subsequent CLI steps can reference them!
        J regJson = J::object();
        for (const auto& [k, attr] : l.mesh.attributes) {
            if (attr.name.rfind("region:", 0) != 0) continue;
            const std::string rName = attr.name.substr(7);
            J indices = J::array();
            for (size_t idx = 0; idx < attr.idata.size(); ++idx)
                if (attr.idata[idx] > 0) indices.push_back(idx);
            regJson[rName] = {{"domain", domainName(attr.domain)}, {"count", indices.size()}, {"indices", std::move(indices)}};
        }
        if (!regJson.empty()) mJson["extras"]["forge_regions"] = std::move(regJson);
    }
    ed.write(outPath);
}

ForgeMesh ForgeScene::mergedMesh(const std::string& onlyPart) const {
    ForgeMesh combined;
    combined.name = onlyPart.empty() ? "merged" : onlyPart;
    bool anySkin = false;
    for (const auto& l : layers) {
        if (!onlyPart.empty() && l.name != onlyPart) continue;
        if (l.mesh.skinJoints.size() == l.mesh.positions.size() &&
            l.mesh.skinWeights.size() == l.mesh.positions.size() && !l.mesh.skinJoints.empty()) {
            anySkin = true;
            break;
        }
    }
    for (const auto& l : layers) {
        if (!onlyPart.empty() && l.name != onlyPart) continue;
        const uint32_t baseV = uint32_t(combined.positions.size());
        combined.positions.insert(combined.positions.end(), l.mesh.positions.begin(), l.mesh.positions.end());
        if (anySkin) {
            if (l.mesh.skinJoints.size() == l.mesh.positions.size() &&
                l.mesh.skinWeights.size() == l.mesh.positions.size()) {
                combined.skinJoints.insert(combined.skinJoints.end(), l.mesh.skinJoints.begin(), l.mesh.skinJoints.end());
                combined.skinWeights.insert(combined.skinWeights.end(), l.mesh.skinWeights.begin(), l.mesh.skinWeights.end());
            } else {
                combined.skinJoints.resize(combined.positions.size(), {0, 0, 0, 0});
                combined.skinWeights.resize(combined.positions.size(), {1.f, 0.f, 0.f, 0.f});
            }
        }
        for (size_t f = 0; f < l.mesh.numFaces(); ++f) {
            std::vector<uint32_t> fv;
            for (uint32_t c = l.mesh.faceOffsets[f]; c < l.mesh.faceOffsets[f + 1]; ++c)
                fv.push_back(baseV + l.mesh.cornerVerts[c]);
            combined.appendFace(fv, l.name);
        }
    }
    combined.buildTopology();
    combined.modified = false;
    return combined;
}

nlohmann::json roundTripForgeSceneGLB(const std::string& inputGlb, const std::string& outputGlb) {
    ForgeScene scene = ForgeScene::loadGLB(inputGlb);
    size_t totalPoints = 0, totalEdges = 0, totalFaces = 0, totalNonManifold = 0;
    double maxRoundTripUlpPosError = 0.0;

    // Explicitly exercise `ForgeMesh::toMesh()` -> `ForgeMesh::fromMesh()` round-trip on every single layer!
    J layerReports = J::array();
    for (const auto& l : scene.layers) {
        const TopologySummary topo = l.mesh.summarizeTopology();
        totalPoints += topo.points;
        totalEdges += topo.edges;
        totalFaces += topo.faces;
        totalNonManifold += topo.nonManifoldEdges;

        const Mesh tri = l.mesh.toMesh();
        const ForgeMesh rebuilt = ForgeMesh::fromMesh(tri, l.name);
        if (rebuilt.numPoints() != l.mesh.numPoints() || rebuilt.numFaces() != l.mesh.numFaces() ||
            tri.triangles != l.mesh.cornerVerts) {
            throw std::runtime_error("ForgeMesh triangle round-trip altered vertex/index count on layer " + l.name);
        }
        for (size_t i = 0; i < l.mesh.numPoints(); ++i) {
            maxRoundTripUlpPosError = std::max({maxRoundTripUlpPosError,
                                                std::abs(rebuilt.positions[i].x - l.mesh.positions[i].x),
                                                std::abs(rebuilt.positions[i].y - l.mesh.positions[i].y),
                                                std::abs(rebuilt.positions[i].z - l.mesh.positions[i].z)});
        }
        layerReports.push_back({{"name", l.name}, {"topology", topo.toJson()}});
    }

    scene.saveGLB(outputGlb);
    std::ifstream outIn(outputGlb, std::ios::binary);
    std::vector<uint8_t> outBytes((std::istreambuf_iterator<char>(outIn)), std::istreambuf_iterator<char>());
    const std::string inHash = sha256Hex(scene.originalBytes.data(), scene.originalBytes.size());
    const std::string outHash = sha256Hex(outBytes.data(), outBytes.size());
    const bool byteIdentical = (inHash == outHash && scene.originalBytes.size() == outBytes.size());

    return {
        {"schema", "forge.mesh-roundtrip/1"},
        {"ok", byteIdentical && maxRoundTripUlpPosError == 0.0},
        {"layer_count", scene.layers.size()},
        {"total_points", totalPoints},
        {"total_edges", totalEdges},
        {"total_faces", totalFaces},
        {"non_manifold_edges", totalNonManifold},
        {"max_position_error_m", maxRoundTripUlpPosError},
        {"input_sha256", inHash},
        {"output_sha256", outHash},
        {"byte_identical", byteIdentical},
        {"visual_approval", false},
        {"hint", byteIdentical ? "All layers converted through ForgeMesh radial-edge topology and round-tripped with identical SHA-256."
                               : "Round-trip hash differed; inspect modified flags."},
        {"next_actions", J::array({"select", "mesh-clean", "mesh-analyze", "remesh"})},
        {"layers", layerReports},
    };
}

} // namespace forge::blender
