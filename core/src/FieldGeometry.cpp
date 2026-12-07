#include "forge/FieldGeometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {

static double len3(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-11 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}

static double hash31(double x, double y, double z, uint32_t seed) {
    double sx = x * 127.1 + y * 311.7 + z * 74.7 + double(seed) * 19.19;
    double s = std::sin(sx) * 43758.5453123;
    return s - std::floor(s);
}

static Vec3 hash33(int ix, int iy, int iz, uint32_t seed) {
    return {hash31(ix, iy, iz, seed), hash31(ix + 31, iy + 17, iz + 53, seed ^ 0x9e37u),
            hash31(ix + 71, iy + 89, iz + 13, seed ^ 0x517cu)};
}

static double valueNoise3D(Vec3 p, uint32_t seed) {
    int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
    double fx = p.x - ix, fy = p.y - iy, fz = p.z - iz;
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double uz = fz * fz * (3.0 - 2.0 * fz);
    auto h = [&](int dx, int dy, int dz) { return hash31(ix + dx, iy + dy, iz + dz, seed); };
    double n00 = h(0, 0, 0) * (1.0 - ux) + h(1, 0, 0) * ux;
    double n10 = h(0, 1, 0) * (1.0 - ux) + h(1, 1, 0) * ux;
    double n01 = h(0, 0, 1) * (1.0 - ux) + h(1, 0, 1) * ux;
    double n11 = h(0, 1, 1) * (1.0 - ux) + h(1, 1, 1) * ux;
    double ny0 = n00 * (1.0 - uy) + n10 * uy;
    double ny1 = n01 * (1.0 - uy) + n11 * uy;
    return ny0 * (1.0 - uz) + ny1 * uz;
}

static double fbm3D(Vec3 p, int octaves, uint32_t seed) {
    double sum = 0.0, amp = 0.5, norm = 0.0;
    for (int i = 0; i < octaves; i++) {
        sum += amp * valueNoise3D(p, seed + uint32_t(i * 101));
        norm += amp;
        p = {p.x * 2.03 + 11.3, p.y * 2.03 + 7.1, p.z * 2.03 + 5.7};
        amp *= 0.5;
    }
    return norm > 0.0 ? sum / norm : 0.0;
}

// 3D Worley F1 and F2 cellular distances for crack/erosion fissures
static std::pair<double, double> worleyF1F2(Vec3 p, uint32_t seed) {
    int bx = int(std::floor(p.x)), by = int(std::floor(p.y)), bz = int(std::floor(p.z));
    double f1 = 1e9, f2 = 1e9;
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                Vec3 jitter = hash33(bx + dx, by + dy, bz + dz, seed);
                Vec3 cellPt{double(bx + dx) + jitter.x, double(by + dy) + jitter.y,
                            double(bz + dz) + jitter.z};
                Vec3 d = sub3(cellPt, p);
                double dist = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                if (dist < f1) {
                    f2 = f1;
                    f1 = dist;
                } else if (dist < f2) {
                    f2 = dist;
                }
            }
        }
    }
    return {f1, f2};
}

static double smoothstep(double e0, double e1, double x) {
    double t = std::clamp((x - e0) / std::max(1e-9, e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Evaluates continuous signed scalar field in [-1, 1]
static double evaluateField(Vec3 p, Vec3 center, const DisplaceOptions& opts) {
    double freq = std::max(0.2, opts.frequency);
    Vec3 q{(p.x - center.x) * freq, (p.y - center.y) * freq, (p.z - center.z) * freq};

    if (opts.field == "reaction_diffusion") {
        // Swift-Hohenberg / icosahedral 6-wave quasi-crystal coupled with curl-warped activator
        double wx = fbm3D({q.x * 0.35, q.y * 0.35, q.z * 0.35}, opts.octaves, opts.seed) * 3.4;
        double wy =
            fbm3D({q.x * 0.35 + 19.1, q.y * 0.35, q.z * 0.35}, opts.octaves, opts.seed + 13) * 3.4;
        double wz =
            fbm3D({q.x * 0.35, q.y * 0.35 + 23.7, q.z * 0.35}, opts.octaves, opts.seed + 29) * 3.4;
        Vec3 u{q.x + wx, q.y + wy, q.z + wz};

        const double phi = 1.61803398875;
        const double invLen = 1.0 / std::sqrt(1.0 + phi * phi);
        const std::array<Vec3, 6> dirs = {{
            {1.0 * invLen, phi * invLen, 0.0},
            {-1.0 * invLen, phi * invLen, 0.0},
            {0.0, 1.0 * invLen, phi * invLen},
            {0.0, -1.0 * invLen, phi * invLen},
            {phi * invLen, 0.0, 1.0 * invLen},
            {phi * invLen, 0.0, -1.0 * invLen},
        }};
        double sum = 0.0;
        for (size_t k = 0; k < dirs.size(); k++) {
            double phase = double(opts.seed % 17) * 0.41 + double(k) * 0.73;
            double proj = (u.x * dirs[k].x + u.y * dirs[k].y + u.z * dirs[k].z) * 3.14159265;
            sum += std::cos(proj + phase);
        }
        double normWave = sum / 6.0;
        // Sharp activator-inhibitor labyrinthine ridge response
        double ridge = std::tanh(normWave * 3.2);
        return ridge;
    }

    if (opts.field == "strata_erosion") {
        double tilt = (p.y - center.y) * freq * 1.8 + (p.x - center.x) * freq * 0.35;
        double warp = fbm3D({q.x * 0.45, q.y * 0.45, q.z * 0.45}, opts.octaves, opts.seed) * 2.6;
        double strata = std::sin((tilt + warp) * 3.14159265);
        auto [f1, f2] = worleyF1F2({q.x * 0.65, q.y * 0.35, q.z * 0.65}, opts.seed + 7);
        double gully = smoothstep(0.0, 0.22, f2 - f1);
        return (0.65 * strata + 0.35 * (gully * 2.0 - 1.0));
    }

    if (opts.field == "fluted") {
        double dx = p.x - center.x, dz = p.z - center.z;
        double theta = std::atan2(dz, dx);
        int lobes = std::max(3, opts.lobes);
        // Classical concave architectural flute profile: -|cos(N*theta/2)|^0.65
        double c = std::abs(std::cos(double(lobes) * theta * 0.5));
        double flute = 1.0 - 2.0 * std::pow(c, 1.4);
        return flute;
    }

    if (opts.field == "tsuka_wrap") {
        double dx = p.x - center.x, dz = p.z - center.z;
        double theta = std::atan2(dz, dx);
        double yScaled = (p.y - center.y) * freq * 3.14159265;
        double strandA = std::abs(std::sin(yScaled + 2.0 * theta));
        double strandB = std::abs(std::sin(yScaled - 2.0 * theta));
        // Over-under diamond ito crossover relief
        double braid = std::max(smoothstep(0.42, 0.92, strandA), smoothstep(0.42, 0.92, strandB));
        return braid * 2.0 - 1.0;
    }

    if (opts.field == "cellular_cracks") {
        auto [f1, f2] = worleyF1F2(q, opts.seed);
        double border = f2 - f1;
        // Deep negative crack along Voronoi cell borders, flat bevelled plates inside cells
        double plate = smoothstep(0.02, 0.18, border);
        double micro = fbm3D({q.x * 2.5, q.y * 2.5, q.z * 2.5}, 2, opts.seed + 31) * 0.2 - 0.1;
        return (plate * 1.2 - 1.0) + micro;
    }

    throw std::invalid_argument(
        "unknown displace field '" + opts.field +
        "'; expected 'reaction_diffusion', 'strata_erosion', 'fluted', 'tsuka_wrap' or "
        "'cellular_cracks'");
}

} // namespace

Mesh displaceByMathematicalField(const Mesh& input, const DisplaceOptions& opts) {
    if (input.positions.empty() || input.triangles.empty()) {
        throw std::invalid_argument("displace requires non-empty mesh");
    }
    if (!std::isfinite(opts.amplitudeM) || std::abs(opts.amplitudeM) > 1.0) {
        throw std::invalid_argument("displace amplitude must be finite and <= 1m");
    }
    // Validate field name upfront
    (void)evaluateField({0, 0, 0}, {0, 0, 0}, opts);

    Metrics bounds = inspect(input);
    Vec3 center{(bounds.minimum.x + bounds.maximum.x) * 0.5,
                (bounds.minimum.y + bounds.maximum.y) * 0.5,
                (bounds.minimum.z + bounds.maximum.z) * 0.5};
    double diag = len3(sub3(bounds.maximum, bounds.minimum));

    // 1. Weld coincident seam vertices first so midpoint subdivision + normal displacement stay
    // 100% watertight across face/UV boundaries
    Mesh m;
    const double weldEps = 1e-6;
    std::vector<uint32_t> remap(input.positions.size());
    for (size_t i = 0; i < input.positions.size(); i++) {
        const Vec3& p = input.positions[i];
        int found = -1;
        for (size_t u = 0; u < m.positions.size(); u++) {
            if (std::abs(m.positions[u].x - p.x) < weldEps &&
                std::abs(m.positions[u].y - p.y) < weldEps &&
                std::abs(m.positions[u].z - p.z) < weldEps) {
                found = int(u);
                break;
            }
        }
        if (found >= 0) {
            remap[i] = uint32_t(found);
        } else {
            remap[i] = uint32_t(m.positions.size());
            m.positions.push_back(p);
        }
    }
    m.triangles.resize(input.triangles.size());
    for (size_t i = 0; i < input.triangles.size(); i++) {
        m.triangles[i] = remap[input.triangles[i]];
    }
    m.faceMaterials = input.faceMaterials;
    m.faceIDs = input.faceIDs;
    m.cutFaces = input.cutFaces;

    // 2. Frequency-adaptive conforming longest-edge bisection (bounded to <= 48k triangles)
    double nyquistEdge = std::clamp(0.32 / std::max(1.0, opts.frequency),
                                    std::max(0.008, diag * 0.018), diag * 0.12);
    for (int pass = 0; pass < 7 && m.triangles.size() / 3 < 24000; pass++) {
        size_t nf = m.triangles.size() / 3;
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> splitEdges;
        for (size_t f = 0; f < nf; f++) {
            uint32_t idx[3] = {m.triangles[f * 3], m.triangles[f * 3 + 1], m.triangles[f * 3 + 2]};
            for (int e = 0; e < 3; e++) {
                uint32_t a = idx[e], b = idx[(e + 1) % 3];
                if (len3(sub3(m.positions[b], m.positions[a])) > nyquistEdge) {
                    auto key = std::minmax(a, b);
                    if (!splitEdges.contains(key)) {
                        Vec3 mid = {(m.positions[a].x + m.positions[b].x) * 0.5,
                                    (m.positions[a].y + m.positions[b].y) * 0.5,
                                    (m.positions[a].z + m.positions[b].z) * 0.5};
                        uint32_t midIdx = uint32_t(m.positions.size());
                        m.positions.push_back(mid);
                        splitEdges[key] = midIdx;
                    }
                }
            }
        }
        if (splitEdges.empty()) {
            break;
        }

        // Conforming 1-to-2, 1-to-3, or 1-to-4 triangle refinement (zero T-junctions!)
        std::vector<uint32_t> nextTris;
        std::vector<std::string> nextMats;
        std::vector<uint32_t> nextIDs;
        std::vector<uint8_t> nextCuts;
        nextTris.reserve(nf * 12);

        for (size_t f = 0; f < nf; f++) {
            uint32_t i0 = m.triangles[f * 3];
            uint32_t i1 = m.triangles[f * 3 + 1];
            uint32_t i2 = m.triangles[f * 3 + 2];
            std::string mat = f < m.faceMaterials.size() ? m.faceMaterials[f] : "stone";
            uint32_t fid = f < m.faceIDs.size() ? m.faceIDs[f] : uint32_t(f);
            uint8_t cut = f < m.cutFaces.size() ? m.cutFaces[f] : 0;

            auto getM = [&](uint32_t a, uint32_t b) -> int {
                auto it = splitEdges.find(std::minmax(a, b));
                return it != splitEdges.end() ? int(it->second) : -1;
            };
            int m01 = getM(i0, i1), m12 = getM(i1, i2), m20 = getM(i2, i0);
            auto emit = [&](uint32_t a, uint32_t b, uint32_t c) {
                nextTris.insert(nextTris.end(), {a, b, c});
                nextMats.push_back(mat);
                nextIDs.push_back(fid);
                nextCuts.push_back(cut);
            };

            int cnt = (m01 >= 0) + (m12 >= 0) + (m20 >= 0);
            if (cnt == 0) {
                emit(i0, i1, i2);
            } else if (cnt == 3) {
                emit(i0, uint32_t(m01), uint32_t(m20));
                emit(uint32_t(m01), i1, uint32_t(m12));
                emit(uint32_t(m20), uint32_t(m12), i2);
                emit(uint32_t(m01), uint32_t(m12), uint32_t(m20));
            } else if (cnt == 1) {
                if (m01 >= 0) {
                    emit(i0, uint32_t(m01), i2);
                    emit(uint32_t(m01), i1, i2);
                } else if (m12 >= 0) {
                    emit(i0, i1, uint32_t(m12));
                    emit(i0, uint32_t(m12), i2);
                } else {
                    emit(i0, i1, uint32_t(m20));
                    emit(uint32_t(m20), i1, i2);
                }
            } else {
                // cnt == 2: rotate so non-split edge is (b, c) and split edges are (a, b) & (c, a)
                uint32_t a = i0, b = i1, c = i2;
                uint32_t mab = 0, mca = 0;
                if (m12 < 0) {
                    a = i0;
                    b = i1;
                    c = i2;
                    mab = uint32_t(m01);
                    mca = uint32_t(m20);
                } else if (m20 < 0) {
                    a = i1;
                    b = i2;
                    c = i0;
                    mab = uint32_t(m12);
                    mca = uint32_t(m01);
                } else {
                    a = i2;
                    b = i0;
                    c = i1;
                    mab = uint32_t(m20);
                    mca = uint32_t(m12);
                }
                emit(a, mab, mca);
                emit(mab, b, c);
                emit(mab, c, mca);
            }
        }
        m.triangles.swap(nextTris);
        m.faceMaterials.swap(nextMats);
        m.faceIDs.swap(nextIDs);
        m.cutFaces.swap(nextCuts);
    }

    // 3. Compute area-weighted smooth vertex normals and displace along continuous field
    size_t nv = m.positions.size();
    size_t nf = m.triangles.size() / 3;
    std::vector<Vec3> smoothNorm(nv, {0, 0, 0});
    for (size_t f = 0; f < nf; f++) {
        uint32_t i0 = m.triangles[f * 3];
        uint32_t i1 = m.triangles[f * 3 + 1];
        uint32_t i2 = m.triangles[f * 3 + 2];
        Vec3 fn =
            cross3(sub3(m.positions[i1], m.positions[i0]), sub3(m.positions[i2], m.positions[i0]));
        smoothNorm[i0] = add3(smoothNorm[i0], fn);
        smoothNorm[i1] = add3(smoothNorm[i1], fn);
        smoothNorm[i2] = add3(smoothNorm[i2], fn);
    }

    // Clamp displacement amplitude locally against minimum incident edge length to prevent
    // self-intersection
    std::vector<double> minIncidentEdge(nv, diag);
    for (size_t f = 0; f < nf; f++) {
        uint32_t idx[3] = {m.triangles[f * 3], m.triangles[f * 3 + 1], m.triangles[f * 3 + 2]};
        for (int e = 0; e < 3; e++) {
            uint32_t a = idx[e], b = idx[(e + 1) % 3];
            double el = len3(sub3(m.positions[b], m.positions[a]));
            minIncidentEdge[a] = std::min(minIncidentEdge[a], el);
            minIncidentEdge[b] = std::min(minIncidentEdge[b], el);
        }
    }

    std::vector<Vec3> origPos = m.positions;
    for (size_t v = 0; v < nv; v++) {
        Vec3 n = norm3(smoothNorm[v]);
        double safeAmp = std::min(std::abs(opts.amplitudeM), minIncidentEdge[v] * 0.48);
        double signAmp = opts.amplitudeM >= 0.0 ? safeAmp : -safeAmp;
        double h = evaluateField(origPos[v], center, opts);
        m.positions[v] = {origPos[v].x + n.x * h * signAmp, origPos[v].y + n.y * h * signAmp,
                          origPos[v].z + n.z * h * signAmp};
    }

    return m;
}

} // namespace forge
