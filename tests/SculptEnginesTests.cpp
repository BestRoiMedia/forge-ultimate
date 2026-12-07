// Contract for ZBrush plan P1: tessimate (split/collapse engine), density field, density-remesh (all quads).
#include "forge/blender/DensityField.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/Tessimate.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>

using nlohmann::json;
using namespace forge;
using namespace forge::blender;

namespace {
int step = 0;
void requireTrue(bool cond, const std::string& msg) {
    ++step;
    if (!cond) {
        std::cerr << "FAIL step " << step << ": " << msg << "\n";
        std::exit(1);
    }
}

// UV sphere (quads + triangle fans at the poles), radius r.
ForgeMesh makeSphere(double r, int rings = 24, int segs = 48) {
    ForgeMesh m;
    m.name = "sphere";
    m.appendPoint({0, r, 0});
    for (int i = 1; i < rings; ++i) {
        const double th = M_PI * double(i) / rings;
        for (int j = 0; j < segs; ++j) {
            const double ph = 2 * M_PI * double(j) / segs;
            m.appendPoint({r * std::sin(th) * std::cos(ph), r * std::cos(th), r * std::sin(th) * std::sin(ph)});
        }
    }
    const uint32_t south = m.appendPoint({0, -r, 0});
    auto ring = [&](int i, int j) { return uint32_t(1 + (i - 1) * segs + ((j % segs) + segs) % segs); };
    for (int j = 0; j < segs; ++j) m.appendFace({0, ring(1, j + 1), ring(1, j)}, "skin");
    for (int i = 1; i + 1 < rings; ++i)
        for (int j = 0; j < segs; ++j) m.appendFace({ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)}, "skin");
    for (int j = 0; j < segs; ++j) m.appendFace({south, ring(rings - 1, j), ring(rings - 1, j + 1)}, "skin");
    m.buildTopology();
    return m;
}

// Closed quad box with `n` cells per metre; each side its own material so group borders = the box's edges.
ForgeMesh makeBox(double sx, double sy, double sz, int n) {
    ForgeMesh m;
    m.name = "box";
    auto face = [&](Vec3 o, Vec3 u, Vec3 v, int nu, int nv, const std::string& mat) {
        const uint32_t base = uint32_t(m.numPoints());
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                const double a = double(i) / nu, b = double(j) / nv;
                m.appendPoint({o.x + u.x * a + v.x * b, o.y + u.y * a + v.y * b, o.z + u.z * a + v.z * b});
            }
        for (int j = 0; j < nv; ++j)
            for (int i = 0; i < nu; ++i) {
                const uint32_t p0 = base + uint32_t(j * (nu + 1) + i);
                m.appendFace({p0, p0 + 1, p0 + uint32_t(nu + 2), p0 + uint32_t(nu + 1)}, mat);
            }
    };
    const double x = sx / 2, z = sz / 2;
    const int nx = std::max(1, int(sx * n)), ny = std::max(1, int(sy * n)), nz = std::max(1, int(sz * n));
    face({-x, 0, z}, {sx, 0, 0}, {0, sy, 0}, nx, ny, "front");
    face({x, 0, -z}, {-sx, 0, 0}, {0, sy, 0}, nx, ny, "back");
    face({x, 0, z}, {0, 0, -sz}, {0, sy, 0}, nz, ny, "right");
    face({-x, 0, -z}, {0, 0, sz}, {0, sy, 0}, nz, ny, "left");
    face({-x, sy, z}, {sx, 0, 0}, {0, 0, -sz}, nx, nz, "top");
    face({-x, 0, -z}, {sx, 0, 0}, {0, 0, sz}, nx, nz, "bottom");
    // weld the shared box edges
    std::vector<uint32_t> remap(m.numPoints());
    std::vector<Vec3> uniq;
    for (size_t i = 0; i < m.numPoints(); ++i) {
        size_t k = 0;
        for (; k < uniq.size(); ++k)
            if (std::abs(uniq[k].x - m.positions[i].x) + std::abs(uniq[k].y - m.positions[i].y) + std::abs(uniq[k].z - m.positions[i].z) < 1e-9) break;
        if (k == uniq.size()) uniq.push_back(m.positions[i]);
        remap[i] = uint32_t(k);
    }
    for (auto& v : m.cornerVerts) v = remap[v];
    m.positions = uniq;
    m.buildTopology();
    return m;
}

double meanEdgeWhere(const ForgeMesh& m, bool top) {
    double s = 0;
    int c = 0;
    for (const auto& e : m.edges) {
        const Vec3 a = m.positions[e.v0], b = m.positions[e.v1];
        if (((a.y + b.y) / 2 > 0.05) != top || std::abs((a.y + b.y) / 2) < 0.05) continue;
        s += std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
        ++c;
    }
    return c ? s / c : 0.0;
}
} // namespace

int main() {
    // 1. tessimate on a sphere: right size, good triangles, on the surface, nothing folded.
    {
        ForgeMesh m = makeSphere(0.2);
        TessimateOptions o;
        o.targetEdgeMm = 20.0;
        const json r = tessimate(m, o);
        requireTrue(r["ok"].get<bool>(), "tessimate sphere ok: " + r.dump());
        const double med = r["edge_length_vs_target"]["median"].get<double>();
        requireTrue(med > 0.85 && med < 1.2, "median edge near 20 mm");
        requireTrue(r["min_angle_deg"]["p5"].get<double>() > 25.0, "no slivers");
        requireTrue(r["max_deviation_mm"].get<double>() < 2.0, "stays on the sphere");
        requireTrue(r["folded_face_share"].get<double>() == 0.0, "no folded faces");
        requireTrue(r["after"]["manifold"].get<bool>() && r["after"]["boundary_edges"].get<size_t>() == 0, "closed manifold");
        const auto* mat = m.findAttribute(AttrDomain::Face, "material");
        requireTrue(mat && mat->sdata[0] == "skin", "face material carried over");
    }
    // 2. density: top half x4 gives edges about half as long there.
    {
        ForgeMesh m = makeSphere(0.2);
        std::vector<uint8_t> top(m.numPoints());
        for (size_t i = 0; i < m.numPoints(); ++i) top[i] = m.positions[i].y > 0.0 ? 1 : 0;
        m.setRegionMask(AttrDomain::Point, "top", top);
        DensityOptions d;
        d.regions = {{"top", 4.0}};
        d.smoothPasses = 1;
        const json dr = buildDensityField(m, d);
        requireTrue(dr["max"].get<double>() == 4.0 && dr["min"].get<double>() == 1.0, "density spans 1..4");
        TessimateOptions o;
        o.targetEdgeMm = 24.0;
        tessimate(m, o);
        m.buildTopology();
        const double ratio = meanEdgeWhere(m, true) / meanEdgeWhere(m, false);
        requireTrue(ratio > 0.4 && ratio < 0.65, "top edges about half as long (ratio " + std::to_string(ratio) + ")");
    }
    // 3. local mode: only the region is retessellated; the rest is untouched, quads stay quads.
    {
        ForgeMesh m = makeSphere(0.2);
        const ForgeMesh before = m;
        std::vector<uint8_t> cap(m.numPoints());
        for (size_t i = 0; i < m.numPoints(); ++i) cap[i] = m.positions[i].y > 0.12 ? 1 : 0;
        m.setRegionMask(AttrDomain::Point, "cap", cap);
        TessimateOptions o;
        o.targetEdgeMm = 8.0;
        o.region = "cap";
        const json r = tessimate(m, o);
        requireTrue(r["mode"] == "local", "local mode");
        size_t quadsBelow = 0, quadsBelowBefore = 0;
        for (size_t f = 0; f < before.numFaces(); ++f)
            if (before.faceDegree(uint32_t(f)) == 4 && before.faceCentroid(uint32_t(f)).y < 0.1) ++quadsBelowBefore;
        for (size_t f = 0; f < m.numFaces(); ++f)
            if (m.faceDegree(uint32_t(f)) == 4 && m.faceCentroid(uint32_t(f)).y < 0.1) ++quadsBelow;
        requireTrue(quadsBelow == quadsBelowBefore, "faces outside the region unchanged");
        requireTrue(m.summarizeTopology().boundaryEdges == 0 && m.summarizeTopology().manifold, "no cracks at the region border");
        requireTrue(m.numFaces() > before.numFaces(), "the region got finer");
    }
    // 4. density-remesh (match) on a sphere: quads, count on target, on the surface.
    {
        ForgeMesh m = makeSphere(0.2);
        DensityRemeshOptions o;
        o.targetQuads = 1500;
        o.method = "match";
        const json r = densityRemesh(m, o);
        requireTrue(r["quad_share"].get<double>() >= 0.995, "nearly all quads: " + r.dump());
        const double cnt = r["quad_count_vs_target"].get<double>();
        requireTrue(cnt > 0.9 && cnt < 1.1, "quad count within 10% of 1500");
        requireTrue(r["folded_face_share"].get<double>() == 0.0, "no folded faces");
        requireTrue(r["max_deviation_mm"].get<double>() < 3.0, "on the sphere");
    }
    // 5. density-remesh keeps a box's edges (material borders) as edge loops and its corners sharp.
    for (const std::string method : {"match", "split"}) {
        ForgeMesh m = makeBox(0.3, 0.3, 0.3, 40);
        DensityRemeshOptions o;
        o.targetEdgeMm = 30.0;
        o.method = method;
        const json r = densityRemesh(m, o);
        requireTrue(r["max_deviation_mm"].get<double>() < 1.0, method + ": box corners and edges stay sharp: " + r.dump());
        requireTrue(r["kept_edge_count"].get<size_t>() > 0, method + ": box edges kept");
        requireTrue(r["quad_share"].get<double>() >= (method == "split" ? 0.999 : 0.99), method + ": quads");
        const auto* mat = m.findAttribute(AttrDomain::Face, "material");
        size_t top = 0;
        for (size_t f = 0; f < m.numFaces(); ++f)
            if (mat && mat->sdata[f] == "top" && m.faceCentroid(uint32_t(f)).y > 0.299) ++top;
        requireTrue(top > 0, method + ": top faces keep their material");
    }
    // 6. Field method: clean edge flow. A torus needs no irregular points at all, a sphere only 8.
    {
        auto torus = [](double R, double r, int a, int b) {
            ForgeMesh m;
            for (int i = 0; i < a; ++i)
                for (int j = 0; j < b; ++j) {
                    const double u = 2 * M_PI * i / a, v = 2 * M_PI * j / b;
                    m.appendPoint({(R + r * std::cos(v)) * std::cos(u), r * std::sin(v), (R + r * std::cos(v)) * std::sin(u)});
                }
            auto I = [&](int i, int j) { return uint32_t(((i + a) % a) * b + (j + b) % b); };
            for (int i = 0; i < a; ++i)
                for (int j = 0; j < b; ++j) m.appendFace({I(i, j), I(i, j + 1), I(i + 1, j + 1), I(i + 1, j)});
            m.buildTopology();
            return m;
        };
        for (int shape = 0; shape < 2; ++shape) {
            json res[3];
            for (int k = 0; k < 3; ++k) {
                ForgeMesh m = shape == 0 ? torus(0.3, 0.1, 96, 32) : makeSphere(0.2, 48, 96);
                DensityRemeshOptions o;
                o.targetQuads = 2000;
                o.method = k == 0 ? "match" : "field";
                o.integerOffsets = k == 2;
                res[k] = densityRemesh(m, o);
                std::cout << (shape == 0 ? "torus " : "sphere ") << o.method << (k == 2 ? "+int" : "") << ": quads " << res[k]["quads"] << " irregular "
                          << res[k]["irregular_vertex_share"] << " angle " << res[k]["corner_angle_off_90_deg"]["median"] << " folded "
                          << res[k]["folded_face_share"] << " dev " << res[k]["max_deviation_mm"] << "/" << res[k]["mean_deviation_mm"]
                          << " open edges " << res[k]["after"]["boundary_edges"] << " field " << res[k].value("field", json()) << "\n";
            }
            const std::string nm = shape == 0 ? "torus" : "sphere";
            requireTrue(res[1]["quad_share"].get<double>() >= 0.999 && res[1]["after"]["boundary_edges"].get<size_t>() == 0,
                        nm + " field: closed, all quads");
            requireTrue(res[1]["irregular_vertex_share"].get<double>() < res[0]["irregular_vertex_share"].get<double>(),
                        nm + " field has fewer irregular points than match");
            requireTrue(res[1]["irregular_vertex_share"].get<double>() < (shape == 0 ? 0.10 : 0.17), nm + " field irregular share low");
            ForgeMesh ma = shape == 0 ? torus(0.3, 0.1, 96, 32) : makeSphere(0.2, 48, 96);
            DensityRemeshOptions oa;
            oa.targetQuads = 2000;
            const json ra = densityRemesh(ma, oa); // default: auto
            std::cout << nm << " auto -> " << ra["method"] << ": " << ra["auto_choice"]["why"] << "\n";
            requireTrue(ra["folded_face_share"].get<double>() <= 0.005, nm + " auto never returns a folding result");
            requireTrue(res[1]["mean_deviation_mm"].get<double>() < 1.0, nm + " field stays on the surface");
        }
    }
    // 7. Symmetry: exact mirror, closed seam, count on target.
    {
        ForgeMesh m = makeSphere(0.2, 32, 64);
        DensityRemeshOptions o;
        o.targetQuads = 1200;
        o.symmetry = "x";
        o.method = "match";
        const json r = densityRemesh(m, o);
        requireTrue(r["symmetry"]["mirror_error_mm"].get<double>() == 0.0, "mirror is exact");
        requireTrue(r["after"]["boundary_edges"].get<size_t>() == 0, "seam welded, closed");
        requireTrue(r["symmetry"]["source_asymmetry_max_mm"].get<double>() < 1.0, "a sphere is reported symmetric");
        const double cnt = r["quad_count_vs_target"].get<double>();
        requireTrue(cnt > 0.85 && cnt < 1.15, "symmetric count near target");
        size_t unmatched = 0;
        for (const Vec3& p : m.positions) {
            double best = 1e9;
            for (const Vec3& q : m.positions) best = std::min(best, std::abs(p.x + q.x) + std::abs(p.y - q.y) + std::abs(p.z - q.z));
            if (best > 1e-9) ++unmatched;
        }
        requireTrue(unmatched == 0, "every point has its mirror twin");
    }
    // 8. Guides: edges near a tilted ring guide follow it more closely than without the guide.
    {
        auto tube = [] {
            ForgeMesh m;
            const int a = 64, b = 48;
            for (int j = 0; j <= b; ++j)
                for (int i = 0; i < a; ++i) {
                    const double u = 2 * M_PI * i / a;
                    m.appendPoint({0.1 * std::cos(u), 0.4 * double(j) / b, 0.1 * std::sin(u)});
                }
            for (int j = 0; j < b; ++j)
                for (int i = 0; i < a; ++i)
                    m.appendFace({uint32_t(j * a + i), uint32_t(j * a + (i + 1) % a), uint32_t((j + 1) * a + (i + 1) % a), uint32_t((j + 1) * a + i)});
            m.buildTopology();
            return m;
        };
        std::vector<Vec3> ring;
        const double tilt = 0.5; // the ring rises across the tube
        for (int k = 0; k <= 64; ++k) {
            const double u = 2 * M_PI * k / 64;
            ring.push_back({0.1 * std::cos(u), 0.2 + tilt * 0.1 * std::cos(u), 0.1 * std::sin(u)});
        }
        auto alignment = [&](const ForgeMesh& m) { // mean best |cos| of edges near the ring against its tangent
            double sum = 0.0;
            int cnt = 0;
            for (const auto& e : m.edges) {
                const Vec3 a = m.positions[e.v0], b = m.positions[e.v1], mid{(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2};
                double best = 1e9;
                Vec3 tan{};
                for (size_t k = 0; k + 1 < ring.size(); ++k) {
                    const Vec3 p = ring[k], q = ring[k + 1];
                    const double d = std::hypot(mid.x - p.x, mid.y - p.y, mid.z - p.z);
                    if (d < best) {
                        best = d;
                        tan = {q.x - p.x, q.y - p.y, q.z - p.z};
                    }
                }
                if (best > 0.012) continue;
                const Vec3 ed{b.x - a.x, b.y - a.y, b.z - a.z};
                const double c = std::abs(ed.x * tan.x + ed.y * tan.y + ed.z * tan.z) /
                                 (std::hypot(ed.x, ed.y, ed.z) * std::hypot(tan.x, tan.y, tan.z) + 1e-12);
                sum += std::max(c, std::sqrt(std::max(0.0, 1 - c * c))); // along or across the guide both count
                ++cnt;
            }
            return cnt ? sum / cnt : 0.0;
        };
        ForgeMesh plain = tube(), guided = tube();
        DensityRemeshOptions o;
        o.method = "field";
        o.targetEdgeMm = 20.0;
        densityRemesh(plain, o);
        o.guides = {ring};
        const json r = densityRemesh(guided, o);
        const double ap = alignment(plain), ag = alignment(guided);
        std::cout << "guide alignment: without " << ap << ", with " << ag << ", guided points " << r["field"]["guided_points"] << "\n";
        requireTrue(r["field"]["guided_points"].get<size_t>() > 0, "guide reached the field");
        requireTrue(ag > ap, "edges follow the guide better with it");
    }
    std::cout << "sculpt engines contract: " << step << " checks passed\n";
    return 0;
}
