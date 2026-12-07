#include "forge/blender/DensityField.hpp"
#include "SurfaceBVH.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace forge::blender {
namespace {
using J = nlohmann::json;
using namespace surf;
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

// ZBrush's own rule (ZRemesh_colorToDensity, decompiled 2026-11-29): red raises, green+blue lower.
double colorToDensity(double r, double g, double b, double minD, double maxD) {
    const double num = 1.0 + (1.0 - (g + b) / 2.0) * (maxD - 1.0);
    const double den = 1.0 + (1.0 - r) * (1.0 / minD - 1.0);
    return num / den;
}
} // namespace

J buildDensityField(ForgeMesh& mesh, const DensityOptions& opts, const std::string& picturePath) {
    if (mesh.numPoints() == 0) throw std::invalid_argument("density: empty mesh");
    if (opts.minDensity <= 0.0 || opts.maxDensity < opts.minDensity) throw std::invalid_argument("density: bad range");
    mesh.buildTopology();
    const size_t n = mesh.numPoints();
    std::vector<double> d(n, opts.base);
    J parts = J::array();

    if (opts.fromColor) {
        const auto* col = mesh.findAttribute(AttrDomain::Point, "color");
        if (!col) throw std::invalid_argument("density --from-color: the mesh has no point colour");
        const int comps = attrComponents(col->type);
        for (size_t i = 0; i < n; ++i)
            d[i] *= colorToDensity(col->fdata[i * size_t(comps)], col->fdata[i * size_t(comps) + 1], col->fdata[i * size_t(comps) + 2],
                                   opts.minDensity, opts.maxDensity);
        parts.push_back("from_color");
    }
    if (opts.curvature > 0.0) {
        // Curvature as normal turn per metre between neighbours, judged at the edge length asked for.
        const auto nrm = mesh.computePointNormals();
        std::vector<double> k(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            int cnt = 0;
            for (uint32_t e : mesh.pointEdges[i]) {
                const uint32_t j = mesh.edges[e].v0 == i ? mesh.edges[e].v1 : mesh.edges[e].v0;
                const double len = vLen(vSub(mesh.positions[i], mesh.positions[j]));
                if (len < 1e-9) continue;
                sum += std::acos(std::clamp(vDot(nrm[i], nrm[j]), -1.0, 1.0)) / len;
                ++cnt;
            }
            k[i] = cnt ? sum / cnt : 0.0;
        }
        for (int pass = 0; pass < 2; ++pass) { // two smoothing passes against single-vertex noise
            std::vector<double> nk = k;
            for (size_t i = 0; i < n; ++i) {
                double s = k[i];
                int c = 1;
                for (uint32_t e : mesh.pointEdges[i]) {
                    s += k[mesh.edges[e].v0 == i ? mesh.edges[e].v1 : mesh.edges[e].v0];
                    ++c;
                }
                nk[i] = s / c;
            }
            k = std::move(nk);
        }
        const double L0 = opts.curvatureEdgeMm * 0.001;
        for (size_t i = 0; i < n; ++i) d[i] *= 1.0 + opts.curvature * std::min(1.0, k[i] * L0 / (M_PI / 4.0));
        parts.push_back("curvature");
    }
    for (const auto& [name, mult] : opts.regions) {
        const auto regs = mesh.listRegions();
        if (std::find(regs.begin(), regs.end(), name) == regs.end())
            throw std::invalid_argument("density: no region named '" + name + "' (make one with `select`)");
        const auto mask = mesh.getRegionMask(AttrDomain::Point, name);
        size_t count = 0;
        for (size_t i = 0; i < n; ++i)
            if (mask[i]) {
                d[i] *= mult;
                ++count;
            }
        parts.push_back({{"region", name}, {"multiplier", mult}, {"points", count}});
    }
    for (auto& v : d) v = std::clamp(v, opts.minDensity, opts.maxDensity);
    for (int pass = 0; pass < opts.smoothPasses; ++pass) { // geometric mean of neighbours keeps ratios fair
        std::vector<double> nd = d;
        for (size_t i = 0; i < n; ++i) {
            double s = std::log(d[i]);
            int c = 1;
            for (uint32_t e : mesh.pointEdges[i]) {
                s += std::log(d[mesh.edges[e].v0 == i ? mesh.edges[e].v1 : mesh.edges[e].v0]);
                ++c;
            }
            nd[i] = std::exp(s / c);
        }
        d = std::move(nd);
    }
    AttributeLayer& a = mesh.ensureAttribute(AttrDomain::Point, opts.attr, AttrType::Float);
    a.fdata = d;
    mesh.modified = true;

    // Share of surface area at each density, so the agent can predict the quad count it will get.
    double area = 0.0, weighted = 0.0;
    double low = 0.0, high = 0.0;
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const double fa = mesh.faceArea(uint32_t(f));
        double fd = 0.0;
        const uint32_t s = mesh.faceOffsets[f], e = mesh.faceOffsets[f + 1];
        for (uint32_t c = s; c < e; ++c) fd += d[mesh.cornerVerts[c]];
        fd /= double(e - s);
        area += fa;
        weighted += fa * fd;
        if (fd < 0.9) low += fa;
        if (fd > 1.1) high += fa;
    }
    if (!picturePath.empty()) {
        std::vector<float> heat(n);
        const double span = std::log(opts.maxDensity / opts.minDensity);
        for (size_t i = 0; i < n; ++i) heat[i] = float(std::log(d[i] / opts.minDensity) / span);
        renderForgeMeshReviewPNG(mesh, picturePath, {}, heat);
    }
    const auto [mn, mx] = std::minmax_element(d.begin(), d.end());
    return {
        {"schema", "forge.density/1"},
        {"ok", true},
        {"attribute", opts.attr},
        {"sources", parts},
        {"min", r3(*mn)},
        {"max", r3(*mx)},
        {"area_weighted_mean", area > 0 ? r3(weighted / area) : 0.0},
        {"area_share_denser", area > 0 ? r3(high / area) : 0.0},
        {"area_share_sparser", area > 0 ? r3(low / area) : 0.0},
        {"surface_area_m2", r3(area * 1000.0) / 1000.0},
        {"quads_per_10mm_edge_estimate", area > 0 ? size_t(weighted / (0.01 * 0.01)) : 0},
        {"hint", "Quads at edge E mm is about quads_per_10mm_edge_estimate * (10/E)^2. Feed this to density-remesh or tessimate."},
        {"next_actions", J::array({"density-remesh", "tessimate"})},
    };
}

} // namespace forge::blender
