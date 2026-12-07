#pragma once
// Included inside forge, alongside the native review rasterizer.
namespace {
struct DirectShadow {
    ReviewCamera camera;
    Basis basis;
    ReviewRaster raster;
    DirectShadow(const ReviewScene& scene, Vec3 toward) {
        camera.towardCamera = normalized(toward);
        if (std::abs(camera.towardCamera.y) > .99) camera.up = {0, 0, 1};
        basis = basisOf(camera);
        double l = 1e30, r = -1e30, b = 1e30, t = -1e30;
        for (Vec3 p : scene.positions) {
            const double x = dot(p, basis.right), y = dot(p, basis.up);
            l = std::min(l, x);
            r = std::max(r, x);
            b = std::min(b, y);
            t = std::max(t, y);
        }
        camera.width = camera.height = 1024;
        camera.pixelsPerMeter = 1016 / std::max({r - l, t - b, .001});
        camera.originX = 512 - (r + l) * .5 * camera.pixelsPerMeter;
        camera.originY = 512 + (t + b) * .5 * camera.pixelsPerMeter;
        raster = rasterizeReview(scene, camera);
    }
    double visible(Vec3 p, double facing) const {
        const double px = camera.originX + dot(p, basis.right) * camera.pixelsPerMeter;
        const double py = camera.originY - dot(p, basis.up) * camera.pixelsPerMeter;
        const double bias = (1.3 + std::min(4., 1. / std::max(.1, std::abs(facing)))) / camera.pixelsPerMeter;
        const double depth = dot(p, basis.toward) + bias;
        double vis = 0;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int x = std::clamp(int(px) + i, 0, raster.width - 1), y = std::clamp(int(py) + j, 0, raster.height - 1);
                vis += depth >= raster.depth[size_t(y) * size_t(raster.width) + size_t(x)];
            }
        return vis / 9.;
    }
};

inline int sampleCoordinate(int index, int size, int wrap) {
    if (wrap == 33071) return std::clamp(index, 0, size - 1);
    const int period = wrap == 33648 ? 2 * size : size;
    const int k = ((index % period) + period) % period;
    return k < size ? k : period - 1 - k;
}

inline std::array<double, 4> sampleSurfaceMap(const ReviewScene& scene, const ReviewSurfaceMap& map,
                                              const std::array<uint32_t, 3>& ids, const std::array<double, 3>& w, bool srgb) {
    if (map.image < 0) return {1, 1, 1, 1};
    const auto& image = scene.textures.at(size_t(map.image));
    const auto& uv = map.uv == 1 ? scene.uv1 : scene.uv0;
    if (uv.size() != scene.positions.size()) throw std::invalid_argument("Missing UV set for a material lighting texture");
    double u = 0, v = 0;
    for (size_t k = 0; k < 3; ++k) {
        u += w[k] * uv[ids[k]][0];
        v += w[k] * uv[ids[k]][1];
    }
    u *= map.scale[0];
    v *= map.scale[1];
    const double ca = std::cos(map.rotation), sa = std::sin(map.rotation);
    double x = (ca * u - sa * v + map.offset[0]) * image.width - .5;
    double y = (sa * u + ca * v + map.offset[1]) * image.height - .5;
    if (map.nearest) {
        x = std::floor(x + .5);
        y = std::floor(y + .5);
    }
    const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    const double dx = x - x0, dy = y - y0;
    std::array<double, 4> value{};
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
            const int sx = sampleCoordinate(x0 + i, image.width, map.wrapS);
            const int sy = sampleCoordinate(y0 + j, image.height, map.wrapT);
            const size_t index = (size_t(sy) * size_t(image.width) + size_t(sx)) * 4;
            const double wt = (i ? dx : 1 - dx) * (j ? dy : 1 - dy);
            for (size_t c = 0; c < 4; ++c) {
                const double channel = image.rgba[index + c] / 255.;
                value[c] += wt * (srgb && c < 3 ? srgbToLinear(channel) : channel);
            }
        }
    return value;
}

inline std::array<double, 3> shadeDirectSurface(const ReviewScene& scene, const ReviewRaster& raster, size_t pixel,
                                                Vec3 normal, Vec3 light, const DirectShadow& shadow) {
    const auto tri = raster.tri[pixel];
    const int material = scene.triangleMaterial[tri];
    const ReviewSurfaceLighting defaultLighting{};
    const auto& m = material < 0 ? defaultLighting : scene.materials[size_t(material)].lighting;
    std::array<uint32_t, 3> ids{};
    std::array<double, 3> w = {raster.bary[2 * pixel], raster.bary[2 * pixel + 1], 0};
    w[2] = 1 - w[0] - w[1];
    Vec3 p{};
    for (size_t k = 0; k < 3; ++k) {
        ids[k] = scene.triangles[size_t(3 * tri) + k];
        p = p + scene.positions[ids[k]] * w[k];
    }
    const double nl = std::max(0., dot(normal, light)), nv = std::max(1e-5, normal.z);
    if (nl <= 0) return {};
    const Vec3 geom = normalized(cross(scene.positions[ids[1]] - scene.positions[ids[0]], scene.positions[ids[2]] - scene.positions[ids[0]]));
    const double visShadow = shadow.visible(p, dot(geom, shadow.basis.toward));
    const auto rm = sampleSurfaceMap(scene, m.roughMetal, ids, w, false);
    const auto strength = sampleSurfaceMap(scene, m.specularStrength, ids, w, false);
    const auto tint = sampleSurfaceMap(scene, m.specularTint, ids, w, true);
    const auto base = pixelColorLinear(scene, raster, pixel);
    const double rough = std::clamp(m.roughness * rm[1], .045, 1.), metal = std::clamp(m.metalness * rm[2], 0., 1.);
    const double weight = std::clamp(m.specular * strength[3], 0., 1.);
    const Vec3 h = normalized(Vec3{0, 0, 1} + light);
    const double nh = std::max(0., dot(normal, h)), vh = std::max(0., h.z), a2 = std::pow(rough, 4);
    const double denom = nh * nh * (a2 - 1) + 1, distribution = a2 / (kPi * denom * denom);
    const double vis = .5 / std::max(1e-8, nl * std::sqrt(nv * nv * (1 - a2) + a2) + nv * std::sqrt(nl * nl * (1 - a2) + a2));
    const double schlick = std::pow(1 - vh, 5), f0 = std::pow((m.ior - 1) / (m.ior + 1), 2);
    double maxFr = 0;
    std::array<double, 3> fr{}, out{};
    for (size_t c = 0; c < 3; ++c) {
        const double d0 = std::min(1., f0 * m.specularColor[c] * tint[c]);
        fr[c] = weight * (d0 + (1 - d0) * schlick);
        maxFr = std::max(maxFr, fr[c]);
    }
    for (size_t c = 0; c < 3; ++c) {
        const double dielectric = (1 - maxFr) * base[c] / kPi + fr[c] * distribution * vis;
        const double metalBRDF = (base[c] + (1 - base[c]) * schlick) * distribution * vis;
        const double radiance = visShadow * nl * 2.8 * ((1 - metal) * dielectric + metal * metalBRDF);
        out[c] = std::clamp(radiance, 0., 1.);
    }
    return out;
}
} // namespace
