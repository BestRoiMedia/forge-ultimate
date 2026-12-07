#include "SurfaceBVH.hpp"
#include "forge/Parallel.hpp"
#include "forge/blender/Multires.hpp"
#include <zlib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace forge::blender {
namespace {

using J = nlohmann::json;
using namespace surf;
namespace fs = std::filesystem;
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }

// ---- image writers ----
// PNG with 1 or 3 channels, 8 or 16 bits, from values in [0,1] (portable: zlib, no platform image API).
void writePng(const std::string& path, int w, int h, int channels, int bits, const std::vector<float>& v) {
    if ((channels != 1 && channels != 3) || (bits != 8 && bits != 16) || w <= 0 || h <= 0 ||
        v.size() < size_t(w) * size_t(h) * size_t(channels))
        throw std::invalid_argument("writePng: unsupported layout for " + path);
    const size_t bpc = size_t(bits / 8), row = size_t(w) * size_t(channels) * bpc;
    std::vector<uint8_t> raw((row + 1) * size_t(h));
    for (int y = 0; y < h; ++y) {
        uint8_t* r = raw.data() + size_t(y) * (row + 1);
        r[0] = 0; // filter: none
        for (size_t i = 0; i < size_t(w) * size_t(channels); ++i) {
            const float x = std::clamp(v[size_t(y) * size_t(w) * size_t(channels) + i], 0.0f, 1.0f);
            if (bits == 16) {
                const uint16_t q = uint16_t(std::lround(x * 65535.0f));
                r[1 + 2 * i] = uint8_t(q >> 8), r[2 + 2 * i] = uint8_t(q & 0xff); // PNG is big endian
            } else {
                r[1 + i] = uint8_t(std::lround(x * 255.0f));
            }
        }
    }
    uLongf zlen = compressBound(uLong(raw.size()));
    std::vector<uint8_t> z(zlen);
    if (compress2(z.data(), &zlen, raw.data(), uLong(raw.size()), 6) != Z_OK) throw std::runtime_error("could not compress " + path);
    z.resize(zlen);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("could not write " + path);
    auto be32 = [&](uint32_t x) {
        const uint8_t b4[4] = {uint8_t(x >> 24), uint8_t(x >> 16), uint8_t(x >> 8), uint8_t(x)};
        out.write(reinterpret_cast<const char*>(b4), 4);
    };
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        be32(uint32_t(data.size()));
        out.write(type, 4);
        if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
        uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(type), 4);
        if (!data.empty()) crc = crc32(crc, data.data(), uInt(data.size()));
        be32(uint32_t(crc));
    };
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.write(reinterpret_cast<const char*>(sig), 8);
    std::vector<uint8_t> ihdr = {uint8_t(w >> 24), uint8_t(w >> 16), uint8_t(w >> 8), uint8_t(w), uint8_t(h >> 24), uint8_t(h >> 16), uint8_t(h >> 8),
                                 uint8_t(h), uint8_t(bits), uint8_t(channels == 1 ? 0 : 2), 0, 0, 0};
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    if (!out) throw std::runtime_error("could not write " + path);
}

// Uncompressed scanline OpenEXR 2.0, FLOAT channels B, G, R (alphabetical), from linear values.
void writeExrRGB(const std::string& path, int w, int h, const std::vector<float>& rgb) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not write " + path);
    auto u8 = [&](uint8_t v) { out.put(char(v)); };
    auto i32 = [&](int32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto f32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto str = [&](const std::string& s) { out.write(s.c_str(), std::streamsize(s.size() + 1)); };
    auto attr = [&](const std::string& name, const std::string& type, int32_t size) {
        str(name);
        str(type);
        i32(size);
    };
    i32(20000630); // magic
    i32(2);        // version 2, scanline, single part
    attr("channels", "chlist", 3 * (2 + 16) + 1);
    for (const char* c : {"B", "G", "R"}) {
        str(c);
        i32(2); // FLOAT
        u8(0);  // pLinear
        u8(0);
        u8(0);
        u8(0);
        i32(1); // xSampling
        i32(1); // ySampling
    }
    u8(0);
    attr("compression", "compression", 1);
    u8(0);
    attr("dataWindow", "box2i", 16);
    i32(0), i32(0), i32(w - 1), i32(h - 1);
    attr("displayWindow", "box2i", 16);
    i32(0), i32(0), i32(w - 1), i32(h - 1);
    attr("lineOrder", "lineOrder", 1);
    u8(0);
    attr("pixelAspectRatio", "float", 4);
    f32(1.0f);
    attr("screenWindowCenter", "v2f", 8);
    f32(0.0f), f32(0.0f);
    attr("screenWindowWidth", "float", 4);
    f32(1.0f);
    u8(0); // end of header
    const int64_t lineBytes = 8 + int64_t(w) * 3 * 4;
    const int64_t tableStart = int64_t(out.tellp());
    const int64_t first = tableStart + int64_t(h) * 8;
    for (int y = 0; y < h; ++y) {
        const int64_t off = first + int64_t(y) * lineBytes;
        out.write(reinterpret_cast<const char*>(&off), 8);
    }
    for (int y = 0; y < h; ++y) {
        i32(y);
        i32(w * 3 * 4);
        for (int c : {2, 1, 0}) // B, G, R
            for (int x = 0; x < w; ++x) f32(rgb[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(c)]);
    }
    if (!out) throw std::runtime_error("short write " + path);
}

// ---- UV-space rasteriser ----
struct Raster {
    int w{0}, h{0};
    std::vector<uint8_t> cover;
    std::vector<Vec3> pos, nrm, tan;
};

// Point tangents from UV derivatives (per face, summed at points, orthonormalised against the point normal).
std::vector<Vec3> pointTangents(const ForgeMesh& m, const AttributeLayer& cuv, const std::vector<Vec3>& N) {
    std::vector<Vec3> T(m.numPoints(), Vec3{0, 0, 0});
    for (size_t f = 0; f < m.numFaces(); ++f) {
        const uint32_t s = m.faceOffsets[f], e = m.faceOffsets[f + 1];
        for (uint32_t c = s + 1; c + 1 < e; ++c) {
            const uint32_t cs[3] = {s, c, c + 1};
            const Vec3 p0 = m.positions[m.cornerVerts[cs[0]]], p1 = m.positions[m.cornerVerts[cs[1]]], p2 = m.positions[m.cornerVerts[cs[2]]];
            const double u0 = cuv.fdata[2 * cs[0]], v0 = cuv.fdata[2 * cs[0] + 1];
            const double du1 = cuv.fdata[2 * cs[1]] - u0, dv1 = cuv.fdata[2 * cs[1] + 1] - v0;
            const double du2 = cuv.fdata[2 * cs[2]] - u0, dv2 = cuv.fdata[2 * cs[2] + 1] - v0;
            const double det = du1 * dv2 - du2 * dv1;
            if (std::abs(det) < 1e-14) continue;
            const Vec3 e1 = vSub(p1, p0), e2 = vSub(p2, p0);
            const Vec3 t = vScale(vSub(vScale(e1, dv2), vScale(e2, dv1)), 1.0 / det);
            for (uint32_t k : cs) T[m.cornerVerts[k]] = vAdd(T[m.cornerVerts[k]], t);
        }
    }
    for (size_t i = 0; i < T.size(); ++i) {
        Vec3 t = vSub(T[i], vScale(N[i], vDot(T[i], N[i])));
        if (vLen(t) < 1e-12) t = vCross(N[i], std::abs(N[i].x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
        T[i] = vUnit(t);
    }
    return T;
}

Raster rasterise(const ForgeMesh& m, int size, bool withTangent) {
    const auto* cuv = m.findAttribute(AttrDomain::Corner, "uv");
    if (!cuv) throw std::invalid_argument("bake-levels: the base has no UVs; run unwrap before `levels --add`");
    Raster r;
    r.w = r.h = size;
    const size_t np = size_t(size) * size_t(size);
    r.cover.assign(np, 0);
    r.pos.assign(np, Vec3{});
    r.nrm.assign(np, Vec3{});
    if (withTangent) r.tan.assign(np, Vec3{});
    const std::vector<Vec3> N = m.computePointNormals();
    const std::vector<Vec3> T = withTangent ? pointTangents(m, *cuv, N) : std::vector<Vec3>{};
    // Triangles grouped by row band so threads never write the same pixel.
    struct Tri {
        uint32_t c[3];
        double x[3], y[3];
        int y0, y1;
    };
    std::vector<Tri> tris;
    for (size_t f = 0; f < m.numFaces(); ++f) {
        const uint32_t s = m.faceOffsets[f], e = m.faceOffsets[f + 1];
        for (uint32_t c = s + 1; c + 1 < e; ++c) {
            Tri t;
            t.c[0] = s, t.c[1] = c, t.c[2] = c + 1;
            for (int k = 0; k < 3; ++k) {
                t.x[k] = cuv->fdata[2 * t.c[k]] * size - 0.5;
                t.y[k] = cuv->fdata[2 * t.c[k] + 1] * size - 0.5;
            }
            t.y0 = std::max(0, int(std::floor(std::min({t.y[0], t.y[1], t.y[2]}))));
            t.y1 = std::min(size - 1, int(std::ceil(std::max({t.y[0], t.y[1], t.y[2]}))));
            if (t.y0 <= t.y1) tris.push_back(t);
        }
    }
    const int bands = 64;
    const int bandH = (size + bands - 1) / bands;
    std::vector<std::vector<uint32_t>> inBand(static_cast<size_t>(bands));
    for (uint32_t i = 0; i < tris.size(); ++i)
        for (int b = tris[i].y0 / bandH; b <= tris[i].y1 / bandH && b < bands; ++b) inBand[size_t(b)].push_back(i);
    parallelFor(size_t(bands), [&](size_t b) {
        const int yb0 = int(b) * bandH, yb1 = std::min(size - 1, yb0 + bandH - 1);
        for (uint32_t ti : inBand[b]) {
            const Tri& t = tris[ti];
            const double x0 = std::min({t.x[0], t.x[1], t.x[2]}), x1 = std::max({t.x[0], t.x[1], t.x[2]});
            const double area = (t.x[1] - t.x[0]) * (t.y[2] - t.y[0]) - (t.x[2] - t.x[0]) * (t.y[1] - t.y[0]);
            if (std::abs(area) < 1e-14) continue;
            for (int y = std::max(t.y0, yb0); y <= std::min(t.y1, yb1); ++y)
                for (int x = std::max(0, int(std::floor(x0))); x <= std::min(size - 1, int(std::ceil(x1))); ++x) {
                    const double px = x, py = y;
                    const double w0 = ((t.x[1] - px) * (t.y[2] - py) - (t.x[2] - px) * (t.y[1] - py)) / area;
                    const double w1 = ((t.x[2] - px) * (t.y[0] - py) - (t.x[0] - px) * (t.y[2] - py)) / area;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                    const size_t pi = size_t(y) * size_t(size) + size_t(x);
                    const uint32_t v0 = m.cornerVerts[t.c[0]], v1 = m.cornerVerts[t.c[1]], v2 = m.cornerVerts[t.c[2]];
                    r.cover[pi] = 1;
                    r.pos[pi] = vAdd(vAdd(vScale(m.positions[v0], w0), vScale(m.positions[v1], w1)), vScale(m.positions[v2], w2));
                    r.nrm[pi] = vUnit(vAdd(vAdd(vScale(N[v0], w0), vScale(N[v1], w1)), vScale(N[v2], w2)));
                    if (withTangent) r.tan[pi] = vAdd(vAdd(vScale(T[v0], w0), vScale(T[v1], w1)), vScale(T[v2], w2));
                }
        }
    });
    return r;
}

// Grow covered texels outward so filtering at UV seams does not pull in background.
void pad(std::vector<float>& img, std::vector<uint8_t> cover, int w, int h, int ch, int passes) {
    for (int p = 0; p < passes; ++p) {
        std::vector<uint8_t> next = cover;
        std::vector<float> out = img;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * size_t(w) + size_t(x);
                if (cover[i]) continue;
                double acc[3] = {0, 0, 0};
                int n = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        const size_t j = size_t(yy) * size_t(w) + size_t(xx);
                        if (!cover[j]) continue;
                        for (int c = 0; c < ch; ++c) acc[c] += img[j * size_t(ch) + size_t(c)];
                        ++n;
                    }
                if (!n) continue;
                for (int c = 0; c < ch; ++c) out[i * size_t(ch) + size_t(c)] = float(acc[c] / n);
                next[i] = 1;
            }
        img = std::move(out);
        cover = std::move(next);
    }
}

} // namespace

J bakeFromLevels(const ForgeMesh& meshIn, const BakeLevelsOptions& o, const std::string& outDir) {
    const auto t0 = std::chrono::steady_clock::now();
    ForgeMesh mesh = meshIn;
    std::string why;
    if (!multiresAbsorb(mesh, &why)) throw std::invalid_argument("bake-levels: " + why);
    const MultiresStack& st = *mesh.extras->multires;
    const int hi = o.highLevel < 0 ? st.levels : o.highLevel;
    if (o.lowLevel < 0 || hi > st.levels || o.lowLevel >= hi) throw std::invalid_argument("bake-levels: need 0 <= --low < --high <= levels");
    if (o.size < 16 || o.size > 16384) throw std::invalid_argument("bake-levels: --size 16..16384");
    if (o.format != "png16" && o.format != "png8" && o.format != "exr") throw std::invalid_argument("bake-levels: --format png16, png8 or exr");
    fs::create_directories(outDir);
    ForgeMesh low = multiresWeldedLevel(st, o.lowLevel), high = multiresWeldedLevel(st, hi);
    const Raster L = rasterise(low, o.size, true), H = rasterise(high, o.size, false);
    const int W = o.size;
    const size_t np = size_t(W) * size_t(W);
    std::vector<uint8_t> both(np, 0);
    size_t covered = 0, lowOnly = 0;
    for (size_t i = 0; i < np; ++i) {
        both[i] = L.cover[i] && H.cover[i];
        covered += both[i];
        lowOnly += (L.cover[i] && !H.cover[i]);
    }
    // Texels where the two levels disagree wildly come from folds or overlapping parts in the model, not detail:
    // the high surface faces away from the low one, or the offset is a far outlier. They are filled from good
    // neighbours instead of written as noise, and counted in the report.
    std::vector<uint8_t> bad(np, 0);
    size_t badCount = 0;
    {
        std::vector<double> absd;
        absd.reserve(covered);
        for (size_t i = 0; i < np; ++i)
            if (both[i]) absd.push_back(std::abs(vDot(vSub(H.pos[i], L.pos[i]), L.nrm[i])));
        std::sort(absd.begin(), absd.end());
        const double p95 = absd.empty() ? 0.0 : absd[size_t(0.95 * double(absd.size() - 1))];
        const double limit = std::max(4.0 * p95, 0.002);
        for (size_t i = 0; i < np; ++i) {
            if (!both[i]) continue;
            const double dd = std::abs(vDot(vSub(H.pos[i], L.pos[i]), L.nrm[i]));
            if (vDot(H.nrm[i], L.nrm[i]) < 0.1 || dd > limit) {
                bad[i] = 1;
                both[i] = 0;
                ++badCount;
            }
        }
    }
    // Fill bad texels (inside the UV islands) from good neighbours before the outward padding.
    auto fillBad = [&](std::vector<float>& img, int ch) {
        if (!badCount) return;
        std::vector<uint8_t> cover = both;
        for (int pass = 0; pass < 64; ++pass) {
            bool left = false;
            std::vector<float> out = img;
            std::vector<uint8_t> next = cover;
            for (int y = 0; y < W; ++y)
                for (int x = 0; x < W; ++x) {
                    const size_t i = size_t(y) * size_t(W) + size_t(x);
                    if (cover[i] || !bad[i]) continue;
                    double acc[3] = {0, 0, 0};
                    int n = 0;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = x + dx, yy = y + dy;
                            if (xx < 0 || yy < 0 || xx >= W || yy >= W) continue;
                            const size_t j = size_t(yy) * size_t(W) + size_t(xx);
                            if (!cover[j]) continue;
                            for (int c = 0; c < ch; ++c) acc[c] += img[j * size_t(ch) + size_t(c)];
                            ++n;
                        }
                    if (!n) {
                        left = true;
                        continue;
                    }
                    for (int c = 0; c < ch; ++c) out[i * size_t(ch) + size_t(c)] = float(acc[c] / n);
                    next[i] = 1;
                }
            img = std::move(out);
            cover = std::move(next);
            if (!left) break;
        }
    };
    std::vector<uint8_t> written = both; // good texels plus filled bad ones, for the outward padding
    for (size_t i = 0; i < np; ++i) written[i] = written[i] || bad[i];
    J maps = J::object();
    std::vector<double> disp(np, 0.0);
    double dMax = 0.0;
    std::vector<Vec3> vec(np, Vec3{});
    for (size_t i = 0; i < np; ++i) {
        if (!both[i]) continue;
        const Vec3 n = L.nrm[i];
        Vec3 t = vSub(L.tan[i], vScale(n, vDot(L.tan[i], n)));
        t = vUnit(t);
        const Vec3 b = vCross(n, t);
        const Vec3 d = vSub(H.pos[i], L.pos[i]);
        disp[i] = vDot(d, n);
        dMax = std::max(dMax, std::abs(disp[i]));
        vec[i] = {vDot(d, t), vDot(d, b), vDot(d, n)};
    }
    const bool png = o.format != "exr";
    const int bits = o.format == "png8" ? 8 : 16;
    for (const std::string& map : o.maps) {
        const std::string path = (fs::path(outDir) / (map + (png ? ".png" : ".exr"))).string();
        if (map == "normal") {
            std::vector<float> img(np * 3, 0.5f);
            double sumTilt = 0.0;
            for (size_t i = 0; i < np; ++i) {
                img[3 * i + 2] = 1.0f;
                if (!both[i]) continue;
                const Vec3 n = L.nrm[i];
                Vec3 t = vUnit(vSub(L.tan[i], vScale(n, vDot(L.tan[i], n))));
                const Vec3 b = vCross(n, t);
                const Vec3 hn = H.nrm[i];
                const Vec3 ts = vUnit({vDot(hn, t), vDot(hn, b), vDot(hn, n)});
                sumTilt += std::acos(std::clamp(ts.z, -1.0, 1.0)) * 180.0 / M_PI;
                img[3 * i] = float(ts.x * 0.5 + 0.5);
                img[3 * i + 1] = float(ts.y * 0.5 + 0.5);
                img[3 * i + 2] = float(ts.z * 0.5 + 0.5);
            }
            fillBad(img, 3);
            pad(img, written, W, W, 3, o.padding);
            if (png) writePng(path, W, W, 3, bits, img);
            else writeExrRGB(path, W, W, img);
            maps["normal"] = {{"path", path}, {"space", "tangent, +Y up (glTF/OpenGL)"},
                              {"mean_tilt_deg", covered > badCount ? r3(sumTilt / double(covered - badCount)) : 0.0}};
        } else if (map == "displacement") {
            const double scale = dMax > 1e-9 ? dMax : 1e-3;
            if (png) {
                std::vector<float> img(np, 0.5f);
                for (size_t i = 0; i < np; ++i)
                    if (both[i]) img[i] = float(0.5 + 0.5 * disp[i] / scale);
                fillBad(img, 1);
                pad(img, written, W, W, 1, o.padding);
                writePng(path, W, W, 1, bits, img);
            } else {
                std::vector<float> img(np * 3, 0.0f);
                for (size_t i = 0; i < np; ++i)
                    for (int c = 0; c < 3; ++c) img[3 * i + size_t(c)] = both[i] ? float(disp[i]) : 0.0f;
                fillBad(img, 3);
                pad(img, written, W, W, 3, o.padding);
                writeExrRGB(path, W, W, img);
            }
            maps["displacement"] = {{"path", path},
                                    {"encoding", png ? "0.5 = no change; value = (pixel - 0.5) * 2 * scale_mm" : "metres along the normal (float)"},
                                    {"scale_mm", r3(scale * 1000.0)},
                                    {"max_abs_mm", r3(dMax * 1000.0)}};
        } else if (map == "vector") {
            double vMax = 1e-9;
            for (const Vec3& v : vec) vMax = std::max({vMax, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
            std::vector<float> img(np * 3, png ? 0.5f : 0.0f);
            for (size_t i = 0; i < np; ++i) {
                if (!both[i]) continue;
                const double c[3] = {vec[i].x, vec[i].y, vec[i].z};
                for (int k = 0; k < 3; ++k) img[3 * i + size_t(k)] = png ? float(0.5 + 0.5 * c[k] / vMax) : float(c[k]);
            }
            fillBad(img, 3);
            pad(img, written, W, W, 3, o.padding);
            if (png) writePng(path, W, W, 3, bits, img);
            else writeExrRGB(path, W, W, img);
            maps["vector"] = {{"path", path},
                              {"space", "tangent (x = tangent, y = bitangent, z = normal)"},
                              {"encoding", png ? "0.5 = no change; value = (pixel - 0.5) * 2 * scale_mm" : "metres (float)"},
                              {"scale_mm", r3(vMax * 1000.0)}};
        } else {
            throw std::invalid_argument("bake-levels: unknown map '" + map + "' (normal, displacement, vector)");
        }
    }
    size_t lowTexels = 0;
    for (uint8_t c : L.cover) lowTexels += c;
    const double coverShare = lowTexels ? double(covered) / double(lowTexels) : 0.0;
    const double badShare = lowTexels ? double(badCount) / double(lowTexels) : 0.0;
    return {{"schema", "forge.bake-levels/1"},
            {"ok", coverShare > 0.98},
            {"low_level", o.lowLevel},
            {"high_level", hi},
            {"size", W},
            {"format", o.format},
            {"uv_texels", lowTexels},
            {"high_covers_low_share", r3(coverShare)},
            {"bad_texel_share", std::round(badShare * 1e5) / 1e5},
            {"maps", maps},
            {"seconds", r3(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count())},
            {"hint", coverShare <= 0.98 ? "Part of the low level's UV area has no high-level surface (overlapping UVs?); check the UV layout."
                     : badShare > 0.01 ? "Maps baked, but over 1% of texels came from folds or overlapping parts and were filled from neighbours: "
                                         "check mesh-analyze for non-manifold edges and self-intersections in the model."
                                       : "Maps baked from the levels; put the low level in the game with these maps."},
            {"next_actions", J::array({"levels --go " + std::to_string(o.lowLevel), "review-picture"})}};
}

} // namespace forge::blender
