// Contract: normals-fit shapes a part toward the form the views' normal maps show. Synthetic: a sphere with a dent in
// its front is drawn as normal maps from a front and a side view; a plain sphere with subdivision levels is fitted to
// them and must take on the dent, lower its normal error, and leave the unseen back nearly where it was.
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/Multires.hpp"
#include "forge/blender/NormalsFit.hpp"
#include <zlib.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace fs = std::filesystem;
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
ForgeMesh quadSphere(double r, int rings, int segs) {
    ForgeMesh m;
    m.name = "ball";
    m.appendPoint({0, r, 0});
    for (int i = 1; i < rings; ++i)
        for (int j = 0; j < segs; ++j) {
            const double th = M_PI * double(i) / rings, ph = 2 * M_PI * double(j) / segs;
            m.appendPoint({r * std::sin(th) * std::cos(ph), r * std::cos(th), r * std::sin(th) * std::sin(ph)});
        }
    const uint32_t south = m.appendPoint({0, -r, 0});
    auto ring = [&](int i, int j) { return uint32_t(1 + (i - 1) * segs + ((j % segs) + segs) % segs); };
    for (int j = 0; j < segs; ++j) m.appendFace({0, ring(1, j + 1), ring(1, j)});
    for (int i = 1; i + 1 < rings; ++i)
        for (int j = 0; j < segs; ++j) m.appendFace({ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)});
    for (int j = 0; j < segs; ++j) m.appendFace({south, ring(rings - 1, j), ring(rings - 1, j + 1)});
    m.buildTopology();
    return m;
}
// target surface: radius r, pressed in by `dent` m around +Z (the front) with a Gaussian of width w (radians)
double radiusAt(Vec3 d, double r, double dent, double w) {
    const double ang = std::acos(std::clamp(d.z, -1.0, 1.0));
    return r - dent * std::exp(-0.5 * ang * ang / (w * w));
}
Vec3 targetPoint(double th, double ph, double r, double dent, double w) {
    const Vec3 d{std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)};
    const double rr = radiusAt(d, r, dent, w);
    return {d.x * rr, d.y * rr, d.z * rr};
}
// Write one view's normal map of the target by ray-marching it (orthographic, camera on `toCam`).
void writeView(const std::string& path, Vec3 toCam, Vec3 right, int W, int H, double ppm, double ox, double oy, double r,
               double dent, double w) {
    std::vector<float> n(size_t(W) * size_t(H) * 3, 0.f);
    const Vec3 up{0, 1, 0};
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const double sx = (x + 0.5 - ox) / ppm, sy = (oy - (y + 0.5)) / ppm;
            Vec3 p{right.x * sx + up.x * sy + toCam.x * 1.0, right.y * sx + up.y * sy + toCam.y * 1.0, right.z * sx + up.z * sy + toCam.z * 1.0};
            // march toward the target along -toCam
            bool hit = false;
            for (int k = 0; k < 4000; ++k) {
                const double len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
                const Vec3 d{p.x / len, p.y / len, p.z / len};
                if (len <= radiusAt(d, r, dent, w)) {
                    hit = true;
                    break;
                }
                p = {p.x - toCam.x * 0.0005, p.y - toCam.y * 0.0005, p.z - toCam.z * 0.0005};
                if (k > 3000) break;
            }
            if (!hit) continue;
            // numeric normal from the target's parametric surface
            const double len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            const double th = std::acos(std::clamp(p.y / len, -1.0, 1.0)), ph = std::atan2(p.z, p.x);
            const double e = 1e-4;
            const Vec3 a = targetPoint(th, ph, r, dent, w), b = targetPoint(th + e, ph, r, dent, w), c = targetPoint(th, ph + e, r, dent, w);
            const Vec3 u{b.x - a.x, b.y - a.y, b.z - a.z}, v{c.x - a.x, c.y - a.y, c.z - a.z};
            Vec3 nn{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
            const double nl = std::sqrt(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z);
            nn = {nn.x / nl, nn.y / nl, nn.z / nl};
            if (nn.x * a.x + nn.y * a.y + nn.z * a.z < 0) nn = {-nn.x, -nn.y, -nn.z};
            const double cx = nn.x * right.x + nn.y * right.y + nn.z * right.z, cy = nn.y, cz = nn.x * toCam.x + nn.y * toCam.y + nn.z * toCam.z;
            float* q = &n[(size_t(y) * size_t(W) + size_t(x)) * 3];
            q[0] = float(cx), q[1] = float(cy), q[2] = float(cz);
        }
    std::ofstream f(path, std::ios::binary);
    f.write("FNRM", 4);
    const int32_t w32 = W, h32 = H;
    f.write(reinterpret_cast<const char*>(&w32), 4);
    f.write(reinterpret_cast<const char*>(&h32), 4);
    f.write(reinterpret_cast<const char*>(n.data()), std::streamsize(n.size() * sizeof(float)));
}

void writeMinimalRgbaPng(const std::string& path, int W, int H, const std::vector<uint8_t>& rgba) {
    auto writeBE32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(uint8_t((v >> 24) & 0xff));
        buf.push_back(uint8_t((v >> 16) & 0xff));
        buf.push_back(uint8_t((v >> 8) & 0xff));
        buf.push_back(uint8_t(v & 0xff));
    };
    auto appendChunk = [&](std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
        writeBE32(out, uint32_t(data.size()));
        const size_t tStart = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        const uint32_t crc = uint32_t(crc32(0L, out.data() + tStart, uInt(4 + data.size())));
        writeBE32(out, crc);
    };
    std::vector<uint8_t> raw;
    raw.reserve(size_t(H) * size_t(1 + W * 4));
    for (int y = 0; y < H; ++y) {
        raw.push_back(0); // filter type None
        const size_t row = size_t(y) * size_t(W) * 4;
        raw.insert(raw.end(), rgba.begin() + std::ptrdiff_t(row), rgba.begin() + std::ptrdiff_t(row + size_t(W) * 4));
    }
    uLongf zLen = compressBound(uLong(raw.size()));
    std::vector<uint8_t> zData(zLen);
    if (compress2(zData.data(), &zLen, raw.data(), uLong(raw.size()), Z_DEFAULT_COMPRESSION) != Z_OK)
        throw std::runtime_error("zlib compress2 failed");
    zData.resize(zLen);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    writeBE32(ihdr, uint32_t(W));
    writeBE32(ihdr, uint32_t(H));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0}); // 8-bit RGBA
    appendChunk(png, "IHDR", ihdr);
    appendChunk(png, "IDAT", zData);
    appendChunk(png, "IEND", {});
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
}

void writeViewPng(const std::string& nrmPngPath, const std::string& depPngPath, Vec3 toCam, Vec3 right,
                  int W, int H, double ppm, double ox, double oy, double r, double dent, double w) {
    std::vector<uint8_t> nrmRgba(size_t(W) * size_t(H) * 4, 0);
    std::vector<uint8_t> depRgba(size_t(W) * size_t(H) * 4, 0);
    const Vec3 up{0, 1, 0};
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const double sx = (x + 0.5 - ox) / ppm, sy = (oy - (y + 0.5)) / ppm;
            Vec3 p{right.x * sx + up.x * sy + toCam.x * 1.0, right.y * sx + up.y * sy + toCam.y * 1.0, right.z * sx + up.z * sy + toCam.z * 1.0};
            bool hit = false;
            for (int k = 0; k < 4000; ++k) {
                const double len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
                const Vec3 d{p.x / len, p.y / len, p.z / len};
                if (len <= radiusAt(d, r, dent, w)) { hit = true; break; }
                p = {p.x - toCam.x * 0.0005, p.y - toCam.y * 0.0005, p.z - toCam.z * 0.0005};
                if (k > 3000) break;
            }
            if (!hit) continue; // transparent background (alpha = 0)
            const double len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            const double th = std::acos(std::clamp(p.y / len, -1.0, 1.0)), ph = std::atan2(p.z, p.x);
            const double e = 1e-4;
            const Vec3 a = targetPoint(th, ph, r, dent, w), b = targetPoint(th + e, ph, r, dent, w), c = targetPoint(th, ph + e, r, dent, w);
            const Vec3 u{b.x - a.x, b.y - a.y, b.z - a.z}, v{c.x - a.x, c.y - a.y, c.z - a.z};
            Vec3 nn{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
            const double nl = std::sqrt(nn.x * nn.x + nn.y * nn.y + nn.z * nn.z);
            nn = {nn.x / nl, nn.y / nl, nn.z / nl};
            if (nn.x * a.x + nn.y * a.y + nn.z * a.z < 0) nn = {-nn.x, -nn.y, -nn.z};
            const double cx = nn.x * right.x + nn.y * right.y + nn.z * right.z;
            const double cy = nn.y;
            const double cz = nn.x * toCam.x + nn.y * toCam.y + nn.z * toCam.z;
            const size_t idx = (size_t(y) * size_t(W) + size_t(x)) * 4;
            nrmRgba[idx + 0] = uint8_t(std::clamp(std::lround((cx * 0.5 + 0.5) * 255.0), 0L, 255L));
            nrmRgba[idx + 1] = uint8_t(std::clamp(std::lround((cy * 0.5 + 0.5) * 255.0), 0L, 255L));
            nrmRgba[idx + 2] = uint8_t(std::clamp(std::lround((cz * 0.5 + 0.5) * 255.0), 0L, 255L));
            nrmRgba[idx + 3] = 255;

            // Bright = near camera (Nano Banana 3 / Depth Anything convention)
            const double camDepth = p.x * toCam.x + p.y * toCam.y + p.z * toCam.z;
            const double bright = std::clamp((camDepth + r) / (2.0 * r), 0.05, 1.0);
            const uint8_t d8 = uint8_t(std::lround(bright * 255.0));
            depRgba[idx + 0] = d8;
            depRgba[idx + 1] = d8;
            depRgba[idx + 2] = d8;
            depRgba[idx + 3] = 255;
        }
    writeMinimalRgbaPng(nrmPngPath, W, H, nrmRgba);
    if (!depPngPath.empty()) writeMinimalRgbaPng(depPngPath, W, H, depRgba);
}
} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "forge-normals-fit";
    fs::create_directories(dir);
    const double r = 0.2, dent = 0.03, w = 0.45;
    const int W = 200, H = 200;
    const double ppm = 400, ox = 100, oy = 100;
    writeView((dir / "front.nrm").string(), {0, 0, 1}, {1, 0, 0}, W, H, ppm, ox, oy, r, dent, w);
    writeView((dir / "profile.nrm").string(), {1, 0, 0}, {0, 0, -1}, W, H, ppm, ox, oy, r, dent, w);
    const json views = {{"views", {{{"name", "front"}, {"crop_px", {0, 0, W, H}}, {"origin_px", {ox, oy}}, {"pixels_per_meter", ppm}, {"yaw_deg", 0}},
                                   {{"name", "profile"}, {"crop_px", {0, 0, W, H}}, {"origin_px", {ox, oy}}, {"pixels_per_meter", ppm}, {"yaw_deg", 90}}}}};
    ForgeScene sc;
    ForgeSceneLayer layer;
    layer.name = "ball";
    layer.mesh = quadSphere(r, 16, 32);
    multiresAddLevels(layer.mesh, 2);
    sc.layers.push_back(std::move(layer));
    auto frontPoint = [&]() {
        double best = -1;
        for (const Vec3& p : sc.layers[0].mesh.positions) best = std::max(best, p.z);
        return best;
    };
    auto backPoint = [&]() {
        double best = 1;
        for (const Vec3& p : sc.layers[0].mesh.positions) best = std::min(best, p.z);
        return best;
    };
    const double front0 = frontPoint(), back0 = backPoint();
    NormalsFitOptions o;
    o.finishRounds = 0;
    const json rep = normalsFit(sc, "ball", views, dir.string(), o);
    std::cout << rep.dump().substr(0, 600) << "\n";
    const double front1 = frontPoint(), back1 = backPoint();
    std::cout << "front " << front0 << " -> " << front1 << ", back " << back0 << " -> " << back1 << "\n";
    requireTrue(rep["passes"].size() == 2, "fits through both levels");
    const auto& last = rep["passes"].back();
    requireTrue(last["normal_error_deg_after"].get<double>() < last["normal_error_deg_before"].get<double>(), "normal error falls on the top level");
    requireTrue(rep["passes"][0]["normal_error_deg_after"].get<double>() < rep["passes"][0]["normal_error_deg_before"].get<double>(), "normal error falls on level 1");
    requireTrue(front0 - front1 > 0.008, "the dent forms: the front moves in by more than 8 mm");
    requireTrue(std::abs(back1 - back0) < 0.01, "the unseen back stays within 1 cm");

    // Second contract: direct RGBA PNG normal maps + bright-is-near depth PNGs (e.g. Nano Banana 3 outputs)
    const fs::path pngDir = fs::temp_directory_path() / "forge-normals-fit-png";
    fs::remove_all(pngDir);
    fs::create_directories(pngDir);
    writeViewPng((pngDir / "front_normal.png").string(), (pngDir / "front_depth.png").string(),
                 {0, 0, 1}, {1, 0, 0}, W, H, ppm, ox, oy, r, dent, w);
    writeViewPng((pngDir / "profile_normal.png").string(), "",
                 {1, 0, 0}, {0, 0, -1}, W, H, ppm, ox, oy, r, dent, w);

    ForgeScene scPng;
    ForgeSceneLayer layerPng;
    layerPng.name = "ball";
    layerPng.mesh = quadSphere(r, 16, 32);
    multiresAddLevels(layerPng.mesh, 2);
    scPng.layers.push_back(std::move(layerPng));
    const double pngFront0 = [&]() {
        double best = -1;
        for (const Vec3& p : scPng.layers[0].mesh.positions) best = std::max(best, p.z);
        return best;
    }();
    const json repPng = normalsFit(scPng, "ball", views, pngDir.string(), o);
    const double pngFront1 = [&]() {
        double best = -1;
        for (const Vec3& p : scPng.layers[0].mesh.positions) best = std::max(best, p.z);
        return best;
    }();
    const double pngBack1 = [&]() {
        double best = 1;
        for (const Vec3& p : scPng.layers[0].mesh.positions) best = std::min(best, p.z);
        return best;
    }();
    std::cout << "PNG normals+depth front " << pngFront0 << " -> " << pngFront1 << "\n";
    requireTrue(repPng["passes"].size() == 2, "PNG normal+depth maps fit through both levels");
    requireTrue(repPng["passes"].back()["normal_error_deg_after"].get<double>() <
                    repPng["passes"].back()["normal_error_deg_before"].get<double>(),
                "PNG normal error falls on the top level");
    requireTrue(pngFront0 - pngFront1 > 0.008, "PNG normal+depth dent moves front in by > 8 mm");
    requireTrue(std::abs(pngBack1 - back0) < 0.01, "PNG unseen back stays within 1 cm");

    // Third contract: regional map authority locks protected regions (e.g. handsFeetWeight = 0.0 keeps lower foot band anchored)
    {
        ForgeScene scReg;
        ForgeSceneLayer layerReg;
        layerReg.name = "ball";
        layerReg.mesh = quadSphere(r, 16, 32);
        multiresAddLevels(layerReg.mesh, 2);
        scReg.layers.push_back(std::move(layerReg));
        std::vector<Vec3> origPos = scReg.layers[0].mesh.positions;
        NormalsFitOptions oReg = o;
        oReg.handsFeetWeight = 0.0;
        oReg.faceWeight = 0.25;
        oReg.innerLimbWeight = 0.25;
        const json repReg = normalsFit(scReg, "ball", views, pngDir.string(), oReg);
        requireTrue(repReg["passes"].size() == 2, "regional authority pass runs through both levels");
        // Check that lower extremity band (yFrac <= 0.07) moved dramatically less than the unprotected front center
        double maxFootDisp = 0.0;
        double maxBodyDisp = 0.0;
        for (size_t i = 0; i < origPos.size(); ++i) {
            const double yFrac = (origPos[i].y + r) / (2.0 * r);
            const Vec3 d{scReg.layers[0].mesh.positions[i].x - origPos[i].x,
                         scReg.layers[0].mesh.positions[i].y - origPos[i].y,
                         scReg.layers[0].mesh.positions[i].z - origPos[i].z};
            const double disp = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            if (yFrac <= 0.06) maxFootDisp = std::max(maxFootDisp, disp);
            if (yFrac >= 0.42 && yFrac <= 0.58 && origPos[i].z > 0.14) maxBodyDisp = std::max(maxBodyDisp, disp);
        }
        std::cout << "Regional authority: footDisp=" << (maxFootDisp * 1000.0) << " mm, bodyDisp=" << (maxBodyDisp * 1000.0) << " mm\n";
        requireTrue(maxBodyDisp > 0.008, "regional authority still sculpts unprotected body zone (> 8 mm)");
        requireTrue(maxFootDisp < maxBodyDisp * 0.35, "regional authority keeps handsFeetWeight=0 foot zone strongly anchored");
    }

    std::cout << "normals fit contract: " << step << " checks passed\n";
    return 0;
}
