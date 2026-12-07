#include "forge/ai/ShapeFromImage.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/Parallel.hpp"
#include "forge/blender/FlexDualGrid.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace forge::ai {
using blender::ForgeMesh;
using blender::SampledField;

std::vector<uint8_t> prepareShapeImage(const std::vector<uint8_t>& rgba, int w, int h, int& outSize) {
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (rgba[(size_t(y) * w + x) * 4 + 3] > 127) x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
    if (x1 < 0) throw std::invalid_argument("shape image: no figure (the image has no opaque pixels)");
    const int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
    int px, py;
    if (cw > ch) px = int(cw * 0.1), py = int(px + (cw - ch) / 2.0);
    else py = int(ch * 0.1), px = int(py + (ch - cw) / 2.0);
    const int ow = cw + 2 * px, oh = ch + 2 * py;
    std::vector<uint8_t> out(size_t(ow) * oh * 3, 255);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint8_t* s = &rgba[(size_t(y0 + y) * w + x0 + x) * 4];
            const float a = s[3] / 255.0f;
            uint8_t* d = &out[(size_t(py + y) * ow + px + x) * 3];
            for (int c = 0; c < 3; ++c) d[c] = uint8_t(std::clamp(s[c] / 255.0f * a + (1 - a), 0.0f, 1.0f) * 255.0f); // truncates, as the reference
        }
    outSize = ow; // ow == oh up to a pixel of rounding
    (void)oh;
    return out;
}

ForgeMesh shapeFromImage(const std::vector<uint8_t>& rgba, int w, int h, const ShapeFromImageOptions& o, nlohmann::json& report) {
    if (!available()) throw std::runtime_error("image-shape needs Forge's GPU inference engine; this build or machine has none");
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const std::string dir = o.weightsDir;
    int side = 0;
    const std::vector<uint8_t> img = prepareShapeImage(rgba, w, h, side);
    const int imgH = int(img.size() / 3 / size_t(side));

    auto t = clk::now();
    int tokenCount = 0;
    std::vector<float> tokens;
    {
        DinoV2Encoder enc(dir + "/image_encoder_dinov2/model.safetensors");
        tokens = enc.encode(img, side, imgH, tokenCount);
    }
    report["image_encoder_ms"] = ms(t);

    t = clk::now();
    std::vector<float> noise(size_t(2048) * 64);
    {
        std::mt19937_64 rng(o.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : noise) x = nd(rng);
    }
    std::vector<float> latents;
    {
        TripoSGFlow flow(dir + "/transformer/diffusion_pytorch_model.safetensors");
        latents = flow.sample(noise, tokens, tokenCount, o.steps, o.guidance);
    }
    report["flow_ms"] = ms(t);

    // coarse-to-fine sampling of the decoder: every 4th node first, then full resolution only in blocks near the surface
    t = clk::now();
    TripoSGDecoder dec(dir + "/vae/diffusion_pytorch_model.safetensors");
    dec.setLatents(latents);
    const int N = std::max(32, o.resolution / 4 * 4), S = 4, C = N / S;
    const double lo = -1.005, hstep = 2.01 / N;
    std::vector<float> pts;
    auto node = [&](int i, int j, int k) {
        pts.push_back(float(lo + i * hstep)), pts.push_back(float(lo + j * hstep)), pts.push_back(float(lo + k * hstep));
    };
    for (int i = 0; i <= C; ++i)
        for (int j = 0; j <= C; ++j)
            for (int k = 0; k <= C; ++k) node(i * S, j * S, k * S);
    const std::vector<float> coarse = dec.query(pts);
    auto cv = [&](int i, int j, int k) { return coarse[(size_t(i) * (C + 1) + j) * (C + 1) + k]; };
    // near-surface blocks: a sign change or |value| < 1 (TripoSG's own band) at a corner, dilated by one block
    std::vector<uint8_t> near(size_t(C) * C * C, 0), mark(near.size(), 0);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < C; ++j)
            for (int k = 0; k < C; ++k) {
                bool pos = false, neg = false, band = false;
                for (int c = 0; c < 8; ++c) {
                    const float v = cv(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
                    pos |= v > 0, neg |= v <= 0, band |= std::abs(v) < 1.0f;
                }
                near[(size_t(i) * C + j) * C + k] = (pos && neg) || band;
            }
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < C; ++j)
            for (int k = 0; k < C; ++k)
                if (near[(size_t(i) * C + j) * C + k])
                    for (int a = -1; a <= 1; ++a)
                        for (int b = -1; b <= 1; ++b)
                            for (int c = -1; c <= 1; ++c) {
                                const int x = i + a, y = j + b, z = k + c;
                                if (x >= 0 && y >= 0 && z >= 0 && x < C && y < C && z < C) mark[(size_t(x) * C + y) * C + z] = 1;
                            }
    SampledField F;
    F.lo = {lo, lo, lo}, F.h = hstep, F.n[0] = F.n[1] = F.n[2] = N + 1;
    const size_t n1 = size_t(N) + 1;
    F.v.assign(n1 * n1 * n1, 0.0f);
    // everything first from the coarse grid (trilinear), then exact values where it matters
    parallelFor(n1, [&](size_t i) {
        for (size_t j = 0; j < n1; ++j)
            for (size_t k = 0; k < n1; ++k) {
                const int ci = std::min(int(i) / S, C - 1), cj = std::min(int(j) / S, C - 1), ck = std::min(int(k) / S, C - 1);
                const float fx = float(int(i) - ci * S) / S, fy = float(int(j) - cj * S) / S, fz = float(int(k) - ck * S) / S;
                float v = 0;
                for (int c = 0; c < 8; ++c) {
                    const int a = c & 1, b = (c >> 1) & 1, d = (c >> 2) & 1;
                    v += (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (d ? fz : 1 - fz) * cv(ci + a, cj + b, ck + d);
                }
                F.v[(i * n1 + j) * n1 + k] = v;
            }
    });
    std::vector<uint32_t> fineIdx;
    pts.clear();
    std::vector<uint8_t> done(F.v.size(), 0);
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < C; ++j)
            for (int k = 0; k < C; ++k) {
                if (!mark[(size_t(i) * C + j) * C + k]) continue;
                for (int a = 0; a <= S; ++a)
                    for (int b = 0; b <= S; ++b)
                        for (int c = 0; c <= S; ++c) {
                            const size_t x = size_t(i * S + a), y = size_t(j * S + b), z = size_t(k * S + c), id = (x * n1 + y) * n1 + z;
                            if (done[id]) continue;
                            done[id] = 1;
                            fineIdx.push_back(uint32_t(id));
                            node(int(x), int(y), int(z));
                        }
            }
    const std::vector<float> fine = dec.query(pts);
    for (size_t q = 0; q < fineIdx.size(); ++q) F.v[fineIdx[q]] = fine[q];
    report["decode_ms"] = ms(t);
    report["grid"] = N;
    report["decoder_queries"] = coarse.size() + fine.size();

    t = clk::now();
    blender::FlexDualGridOptions fo;
    ForgeMesh mesh = blender::sampledFieldToManifoldMesh(F, fo, "shape");
    report["specks"] = blender::dropSmallPieces(mesh, o.minPieceFaces);
    if (o.heightMetres > 0 && !mesh.positions.empty()) {
        double ylo = 1e9, yhi = -1e9;
        for (const auto& p : mesh.positions) ylo = std::min(ylo, double(p.y)), yhi = std::max(yhi, double(p.y));
        const double s = o.heightMetres / std::max(1e-9, yhi - ylo);
        for (auto& p : mesh.positions) p.x *= s, p.y = (p.y - ylo) * s, p.z *= s; // feet on the ground
        report["scale"] = s;
    }
    report["mesh_ms"] = ms(t);
    report["triangles"] = mesh.numFaces();
    report["device"] = deviceName();
    return mesh;
}

} // namespace forge::ai
