// Native C++20 / Metal / CUDA implementation of Marigold Normals v1.1 (CreativeML Open RAIL++-M):
// Stable Diffusion 2.1 AutoencoderKL + UNet2DConditionModel (8-ch input) + OpenCLIP ViT-H/14 empty-prompt
// cache + zero-terminal-SNR v-prediction DDIM sampler. Zero Python or external runtime dependencies.
#include "forge/ai/Engine.hpp"
#include "Device.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::ai {
namespace {
namespace fs = std::filesystem;

void traceM(const std::string& msg) {
    static const bool on = std::getenv("FORGE_AI_TRACE") != nullptr;
    if (on) std::fprintf(stderr, "[forge marigold] %s\n", msg.c_str()), std::fflush(stderr);
}

// Lightweight safetensors reader supporting F16, F32, BF16.
struct SafeFile {
    nlohmann::json header;
    std::ifstream file;
    uint64_t dataStart{};
    std::string path;

    explicit SafeFile(const std::string& p) : path(p) {
        file.open(p, std::ios::binary);
        if (!file) throw std::runtime_error("MarigoldNormals: cannot open " + p);
        uint64_t n = 0;
        file.read(reinterpret_cast<char*>(&n), 8);
        std::string h(n, '\0');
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
        if (!file) throw std::runtime_error("MarigoldNormals: short read on " + name);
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
                uint32_t bits = uint32_t(src[i]) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
            return out;
        }
        throw std::runtime_error("MarigoldNormals: unsupported dtype " + dt + " for " + name);
    }

    std::vector<half_t> readHalf(const std::string& name) {
        const auto& t = header.at(name);
        const std::string dt = t.at("dtype").get<std::string>();
        const auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
        const size_t bytes = size_t(off[1] - off[0]);
        std::vector<char> raw(bytes);
        file.seekg(std::streamoff(dataStart + off[0]));
        file.read(raw.data(), std::streamsize(bytes));
        if (!file) throw std::runtime_error("MarigoldNormals: short read on " + name);
        if (dt == "F16") {
            std::vector<half_t> out(bytes / 2);
            std::memcpy(out.data(), raw.data(), bytes);
            return out;
        }
        auto f = readFloat(name);
        std::vector<half_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = floatToHalf(f[i]);
        return out;
    }

    DArr<float> loadF(Device& d, const std::string& name) {
        DArr<float> arr(d, 1);
        arr.upload(readFloat(name));
        return arr;
    }

    DArr<half_t> loadH(Device& d, const std::string& name) {
        DArr<half_t> arr(d, 1);
        arr.upload(readHalf(name));
        return arr;
    }

    // Permute PyTorch Conv2d [Cout, Cin, 3, 3] -> [Cout, 9 * Cin] with inner layout (ky*3 + kx)*Cin + ci
    DArr<half_t> loadConv3x3(Device& d, const std::string& name, int& cOut, int& cIn) {
        const auto sh = shape(name);
        if (sh.size() != 4 || sh[2] != 3 || sh[3] != 3)
            throw std::runtime_error("MarigoldNormals: expected 3x3 conv weight for " + name);
        cOut = int(sh[0]), cIn = int(sh[1]);
        const auto src = readHalf(name);
        std::vector<half_t> dst(src.size());
        for (int co = 0; co < cOut; ++co) {
            for (int ci = 0; ci < cIn; ++ci) {
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        const size_t si = ((size_t(co) * cIn + ci) * 3 + ky) * 3 + kx;
                        const size_t di = size_t(co) * (9 * size_t(cIn)) + size_t(ky * 3 + kx) * cIn + ci;
                        dst[di] = src[si];
                    }
                }
            }
        }
        DArr<half_t> arr(d, 1);
        arr.upload(dst);
        return arr;
    }

    // 1x1 conv [Cout, Cin, 1, 1] is already [Cout, Cin] row-major!
    DArr<half_t> loadConv1x1(Device& d, const std::string& name, int& cOut, int& cIn) {
        const auto sh = shape(name);
        if (sh.size() != 4 || sh[2] != 1 || sh[3] != 1)
            throw std::runtime_error("MarigoldNormals: expected 1x1 conv weight for " + name);
        cOut = int(sh[0]), cIn = int(sh[1]);
        return loadH(d, name);
    }
};

std::string findModelFile(const std::string& dir, const std::string& sub, const std::vector<std::string>& names) {
    for (const auto& nm : names) {
        const fs::path p = fs::path(dir) / sub / nm;
        if (fs::exists(p)) return p.string();
    }
    throw std::runtime_error("MarigoldNormals: missing weights under " + (fs::path(dir) / sub).string());
}

struct Conv3 {
    DArr<half_t> w, b;
    int cOut{}, cIn{};
    void load(SafeFile& sf, Device& d, const std::string& pfx) {
        w = sf.loadConv3x3(d, pfx + ".weight", cOut, cIn);
        b = sf.loadH(d, pfx + ".bias");
    }
    void run(Device& d, HV x, int H, int W, int stride, int padL, int padT, HV out, DArr<half_t>& scratch) const {
        const int outH = (stride == 1) ? H : (H / 2);
        const int outW = (stride == 1) ? W : (W / 2);
        const int stripH = std::max(1, std::min(outH, 16384 / std::max(1, outW)));
        const size_t need = size_t(stripH) * outW * 9 * cIn;
        if (scratch.size() < need) scratch.resize(need);
        for (int y0 = 0; y0 < outH; y0 += stripH) {
            const int sh = std::min(stripH, outH - y0);
            d.im2col2dStrip(x, scratch, H, W, cIn, stride, padL, padT, y0, sh, outW);
            d.linear(scratch, w, b, out + size_t(y0) * outW * cOut, sh * outW, 9 * cIn, cOut);
        }
    }
};

struct LinearL {
    DArr<half_t> w, b;
    int cOut{}, cIn{};
    bool hasBias{};
    void load(SafeFile& sf, Device& d, const std::string& pfx, bool reqBias = true) {
        const auto sh = sf.shape(pfx + ".weight");
        if (sh.size() == 4 && sh[2] == 1 && sh[3] == 1) {
            cOut = int(sh[0]), cIn = int(sh[1]);
        } else if (sh.size() == 2) {
            cOut = int(sh[0]), cIn = int(sh[1]);
        } else {
            throw std::runtime_error("MarigoldNormals: unexpected linear shape for " + pfx);
        }
        w = sf.loadH(d, pfx + ".weight");
        hasBias = sf.has(pfx + ".bias");
        if (hasBias) b = sf.loadH(d, pfx + ".bias");
        else if (reqBias) throw std::runtime_error("MarigoldNormals: missing bias for " + pfx);
    }
    void run(Device& d, HV x, HV y, int rows) const {
        d.linear(x, w, hasBias ? HV(b) : HV{}, y, rows, cIn, cOut);
    }
};

struct NormL {
    DArr<float> g, b;
    void load(SafeFile& sf, Device& d, const std::string& pfx) {
        g = sf.loadF(d, pfx + ".weight");
        b = sf.loadF(d, pfx + ".bias");
    }
};

struct ResBlock {
    NormL norm1, norm2;
    Conv3 conv1, conv2;
    LinearL timeProj;
    bool hasTime{false};
    LinearL shortcut;
    bool hasShortcut{false};
    float eps{1e-5f};

    void load(SafeFile& sf, Device& d, const std::string& pfx, float normEps) {
        eps = normEps;
        norm1.load(sf, d, pfx + ".norm1");
        conv1.load(sf, d, pfx + ".conv1");
        norm2.load(sf, d, pfx + ".norm2");
        conv2.load(sf, d, pfx + ".conv2");
        hasTime = sf.has(pfx + ".time_emb_proj.weight");
        if (hasTime) timeProj.load(sf, d, pfx + ".time_emb_proj", true);
        hasShortcut = sf.has(pfx + ".conv_shortcut.weight");
        if (hasShortcut) shortcut.load(sf, d, pfx + ".conv_shortcut", true);
    }

    DArr<half_t> run(Device& d, HV x, int H, int W, HV tembSilu, DArr<half_t>& scratch) const {
        const int hw = H * W;
        DArr<half_t> h1(d, size_t(hw) * conv1.cIn);
        d.groupNorm2d(x, h1, norm1.g, norm1.b, hw, conv1.cIn, 32, eps, true);
        DArr<half_t> h2(d, size_t(hw) * conv1.cOut);
        conv1.run(d, h1, H, W, 1, 1, 1, h2, scratch);
        h1.reset();
        if (hasTime) {
            DArr<half_t> tb(d, size_t(conv1.cOut));
            timeProj.run(d, tembSilu, tb, 1);
            d.addBroadcastH(h2, tb, hw, conv1.cOut);
        }
        d.groupNorm2d(h2, h2, norm2.g, norm2.b, hw, conv2.cIn, 32, eps, true);
        DArr<half_t> out(d, size_t(hw) * conv2.cOut);
        conv2.run(d, h2, H, W, 1, 1, 1, out, scratch);
        h2.reset();
        if (hasShortcut) {
            DArr<half_t> sk(d, size_t(hw) * conv2.cOut);
            shortcut.run(d, x, sk, hw);
            d.addH(out, sk, size_t(hw) * conv2.cOut);
        } else {
            d.addH(out, x, size_t(hw) * conv2.cOut);
        }
        return out;
    }
};

struct VaeMidAttn {
    NormL gn;
    LinearL toQ, toK, toV, toOut;
    int C{512};
    void load(SafeFile& sf, Device& d, const std::string& pfx) {
        gn.load(sf, d, pfx + ".group_norm");
        toQ.load(sf, d, pfx + ".to_q", true);
        toK.load(sf, d, pfx + ".to_k", true);
        toV.load(sf, d, pfx + ".to_v", true);
        toOut.load(sf, d, pfx + ".to_out.0", true);
        C = toQ.cIn;
    }
    DArr<half_t> run(Device& d, HV x, int H, int W) const {
        const int hw = H * W;
        DArr<half_t> h(d, size_t(hw) * C);
        d.groupNorm2d(x, h, gn.g, gn.b, hw, C, 32, 1e-6f, false);
        DArr<half_t> q(d, size_t(hw) * C), k(d, size_t(hw) * C), v(d, size_t(hw) * C), o(d, size_t(hw) * C);
        toQ.run(d, h, q, hw);
        toK.run(d, h, k, hw);
        toV.run(d, h, v, hw);
        d.attention(q, k, v, o, 1, hw, hw, C);
        q.reset(), k.reset(), v.reset();
        toOut.run(d, o, h, hw);
        d.addH(h, x, size_t(hw) * C);
        return h;
    }
};

struct SpatialTransformer {
    NormL gn, norm1, norm2, norm3;
    LinearL projIn, projOut;
    LinearL a1Q, a1K, a1V, a1Out;
    LinearL a2Q, a2K, a2V, a2Out;
    LinearL ffProj, ffOut;
    int C{}, heads{}, hd{64};

    void load(SafeFile& sf, Device& d, const std::string& pfx, int numHeads) {
        heads = numHeads;
        gn.load(sf, d, pfx + ".norm");
        projIn.load(sf, d, pfx + ".proj_in", true);
        projOut.load(sf, d, pfx + ".proj_out", true);
        C = projIn.cIn;
        hd = C / heads;
        const std::string tb = pfx + ".transformer_blocks.0";
        norm1.load(sf, d, tb + ".norm1");
        a1Q.load(sf, d, tb + ".attn1.to_q", false);
        a1K.load(sf, d, tb + ".attn1.to_k", false);
        a1V.load(sf, d, tb + ".attn1.to_v", false);
        a1Out.load(sf, d, tb + ".attn1.to_out.0", true);
        norm2.load(sf, d, tb + ".norm2");
        a2Q.load(sf, d, tb + ".attn2.to_q", false);
        a2K.load(sf, d, tb + ".attn2.to_k", false);
        a2V.load(sf, d, tb + ".attn2.to_v", false);
        a2Out.load(sf, d, tb + ".attn2.to_out.0", true);
        norm3.load(sf, d, tb + ".norm3");
        ffProj.load(sf, d, tb + ".ff.net.0.proj", true);
        ffOut.load(sf, d, tb + ".ff.net.2", true);
    }

    DArr<half_t> run(Device& d, HV x, int H, int W, HV ctx, int ctxTokens) const {
        const int hw = H * W;
        DArr<half_t> h(d, size_t(hw) * C), t(d, size_t(hw) * C);
        d.groupNorm2d(x, t, gn.g, gn.b, hw, C, 32, 1e-6f, false);
        projIn.run(d, t, h, hw);

        // 1) Self-attention
        d.layerNormH(h, t, norm1.g, norm1.b, hw, C, 1e-5f);
        {
            DArr<half_t> q(d, size_t(hw) * C), k(d, size_t(hw) * C), v(d, size_t(hw) * C);
            DArr<half_t> qs(d, size_t(hw) * C), ks(d, size_t(hw) * C), vs(d, size_t(hw) * C), os(d, size_t(hw) * C);
            a1Q.run(d, t, q, hw), a1K.run(d, t, k, hw), a1V.run(d, t, v, hw);
            d.splitHeads(q, qs, hw, heads, hd);
            d.splitHeads(k, ks, hw, heads, hd);
            d.splitHeads(v, vs, hw, heads, hd);
            d.attention(qs, ks, vs, os, heads, hw, hw, hd);
            d.mergeHeads(os, q, hw, heads, hd);
            a1Out.run(d, q, t, hw);
            d.addH(h, t, size_t(hw) * C);
        }

        // 2) Cross-attention to empty prompt context [ctxTokens, 1024]
        d.layerNormH(h, t, norm2.g, norm2.b, hw, C, 1e-5f);
        {
            DArr<half_t> q(d, size_t(hw) * C), qs(d, size_t(hw) * C), os(d, size_t(hw) * C);
            DArr<half_t> k(d, size_t(ctxTokens) * C), v(d, size_t(ctxTokens) * C);
            DArr<half_t> ks(d, size_t(ctxTokens) * C), vs(d, size_t(ctxTokens) * C);
            a2Q.run(d, t, q, hw);
            a2K.run(d, ctx, k, ctxTokens);
            a2V.run(d, ctx, v, ctxTokens);
            d.splitHeads(q, qs, hw, heads, hd);
            d.splitHeads(k, ks, ctxTokens, heads, hd);
            d.splitHeads(v, vs, ctxTokens, heads, hd);
            d.attention(qs, ks, vs, os, heads, hw, ctxTokens, hd);
            d.mergeHeads(os, q, hw, heads, hd);
            a2Out.run(d, q, t, hw);
            d.addH(h, t, size_t(hw) * C);
        }

        // 3) FeedForward (GeGLU)
        d.layerNormH(h, t, norm3.g, norm3.b, hw, C, 1e-5f);
        {
            const int D = ffOut.cIn; // 4 * C
            DArr<half_t> ff1(d, size_t(hw) * 2 * D), ff2(d, size_t(hw) * D);
            ffProj.run(d, t, ff1, hw);
            d.geglu(ff1, ff2, hw, D);
            ff1.reset();
            ffOut.run(d, ff2, t, hw);
            d.addH(h, t, size_t(hw) * C);
        }

        projOut.run(d, h, t, hw);
        d.addH(t, x, size_t(hw) * C);
        return t;
    }
};

// Compute OpenCLIP ViT-H/14 empty prompt [77, 1024] natively on Metal/CUDA once and cache to empty_prompt.bin!
std::vector<float> computeOrLoadEmptyPrompt(Device& d, const std::string& weightsDir) {
    const fs::path cachePath = fs::path(weightsDir) / "empty_prompt.bin";
    constexpr size_t kElems = 77 * 1024;
    if (fs::exists(cachePath)) {
        std::ifstream in(cachePath, std::ios::binary);
        std::vector<float> out(kElems);
        in.read(reinterpret_cast<char*>(out.data()), std::streamsize(kElems * sizeof(float)));
        if (in && size_t(in.gcount()) == kElems * sizeof(float)) {
            traceM("loaded cached empty_prompt.bin");
            return out;
        }
    }

    traceM("computing empty prompt via native OpenCLIP ViT-H/14");
    const std::string clipPath = findModelFile(weightsDir, "text_encoder", {"model.fp16.safetensors", "model.safetensors"});
    SafeFile sf(clipPath);

    // SD 2.1 OpenCLIP tokenizer for "": bos=49406, eos=49407, pad=0 ("!")
    std::vector<int> ids(77, 0);
    ids[0] = 49406;
    ids[1] = 49407;

    const auto tokEmb = sf.readFloat("text_model.embeddings.token_embedding.weight");
    const auto posEmb = sf.readFloat("text_model.embeddings.position_embedding.weight");
    std::vector<half_t> xHost(kElems);
    for (int t = 0; t < 77; ++t) {
        const size_t tOff = size_t(ids[size_t(t)]) * 1024;
        const size_t pOff = size_t(t) * 1024;
        for (int c = 0; c < 1024; ++c) xHost[pOff + c] = floatToHalf(tokEmb[tOff + c] + posEmb[pOff + c]);
    }
    DArr<half_t> x(d, kElems);
    x.upload(xHost);

    DArr<half_t> ln(d, kElems), q(d, kElems), k(d, kElems), v(d, kElems);
    DArr<half_t> qs(d, kElems), ks(d, kElems), vs(d, kElems), os(d, kElems);
    DArr<half_t> mlp(d, 77 * 4096);

    for (int L = 0; L < 23; ++L) {
        const std::string p = "text_model.encoder.layers." + std::to_string(L);
        NormL ln1, ln2;
        LinearL qP, kP, vP, oP, fc1, fc2;
        ln1.load(sf, d, p + ".layer_norm1");
        qP.load(sf, d, p + ".self_attn.q_proj", true);
        kP.load(sf, d, p + ".self_attn.k_proj", true);
        vP.load(sf, d, p + ".self_attn.v_proj", true);
        oP.load(sf, d, p + ".self_attn.out_proj", true);
        ln2.load(sf, d, p + ".layer_norm2");
        fc1.load(sf, d, p + ".mlp.fc1", true);
        fc2.load(sf, d, p + ".mlp.fc2", true);

        d.layerNormH(x, ln, ln1.g, ln1.b, 77, 1024, 1e-5f);
        qP.run(d, ln, q, 77), kP.run(d, ln, k, 77), vP.run(d, ln, v, 77);
        d.splitHeads(q, qs, 77, 16, 64);
        d.splitHeads(k, ks, 77, 16, 64);
        d.splitHeads(v, vs, 77, 16, 64);
        d.causalAttention(qs, ks, vs, os, 16, 77, 64);
        d.mergeHeads(os, q, 77, 16, 64);
        oP.run(d, q, ln, 77);
        d.addH(x, ln, kElems);

        d.layerNormH(x, ln, ln2.g, ln2.b, 77, 1024, 1e-5f);
        fc1.run(d, ln, mlp, 77);
        d.gelu(mlp, 77 * 4096);
        fc2.run(d, mlp, ln, 77);
        d.addH(x, ln, kElems);
    }

    NormL finalLn;
    finalLn.load(sf, d, "text_model.final_layer_norm");
    d.layerNormH(x, ln, finalLn.g, finalLn.b, 77, 1024, 1e-5f);
    const auto outH = ln.download(kElems);
    std::vector<float> out(kElems);
    for (size_t i = 0; i < kElems; ++i) out[i] = halfToFloat(outH[i]);

    // Cache atomically if weights directory is writable
    const fs::path tmpPath = cachePath.string() + ".tmp";
    std::ofstream f(tmpPath, std::ios::binary);
    if (f) {
        f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(kElems * sizeof(float)));
        f.close();
        if (f) {
            std::error_code ec;
            fs::rename(tmpPath, cachePath, ec);
            if (ec) fs::remove(tmpPath, ec);
        }
    }
    return out;
}

// High-quality separable Lanczos-3 resize for float32 [H, W, 3] (preserves crisp 1-2px normal creases).
double lanczos3Weight(double x) {
    constexpr double kPi = 3.14159265358979323846;
    x = std::abs(x);
    if (x < 1e-8) return 1.0;
    if (x >= 3.0) return 0.0;
    const double px = kPi * x;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}

std::vector<float> resizeFloat3(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    if (sw == dw && sh == dh) return src;
    const double sx = double(sw) / double(dw), sy = double(sh) / double(dh);
    const double suppX = std::max(1.0, sx), suppY = std::max(1.0, sy);
    std::vector<float> tmp(size_t(sh) * dw * 3, 0.f);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < dw; ++x) {
            const double cx = (double(x) + 0.5) * sx - 0.5;
            const int x0 = int(std::floor(cx - 3.0 * suppX));
            const int x1 = int(std::ceil(cx + 3.0 * suppX));
            double acc[3] = {0, 0, 0}, wSum = 0;
            for (int ix = x0; ix <= x1; ++ix) {
                const int rx = std::clamp(ix, 0, sw - 1);
                const double w = lanczos3Weight((cx - double(ix)) / suppX);
                const size_t si = (size_t(y) * sw + size_t(rx)) * 3;
                acc[0] += w * src[si], acc[1] += w * src[si + 1], acc[2] += w * src[si + 2];
                wSum += w;
            }
            const size_t di = (size_t(y) * dw + size_t(x)) * 3;
            const double inv = wSum > 1e-8 ? 1.0 / wSum : 1.0;
            tmp[di] = float(acc[0] * inv), tmp[di + 1] = float(acc[1] * inv), tmp[di + 2] = float(acc[2] * inv);
        }
    }
    std::vector<float> dst(size_t(dh) * dw * 3, 0.f);
    for (int y = 0; y < dh; ++y) {
        const double cy = (double(y) + 0.5) * sy - 0.5;
        const int y0 = int(std::floor(cy - 3.0 * suppY));
        const int y1 = int(std::ceil(cy + 3.0 * suppY));
        for (int x = 0; x < dw; ++x) {
            double acc[3] = {0, 0, 0}, wSum = 0;
            for (int iy = y0; iy <= y1; ++iy) {
                const int ry = std::clamp(iy, 0, sh - 1);
                const double w = lanczos3Weight((cy - double(iy)) / suppY);
                const size_t si = (size_t(ry) * dw + size_t(x)) * 3;
                acc[0] += w * tmp[si], acc[1] += w * tmp[si + 1], acc[2] += w * tmp[si + 2];
                wSum += w;
            }
            const size_t di = (size_t(y) * dw + size_t(x)) * 3;
            const double inv = wSum > 1e-8 ? 1.0 / wSum : 1.0;
            dst[di] = float(acc[0] * inv), dst[di + 1] = float(acc[1] * inv), dst[di + 2] = float(acc[2] * inv);
        }
    }
    return dst;
}

} // namespace

struct MarigoldNormals::Impl {
    Device& d;
    DArr<half_t> emptyPrompt; // [77, 1024]

    // VAE Encoder
    Conv3 encConvIn, encConvOut;
    NormL encNormOut;
    LinearL quantConv;
    struct VaeDown {
        ResBlock res[2];
        Conv3 down;
        bool hasDown{false};
    } encDown[4];
    ResBlock encMid0, encMid1;
    VaeMidAttn encMidAttn;

    // VAE Decoder
    LinearL postQuantConv;
    Conv3 decConvIn, decConvOut;
    NormL decNormOut;
    ResBlock decMid0, decMid1;
    VaeMidAttn decMidAttn;
    struct VaeUp {
        ResBlock res[3];
        Conv3 up;
        bool hasUp{false};
    } decUp[4];

    // UNet2DConditionModel (SD 2.1, 8->4)
    LinearL timeLin1, timeLin2;
    Conv3 unetConvIn, unetConvOut;
    NormL unetNormOut;
    struct UnetDown {
        ResBlock res[2];
        SpatialTransformer attn[2];
        bool hasAttn{false};
        Conv3 down;
        bool hasDown{false};
    } uDown[4];
    ResBlock uMid0, uMid1;
    SpatialTransformer uMidAttn;
    struct UnetUp {
        ResBlock res[3];
        SpatialTransformer attn[3];
        bool hasAttn{false};
        Conv3 up;
        bool hasUp{false};
    } uUp[4];

    // Zero-terminal-SNR DDIM schedule (1000 train timesteps, scaled_linear [0.00085, 0.012])
    std::vector<double> alphasCumprod;

    explicit Impl(const std::string& weightsDir) : d(sharedDeviceRef()) {
        // 1) Empty prompt embedding [77, 1024]
        const auto ep = computeOrLoadEmptyPrompt(d, weightsDir);
        std::vector<half_t> epH(ep.size());
        for (size_t i = 0; i < ep.size(); ++i) epH[i] = floatToHalf(ep[i]);
        emptyPrompt.bind(d);
        emptyPrompt.upload(epH);

        // 2) Load VAE
        traceM("loading VAE");
        {
            SafeFile sf(findModelFile(weightsDir, "vae", {"diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"}));
            encConvIn.load(sf, d, "encoder.conv_in");
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "encoder.down_blocks." + std::to_string(b);
                encDown[b].res[0].load(sf, d, bp + ".resnets.0", 1e-6f);
                encDown[b].res[1].load(sf, d, bp + ".resnets.1", 1e-6f);
                encDown[b].hasDown = sf.has(bp + ".downsamplers.0.conv.weight");
                if (encDown[b].hasDown) encDown[b].down.load(sf, d, bp + ".downsamplers.0.conv");
            }
            encMid0.load(sf, d, "encoder.mid_block.resnets.0", 1e-6f);
            encMidAttn.load(sf, d, "encoder.mid_block.attentions.0");
            encMid1.load(sf, d, "encoder.mid_block.resnets.1", 1e-6f);
            encNormOut.load(sf, d, "encoder.conv_norm_out");
            encConvOut.load(sf, d, "encoder.conv_out");
            quantConv.load(sf, d, "quant_conv", true);

            postQuantConv.load(sf, d, "post_quant_conv", true);
            decConvIn.load(sf, d, "decoder.conv_in");
            decMid0.load(sf, d, "decoder.mid_block.resnets.0", 1e-6f);
            decMidAttn.load(sf, d, "decoder.mid_block.attentions.0");
            decMid1.load(sf, d, "decoder.mid_block.resnets.1", 1e-6f);
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "decoder.up_blocks." + std::to_string(b);
                for (int r = 0; r < 3; ++r) decUp[b].res[r].load(sf, d, bp + ".resnets." + std::to_string(r), 1e-6f);
                decUp[b].hasUp = sf.has(bp + ".upsamplers.0.conv.weight");
                if (decUp[b].hasUp) decUp[b].up.load(sf, d, bp + ".upsamplers.0.conv");
            }
            decNormOut.load(sf, d, "decoder.conv_norm_out");
            decConvOut.load(sf, d, "decoder.conv_out");
        }

        // 3) Load UNet
        traceM("loading UNet");
        {
            SafeFile sf(findModelFile(weightsDir, "unet", {"diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"}));
            timeLin1.load(sf, d, "time_embedding.linear_1", true);
            timeLin2.load(sf, d, "time_embedding.linear_2", true);
            unetConvIn.load(sf, d, "conv_in");
            const int downHeads[4] = {5, 10, 20, 0};
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "down_blocks." + std::to_string(b);
                uDown[b].hasAttn = downHeads[b] > 0;
                for (int r = 0; r < 2; ++r) {
                    uDown[b].res[r].load(sf, d, bp + ".resnets." + std::to_string(r), 1e-5f);
                    if (uDown[b].hasAttn) uDown[b].attn[r].load(sf, d, bp + ".attentions." + std::to_string(r), downHeads[b]);
                }
                uDown[b].hasDown = sf.has(bp + ".downsamplers.0.conv.weight");
                if (uDown[b].hasDown) uDown[b].down.load(sf, d, bp + ".downsamplers.0.conv");
            }
            uMid0.load(sf, d, "mid_block.resnets.0", 1e-5f);
            uMidAttn.load(sf, d, "mid_block.attentions.0", 20);
            uMid1.load(sf, d, "mid_block.resnets.1", 1e-5f);
            const int upHeads[4] = {0, 20, 10, 5};
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "up_blocks." + std::to_string(b);
                uUp[b].hasAttn = upHeads[b] > 0;
                for (int r = 0; r < 3; ++r) {
                    uUp[b].res[r].load(sf, d, bp + ".resnets." + std::to_string(r), 1e-5f);
                    if (uUp[b].hasAttn) uUp[b].attn[r].load(sf, d, bp + ".attentions." + std::to_string(r), upHeads[b]);
                }
                uUp[b].hasUp = sf.has(bp + ".upsamplers.0.conv.weight");
                if (uUp[b].hasUp) uUp[b].up.load(sf, d, bp + ".upsamplers.0.conv");
            }
            unetNormOut.load(sf, d, "conv_norm_out");
            unetConvOut.load(sf, d, "conv_out");
        }

        // 4) Precompute scaled_linear + rescale_betas_zero_snr alphas_cumprod (exact diffusers DDIMScheduler)
        constexpr int kT = 1000;
        const double b0 = std::sqrt(0.00085), b1 = std::sqrt(0.012);
        alphasCumprod.resize(kT);
        double prod = 1.0;
        for (int t = 0; t < kT; ++t) {
            const double sqb = b0 + (b1 - b0) * (double(t) / double(kT - 1));
            const double beta = sqb * sqb;
            prod *= (1.0 - beta);
            alphasCumprod[size_t(t)] = prod;
        }
        // rescale_zero_terminal_snr
        const double a0 = std::sqrt(alphasCumprod[0]);
        const double aT = std::sqrt(alphasCumprod[kT - 1]);
        for (int t = 0; t < kT; ++t) {
            const double s = (std::sqrt(alphasCumprod[size_t(t)]) - aT) * (a0 / (a0 - aT));
            alphasCumprod[size_t(t)] = std::clamp(s * s, 0.0, 1.0);
        }
        traceM("MarigoldNormals ready");
    }

    // Encode [H, W, 3] in [-1, 1] -> [H/8, W/8, 4] scaled by 0.18215
    DArr<half_t> encodeVAE(const std::vector<float>& imgNorm, int H, int W) {
        DArr<half_t> scratch(d, 1);
        std::vector<half_t> inH(imgNorm.size());
        for (size_t i = 0; i < imgNorm.size(); ++i) inH[i] = floatToHalf(imgNorm[i]);
        DArr<half_t> x(d, inH.size());
        x.upload(inH);

        int h = H, w = W;
        DArr<half_t> cur(d, size_t(h) * w * encConvIn.cOut);
        encConvIn.run(d, x, h, w, 1, 1, 1, cur, scratch);
        x.reset();

        for (int b = 0; b < 4; ++b) {
            cur = encDown[b].res[0].run(d, cur, h, w, HV{}, scratch);
            cur = encDown[b].res[1].run(d, cur, h, w, HV{}, scratch);
            if (encDown[b].hasDown) {
                // VAE Downsample2D uses asymmetric pad (0, 1, 0, 1) -> padL=0, padT=0, stride=2!
                DArr<half_t> nxt(d, size_t(h / 2) * (w / 2) * encDown[b].down.cOut);
                encDown[b].down.run(d, cur, h, w, 2, 0, 0, nxt, scratch);
                cur = std::move(nxt);
                h /= 2, w /= 2;
            }
        }
        cur = encMid0.run(d, cur, h, w, HV{}, scratch);
        cur = encMidAttn.run(d, cur, h, w);
        cur = encMid1.run(d, cur, h, w, HV{}, scratch);
        d.groupNorm2d(cur, cur, encNormOut.g, encNormOut.b, h * w, 512, 32, 1e-6f, true);

        DArr<half_t> moments(d, size_t(h) * w * 8);
        encConvOut.run(d, cur, h, w, 1, 1, 1, moments, scratch);
        cur.reset();
        DArr<half_t> qm(d, size_t(h) * w * 8);
        quantConv.run(d, moments, qm, h * w);
        moments.reset();

        // Posterior mode = mean (first 4 of 8 channels) * 0.18215
        const auto qHost = qm.download(size_t(h) * w * 8);
        std::vector<half_t> latH(size_t(h) * w * 4);
        for (int i = 0; i < h * w; ++i)
            for (int c = 0; c < 4; ++c) latH[size_t(i) * 4 + c] = floatToHalf(halfToFloat(qHost[size_t(i) * 8 + c]) * 0.18215f);
        DArr<half_t> lat(d, latH.size());
        lat.upload(latH);
        return lat;
    }

    // Decode [lh, lw, 4] (scaled by 0.18215) -> [lh*8, lw*8, 3] float32 in [-1, 1]
    std::vector<float> decodeVAE(const std::vector<float>& latent, int lh, int lw) {
        DArr<half_t> scratch(d, 1);
        std::vector<half_t> inH(latent.size());
        for (size_t i = 0; i < latent.size(); ++i) inH[i] = floatToHalf(latent[i] / 0.18215f);
        DArr<half_t> z(d, inH.size());
        z.upload(inH);

        int h = lh, w = lw;
        DArr<half_t> pq(d, size_t(h) * w * 4);
        postQuantConv.run(d, z, pq, h * w);
        z.reset();

        DArr<half_t> cur(d, size_t(h) * w * decConvIn.cOut);
        decConvIn.run(d, pq, h, w, 1, 1, 1, cur, scratch);
        pq.reset();

        cur = decMid0.run(d, cur, h, w, HV{}, scratch);
        cur = decMidAttn.run(d, cur, h, w);
        cur = decMid1.run(d, cur, h, w, HV{}, scratch);

        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < 3; ++r) cur = decUp[b].res[r].run(d, cur, h, w, HV{}, scratch);
            if (decUp[b].hasUp) {
                const int c = decUp[b].up.cIn;
                DArr<half_t> up(d, size_t(h * 2) * (w * 2) * c);
                d.upsample2d(cur, up, h, w, c);
                cur.reset();
                h *= 2, w *= 2;
                DArr<half_t> nxt(d, size_t(h) * w * decUp[b].up.cOut);
                decUp[b].up.run(d, up, h, w, 1, 1, 1, nxt, scratch);
                cur = std::move(nxt);
            }
        }
        d.groupNorm2d(cur, cur, decNormOut.g, decNormOut.b, h * w, 128, 32, 1e-6f, true);
        DArr<half_t> outH(d, size_t(h) * w * 3);
        decConvOut.run(d, cur, h, w, 1, 1, 1, outH, scratch);
        cur.reset();
        const auto hostH = outH.download(size_t(h) * w * 3);
        std::vector<float> out(hostH.size());
        for (size_t i = 0; i < hostH.size(); ++i) out[i] = halfToFloat(hostH[i]);
        return out;
    }

    // One UNet forward pass: rgbLat [lh, lw, 4] + zLat [lh, lw, 4] -> v_pred [lh, lw, 4]
    std::vector<float> runUNet(HV rgbLat, const std::vector<float>& zLat, int lh, int lw, int timestep) {
        DArr<half_t> scratch(d, 1);

        // Sinusoidal timestep embedding (SD2.1 flip_sin_to_cos = true -> [cos, sin])
        std::vector<half_t> teIn(320);
        for (int i = 0; i < 160; ++i) {
            const double f = std::exp(-std::log(10000.0) * double(i) / 160.0) * double(timestep);
            teIn[size_t(i)] = floatToHalf(float(std::cos(f)));
            teIn[size_t(160 + i)] = floatToHalf(float(std::sin(f)));
        }
        DArr<half_t> te0(d, 320), te1(d, 1280), tembSilu(d, 1280);
        te0.upload(teIn);
        timeLin1.run(d, te0, te1, 1);
        d.silu(te1, 1280);
        timeLin2.run(d, te1, tembSilu, 1);
        d.silu(tembSilu, 1280);

        // Concatenate [rgb_latent, noisy_target_latent] -> 8 channels
        std::vector<half_t> zH(zLat.size());
        for (size_t i = 0; i < zLat.size(); ++i) zH[i] = floatToHalf(zLat[i]);
        DArr<half_t> zDev(d, zH.size());
        zDev.upload(zH);
        DArr<half_t> x8(d, size_t(lh) * lw * 8);
        d.concatCh2d(rgbLat, zDev, x8, lh * lw, 4, 4);
        zDev.reset();

        int h = lh, w = lw;
        DArr<half_t> cur(d, size_t(h) * w * 320);
        unetConvIn.run(d, x8, h, w, 1, 1, 1, cur, scratch);
        x8.reset();

        struct Skip {
            DArr<half_t> data;
            int C{};
        };
        std::vector<Skip> skips;
        skips.reserve(12);
        auto pushSkip = [&](const DArr<half_t>& src, int ch) {
            DArr<half_t> cp(d, src.size());
            d.copy(cp.v().buf, 0, src.v().buf, 0, src.size() * sizeof(half_t));
            skips.push_back({std::move(cp), ch});
        };
        pushSkip(cur, 320);

        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < 2; ++r) {
                cur = uDown[b].res[r].run(d, cur, h, w, tembSilu, scratch);
                if (uDown[b].hasAttn) cur = uDown[b].attn[r].run(d, cur, h, w, emptyPrompt, 77);
                pushSkip(cur, uDown[b].res[r].conv2.cOut);
            }
            if (uDown[b].hasDown) {
                DArr<half_t> nxt(d, size_t(h / 2) * (w / 2) * uDown[b].down.cOut);
                uDown[b].down.run(d, cur, h, w, 2, 1, 1, nxt, scratch);
                cur = std::move(nxt);
                h /= 2, w /= 2;
                pushSkip(cur, uDown[b].down.cOut);
            }
        }

        cur = uMid0.run(d, cur, h, w, tembSilu, scratch);
        cur = uMidAttn.run(d, cur, h, w, emptyPrompt, 77);
        cur = uMid1.run(d, cur, h, w, tembSilu, scratch);

        int curC = 1280;
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < 3; ++r) {
                Skip sk = std::move(skips.back());
                skips.pop_back();
                DArr<half_t> cat(d, size_t(h) * w * size_t(curC + sk.C));
                d.concatCh2d(cur, sk.data, cat, h * w, curC, sk.C);
                cur.reset(), sk.data.reset();
                cur = uUp[b].res[r].run(d, cat, h, w, tembSilu, scratch);
                cat.reset();
                curC = uUp[b].res[r].conv2.cOut;
                if (uUp[b].hasAttn) cur = uUp[b].attn[r].run(d, cur, h, w, emptyPrompt, 77);
            }
            if (uUp[b].hasUp) {
                DArr<half_t> up(d, size_t(h * 2) * (w * 2) * curC);
                d.upsample2d(cur, up, h, w, curC);
                cur.reset();
                h *= 2, w *= 2;
                DArr<half_t> nxt(d, size_t(h) * w * uUp[b].up.cOut);
                uUp[b].up.run(d, up, h, w, 1, 1, 1, nxt, scratch);
                cur = std::move(nxt);
                curC = uUp[b].up.cOut;
            }
        }

        d.groupNorm2d(cur, cur, unetNormOut.g, unetNormOut.b, h * w, 320, 32, 1e-5f, true);
        DArr<half_t> outH(d, size_t(h) * w * 4);
        unetConvOut.run(d, cur, h, w, 1, 1, 1, outH, scratch);
        cur.reset();
        const auto hostH = outH.download(size_t(h) * w * 4);
        std::vector<float> out(hostH.size());
        for (size_t i = 0; i < hostH.size(); ++i) out[i] = halfToFloat(hostH[i]);
        return out;
    }
};

MarigoldNormals::MarigoldNormals(const std::string& weightsDir) : impl(std::make_unique<Impl>(weightsDir)) {}
MarigoldNormals::~MarigoldNormals() = default;

std::vector<float> MarigoldNormals::predict(const std::vector<uint8_t>& rgb, int width, int height, const Settings& s) {
    if (width <= 0 || height <= 0 || rgb.size() < size_t(width) * height * 3)
        throw std::invalid_argument("MarigoldNormals::predict: invalid image dimensions");

    // 1) Normalize input RGB [0, 255] -> [-1, 1] and resize longest edge to processingResolution
    std::vector<float> srcF(size_t(width) * height * 3);
    for (size_t i = 0; i < srcF.size(); ++i) srcF[i] = (float(rgb[i]) / 255.0f) * 2.0f - 1.0f;

    const int maxDim = std::max(width, height);
    const int targetMax = s.processingResolution <= 0 ? maxDim : std::max(64, s.processingResolution);
    const double scale = double(targetMax) / double(maxDim);
    const int rW = std::max(1, int(std::lround(double(width) * scale)));
    const int rH = std::max(1, int(std::lround(double(height) * scale)));
    const auto resized = resizeFloat3(srcF, width, height, rW, rH);

    // 2) Replicate-edge pad right & bottom to multiple of 64 (exact skip parity across VAE /8 and UNet /8!)
    const int pW = ((rW + 63) / 64) * 64;
    const int pH = ((rH + 63) / 64) * 64;
    std::vector<float> padded(size_t(pH) * pW * 3);
    for (int y = 0; y < pH; ++y) {
        const int sy = std::min(y, rH - 1);
        for (int x = 0; x < pW; ++x) {
            const int sx = std::min(x, rW - 1);
            std::memcpy(&padded[(size_t(y) * pW + x) * 3], &resized[(size_t(sy) * rW + sx) * 3], 3 * sizeof(float));
        }
    }

    const int lW = pW / 8, lH = pH / 8;
    traceM("encoding image " + std::to_string(pW) + "x" + std::to_string(pH) + " -> latent " + std::to_string(lW) + "x" + std::to_string(lH));
    DArr<half_t> rgbLat = impl->encodeVAE(padded, pH, pW);

    // 3) Build trailing DDIM timesteps for num_inference_steps
    const int steps = std::clamp(s.steps, 1, 50);
    const int stepRatio = 1000 / steps;
    std::vector<int> timesteps;
    for (int k = 0; k < steps; ++k) {
        const int t = int(std::lround(1000.0 - double(k) * (1000.0 / double(steps)))) - 1;
        timesteps.push_back(std::clamp(t, 0, 999));
    }

    // 4) Run ensemble passes & combine via Weiszfeld L1 spherical median (matches diffusers ensemble_normals: sharp edges!)
    const int ens = std::clamp(s.ensemble, 1, 16);
    const size_t nPix = size_t(rH) * rW;
    std::vector<std::vector<float>> ensPreds(size_t(ens), std::vector<float>(nPix * 3));
    std::mt19937_64 rng(s.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int e = 0; e < ens; ++e) {
        std::vector<float> z(size_t(lH) * lW * 4);
        for (float& v : z) v = nd(rng);
        for (int si = 0; si < steps; ++si) {
            const int t = timesteps[size_t(si)];
            const int prevT = t - stepRatio;
            const double alphaT = impl->alphasCumprod[size_t(t)];
            const double betaT = 1.0 - alphaT;
            const double alphaPrev = prevT >= 0 ? impl->alphasCumprod[size_t(prevT)] : impl->alphasCumprod[0];
            const double sqA = std::sqrt(alphaT), sqB = std::sqrt(betaT);
            const double sqAP = std::sqrt(alphaPrev), sqBP = std::sqrt(1.0 - alphaPrev);

            const auto vPred = impl->runUNet(rgbLat, z, lH, lW, t);
            for (size_t i = 0; i < z.size(); ++i) {
                const double x0 = sqA * double(z[i]) - sqB * double(vPred[i]);
                const double eps = sqA * double(vPred[i]) + sqB * double(z[i]);
                z[i] = float(sqAP * x0 + sqBP * eps);
            }
        }
        const auto dec = impl->decodeVAE(z, lH, lW);
        auto& dstE = ensPreds[size_t(e)];
        for (int y = 0; y < rH; ++y) {
            for (int x = 0; x < rW; ++x) {
                const size_t pi = (size_t(y) * pW + x) * 3;
                const size_t ri = (size_t(y) * rW + x) * 3;
                double nx = std::clamp(double(dec[pi]), -1.0, 1.0);
                double ny = std::clamp(double(dec[pi + 1]), -1.0, 1.0);
                double nz = std::clamp(double(dec[pi + 2]), -1.0, 1.0);
                const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-6) nx /= len, ny /= len, nz /= len;
                else nx = 0.0, ny = 0.0, nz = 1.0;
                dstE[ri] = float(nx), dstE[ri + 1] = float(ny), dstE[ri + 2] = float(nz);
            }
        }
    }

    // 5) Compute geodesic L1 spherical median (Weiszfeld iterations) on unit sphere, resize back to (width, height), re-normalize!
    std::vector<float> avgR(nPix * 3);
    if (ens == 1) {
        avgR = std::move(ensPreds[0]);
    } else {
        for (size_t i = 0; i < nPix; ++i) {
            const size_t k = i * 3;
            double mx = 0.0, my = 0.0, mz = 0.0;
            for (int e = 0; e < ens; ++e) {
                mx += ensPreds[size_t(e)][k];
                my += ensPreds[size_t(e)][k + 1];
                mz += ensPreds[size_t(e)][k + 2];
            }
            double len = std::sqrt(mx * mx + my * my + mz * mz);
            if (len > 1e-6) mx /= len, my /= len, mz /= len;
            else mx = 0.0, my = 0.0, mz = 1.0;
            if (ens >= 3) {
                for (int it = 0; it < 12; ++it) {
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int e = 0; e < ens; ++e) {
                        const double ex = ensPreds[size_t(e)][k];
                        const double ey = ensPreds[size_t(e)][k + 1];
                        const double ez = ensPreds[size_t(e)][k + 2];
                        const double dx = mx - ex, dy = my - ey, dz = mz - ez;
                        const double w = 1.0 / std::max(1e-4, std::sqrt(dx * dx + dy * dy + dz * dz));
                        sx += w * ex, sy += w * ey, sz += w * ez;
                    }
                    len = std::sqrt(sx * sx + sy * sy + sz * sz);
                    if (len > 1e-8) mx = sx / len, my = sy / len, mz = sz / len;
                }
            }
            avgR[k] = float(mx), avgR[k + 1] = float(my), avgR[k + 2] = float(mz);
        }
    }
    auto out = resizeFloat3(avgR, rW, rH, width, height);
    for (size_t i = 0; i < size_t(width) * height; ++i) {
        float& nx = out[i * 3];
        float& ny = out[i * 3 + 1];
        float& nz = out[i * 3 + 2];
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-6f) nx /= len, ny /= len, nz /= len;
        else nx = 0.f, ny = 0.f, nz = 1.f;
    }
    impl->d.trimScratch();
    return out;
}

} // namespace forge::ai
