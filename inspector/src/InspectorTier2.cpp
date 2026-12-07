// Forge Inspector Tier 2 (Track A commercially_clean, ~20.3M params = ~39 MiB fp16):
// Native C++20/Metal/CUDA local-global 3D defect localization & surface restoration network.
// Written once over Forge's shared GPU layer (Device.hpp); runs identically on macOS Metal and Windows CUDA
// with zero Python at runtime.
#include "forge/ai/Engine.hpp"
#include "Device.hpp"
#include "forge/Parallel.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace forge::ai {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kRmsEps = 1e-6f;

struct SafeReader {
    nlohmann::json header;
    std::ifstream file;
    uint64_t dataStart{};
    std::string path;

    explicit SafeReader(const std::string& p) : path(p) {
        file.open(p, std::ios::binary);
        if (!file) throw std::runtime_error("ForgeInspectorTier2: cannot open " + p);
        uint64_t n = 0;
        file.read(reinterpret_cast<char*>(&n), 8);
        if (!file || n == 0 || n > (64u << 20))
            throw std::runtime_error("ForgeInspectorTier2: invalid safetensors header in " + p);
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
        if (!file) throw std::runtime_error("ForgeInspectorTier2: short read on " + name);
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
        throw std::runtime_error("ForgeInspectorTier2: unsupported dtype " + dt + " for " + name);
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
            if (!file) throw std::runtime_error("ForgeInspectorTier2: short read on " + name);
            return out;
        }
        auto f = readFloat(name);
        std::vector<half_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = floatToHalf(f[i]);
        return out;
    }
};

struct SwiGLUWeights {
    DArr<half_t> w12; // [2*hid, dim]
    DArr<half_t> w3;  // [dim, hid]
    int dim{0};
    int hid{0};
};

struct LocalBlockWeights {
    DArr<float> normW;    // [D]
    DArr<half_t> edgeW0;  // [D, 2*D+4]
    DArr<half_t> edgeW2;  // [D, D]
    DArr<float> ffnNormW; // [D]
    SwiGLUWeights ffn;
};

struct AttnWeights {
    DArr<half_t> qW;   // [dim, dim]
    DArr<half_t> kW;   // [dim, kvDim]
    DArr<half_t> vW;   // [dim, kvDim]
    DArr<half_t> outW; // [dim, dim]
    int dim{0};
    int kvDim{0};
    int heads{8};
};

struct GlobalBlockWeights {
    DArr<float> n1W;
    AttnWeights sa;
    DArr<float> nCaW;
    AttnWeights ca;
    float caGate{0.0f};
    DArr<float> n2W;
    SwiGLUWeights ffn;
};

void loadSwiGLU(Device& d, SafeReader& sf, const std::string& pfx, SwiGLUWeights& out) {
    const auto s12 = sf.shape(pfx + ".w12.weight");
    const auto s3 = sf.shape(pfx + ".w3.weight");
    out.hid = int(s3[1]);
    out.dim = int(s3[0]);
    if (int(s12[0]) != 2 * out.hid || int(s12[1]) != out.dim)
        throw std::runtime_error("ForgeInspectorTier2: shape mismatch in " + pfx);
    out.w12.bind(d), out.w12.upload(sf.readHalf(pfx + ".w12.weight"));
    out.w3.bind(d), out.w3.upload(sf.readHalf(pfx + ".w3.weight"));
}

void loadAttn(Device& d, SafeReader& sf, const std::string& pfx, int heads, AttnWeights& out) {
    const auto sq = sf.shape(pfx + ".q.weight");
    const auto skv = sf.shape(pfx + ".kv.weight");
    out.dim = int(sq[0]);
    out.kvDim = int(skv[1]);
    out.heads = heads;
    if (int(skv[0]) != 2 * out.dim)
        throw std::runtime_error("ForgeInspectorTier2: kv shape mismatch in " + pfx);
    out.qW.bind(d), out.qW.upload(sf.readHalf(pfx + ".q.weight"));
    auto kvAll = sf.readHalf(pfx + ".kv.weight");
    const size_t halfSz = size_t(out.dim) * size_t(out.kvDim);
    std::vector<half_t> kPart(kvAll.begin(), kvAll.begin() + std::ptrdiff_t(halfSz));
    std::vector<half_t> vPart(kvAll.begin() + std::ptrdiff_t(halfSz), kvAll.end());
    out.kW.bind(d), out.kW.upload(kPart);
    out.vW.bind(d), out.vW.upload(vPart);
    out.outW.bind(d), out.outW.upload(sf.readHalf(pfx + ".out.weight"));
}

inline uint64_t packEdge(uint32_t a, uint32_t b) {
    return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

} // namespace

struct ForgeInspectorTier2::Impl {
    Device* dev{nullptr};
    int inFeatDim{22};
    int localDim{256};
    int globalDim{384};
    int numLatents{256};
    int heads{8};
    int kNeighbors{16};
    int numClasses{7};
    int refCondDim{1024};

    // in_proj: Linear(61->256, b) -> RMSNorm(256) -> SiLU -> Linear(256->256, b)
    DArr<half_t> inW0, inB0, inW3, inB3;
    DArr<float> inNormW;

    std::vector<LocalBlockWeights> localBlocks;

    DArr<float> latentsF; // [numLatents * globalDim]
    DArr<float> encNormQW, encNormKVW;
    AttnWeights encCross;
    std::vector<GlobalBlockWeights> globalBlocks;

    DArr<float> decNormQW, decNormKVW;
    AttnWeights decCross;

    // fuse: RMSNorm(256) -> SwiGLU(256, 512) -> RMSNorm(256)
    DArr<float> fuseN0W, fuseN2W;
    SwiGLUWeights fuseFfn;

    // Tiny output heads evaluated in exact fp32 on host after downloading final hF [N, 256]
    std::vector<float> defectW, defectB; // [7, 256], [7]
    std::vector<float> exciseW, exciseB; // [1, 256], [1]
    std::vector<float> deltaW, deltaB;   // [3, 256], [3]

    explicit Impl(const std::string& path) {
        if (!available())
            throw std::runtime_error("ForgeInspectorTier2: no GPU backend available");
        dev = &sharedDeviceRef();
        SafeReader sf(path);

        const auto sIn0 = sf.shape("in_proj.0.weight");
        localDim = int(sIn0[0]);
        inFeatDim = int(sIn0[1]) - 39; // 39 = 3 + 6 * 6 Fourier PE
        const auto sLat = sf.shape("latents");
        numLatents = int(sLat[1]);
        globalDim = int(sLat[2]);
        const auto sDef = sf.shape("defect_head.weight");
        numClasses = int(sDef[0]);
        if (sf.header.contains("__metadata__")) {
            const auto& md = sf.header["__metadata__"];
            if (md.contains("k_neighbors")) kNeighbors = std::stoi(md["k_neighbors"].get<std::string>());
        }

        inW0.bind(*dev), inW0.upload(sf.readHalf("in_proj.0.weight"));
        inB0.bind(*dev), inB0.upload(sf.readHalf("in_proj.0.bias"));
        inNormW.bind(*dev), inNormW.upload(sf.readFloat("in_proj.1.weight"));
        inW3.bind(*dev), inW3.upload(sf.readHalf("in_proj.3.weight"));
        inB3.bind(*dev), inB3.upload(sf.readHalf("in_proj.3.bias"));

        for (int li = 0; sf.has("local_blocks." + std::to_string(li) + ".norm.weight"); ++li) {
            const std::string pfx = "local_blocks." + std::to_string(li);
            LocalBlockWeights lb;
            lb.normW.bind(*dev), lb.normW.upload(sf.readFloat(pfx + ".norm.weight"));
            lb.edgeW0.bind(*dev), lb.edgeW0.upload(sf.readHalf(pfx + ".edge_mlp.0.weight"));
            lb.edgeW2.bind(*dev), lb.edgeW2.upload(sf.readHalf(pfx + ".edge_mlp.2.weight"));
            lb.ffnNormW.bind(*dev), lb.ffnNormW.upload(sf.readFloat(pfx + ".ffn_norm.weight"));
            loadSwiGLU(*dev, sf, pfx + ".ffn", lb.ffn);
            localBlocks.push_back(std::move(lb));
        }

        latentsF.bind(*dev), latentsF.upload(sf.readFloat("latents"));
        encNormQW.bind(*dev), encNormQW.upload(sf.readFloat("enc_norm_q.weight"));
        encNormKVW.bind(*dev), encNormKVW.upload(sf.readFloat("enc_norm_kv.weight"));
        loadAttn(*dev, sf, "enc_cross", heads, encCross);

        for (int gi = 0; sf.has("global_blocks." + std::to_string(gi) + ".n1.weight"); ++gi) {
            const std::string pfx = "global_blocks." + std::to_string(gi);
            GlobalBlockWeights gb;
            gb.n1W.bind(*dev), gb.n1W.upload(sf.readFloat(pfx + ".n1.weight"));
            loadAttn(*dev, sf, pfx + ".sa", heads, gb.sa);
            gb.nCaW.bind(*dev), gb.nCaW.upload(sf.readFloat(pfx + ".n_ca.weight"));
            loadAttn(*dev, sf, pfx + ".ca", heads, gb.ca);
            refCondDim = gb.ca.kvDim;
            auto g = sf.readFloat(pfx + ".ca_gate");
            gb.caGate = g.empty() ? 0.0f : g[0];
            gb.n2W.bind(*dev), gb.n2W.upload(sf.readFloat(pfx + ".n2.weight"));
            loadSwiGLU(*dev, sf, pfx + ".ffn", gb.ffn);
            globalBlocks.push_back(std::move(gb));
        }

        decNormQW.bind(*dev), decNormQW.upload(sf.readFloat("dec_norm_q.weight"));
        decNormKVW.bind(*dev), decNormKVW.upload(sf.readFloat("dec_norm_kv.weight"));
        loadAttn(*dev, sf, "dec_cross", heads, decCross);

        fuseN0W.bind(*dev), fuseN0W.upload(sf.readFloat("fuse.0.weight"));
        loadSwiGLU(*dev, sf, "fuse.1", fuseFfn);
        fuseN2W.bind(*dev), fuseN2W.upload(sf.readFloat("fuse.2.weight"));

        defectW = sf.readFloat("defect_head.weight");
        defectB = sf.readFloat("defect_head.bias");
        exciseW = sf.readFloat("excise_head.weight");
        exciseB = sf.readFloat("excise_head.bias");
        deltaW = sf.readFloat("delta_head.weight");
        deltaB = sf.readFloat("delta_head.bias");
    }

    void runSwiGLU(HV xIn, const SwiGLUWeights& w, int rows, DArr<half_t>& tmp2, DArr<half_t>& tmp1, DArr<half_t>& out) {
        tmp2.resize(size_t(rows) * 2 * size_t(w.hid));
        tmp1.resize(size_t(rows) * size_t(w.hid));
        out.resize(size_t(rows) * size_t(w.dim));
        dev->linear(xIn, w.w12, {}, tmp2, rows, w.dim, 2 * w.hid);
        dev->swiglu(tmp2, tmp1, rows, w.hid);
        dev->linear(tmp1, w.w3, {}, out, rows, w.hid, w.dim);
    }

    void runAttn(HV qIn, HV kvIn, const AttnWeights& w, int nq, int nk,
                 DArr<half_t>& qFlat, DArr<half_t>& kFlat, DArr<half_t>& vFlat,
                 DArr<half_t>& Q, DArr<half_t>& K, DArr<half_t>& V,
                 DArr<half_t>& O, DArr<half_t>& oFlat, DArr<half_t>& out) {
        const int D = w.dim, H = w.heads, hd = D / H;
        qFlat.resize(size_t(nq) * D);
        kFlat.resize(size_t(nk) * D);
        vFlat.resize(size_t(nk) * D);
        Q.resize(size_t(nq) * D);
        K.resize(size_t(nk) * D);
        V.resize(size_t(nk) * D);
        O.resize(size_t(nq) * D);
        oFlat.resize(size_t(nq) * D);
        out.resize(size_t(nq) * D);

        dev->linear(qIn, w.qW, {}, qFlat, nq, D, D);
        dev->linear(kvIn, w.kW, {}, kFlat, nk, w.kvDim, D);
        dev->linear(kvIn, w.vW, {}, vFlat, nk, w.kvDim, D);
        dev->splitHeads(qFlat, Q, nq, H, hd);
        dev->splitHeads(kFlat, K, nk, H, hd);
        dev->splitHeads(vFlat, V, nk, H, hd);
        dev->attention(Q, K, V, O, H, nq, nk, hd);
        dev->mergeHeads(O, oFlat, nq, H, hd);
        dev->linear(oFlat, w.outW, {}, out, nq, D, D);
    }

    InspectorTier2Output infer(const std::vector<float>& feat22, int N,
                               const std::vector<int32_t>& knnIn,
                               const std::vector<float>& refTokens, int refCount) {
        if (N <= 0) return {};
        if (int(feat22.size()) != N * inFeatDim)
            throw std::runtime_error("ForgeInspectorTier2::infer: feat22 size mismatch");

        const int D = localDim;
        const int G = globalDim;
        const int L = numLatents;
        const int K = std::min(kNeighbors, N);

        std::vector<int32_t> knn = knnIn.empty() ? ForgeInspectorTier2::computeKnn16(feat22, N) : knnIn;
        if (int(knn.size()) != N * K)
            throw std::runtime_error("ForgeInspectorTier2::infer: knnIdx size mismatch");

        // Build [N, 61] = [feat22 (22) | fourier_pos_enc(xyz, 6) (39)] and xyz [N, 3]
        const int inW = inFeatDim + 39;
        std::vector<half_t> xInH(size_t(N) * size_t(inW));
        std::vector<float> xyzF(size_t(N) * 3);
        forge::parallelFor(size_t(N), [&](size_t i) {
            const float* src = feat22.data() + i * size_t(inFeatDim);
            half_t* dst = xInH.data() + i * size_t(inW);
            for (int c = 0; c < inFeatDim; ++c) dst[c] = floatToHalf(src[c]);
            const float x = src[0], y = src[1], z = src[2];
            xyzF[i * 3 + 0] = x;
            xyzF[i * 3 + 1] = y;
            xyzF[i * 3 + 2] = z;
            int off = inFeatDim;
            dst[off++] = floatToHalf(x);
            dst[off++] = floatToHalf(y);
            dst[off++] = floatToHalf(z);
            for (int oct = 0; oct < 6; ++oct) {
                const float freq = float((1 << oct) * kPi);
                dst[off++] = floatToHalf(std::sin(freq * x));
                dst[off++] = floatToHalf(std::sin(freq * y));
                dst[off++] = floatToHalf(std::sin(freq * z));
                dst[off++] = floatToHalf(std::cos(freq * x));
                dst[off++] = floatToHalf(std::cos(freq * y));
                dst[off++] = floatToHalf(std::cos(freq * z));
            }
        });

        DArr<half_t> dIn, dH0, dH1, dNorm;
        DArr<float> dXyz, dHF(*dev, size_t(N) * D);
        DArr<int32_t> dKnn;
        dIn.upload(xInH);
        dXyz.upload(xyzF);
        dKnn.upload(knn);

        // in_proj: Linear(61->D, b) -> RMSNorm -> SiLU -> Linear(D->D, b)
        dH0.resize(size_t(N) * D);
        dH1.resize(size_t(N) * D);
        dev->linear(dIn, inW0, inB0, dH0, N, inW, D);
        dev->rmsNorm(dH0, inNormW, N, D, kRmsEps);
        dev->silu(dH0, size_t(N) * D);
        dev->linear(dH0, inW3, inB3, dH1, N, D, D);
        dev->toF(dH1, dHF, size_t(N) * D, 1.0f);

        // Shared scratch buffers
        const int edgeChunk = 1024;
        DArr<half_t> eIn, eMid, eOut, aggH(*dev, size_t(N) * D);
        DArr<half_t> swTmp2, swTmp1, swOut;
        dNorm.resize(size_t(N) * D);

        // 3 x LocalEdgeConvBlock
        for (const auto& lb : localBlocks) {
            dev->toH(dHF, dNorm, size_t(N) * D);
            dev->rmsNorm(dNorm, lb.normW, N, D, kRmsEps);
            for (int s = 0; s < N; s += edgeChunk) {
                const int cnt = std::min(edgeChunk, N - s);
                const int rows = cnt * K;
                eIn.resize(size_t(rows) * (2 * D + 4));
                eMid.resize(size_t(rows) * D);
                eOut.resize(size_t(rows) * D);
                dev->edgeConvGather(dNorm, dXyz, dKnn, eIn, N, s, cnt, K, D);
                dev->linear(eIn, lb.edgeW0, {}, eMid, rows, 2 * D + 4, D);
                dev->silu(eMid, size_t(rows) * D);
                dev->linear(eMid, lb.edgeW2, {}, eOut, rows, D, D);
                dev->maxPoolK(eOut, aggH + size_t(s) * D, cnt, K, D);
            }
            dev->addToF(dHF, aggH, size_t(N) * D);

            dev->toH(dHF, dNorm, size_t(N) * D);
            dev->rmsNorm(dNorm, lb.ffnNormW, N, D, kRmsEps);
            runSwiGLU(dNorm, lb.ffn, N, swTmp2, swTmp1, swOut);
            dev->addToF(dHF, swOut, size_t(N) * D);
        }

        // Perceiver encoder cross-attention: z = latents + enc_cross(rms(latents), rms(h))
        DArr<float> dZF(*dev, size_t(L) * G);
        dev->copy(dZF.v().buf, 0, latentsF.v().buf, 0, size_t(L) * G * sizeof(float));

        DArr<half_t> zNorm(*dev, size_t(L) * G);
        DArr<half_t> qFlat, kFlat, vFlat, Q, Kbuf, Vbuf, Obuf, oFlat, aOut;

        dev->toH(dZF, zNorm, size_t(L) * G);
        dev->rmsNorm(zNorm, encNormQW, L, G, kRmsEps);
        dev->toH(dHF, dNorm, size_t(N) * D);
        dev->rmsNorm(dNorm, encNormKVW, N, D, kRmsEps);
        runAttn(zNorm, dNorm, encCross, L, N, qFlat, kFlat, vFlat, Q, Kbuf, Vbuf, Obuf, oFlat, aOut);
        dev->addToF(dZF, aOut, size_t(L) * G);

        // Optional DINOv3 reference tokens upload
        DArr<half_t> dRef;
        const bool hasRef = (!refTokens.empty() && refCount > 0 && int(refTokens.size()) == refCount * refCondDim);
        if (hasRef) {
            std::vector<half_t> refH(refTokens.size());
            for (size_t i = 0; i < refTokens.size(); ++i) refH[i] = floatToHalf(refTokens[i]);
            dRef.upload(refH);
        }

        // 6 x GlobalBlock
        DArr<float> gateBuf;
        for (const auto& gb : globalBlocks) {
            dev->toH(dZF, zNorm, size_t(L) * G);
            dev->rmsNorm(zNorm, gb.n1W, L, G, kRmsEps);
            runAttn(zNorm, zNorm, gb.sa, L, L, qFlat, kFlat, vFlat, Q, Kbuf, Vbuf, Obuf, oFlat, aOut);
            dev->addToF(dZF, aOut, size_t(L) * G);

            if (hasRef) {
                const float gs = std::tanh(gb.caGate);
                if (std::fabs(gs) > 1e-8f) {
                    dev->toH(dZF, zNorm, size_t(L) * G);
                    dev->rmsNorm(zNorm, gb.nCaW, L, G, kRmsEps);
                    runAttn(zNorm, dRef, gb.ca, L, refCount, qFlat, kFlat, vFlat, Q, Kbuf, Vbuf, Obuf, oFlat, aOut);
                    std::vector<float> gv(size_t(G), gs);
                    gateBuf.upload(gv);
                    dev->addScaledToF(dZF, aOut, gateBuf, size_t(L) * G, G);
                }
            }

            dev->toH(dZF, zNorm, size_t(L) * G);
            dev->rmsNorm(zNorm, gb.n2W, L, G, kRmsEps);
            runSwiGLU(zNorm, gb.ffn, L, swTmp2, swTmp1, swOut);
            dev->addToF(dZF, swOut, size_t(L) * G);
        }

        // Perceiver decoder cross-attention: h = h + dec_cross(rms(h), rms(z))
        dev->toH(dHF, dNorm, size_t(N) * D);
        dev->rmsNorm(dNorm, decNormQW, N, D, kRmsEps);
        dev->toH(dZF, zNorm, size_t(L) * G);
        dev->rmsNorm(zNorm, decNormKVW, L, G, kRmsEps);
        runAttn(dNorm, zNorm, decCross, N, L, qFlat, kFlat, vFlat, Q, Kbuf, Vbuf, Obuf, oFlat, aOut);
        dev->addToF(dHF, aOut, size_t(N) * D);

        // fuse: h = h + rms2(SwiGLU(rms0(h)))
        dev->toH(dHF, dNorm, size_t(N) * D);
        dev->rmsNorm(dNorm, fuseN0W, N, D, kRmsEps);
        runSwiGLU(dNorm, fuseFfn, N, swTmp2, swTmp1, swOut);
        dev->rmsNorm(swOut, fuseN2W, N, D, kRmsEps);
        dev->addToF(dHF, swOut, size_t(N) * D);

        // Download final fp32 features [N, D] and evaluate the 3 compact output heads in exact fp32
        const auto hHost = dHF.download(size_t(N) * D);

        InspectorTier2Output out;
        out.exciseProb.resize(size_t(N));
        out.exciseLogit.resize(size_t(N));
        out.defectProbs.resize(size_t(N) * size_t(numClasses));
        out.restoreDelta.resize(size_t(N) * 3);
        out.defectClass.resize(size_t(N));

        forge::parallelFor(size_t(N), [&](size_t i) {
            const float* hi = hHost.data() + i * size_t(D);

            // Excise head [1, D]
            float ex = exciseB[0];
            for (int c = 0; c < D; ++c) ex += hi[c] * exciseW[size_t(c)];
            out.exciseLogit[i] = ex;
            out.exciseProb[i] = 1.0f / (1.0f + std::exp(-std::clamp(ex, -40.0f, 40.0f)));

            // Defect logits [numClasses, D] + softmax
            float logits[16];
            float maxL = -1e30f;
            int bestC = 0;
            for (int k = 0; k < numClasses; ++k) {
                float s = defectB[size_t(k)];
                const float* wk = defectW.data() + size_t(k) * size_t(D);
                for (int c = 0; c < D; ++c) s += hi[c] * wk[c];
                logits[k] = s;
                if (s > maxL) {
                    maxL = s;
                    bestC = k;
                }
            }
            float sumE = 0.0f;
            for (int k = 0; k < numClasses; ++k) {
                logits[k] = std::exp(logits[k] - maxL);
                sumE += logits[k];
            }
            const float invE = 1.0f / std::max(sumE, 1e-12f);
            for (int k = 0; k < numClasses; ++k)
                out.defectProbs[i * size_t(numClasses) + size_t(k)] = logits[k] * invE;
            out.defectClass[i] = uint8_t(bestC);

            // Restore delta head [3, D]
            for (int m = 0; m < 3; ++m) {
                float s = deltaB[size_t(m)];
                const float* wm = deltaW.data() + size_t(m) * size_t(D);
                for (int c = 0; c < D; ++c) s += hi[c] * wm[c];
                out.restoreDelta[i * 3 + size_t(m)] = s;
            }
        });

        return out;
    }
};

ForgeInspectorTier2::ForgeInspectorTier2(const std::string& safetensorsPath)
    : impl(std::make_unique<Impl>(safetensorsPath)) {}
ForgeInspectorTier2::~ForgeInspectorTier2() = default;

InspectorTier2Output ForgeInspectorTier2::infer(const std::vector<float>& feat22, int numVerts,
                                                const std::vector<int32_t>& knnIdx,
                                                const std::vector<float>& refTokens, int refCount) {
    return impl->infer(feat22, numVerts, knnIdx, refTokens, refCount);
}

std::vector<int32_t> ForgeInspectorTier2::computeKnn16(const std::vector<float>& feat22, int N) {
    const int K = std::min(16, N);
    std::vector<int32_t> out(size_t(N) * size_t(K), 0);
    if (N <= 0) return out;
    const size_t n = size_t(N);
    std::vector<float> px(n), py(n), pz(n);
    for (int i = 0; i < N; ++i) {
        px[size_t(i)] = feat22[size_t(i) * 22 + 0];
        py[size_t(i)] = feat22[size_t(i) * 22 + 1];
        pz[size_t(i)] = feat22[size_t(i) * 22 + 2];
    }
    forge::parallelFor(size_t(N), [&](size_t i) {
        const float xi = px[i], yi = py[i], zi = pz[i];
        float bestD[16];
        int32_t bestI[16];
        for (int k = 0; k < K; ++k) {
            bestD[k] = std::numeric_limits<float>::infinity();
            bestI[k] = 0;
        }
        float worstD = std::numeric_limits<float>::infinity();
        int worstSlot = 0;
        for (int j = 0; j < N; ++j) {
            const float dx = px[size_t(j)] - xi;
            const float dy = py[size_t(j)] - yi;
            const float dz = pz[size_t(j)] - zi;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < worstD) {
                bestD[worstSlot] = d2;
                bestI[worstSlot] = j;
                worstD = bestD[0];
                worstSlot = 0;
                for (int k = 1; k < K; ++k) {
                    if (bestD[k] > worstD) {
                        worstD = bestD[k];
                        worstSlot = k;
                    }
                }
            }
        }
        int32_t* dst = out.data() + i * size_t(K);
        for (int k = 0; k < K; ++k) dst[k] = bestI[k];
    });
    return out;
}

std::vector<float> ForgeInspectorTier2::computeFeatures22(const std::vector<float>& vertsNorm,
                                                          const std::vector<uint32_t>& tris) {
    const size_t nv = vertsNorm.size() / 3;
    const size_t nf = tris.size() / 3;
    std::vector<float> X(nv * 22, 0.0f);
    if (nv == 0 || nf == 0) return X;

    // 1. Face & area-weighted vertex normals + aspect ratios
    std::vector<double> fn(nf * 3, 0.0), areas(nf, 0.0), vn(nv * 3, 0.0);
    std::vector<double> maxAspect(nv, 0.0);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t i0 = tris[f * 3 + 0], i1 = tris[f * 3 + 1], i2 = tris[f * 3 + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const double x0 = vertsNorm[size_t(i0) * 3 + 0], y0 = vertsNorm[size_t(i0) * 3 + 1], z0 = vertsNorm[size_t(i0) * 3 + 2];
        const double x1 = vertsNorm[size_t(i1) * 3 + 0], y1 = vertsNorm[size_t(i1) * 3 + 1], z1 = vertsNorm[size_t(i1) * 3 + 2];
        const double x2 = vertsNorm[size_t(i2) * 3 + 0], y2 = vertsNorm[size_t(i2) * 3 + 1], z2 = vertsNorm[size_t(i2) * 3 + 2];
        const double e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        const double e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
        const double cx = e1y * e2z - e1z * e2y;
        const double cy = e1z * e2x - e1x * e2z;
        const double cz = e1x * e2y - e1y * e2x;
        const double len = std::sqrt(cx * cx + cy * cy + cz * cz);
        const double inv = 1.0 / std::max(len, 1e-12);
        fn[f * 3 + 0] = cx * inv;
        fn[f * 3 + 1] = cy * inv;
        fn[f * 3 + 2] = cz * inv;
        areas[f] = 0.5 * len;
        for (uint32_t vi : {i0, i1, i2}) {
            vn[size_t(vi) * 3 + 0] += cx;
            vn[size_t(vi) * 3 + 1] += cy;
            vn[size_t(vi) * 3 + 2] += cz;
        }
        const double l0 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
        const double dx12 = x2 - x1, dy12 = y2 - y1, dz12 = z2 - z1;
        const double l1 = std::sqrt(dx12 * dx12 + dy12 * dy12 + dz12 * dz12);
        const double l2 = std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
        const double lmax = std::max({l0, l1, l2});
        const double alt = 2.0 * areas[f] / std::max(lmax, 1e-12);
        const double asp = std::clamp(lmax / std::max(alt, 1e-12), 1.0, 100.0) / 10.0;
        for (uint32_t vi : {i0, i1, i2}) maxAspect[size_t(vi)] = std::max(maxAspect[size_t(vi)], asp);
    }
    for (size_t i = 0; i < nv; ++i) {
        const double nx = vn[i * 3 + 0], ny = vn[i * 3 + 1], nz = vn[i * 3 + 2];
        const double inv = 1.0 / std::max(std::sqrt(nx * nx + ny * ny + nz * nz), 1e-12);
        vn[i * 3 + 0] = nx * inv;
        vn[i * 3 + 1] = ny * inv;
        vn[i * 3 + 2] = nz * inv;
    }

    // 2. Deduplicated undirected edges & face incidence
    struct EdgeRec {
        uint64_t key;
        uint32_t face;
    };
    std::vector<EdgeRec> erecs;
    erecs.reserve(nf * 3);
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        erecs.push_back({packEdge(a, b), uint32_t(f)});
        erecs.push_back({packEdge(b, c), uint32_t(f)});
        erecs.push_back({packEdge(c, a), uint32_t(f)});
    }
    std::sort(erecs.begin(), erecs.end(), [](const EdgeRec& a, const EdgeRec& b) { return a.key < b.key; });

    struct UniqEdge {
        uint32_t u, w;
        uint32_t count;
        uint32_t fA, fB;
        double len;
    };
    std::vector<UniqEdge> uedges;
    uedges.reserve(erecs.size() / 2 + 1);
    std::vector<double> nzLens;
    nzLens.reserve(erecs.size() / 2 + 1);

    for (size_t i = 0; i < erecs.size();) {
        size_t j = i + 1;
        while (j < erecs.size() && erecs[j].key == erecs[i].key) ++j;
        const uint32_t u = uint32_t(erecs[i].key >> 32);
        const uint32_t w = uint32_t(erecs[i].key & 0xffffffffu);
        const double dx = double(vertsNorm[size_t(u) * 3 + 0]) - double(vertsNorm[size_t(w) * 3 + 0]);
        const double dy = double(vertsNorm[size_t(u) * 3 + 1]) - double(vertsNorm[size_t(w) * 3 + 1]);
        const double dz = double(vertsNorm[size_t(u) * 3 + 2]) - double(vertsNorm[size_t(w) * 3 + 2]);
        const double el = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (el > 1e-12) nzLens.push_back(el);
        const uint32_t cnt = uint32_t(j - i);
        uedges.push_back({u, w, cnt, erecs[i].face, cnt >= 2 ? erecs[i + 1].face : 0u, el});
        i = j;
    }

    double medEdge = 1e-3;
    if (!nzLens.empty()) {
        const size_t mid = nzLens.size() / 2;
        std::nth_element(nzLens.begin(), nzLens.begin() + std::ptrdiff_t(mid), nzLens.end());
        if (nzLens.size() % 2 == 1) {
            medEdge = nzLens[mid];
        } else {
            const double hi = nzLens[mid];
            const double lo = *std::max_element(nzLens.begin(), nzLens.begin() + std::ptrdiff_t(mid));
            medEdge = 0.5 * (lo + hi);
        }
    }

    std::vector<double> elenSum(nv, 0.0), isBnd(nv, 0.0), dihSum(nv, 0.0), dihMax(nv, 0.0);
    std::vector<int> val(nv, 0), dihCnt(nv, 0);
    std::vector<uint32_t> parent(nv);
    std::iota(parent.begin(), parent.end(), 0u);
    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    for (const auto& e : uedges) {
        elenSum[e.u] += e.len;
        elenSum[e.w] += e.len;
        val[e.u] += 1;
        val[e.w] += 1;
        if (e.count == 1) {
            isBnd[e.u] = 1.0;
            isBnd[e.w] = 1.0;
        } else if (e.count == 2) {
            const double dot = std::clamp(
                fn[size_t(e.fA) * 3 + 0] * fn[size_t(e.fB) * 3 + 0] +
                    fn[size_t(e.fA) * 3 + 1] * fn[size_t(e.fB) * 3 + 1] +
                    fn[size_t(e.fA) * 3 + 2] * fn[size_t(e.fB) * 3 + 2],
                -1.0, 1.0);
            const double dih = std::acos(dot) / kPi;
            dihSum[e.u] += dih;
            dihSum[e.w] += dih;
            dihCnt[e.u] += 1;
            dihCnt[e.w] += 1;
            dihMax[e.u] = std::max(dihMax[e.u], dih);
            dihMax[e.w] = std::max(dihMax[e.w], dih);
        }
        const uint32_t ra = findRoot(e.u), rb = findRoot(e.w);
        if (ra != rb) parent[rb] = ra;
    }

    // 3. Connected component sizes -> log10(comp_verts / nv)
    std::vector<uint32_t> compSize(nv, 0);
    for (size_t i = 0; i < nv; ++i) compSize[findRoot(uint32_t(i))] += 1;

    // 4. min_f dot(fn[f], vn[v])
    std::vector<double> minFnDot(nv, 1.0);
    for (size_t f = 0; f < nf; ++f) {
        const double fx = fn[f * 3 + 0], fy = fn[f * 3 + 1], fz = fn[f * 3 + 2];
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = tris[f * 3 + size_t(k)];
            if (vi >= nv) continue;
            const double d = fx * vn[size_t(vi) * 3 + 0] + fy * vn[size_t(vi) * 3 + 1] + fz * vn[size_t(vi) * 3 + 2];
            minFnDot[size_t(vi)] = std::min(minFnDot[size_t(vi)], d);
        }
    }

    // 5. Multi-hop uniform Laplacian smoothing: c1 (1 hop), c4 (4 hops), c8 (8 hops)
    std::vector<double> cur(nv * 3), nxt(nv * 3), c1(nv * 3), c4(nv * 3);
    for (size_t i = 0; i < nv * 3; ++i) cur[i] = double(vertsNorm[i]);

    auto smoothStep = [&](const std::vector<double>& src, std::vector<double>& dst) {
        std::fill(dst.begin(), dst.end(), 0.0);
        for (const auto& e : uedges) {
            const size_t u3 = size_t(e.u) * 3, w3 = size_t(e.w) * 3;
            dst[u3 + 0] += src[w3 + 0];
            dst[u3 + 1] += src[w3 + 1];
            dst[u3 + 2] += src[w3 + 2];
            dst[w3 + 0] += src[u3 + 0];
            dst[w3 + 1] += src[u3 + 1];
            dst[w3 + 2] += src[u3 + 2];
        }
        for (size_t i = 0; i < nv; ++i) {
            const double inv = 1.0 / double(std::max(val[i], 1));
            dst[i * 3 + 0] *= inv;
            dst[i * 3 + 1] *= inv;
            dst[i * 3 + 2] *= inv;
        }
    };

    smoothStep(cur, c1);
    cur = c1;
    for (int it = 0; it < 3; ++it) {
        smoothStep(cur, nxt);
        cur.swap(nxt);
    }
    c4 = cur;
    for (int it = 0; it < 4; ++it) {
        smoothStep(cur, nxt);
        cur.swap(nxt);
    }
    const auto& c8 = cur;

    // 6. Patch centroid centering + assemble exact 22 channels
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
        mx += double(vertsNorm[i * 3 + 0]);
        my += double(vertsNorm[i * 3 + 1]);
        mz += double(vertsNorm[i * 3 + 2]);
    }
    mx /= double(nv);
    my /= double(nv);
    mz /= double(nv);

    for (size_t i = 0; i < nv; ++i) {
        const double vx = double(vertsNorm[i * 3 + 0]);
        const double vy = double(vertsNorm[i * 3 + 1]);
        const double vz = double(vertsNorm[i * 3 + 2]);
        const double nx = vn[i * 3 + 0], ny = vn[i * 3 + 1], nz = vn[i * 3 + 2];
        const double le = std::max(elenSum[i] / double(std::max(val[i], 1)), 1e-7);

        const double l1x = vx - c1[i * 3 + 0], l1y = vy - c1[i * 3 + 1], l1z = vz - c1[i * 3 + 2];
        const double l1MagRel = std::sqrt(l1x * l1x + l1y * l1y + l1z * l1z) / le;
        const double l1SigRel = (l1x * nx + l1y * ny + l1z * nz) / le;

        const double l4x = (vx - c4[i * 3 + 0]) * 100.0;
        const double l4y = (vy - c4[i * 3 + 1]) * 100.0;
        const double l4z = (vz - c4[i * 3 + 2]) * 100.0;
        const double l4Mag = std::sqrt(l4x * l4x + l4y * l4y + l4z * l4z);
        const double l4Sig = l4x * nx + l4y * ny + l4z * nz;

        const double l8x = (vx - c8[i * 3 + 0]) * 100.0;
        const double l8y = (vy - c8[i * 3 + 1]) * 100.0;
        const double l8z = (vz - c8[i * 3 + 2]) * 100.0;
        const double l8Mag = std::sqrt(l8x * l8x + l8y * l8y + l8z * l8z);

        const double logComp = std::log10(std::max(double(compSize[findRoot(uint32_t(i))]) / double(std::max<size_t>(1, nv)), 1e-6));
        const double dMean = dihSum[i] / double(std::max(dihCnt[i], 1));

        float* row = X.data() + i * 22;
        row[0] = float(vx - mx);
        row[1] = float(vy - my);
        row[2] = float(vz - mz);
        row[3] = float(nx);
        row[4] = float(ny);
        row[5] = float(nz);
        row[6] = float(std::clamp(l4x, -10.0, 10.0));
        row[7] = float(std::clamp(l4y, -10.0, 10.0));
        row[8] = float(std::clamp(l4z, -10.0, 10.0));
        row[9] = float(std::clamp(l1MagRel, 0.0, 10.0));
        row[10] = float(std::clamp(l1SigRel, -10.0, 10.0));
        row[11] = float(minFnDot[i]);
        row[12] = float(dMean);
        row[13] = float(dihMax[i]);
        row[14] = float(std::clamp(le / std::max(medEdge, 1e-8), 0.0, 10.0));
        row[15] = float(maxAspect[i]);
        row[16] = float(std::clamp(double(val[i]) / 12.0, 0.0, 5.0));
        row[17] = float(isBnd[i]);
        row[18] = float(logComp);
        row[19] = float(std::clamp(l4Mag, 0.0, 10.0));
        row[20] = float(std::clamp(l4Sig, -10.0, 10.0));
        row[21] = float(std::clamp(l8Mag, 0.0, 10.0));
    }

    return X;
}

} // namespace forge::ai
