// Forge inference engine: the models, written once over the GPU layer (Device.hpp). TripoSG (MIT, VAST-AI-Research):
// DINOv2 image encoder, rectified-flow transformer, VAE encoder and decoder. Architecture notes:
// Games/_research/triposg_teardown/TEARDOWN.md.
#include "forge/ai/Engine.hpp"
#include "Device.hpp"
#include "forge/Parallel.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <random>
#include <stdexcept>

namespace forge::ai {

// ---- fp16 on the host ----------------------------------------------------------------------------------------
half_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return half_t(sign | 0x7c00u | (m ? 0x200u : 0)); // inf / nan
    if (e >= 31) return half_t(sign | 0x7c00u);
    if (e <= 0) { // subnormal or zero, round to nearest even
        if (e < -10) return half_t(sign);
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1))) ++hm;
        return half_t(sign | hm);
    }
    uint32_t h = sign | (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h; // may carry into the exponent: still correct
    return half_t(h);
}
float halfToFloat(half_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = sign;
        else { // subnormal
            int k = -1;
            uint32_t mm = m;
            do ++k, mm <<= 1;
            while (!(mm & 0x400u));
            bits = sign | (uint32_t(127 - 15 - k) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) bits = sign | 0x7f800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

namespace {

// FORGE_AI_TRACE=1 prints each stage to stderr (for diagnosing a new back end or machine)
void trace(const std::string& what) {
    static const bool on = std::getenv("FORGE_AI_TRACE") != nullptr;
    if (on) std::fprintf(stderr, "[forge ai] %s\n", what.c_str()), std::fflush(stderr);
}

std::unique_ptr<Device>& sharedDevice() {
    static std::unique_ptr<Device> d = makeDevice();
    return d;
}
Device& dev() { return sharedDeviceRef(); }

// ---- safetensors ---------------------------------------------------------------------------------------------
// Reads F32 / F16 / BF16. On first use of a file Forge writes NAME.forge-f16 beside it (matrices as F16, vectors kept
// F32) and loads that afterwards: half the bytes to read and no conversion. If the folder is read-only it just reads
// the original.
struct Safetensors {
    nlohmann::json header;
    std::ifstream file;
    uint64_t dataStart{};
    std::string path;

    static void writeHalfCopy(const std::string& src, const std::string& dst) {
        Safetensors in(src, false);
        nlohmann::json h = nlohmann::json::object();
        std::vector<std::string> names;
        for (auto it = in.header.begin(); it != in.header.end(); ++it)
            if (it.key() != "__metadata__") names.push_back(it.key());
        std::sort(names.begin(), names.end(), [&](const std::string& a, const std::string& b) {
            return in.header[a]["data_offsets"][0].get<uint64_t>() < in.header[b]["data_offsets"][0].get<uint64_t>();
        });
        uint64_t off = 0;
        std::vector<std::pair<std::string, bool>> plan; // name, to half
        for (const auto& n : names) {
            const auto& t = in.header[n];
            const auto shape = t["shape"].get<std::vector<int64_t>>();
            const std::string dt = t["dtype"].get<std::string>();
            const bool isWeightMatrix = dt == "F32" && shape.size() >= 2 &&
                                        n.size() >= 7 && n.compare(n.size() - 7, 7, ".weight") == 0 &&
                                        n.find("norm") == std::string::npos &&
                                        n.find("pos") == std::string::npos &&
                                        n.find("token") == std::string::npos &&
                                        n.find("modulation") == std::string::npos;
            const bool toHalf = isWeightMatrix;
            size_t count = 1;
            for (auto d : shape) count *= size_t(d);
            const size_t bytes = toHalf ? count * 2 : (t["data_offsets"][1].get<uint64_t>() - t["data_offsets"][0].get<uint64_t>());
            h[n] = {{"dtype", toHalf ? "F16" : dt}, {"shape", shape}, {"data_offsets", {off, off + bytes}}};
            off += bytes;
            plan.emplace_back(n, toHalf);
        }
        h["__metadata__"] = {{"forge", "fp16 cache of " + std::filesystem::path(src).filename().string()}};
        std::string hs = h.dump();
        while (hs.size() % 8) hs.push_back(' ');
        const std::string tmp = dst + ".partial";
        {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) return;
            const uint64_t n = hs.size();
            out.write(reinterpret_cast<const char*>(&n), 8);
            out.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& [n2, toHalf] : plan) {
                const std::vector<char> raw = in.raw(n2);
                if (toHalf) {
                    std::vector<half_t> hv(raw.size() / 4);
                    for (size_t i = 0; i < hv.size(); ++i) {
                        float f;
                        std::memcpy(&f, raw.data() + 4 * i, 4);
                        hv[i] = floatToHalf(f);
                    }
                    out.write(reinterpret_cast<const char*>(hv.data()), std::streamsize(hv.size() * 2));
                } else {
                    out.write(raw.data(), std::streamsize(raw.size()));
                }
            }
            if (!out) {
                out.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp, dst, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    explicit Safetensors(const std::string& p, bool useCache = true) : path(p) {
        trace("weights " + p);
        if (useCache && !std::getenv("FORGE_AI_NO_F16_CACHE")) {
            const std::string cache = p + ".forge-f16v2";
            std::error_code ec;
            const bool fresh = std::filesystem::exists(cache, ec) &&
                               std::filesystem::last_write_time(cache, ec) >= std::filesystem::last_write_time(p, ec);
            if (!fresh) writeHalfCopy(p, cache);
            if (std::filesystem::exists(cache, ec)) path = cache;
        }
        file.open(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open weights " + path);
        uint64_t n = 0;
        file.read(reinterpret_cast<char*>(&n), 8);
        std::string h(n, '\0');
        file.read(h.data(), std::streamsize(n));
        header = nlohmann::json::parse(h);
        dataStart = 8 + n;
        trace("opened " + path);
    }
    std::vector<int64_t> shape(const std::string& name) const { return header.at(name).at("shape").get<std::vector<int64_t>>(); }
    bool has(const std::string& name) const { return header.contains(name); }
    std::string meta(const std::string& key, const std::string& def = "") const {
        if (!header.contains("__metadata__")) return def;
        const auto& md = header.at("__metadata__");
        if (!md.is_object() || !md.contains(key)) return def;
        return md.at(key).is_string() ? md.at(key).get<std::string>() : md.at(key).dump();
    }
    std::vector<char> raw(const std::string& name) {
        const auto& t = header.at(name);
        const auto off = t.at("data_offsets").get<std::vector<uint64_t>>();
        std::vector<char> r(off[1] - off[0]);
        file.seekg(std::streamoff(dataStart + off[0]));
        file.read(r.data(), std::streamsize(r.size()));
        if (!file) throw std::runtime_error("weights file too short: " + path);
        return r;
    }
    std::string dtype(const std::string& name) const { return header.at(name).at("dtype").get<std::string>(); }
    std::vector<float> f32(const std::string& name) {
        const std::vector<char> r = raw(name);
        const std::string dt = dtype(name);
        std::vector<float> out;
        if (dt == "F32") {
            out.resize(r.size() / 4);
            std::memcpy(out.data(), r.data(), r.size());
        } else if (dt == "F16") {
            out.resize(r.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                half_t hv;
                std::memcpy(&hv, r.data() + 2 * i, 2);
                out[i] = halfToFloat(hv);
            }
        } else if (dt == "BF16") {
            out.resize(r.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                const uint32_t bits = uint32_t(uint16_t(uint8_t(r[2 * i]) | (uint16_t(uint8_t(r[2 * i + 1])) << 8))) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
        } else {
            throw std::runtime_error("unsupported weight dtype " + dt + " for " + name);
        }
        return out;
    }
    DArr<half_t> half(const std::string& name) {
        DArr<half_t> d;
        d.bind(dev());
        if (dtype(name) == "F16") {
            const std::vector<char> r = raw(name);
            std::vector<half_t> h(r.size() / 2);
            std::memcpy(h.data(), r.data(), r.size());
            d.upload(h);
            return d;
        }
        const std::vector<float> v = f32(name);
        std::vector<half_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = floatToHalf(v[i]);
        d.upload(h);
        return d;
    }
    DArr<float> single(const std::string& name) {
        DArr<float> d;
        d.bind(dev());
        d.upload(f32(name));
        return d;
    }
};

template <class T>
DArr<T> arr(size_t n) {
    return DArr<T>(dev(), n);
}
using HA = DArr<half_t>;
using FA = DArr<float>;

// ---- layers --------------------------------------------------------------------------------------------------
struct Linear {
    HA w, b;
    int in{}, out{};
    void load(Safetensors& st, const std::string& prefix) {
        trace("  linear " + prefix);
        const auto s = st.shape(prefix + ".weight");
        out = int(s[0]);
        in = 1;
        for (size_t i = 1; i < s.size(); ++i) in *= int(s[i]); // conv weights flatten to [out, in]
        w = st.half(prefix + ".weight");
        if (st.has(prefix + ".bias")) b = st.half(prefix + ".bias");
    }
    void run(HV x, HV y, int rows) const { dev().linear(x, w, b.empty() ? HV{} : b.v(), y, rows, in, out); }
};

struct Norm {
    FA g, b;
    float eps{1e-5f};
    int width() const { return int(g.size()); }
    void load(Safetensors& st, const std::string& prefix, float e = 1e-5f) {
        g = st.single(prefix + ".weight");
        if (st.has(prefix + ".bias")) b = st.single(prefix + ".bias");
        eps = e;
    }
    FV bias() const { return b.empty() ? FV{} : b.v(); }
    void run(HV x, HV y, int rows, int cols) const { dev().layerNormH(x, y, g, bias(), rows, cols, eps); }
    void runF(FV x, HV y, int rows, int cols) const { dev().layerNormF(x, y, g, bias(), rows, cols, eps); }
};

// A diffusers Attention module as TripoSG uses it. TripoSG's processor splits heads unusually: the projections are
// concatenated per token ([q|k|v] for self-attention, [k|v] for cross-attention), viewed as (heads, parts * hd)
// and split. DINOv2 uses the standard split (vit = true).
struct Attn {
    Linear q, k, v, out;
    Norm normCross;
    FA normQ, normK;
    bool cross{}, hasNormCross{}, qkNorm{}, vit{};
    int heads{8};
    const FA* ropeTable{}; // DINOv3: rotary positions on the patch tokens (after `ropePrefix` cls/register tokens)
    int ropePrefix{0};
    void load(Safetensors& st, const std::string& p, int h, bool isCross) {
        heads = h, cross = isCross;
        q.load(st, p + ".to_q"), k.load(st, p + ".to_k"), v.load(st, p + ".to_v"), out.load(st, p + ".to_out.0");
        hasNormCross = st.has(p + ".norm_cross.weight");
        if (hasNormCross) normCross.load(st, p + ".norm_cross");
        qkNorm = st.has(p + ".norm_q.weight");
        if (qkNorm) normQ = st.single(p + ".norm_q.weight"), normK = st.single(p + ".norm_k.weight");
    }
    struct Scratch {
        HA pq, pk, pv, heads, ho, merged, ctxNorm;
    };
    // y[B*nq, D] = Attn(x[B*nq, D], ctx[B*nk, Dc] or x); every sample b attends only within itself.
    void run(HV x, int B, int nq, HV ctx, int nk, HV y, Scratch& s) const {
        Device& d = dev();
        const int D = q.out, hd = D / heads;
        const int nkv = cross ? nk : nq;
        HV kvIn = cross ? ctx : x;
        s.pq.resize(size_t(B) * nq * D);
        q.run(x, s.pq, B * nq);
        if (cross && hasNormCross) {
            s.ctxNorm.resize(size_t(B) * nkv * k.in);
            normCross.run(kvIn, s.ctxNorm, B * nkv, k.in);
            kvIn = s.ctxNorm;
        }
        s.pk.resize(size_t(B) * nkv * D), s.pv.resize(size_t(B) * nkv * D);
        k.run(kvIn, s.pk, B * nkv);
        v.run(kvIn, s.pv, B * nkv);
        s.heads.resize(size_t(nq) * D + size_t(2) * nkv * D), s.ho.resize(size_t(nq) * D), s.merged.resize(size_t(B) * nq * D);
        const HV hq = s.heads.v(), hk = hq + size_t(nq) * D, hv = hk + size_t(nkv) * D;
        for (int b = 0; b < B; ++b) {
            const HV bq = s.pq + size_t(b) * nq * D, bk = s.pk + size_t(b) * nkv * D, bv = s.pv + size_t(b) * nkv * D;
            if (vit) {
                d.splitHeads(bq, hq, nq, heads, hd), d.splitHeads(bk, hk, nkv, heads, hd), d.splitHeads(bv, hv, nkv, heads, hd);
            } else if (!cross) {
                d.gatherHeads(bq, bk, bv, hq, 3, nq, heads, hd); // q, k, v land contiguously: [3][heads][nq][hd]
            } else {
                d.splitHeads(bq, hq, nq, heads, hd);
                d.gatherHeads(bk, bv, HV{}, hk, 2, nkv, heads, hd);
            }
            if (qkNorm) d.rmsNorm(hq, normQ, heads * nq, hd, 1e-6f), d.rmsNorm(hk, normK, heads * nkv, hd, 1e-6f);
            if (ropeTable) d.rope(hq, *ropeTable, heads, nq, ropePrefix, hd), d.rope(hk, *ropeTable, heads, nkv, ropePrefix, hd);
            d.attention(hq, hk, hv, s.ho, heads, nq, nkv, hd);
            d.mergeHeads(s.ho, s.merged + size_t(b) * nq * D, nq, heads, hd);
        }
        out.run(s.merged, y, B * nq);
    }
};

// diffusers' DiTBlock as TripoSG uses it: [long skip] [self-attn] [cross-attn] feed-forward, pre-norm residuals on an
// fp32 stream.
struct Block {
    bool selfAttn{}, crossAttn{}, hasSkip{};
    Norm n1, n2, n3, skipNorm;
    Attn a1, a2;
    Linear ff1, ff2, skipLinear;
    void load(Safetensors& st, const std::string& p, int heads) {
        hasSkip = st.has(p + ".skip_linear.weight");
        if (hasSkip) skipLinear.load(st, p + ".skip_linear"), skipNorm.load(st, p + ".skip_norm");
        selfAttn = st.has(p + ".attn1.to_q.weight");
        crossAttn = st.has(p + ".attn2.to_q.weight");
        if (selfAttn) n1.load(st, p + ".norm1"), a1.load(st, p + ".attn1", heads, false);
        if (crossAttn) n2.load(st, p + ".norm2"), a2.load(st, p + ".attn2", heads, true);
        n3.load(st, p + ".norm3");
        ff1.load(st, p + ".ff.net.0.proj"), ff2.load(st, p + ".ff.net.2");
    }
    struct Scratch {
        HA normed, tmp, hidden, cat;
        Attn::Scratch attn;
    };
    void run(FV h, int B, int n, HV ctx, int nk, Scratch& s, FV skip = {}) const {
        Device& d = dev();
        const int D = n3.width(), rows = B * n;
        const size_t cnt = size_t(rows) * D;
        s.normed.resize(cnt), s.tmp.resize(cnt);
        if (hasSkip && skip) {
            s.cat.resize(cnt * 2);
            d.concatFront(skip, h, s.cat, rows, D);
            skipLinear.run(s.cat, s.tmp, rows);
            skipNorm.run(s.tmp, s.normed, rows, D);
            d.toF(s.normed, h, cnt, 1.0f);
        }
        if (selfAttn) {
            n1.runF(h, s.normed, rows, D);
            a1.run(s.normed, B, n, HV{}, 0, s.tmp, s.attn);
            d.addToF(h, s.tmp, cnt);
        }
        if (crossAttn) {
            n2.runF(h, s.normed, rows, D);
            a2.run(s.normed, B, n, ctx, nk, s.tmp, s.attn);
            d.addToF(h, s.tmp, cnt);
        }
        n3.runF(h, s.normed, rows, D);
        s.hidden.resize(size_t(rows) * ff1.out);
        ff1.run(s.normed, s.hidden, rows);
        d.gelu(s.hidden, size_t(rows) * ff1.out);
        ff2.run(s.hidden, s.tmp, rows);
        d.addToF(h, s.tmp, cnt);
    }
};

// torch bicubic (A = -0.75, align_corners = false), 2D, channels last: DINOv2's position-embedding resize
std::vector<float> torchBicubic(const std::vector<float>& src, int inH, int inW, int C, int outH, int outW) {
    auto cub = [](double x) {
        const double A = -0.75;
        x = std::abs(x);
        if (x <= 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
        if (x < 2) return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
        return 0.0;
    };
    std::vector<float> out(size_t(outH) * outW * C);
    const double sy = double(inH) / outH, sx = double(inW) / outW;
    for (int y = 0; y < outH; ++y)
        for (int x = 0; x < outW; ++x) {
            const double fy = (y + 0.5) * sy - 0.5, fx = (x + 0.5) * sx - 0.5;
            const int iy = int(std::floor(fy)), ix = int(std::floor(fx));
            const double ty = fy - iy, tx = fx - ix;
            double wy[4], wx[4];
            for (int k = 0; k < 4; ++k) wy[k] = cub(ty - (k - 1)), wx[k] = cub(tx - (k - 1));
            for (int c = 0; c < C; ++c) {
                double acc = 0;
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) {
                        const int yy = std::clamp(iy - 1 + a, 0, inH - 1), xx = std::clamp(ix - 1 + b, 0, inW - 1);
                        acc += wy[a] * wx[b] * src[(size_t(yy) * inW + xx) * C + c];
                    }
                out[(size_t(y) * outW + x) * C + c] = float(acc);
            }
        }
    return out;
}

struct VitLayer {
    Norm n1, n2;
    Attn attn;
    Linear fc1, fc2;
    FA ls1, ls2;
    void load(Safetensors& st, const std::string& p, int heads, bool v3 = false, float eps = 1e-6f) {
        n1.load(st, p + ".norm1", eps), n2.load(st, p + ".norm2", eps);
        attn.vit = true, attn.heads = heads;
        if (v3) {
            attn.q.load(st, p + ".attention.q_proj"), attn.k.load(st, p + ".attention.k_proj");
            attn.v.load(st, p + ".attention.v_proj"), attn.out.load(st, p + ".attention.o_proj");
            fc1.load(st, p + ".mlp.up_proj"), fc2.load(st, p + ".mlp.down_proj");
        } else {
            attn.q.load(st, p + ".attention.attention.query"), attn.k.load(st, p + ".attention.attention.key");
            attn.v.load(st, p + ".attention.attention.value"), attn.out.load(st, p + ".attention.output.dense");
            fc1.load(st, p + ".mlp.fc1"), fc2.load(st, p + ".mlp.fc2");
        }
        ls1 = st.single(p + ".layer_scale1.lambda1"), ls2 = st.single(p + ".layer_scale2.lambda1");
    }
    void run(FA& stream, HA& normed, HA& tmp, HA& hidden, Attn::Scratch& as, int T, int D) const {
        Device& d = dev();
        n1.runF(stream, normed, T, D);
        attn.run(normed, 1, T, HV{}, 0, tmp, as);
        d.addScaledToF(stream, tmp, ls1, size_t(T) * D, D);
        n2.runF(stream, normed, T, D);
        hidden.resize(size_t(T) * fc1.out);
        fc1.run(normed, hidden, T);
        d.gelu(hidden, size_t(T) * fc1.out);
        fc2.run(hidden, tmp, T);
        d.addScaledToF(stream, tmp, ls2, size_t(T) * D, D);
    }
};

} // namespace

Device& sharedDeviceRef() {
    auto& d = sharedDevice();
    if (!d) throw std::runtime_error("Forge's GPU inference engine is not available on this build or machine");
    return *d;
}
bool available() { return sharedDevice() != nullptr; }
std::string deviceName() { return sharedDevice() ? sharedDevice()->name() : std::string(); }
std::string backendName() { return sharedDevice() ? sharedDevice()->backend() : std::string("none"); }
void releaseIdleMemory() {
    if (sharedDevice()) sharedDevice()->trimScratch();
}

// ---- TripoSG VAE decoder ---------------------------------------------------------------------------------------
struct TripoSGDecoder::Impl {
    Linear postQuant, projQuery, projOut;
    Norm normOut;
    std::vector<Block> blocks; // 16 self-attention blocks, then the cross-attention query block
    int D{1024};
    std::vector<HA> shapes;    // per shape: [tokens, D] context after the self-attention blocks
    std::vector<int> tokens;
    Block::Scratch scratch;
};

TripoSGDecoder::TripoSGDecoder(const std::string& path) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    Impl& m = *impl;
    m.postQuant.load(st, "post_quant");
    m.projQuery.load(st, "decoder.proj_query");
    m.projOut.load(st, "decoder.proj_out");
    m.normOut.load(st, "decoder.norm_out");
    m.D = m.postQuant.out;
    for (int i = 0;; ++i) {
        const std::string p = "decoder.blocks." + std::to_string(i);
        if (!st.has(p + ".norm3.weight")) break;
        Block b;
        b.load(st, p, 8);
        m.blocks.push_back(std::move(b));
    }
    if (m.blocks.size() < 2) throw std::runtime_error("TripoSG decoder: unexpected weight layout in " + path);
}
TripoSGDecoder::~TripoSGDecoder() = default;

int TripoSGDecoder::addLatents(const std::vector<float>& z) {
    Impl& m = *impl;
    Device& d = dev();
    const int T = int(z.size() / size_t(m.postQuant.in));
    FA zf = arr<float>(z.size());
    zf.upload(z);
    HA zh = arr<half_t>(z.size()), kv = arr<half_t>(size_t(T) * m.D);
    FA stream = arr<float>(size_t(T) * m.D);
    d.toH(zf, zh, z.size());
    m.postQuant.run(zh, kv, T);
    d.toF(kv, stream, size_t(T) * m.D, 1.0f);
    for (size_t i = 0; i + 1 < m.blocks.size(); ++i) m.blocks[i].run(stream, 1, T, HV{}, 0, m.scratch);
    d.toH(stream, kv, size_t(T) * m.D);
    m.shapes.push_back(std::move(kv));
    m.tokens.push_back(T);
    return int(m.shapes.size()) - 1;
}
void TripoSGDecoder::setLatents(const std::vector<float>& z) {
    impl->shapes.clear(), impl->tokens.clear();
    addLatents(z);
}

std::vector<float> TripoSGDecoder::query(const std::vector<float>& xyz, int shape) {
    Impl& m = *impl;
    Device& d = dev();
    if (m.shapes.empty()) throw std::runtime_error("TripoSG decoder: no shape set");
    const size_t si = shape < 0 ? m.shapes.size() - 1 : size_t(shape);
    const int n = int(xyz.size() / 3);
    std::vector<float> out(static_cast<size_t>(n));
    const int chunk = 65536;
    FA pts = arr<float>(size_t(chunk) * 3), res = arr<float>(size_t(chunk)), hf = arr<float>(size_t(chunk) * m.D);
    HA emb = arr<half_t>(size_t(chunk) * 51), h = arr<half_t>(size_t(chunk) * m.D), normed = arr<half_t>(size_t(chunk) * m.D),
       logit = arr<half_t>(size_t(chunk));
    for (int s0 = 0; s0 < n; s0 += chunk) {
        const int nc = std::min(chunk, n - s0);
        d.upload(pts.v().buf, 0, xyz.data() + size_t(s0) * 3, size_t(nc) * 3 * sizeof(float));
        d.freqEmbed(pts, emb, nc);
        m.projQuery.run(emb, h, nc);
        d.toF(h, hf, size_t(nc) * m.D, 1.0f);
        m.blocks.back().run(hf, 1, nc, m.shapes[si], m.tokens[si], m.scratch);
        m.normOut.runF(hf, normed, nc, m.D);
        m.projOut.run(normed, logit, nc);
        d.toF(logit, res, size_t(nc), -1.0f); // the pipeline returns -logits: positive outside
        d.download(out.data() + s0, res.v().buf, 0, size_t(nc) * sizeof(float));
    }
    return out;
}

// ---- TripoSG VAE encoder ---------------------------------------------------------------------------------------
struct TripoSGEncoder::Impl {
    Linear projIn, quant;
    Norm normOut;
    std::vector<Block> blocks; // a cross-attention block (queries -> all points), then 8 self-attention blocks
    int D{512};
    Block::Scratch scratch;
};

TripoSGEncoder::TripoSGEncoder(const std::string& path) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    Impl& m = *impl;
    m.projIn.load(st, "encoder.proj_in");
    m.quant.load(st, "quant");
    m.normOut.load(st, "encoder.norm_out");
    m.D = m.projIn.out;
    for (int i = 0;; ++i) {
        const std::string p = "encoder.blocks." + std::to_string(i);
        if (!st.has(p + ".norm3.weight")) break;
        Block b;
        b.load(st, p, 8);
        m.blocks.push_back(std::move(b));
    }
}
TripoSGEncoder::~TripoSGEncoder() = default;

std::vector<float> TripoSGEncoder::sampleQueries(const std::vector<float>& pn, int count, uint64_t seed) {
    const size_t n = pn.size() / 6, pick = std::min(n, size_t(count) * 4);
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < pick; ++i) std::swap(idx[i], idx[i + size_t(rng() % (n - i))]);
    idx.resize(pick);
    std::vector<float> dist(pick, 1e30f);
    std::vector<float> out;
    size_t cur = 0;
    for (int c = 0; c < count && c < int(pick); ++c) {
        const float* p = &pn[idx[cur] * 6];
        out.insert(out.end(), p, p + 6);
        size_t best = 0;
        float bd = -1;
        for (size_t i = 0; i < pick; ++i) {
            const float* q = &pn[idx[i] * 6];
            const float dd = (q[0] - p[0]) * (q[0] - p[0]) + (q[1] - p[1]) * (q[1] - p[1]) + (q[2] - p[2]) * (q[2] - p[2]);
            dist[i] = std::min(dist[i], dd);
            if (dist[i] > bd) bd = dist[i], best = i;
        }
        cur = best;
    }
    return out;
}

std::vector<float> TripoSGEncoder::encode(const std::vector<float>& pn, const std::vector<float>& queries) {
    Impl& m = *impl;
    Device& d = dev();
    const int n = int(pn.size() / 6), nq = int(queries.size() / 6), D = m.D;
    // [embed(xyz) 51 | normal 3] for every point and every query
    auto embed = [&](const std::vector<float>& src, int count) {
        std::vector<float> xyz(size_t(count) * 3);
        for (int i = 0; i < count; ++i)
            for (int a = 0; a < 3; ++a) xyz[size_t(i) * 3 + a] = src[size_t(i) * 6 + a];
        FA dx = arr<float>(xyz.size());
        dx.upload(xyz);
        HA e = arr<half_t>(size_t(count) * 51);
        d.freqEmbed(dx, e, count);
        std::vector<half_t> eh = e.download(size_t(count) * 51), full(size_t(count) * 54);
        for (int i = 0; i < count; ++i) {
            std::copy(eh.begin() + ptrdiff_t(i) * 51, eh.begin() + ptrdiff_t(i + 1) * 51, full.begin() + ptrdiff_t(i) * 54);
            for (int a = 0; a < 3; ++a) full[size_t(i) * 54 + 51 + a] = floatToHalf(src[size_t(i) * 6 + 3 + a]);
        }
        HA out = arr<half_t>(full.size());
        out.upload(full);
        return out;
    };
    const HA xq = embed(queries, nq), xkv = embed(pn, n);
    HA hq = arr<half_t>(size_t(nq) * D), hkv = arr<half_t>(size_t(n) * D);
    m.projIn.run(xq, hq, nq);
    m.projIn.run(xkv, hkv, n);
    FA stream = arr<float>(size_t(nq) * D);
    d.toF(hq, stream, size_t(nq) * D, 1.0f);
    for (size_t i = 0; i < m.blocks.size(); ++i) m.blocks[i].run(stream, 1, nq, i == 0 ? hkv.v() : HV{}, i == 0 ? n : 0, m.scratch);
    HA normed = arr<half_t>(size_t(nq) * D), q = arr<half_t>(size_t(nq) * m.quant.out);
    m.normOut.runF(stream, normed, nq, D);
    m.quant.run(normed, q, nq);
    const std::vector<half_t> qh = q.download(size_t(nq) * m.quant.out);
    const int C = m.quant.out / 2; // [mean | logvar]
    std::vector<float> mean(size_t(nq) * C);
    for (int i = 0; i < nq; ++i)
        for (int c = 0; c < C; ++c) mean[size_t(i) * C + c] = halfToFloat(qh[size_t(i) * m.quant.out + c]);
    return mean;
}

// ---- TripoSG flow transformer ----------------------------------------------------------------------------------
struct TripoSGFlow::Impl {
    Linear t1, t2, projIn, projOut;
    Norm normOut;
    std::vector<Block> blocks;
    int D{2048}, C{64};
    Block::Scratch scratch;
};

TripoSGFlow::TripoSGFlow(const std::string& path) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    Impl& m = *impl;
    m.t1.load(st, "time_proj.linear_1"), m.t2.load(st, "time_proj.linear_2");
    m.projIn.load(st, "proj_in"), m.projOut.load(st, "proj_out");
    m.normOut.load(st, "norm_out");
    m.D = m.projIn.out, m.C = m.projIn.in;
    for (int i = 0;; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        if (!st.has(p + ".norm3.weight")) break;
        Block b;
        b.load(st, p, 16);
        m.blocks.push_back(std::move(b));
    }
}
TripoSGFlow::~TripoSGFlow() = default;

std::vector<float> TripoSGFlow::sample(const std::vector<float>& start, const std::vector<float>& image, int tokens, int steps, float guidance, int startStep) {
    Impl& m = *impl;
    Device& d = dev();
    const int N = int(start.size() / size_t(m.C)), L = N + 1, D = m.D, nb = int(m.blocks.size()), Dc = int(image.size() / size_t(tokens));
    const bool single = steps < 0; // one prediction (checks): t = -steps / 1000, guidance < 0 = unconditional
    const int B = single ? 1 : 2;  // classifier-free guidance: the unconditional and conditional passes run as one batch
    FA x = arr<float>(start.size());
    x.upload(start);
    // context: sample 0 the all-zero (unconditional) image, sample 1 the image
    FA imgF = arr<float>(image.size());
    imgF.upload(image);
    HA ctx = arr<half_t>(size_t(B) * image.size());
    if (single) {
        if (guidance < 0) d.zero(ctx.v().buf, 0, image.size() * sizeof(half_t));
        else d.toH(imgF, ctx, image.size());
    } else {
        d.zero(ctx.v().buf, 0, image.size() * sizeof(half_t));
        d.toH(imgF, ctx + image.size(), image.size());
    }
    HA xh = arr<half_t>(start.size()), tokensH = arr<half_t>(size_t(B) * L * D), tEmb = arr<half_t>(size_t(D)), tHidden = arr<half_t>(size_t(m.t1.out)),
       normed = arr<half_t>(size_t(N) * D), vel = arr<half_t>(size_t(B) * N * m.C);
    FA stream = arr<float>(size_t(B) * L * D), velF = arr<float>(size_t(B) * N * m.C);
    std::vector<FA> skips;
    for (int i = 0; i < nb / 2; ++i) skips.push_back(arr<float>(size_t(B) * L * D));
    auto velocity = [&](float t) {
        d.timestep(t, tEmb, D);
        m.t1.run(tEmb, tHidden, 1);
        d.gelu(tHidden, size_t(m.t1.out));
        d.toH(x, xh, start.size());
        for (int b = 0; b < B; ++b) {
            m.t2.run(tHidden, tokensH + size_t(b) * L * D, 1); // token 0: the time embedding
            m.projIn.run(xh, tokensH + (size_t(b) * L + 1) * D, N);
        }
        d.toF(tokensH, stream, size_t(B) * L * D, 1.0f);
        for (int i = 0; i < nb; ++i) {
            const FV skip = i > nb / 2 ? skips[size_t(nb - 1 - i)].v() : FV{}; // pops in reverse: 11<-9 ... 20<-0
            m.blocks[size_t(i)].run(stream, B, L, ctx, tokens, m.scratch, skip);
            if (i < nb / 2) d.copy(skips[size_t(i)].v().buf, 0, stream.v().buf, 0, size_t(B) * L * D * sizeof(float));
        }
        for (int b = 0; b < B; ++b) { // the last N tokens of each sample
            m.normOut.runF(stream + (size_t(b) * L + 1) * D, normed, N, D);
            m.projOut.run(normed, vel + size_t(b) * N * m.C, N);
        }
        d.toF(vel, velF, size_t(B) * N * m.C, 1.0f);
    };
    (void)Dc;
    if (single) {
        velocity(float(-steps) / 1000.0f);
        return velF.download(start.size());
    }
    for (int i = startStep; i < steps; ++i) {
        const float sigma = 1.0f - float(i) / float(steps), next = 1.0f - float(i + 1) / float(steps);
        velocity(sigma * 1000.0f);
        d.cfgStep(x, velF, velF + start.size(), start.size(), guidance, sigma - next);
    }
    return x.download(start.size());
}

std::vector<float> TripoSGFlow::velocity(const std::vector<float>& x, const std::vector<float>& image, int tokens, float t, bool conditional) {
    return sample(x, image, tokens, -int(std::lround(t * 1000.0f)), conditional ? 1.0f : -1.0f);
}

// ---- DINOv2 -----------------------------------------------------------------------------------------------------
struct DinoV2Encoder::Impl {
    Linear patch;                // conv 14 x 14 stride 14 as a matrix over im2col columns (c, ky, kx)
    std::vector<float> cls, pos; // cls [D]; position embeddings for 1 + 16 x 16 tokens
    std::vector<VitLayer> layers;
    Norm final;
    int D{1024}, heads{16};
};

DinoV2Encoder::DinoV2Encoder(const std::string& path) : impl(std::make_unique<Impl>()) {
    trace(std::string("device ") + (available() ? deviceName() : "none"));
    Safetensors st(path);
    Impl& m = *impl;
    m.patch.load(st, "embeddings.patch_embeddings.projection");
    m.D = m.patch.out;
    m.cls = st.f32("embeddings.cls_token");
    const std::vector<float> pos = st.f32("embeddings.position_embeddings");
    const size_t D = size_t(m.D);
    const int g = int(std::lround(std::sqrt(double(pos.size() / D - 1))));
    const std::vector<float> grid(pos.begin() + ptrdiff_t(D), pos.end());
    const std::vector<float> small = torchBicubic(grid, g, g, m.D, 16, 16);
    m.pos.assign(pos.begin(), pos.begin() + ptrdiff_t(D));
    m.pos.insert(m.pos.end(), small.begin(), small.end());
    for (int i = 0;; ++i) {
        const std::string p = "encoder.layer." + std::to_string(i);
        if (!st.has(p + ".norm1.weight")) break;
        VitLayer l;
        l.load(st, p, m.heads);
        m.layers.push_back(std::move(l));
    }
    m.final.load(st, "layernorm", 1e-6f);
}
DinoV2Encoder::~DinoV2Encoder() = default;

std::vector<float> DinoV2Encoder::encode(const std::vector<uint8_t>& rgb, int w, int h, int& tokenCount) {
    return encodePixels(preprocess(rgb, w, h), tokenCount);
}

std::vector<float> DinoV2Encoder::encodePixels(const std::vector<float>& chw, int& tokenCount) {
    Impl& m = *impl;
    Device& d = dev();
    std::vector<half_t> cols(size_t(256) * 588);
    for (int py = 0; py < 16; ++py)
        for (int px = 0; px < 16; ++px)
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < 14; ++ky)
                    for (int kx = 0; kx < 14; ++kx)
                        cols[size_t(py * 16 + px) * 588 + size_t(c * 196 + ky * 14 + kx)] = floatToHalf(chw[(size_t(c) * 224 + py * 14 + ky) * 224 + px * 14 + kx]);
    const int T = 257, D = m.D;
    HA colsD = arr<half_t>(cols.size()), patches = arr<half_t>(size_t(256) * D);
    colsD.upload(cols);
    m.patch.run(colsD, patches, 256);
    const std::vector<half_t> ph = patches.download(size_t(256) * D);
    std::vector<float> init(size_t(T) * D);
    for (int c = 0; c < D; ++c) init[size_t(c)] = m.cls[size_t(c)] + m.pos[size_t(c)];
    for (size_t i = 0; i < ph.size(); ++i) init[size_t(D) + i] = halfToFloat(ph[i]) + m.pos[size_t(D) + i];
    FA stream = arr<float>(init.size());
    stream.upload(init);
    HA normed = arr<half_t>(size_t(T) * D), tmp = arr<half_t>(size_t(T) * D), hidden = arr<half_t>(size_t(T) * 4096);
    Attn::Scratch as;
    for (const VitLayer& l : m.layers) {
        l.n1.runF(stream, normed, T, D);
        l.attn.run(normed, 1, T, HV{}, 0, tmp, as);
        d.addScaledToF(stream, tmp, l.ls1, size_t(T) * D, D);
        l.n2.runF(stream, normed, T, D);
        hidden.resize(size_t(T) * l.fc1.out);
        l.fc1.run(normed, hidden, T);
        d.gelu(hidden, size_t(T) * l.fc1.out);
        l.fc2.run(hidden, tmp, T);
        d.addScaledToF(stream, tmp, l.ls2, size_t(T) * D, D);
    }
    m.final.runF(stream, normed, T, D);
    FA outF = arr<float>(size_t(T) * D);
    d.toF(normed, outF, size_t(T) * D, 1.0f);
    tokenCount = T;
    return outF.download(size_t(T) * D);
}

// ---- DINOv3 -----------------------------------------------------------------------------------------------------
struct DinoV3Encoder::Impl {
    Linear patch;                // conv 16 x 16 stride 16 over im2col columns (c, ky, kx)
    std::vector<float> cls, reg; // [D], [4 x D]
    std::vector<VitLayer> layers;
    int D{1024}, heads{16}, patchSize{16}, registers{4};
    double ropeTheta{100};
    std::map<int, FA> ropeTables; // per image size
};

DinoV3Encoder::DinoV3Encoder(const std::string& path) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    Impl& m = *impl;
    m.patch.load(st, "embeddings.patch_embeddings");
    m.D = m.patch.out;
    m.patchSize = int(std::lround(std::sqrt(double(m.patch.in / 3))));
    m.cls = st.f32("embeddings.cls_token");
    m.reg = st.f32("embeddings.register_tokens");
    m.registers = int(m.reg.size() / size_t(m.D));
    for (int i = 0;; ++i) {
        const std::string p = "layer." + std::to_string(i);
        if (!st.has(p + ".norm1.weight")) break;
        VitLayer l;
        l.load(st, p, m.heads, true, 1e-5f);
        m.layers.push_back(std::move(l));
    }
}
DinoV3Encoder::~DinoV3Encoder() {
    impl.reset();
    releaseIdleMemory();
}

std::vector<float> DinoV3Encoder::encode(const std::vector<uint8_t>& rgb, int w, int h, int size, int& tokenCount) {
    return encodePixels(preprocess(rgb, w, h, size), size, tokenCount);
}

std::vector<float> DinoV3Encoder::encodePixels(const std::vector<float>& chw, int size, int& tokenCount) {
    Impl& m = *impl;
    Device& d = dev();
    const int ps = m.patchSize, g = size / ps, np = g * g, prefix = 1 + m.registers, T = prefix + np, D = m.D, hd = D / m.heads;
    const int cols = 3 * ps * ps;
    std::vector<half_t> im(size_t(np) * cols);
    for (int py = 0; py < g; ++py)
        for (int px = 0; px < g; ++px)
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < ps; ++ky)
                    for (int kx = 0; kx < ps; ++kx)
                        im[size_t(py * g + px) * cols + size_t(c * ps * ps + ky * ps + kx)] = floatToHalf(chw[(size_t(c) * size + py * ps + ky) * size + px * ps + kx]);
    HA colsD = arr<half_t>(im.size()), patches = arr<half_t>(size_t(np) * D);
    colsD.upload(im);
    m.patch.run(colsD, patches, np);
    const std::vector<half_t> ph = patches.download(size_t(np) * D);
    std::vector<float> init(size_t(T) * D);
    std::copy(m.cls.begin(), m.cls.end(), init.begin());
    std::copy(m.reg.begin(), m.reg.end(), init.begin() + D);
    for (size_t i = 0; i < ph.size(); ++i) init[size_t(prefix) * D + i] = halfToFloat(ph[i]);
    // rotary table: patch centres in [-1, 1] (y, x), 2 pi * coord * theta^(-i / (hd/4)), cos then sin, tiled twice
    auto it = m.ropeTables.find(size);
    if (it == m.ropeTables.end()) {
        const int q = hd / 4;
        std::vector<float> tab(size_t(2) * np * hd);
        for (int py = 0; py < g; ++py)
            for (int px = 0; px < g; ++px) {
                const double cy = 2.0 * (py + 0.5) / g - 1.0, cx = 2.0 * (px + 0.5) / g - 1.0;
                const size_t t = size_t(py * g + px);
                for (int j = 0; j < hd; ++j) {
                    const int k = j % (hd / 2); // tiled twice
                    const double coord = k < q ? cy : cx;
                    const double inv = std::pow(m.ropeTheta, -double(k % q) / q);
                    const double a = 2.0 * 3.14159265358979323846 * coord * inv;
                    tab[t * hd + size_t(j)] = float(std::cos(a));
                    tab[size_t(np) * hd + t * hd + size_t(j)] = float(std::sin(a));
                }
            }
        FA ft = arr<float>(tab.size());
        ft.upload(tab);
        it = m.ropeTables.emplace(size, std::move(ft)).first;
    }
    for (VitLayer& l : m.layers) l.attn.ropeTable = &it->second, l.attn.ropePrefix = prefix;
    FA stream = arr<float>(init.size());
    stream.upload(init);
    HA normed = arr<half_t>(size_t(T) * D), tmp = arr<half_t>(size_t(T) * D), hidden = arr<half_t>(size_t(T) * 4096);
    Attn::Scratch as;
    for (const VitLayer& l : m.layers) l.run(stream, normed, tmp, hidden, as, T, D);
    d.layerNormF(stream, normed, FV{}, FV{}, T, D, 1e-5f); // F.layer_norm without weights, as TRELLIS.2
    FA outF = arr<float>(size_t(T) * D);
    d.toF(normed, outF, size_t(T) * D, 1.0f);
    tokenCount = T;
    return outF.download(size_t(T) * D);
}

// ---- TRELLIS.2 stage 1: sparse structure ----------------------------------------------------------------------
namespace {
// host matrix-vector for the small per-step pieces (timestep MLP, shared modulation)
struct HostLinear {
    std::vector<float> w, b;
    int in{}, out{};
    void load(Safetensors& st, const std::string& p) {
        const auto sh = st.shape(p + ".weight");
        out = int(sh[0]), in = int(sh[1]);
        w = st.f32(p + ".weight");
        if (st.has(p + ".bias")) b = st.f32(p + ".bias");
    }
    std::vector<float> run(const std::vector<float>& x) const {
        std::vector<float> y(static_cast<size_t>(out));
        for (int o = 0; o < out; ++o) {
            double acc = b.empty() ? 0.0 : b[size_t(o)];
            const float* row = &w[size_t(o) * in];
            for (int i = 0; i < in; ++i) acc += double(row[i]) * x[size_t(i)];
            y[size_t(o)] = float(acc);
        }
        return y;
    }
};
std::vector<float> siluHost(std::vector<float> v) {
    for (float& x : v) x = x / (1.0f + std::exp(-x));
    return v;
}

// Optional Forge Multi-View LoRA + Continuous 6D Fourier Camera-Pose Adapter (.lora.safetensors).
// Merges W_merged = W_base + (alpha / rank) * (lora_B @ lora_A) into GPU fp16 weights at load time
// for 0% runtime memory overhead and 0% runtime inference latency overhead!
struct LoraAdapter {
    Safetensors st;
    float scale{1.0f};
    HostLinear camFc1, camFc2;
    int camOctaves{4};
    bool hasCam{false};

    explicit LoraAdapter(const std::string& loraPath) : st(loraPath, false) {
        const float rank = std::stof(st.meta("rank", "32"));
        const float alpha = std::stof(st.meta("alpha", "32.0"));
        scale = alpha / std::max(rank, 1.0f);
        camOctaves = std::stoi(st.meta("cam_fourier_octaves", "4"));
        if (st.has("cam_embed.fc1.weight") && st.has("cam_embed.fc2.weight")) {
            camFc1.load(st, "cam_embed.fc1");
            camFc2.load(st, "cam_embed.fc2");
            hasCam = true;
        }
    }

    void loadLinear(Safetensors& baseSt, const std::string& prefix, Linear& dst) {
        const std::string kA = prefix + ".lora_A";
        const std::string kB = prefix + ".lora_B";
        if (!st.has(kA) || !st.has(kB)) {
            dst.load(baseSt, prefix);
            return;
        }
        trace("  linear+lora " + prefix);
        const auto s = baseSt.shape(prefix + ".weight");
        dst.out = int(s[0]);
        dst.in = 1;
        for (size_t i = 1; i < s.size(); ++i) dst.in *= int(s[i]);
        const auto sA = st.shape(kA);
        const auto sB = st.shape(kB);
        const int r = int(sA[0]);
        if (int(sA[1]) != dst.in || int(sB[0]) != dst.out || int(sB[1]) != r)
            throw std::runtime_error("LoRA shape mismatch for " + prefix);

        std::vector<float> baseW = baseSt.f32(prefix + ".weight");
        const std::vector<float> A = st.f32(kA); // [r, in]
        const std::vector<float> B = st.f32(kB); // [out, r]
        const float sc = scale;
        const int inF = dst.in;
        forge::parallelFor(size_t(dst.out), [&](size_t o) {
            float* rowW = &baseW[o * size_t(inF)];
            const float* rowB = &B[o * size_t(r)];
            for (int k = 0; k < r; ++k) {
                const float bk = sc * rowB[k];
                if (bk == 0.0f) continue;
                const float* rowA = &A[size_t(k) * size_t(inF)];
                for (int i = 0; i < inF; ++i) rowW[i] += bk * rowA[i];
            }
        }, 64);
        std::vector<half_t> h(baseW.size());
        for (size_t i = 0; i < baseW.size(); ++i) h[i] = floatToHalf(baseW[i]);
        dst.w.bind(dev());
        dst.w.upload(h);
        if (baseSt.has(prefix + ".bias")) dst.b = baseSt.half(prefix + ".bias");
    }
};

std::vector<float> encodeCamPoseHost(const HostLinear& fc1, const HostLinear& fc2, int octaves,
                                     const std::array<float, 3>& camDir, const std::array<float, 3>& upDir) {
    auto norm3 = [](const std::array<float, 3>& v) {
        const double l = std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]);
        const double inv = l > 1e-12 ? (1.0 / l) : 1.0;
        return std::array<float, 3>{float(v[0] * inv), float(v[1] * inv), float(v[2] * inv)};
    };
    const auto c = norm3(camDir);
    const auto u = norm3(upDir);
    const float p[6] = {c[0], c[1], c[2], u[0], u[1], u[2]};
    std::vector<float> feat;
    feat.reserve(size_t(6 + 12 * octaves));
    for (int i = 0; i < 6; ++i) feat.push_back(p[i]);
    constexpr double kPi = 3.14159265358979323846;
    for (int k = 0; k < octaves; ++k) {
        const double freq = std::ldexp(1.0, k) * kPi;
        for (int i = 0; i < 6; ++i) feat.push_back(float(std::sin(freq * p[i])));
        for (int i = 0; i < 6; ++i) feat.push_back(float(std::cos(freq * p[i])));
    }
    return fc2.run(siluHost(fc1.run(feat)));
}

// debug: when set, TBlock::run writes its stream after each sub-layer (self-attention, cross-attention, feed-forward)
std::string* gBlockDump = nullptr;
// TRELLIS's ModulatedTransformerCrossBlock (share_mod): adaLN self-attention with RoPE and per-head q/k norm, cross
// attention to the image, adaLN feed-forward (tanh GELU)
struct TBlock {
    Linear qkv, sOut, cq, ckv, cOut, ff1, ff2;
    Norm norm2;
    FA gq, gk, cgq, cgk;
    std::vector<float> modulation; // 6C, added to the shared modulation
    int heads{12};
    void load(Safetensors& st, const std::string& p, int h, LoraAdapter* lora = nullptr) {
        heads = h;
        auto loadL = [&](Linear& dst, const std::string& pref) {
            if (lora) lora->loadLinear(st, pref, dst);
            else dst.load(st, pref);
        };
        loadL(qkv, p + ".self_attn.to_qkv");
        loadL(sOut, p + ".self_attn.to_out");
        loadL(cq, p + ".cross_attn.to_q");
        loadL(ckv, p + ".cross_attn.to_kv");
        loadL(cOut, p + ".cross_attn.to_out");
        ff1.load(st, p + ".mlp.mlp.0"), ff2.load(st, p + ".mlp.mlp.2");
        norm2.load(st, p + ".norm2", 1e-6f);
        gq = st.single(p + ".self_attn.q_rms_norm.gamma"), gk = st.single(p + ".self_attn.k_rms_norm.gamma");
        cgq = st.single(p + ".cross_attn.q_rms_norm.gamma"), cgk = st.single(p + ".cross_attn.k_rms_norm.gamma");
        modulation = st.f32(p + ".modulation");
    }
    struct Scratch {
        HA normed, tmp, big, part, hq, hk, hv, ho, merged;
    };
    // h: fp32 [B * L, C]; ctx: fp16 [B * Lc, Cc]; mod: this block's 6C on the device (shift, scale, gate x 2)
    void run(FV h, int B, int L, HV ctx, int Lc, FV mod, const FA& rope, Scratch& s) const {
        Device& d = dev();
        const int C = qkv.in, hd = C / heads, rows = B * L;
        const size_t cnt = size_t(rows) * C;
        s.normed.resize(cnt), s.tmp.resize(cnt), s.merged.resize(cnt);
        s.part.resize(size_t(std::max(L, Lc)) * C), s.hq.resize(size_t(L) * C), s.hk.resize(size_t(std::max(L, Lc)) * C),
            s.hv.resize(size_t(std::max(L, Lc)) * C), s.ho.resize(size_t(L) * C);
        const FV shiftA = mod, scaleA = mod + size_t(C), gateA = mod + size_t(2 * C), shiftM = mod + size_t(3 * C), scaleM = mod + size_t(4 * C),
                 gateM = mod + size_t(5 * C);
        auto heads3 = [&](HV src, int rowsN, int stride, int col0, HV dst) { // one of q/k/v of a fused projection -> [head][tok][d]
            d.copyRowsH(src + size_t(col0), s.part, rowsN, C, stride, C);
            d.splitHeads(s.part, dst, rowsN, heads, hd);
        };
        // self-attention
        d.layerNormF(h, s.normed, FV{}, FV{}, rows, C, 1e-6f);
        d.modulate(s.normed, scaleA, shiftA, rows, C);
        s.big.resize(size_t(rows) * 3 * C);
        qkv.run(s.normed, s.big, rows);
        for (int b = 0; b < B; ++b) {
            const HV base = s.big + size_t(b) * L * 3 * C;
            heads3(base, L, 3 * C, 0, s.hq), heads3(base, L, 3 * C, C, s.hk), heads3(base, L, 3 * C, 2 * C, s.hv);
            d.rmsNormHeads(s.hq, gq, heads, L, hd), d.rmsNormHeads(s.hk, gk, heads, L, hd);
            d.ropePairs(s.hq, rope, heads, L, hd), d.ropePairs(s.hk, rope, heads, L, hd);
            d.attention(s.hq, s.hk, s.hv, s.ho, heads, L, L, hd);
            d.mergeHeads(s.ho, s.merged + size_t(b) * L * C, L, heads, hd);
        }
        sOut.run(s.merged, s.tmp, rows);
        d.addScaledToF(h, s.tmp, gateA, cnt, C);
        auto sub = [&](const char* tag) {
            if (!gBlockDump) return;
            std::vector<float> hv(cnt);
            d.download(hv.data(), h.buf, h.off, cnt * 4);
            std::ofstream(*gBlockDump + "/" + tag + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(hv.data()), std::streamsize(cnt * 4));
        };
        sub("a_self");
        // cross-attention to the image (no modulation, no gate)
        norm2.runF(h, s.normed, rows, C);
        cq.run(s.normed, s.tmp, rows);
        s.big.resize(std::max(size_t(rows) * 3 * C, size_t(B) * Lc * 2 * C));
        ckv.run(ctx, s.big, B * Lc);
        for (int b = 0; b < B; ++b) {
            d.splitHeads(s.tmp + size_t(b) * L * C, s.hq, L, heads, hd);
            const HV kvb = s.big + size_t(b) * Lc * 2 * C;
            heads3(kvb, Lc, 2 * C, 0, s.hk), heads3(kvb, Lc, 2 * C, C, s.hv);
            d.rmsNormHeads(s.hq, cgq, heads, L, hd), d.rmsNormHeads(s.hk, cgk, heads, Lc, hd);
            d.attention(s.hq, s.hk, s.hv, s.ho, heads, L, Lc, hd);
            d.mergeHeads(s.ho, s.merged + size_t(b) * L * C, L, heads, hd);
        }
        cOut.run(s.merged, s.tmp, rows);
        d.addToF(h, s.tmp, cnt);
        sub("b_cross");
        // feed-forward
        d.layerNormF(h, s.normed, FV{}, FV{}, rows, C, 1e-6f);
        d.modulate(s.normed, scaleM, shiftM, rows, C);
        s.big.resize(std::max(s.big.size(), size_t(rows) * ff1.out));
        ff1.run(s.normed, s.big, rows);
        d.geluTanh(s.big, size_t(rows) * ff1.out);
        ff2.run(s.big, s.tmp, rows);
        d.addScaledToF(h, s.tmp, gateM, cnt, C);
    }
};
// TRELLIS's 3D RoPE: per axis head_dim/2/3 frequencies 1 / 10000^(i/n), phases [x | y | z | pad], applied to pairs
std::vector<float> rope3Table(const std::vector<std::array<int, 3>>& coords, int hd) {
    const int half = hd / 2, n = half / 3;
    const size_t T = coords.size();
    std::vector<float> t(size_t(2) * T * half, 0.0f);
    for (size_t i = 0; i < T; ++i)
        for (int p = 0; p < half; ++p) {
            double ph = 0;
            if (p < 3 * n) ph = coords[i][size_t(p / n)] * std::pow(10000.0, -double(p % n) / n);
            t[i * half + size_t(p)] = float(std::cos(ph));
            t[T * half + i * half + size_t(p)] = float(std::sin(ph));
        }
    return t;
}
// dense 3D convolution (3^3, padding 1) as unfold + matrix product, voxel-major [D^3][C]
struct Conv3 {
    Linear lin;
    void load(Safetensors& st, const std::string& p) { lin.load(st, p); }
    void run(HV x, HV y, int D, HA& cols) const {
        const int C = lin.in / 27;
        cols.resize(size_t(D) * D * D * lin.in);
        dev().im2col3(x, cols, D, C);
        lin.run(cols, y, D * D * D);
    }
};
struct Res3 {
    Norm n1, n2;
    Conv3 c1, c2;
    void load(Safetensors& st, const std::string& p) {
        n1.load(st, p + ".norm1"), n2.load(st, p + ".norm2");
        c1.load(st, p + ".conv1"), c2.load(st, p + ".conv2");
    }
    // x [D^3][C] (fp16, updated in place)
    void run(HA& x, int D, HA& t1, HA& t2, HA& cols) const {
        Device& d = dev();
        const int C = n1.width(), N = D * D * D;
        t1.resize(size_t(N) * C), t2.resize(size_t(N) * C);
        n1.run(x, t1, N, C);
        d.silu(t1, size_t(N) * C);
        c1.run(t1, t2, D, cols);
        n2.run(t2, t1, N, C);
        d.silu(t1, size_t(N) * C);
        c2.run(t1, t2, D, cols);
        // x += t2 (clamped fp16 residual, zero extra fp32 buffer allocation)
        d.addH(x, t2, size_t(N) * C);
    }
};
} // namespace

struct TrellisFlow::Impl {
    HostLinear t1, t2, adaLN;
    HostLinear camFc1, camFc2;
    int camOctaves{4};
    bool hasCam{false};
    Linear input, output;
    std::vector<TBlock> blocks;
    int C{1536}, heads{12};
    FA rope;
    std::vector<int> ropeCoords; // the coords the rope table was made for
    TBlock::Scratch scratch;
};
TrellisFlow::TrellisFlow(const std::string& path, const std::string& loraPath) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    std::unique_ptr<LoraAdapter> lora;
    if (!loraPath.empty()) lora = std::make_unique<LoraAdapter>(loraPath);
    Impl& m = *impl;
    if (lora && lora->hasCam) {
        m.camFc1 = std::move(lora->camFc1);
        m.camFc2 = std::move(lora->camFc2);
        m.camOctaves = lora->camOctaves;
        m.hasCam = true;
    }
    m.t1.load(st, "t_embedder.mlp.0"), m.t2.load(st, "t_embedder.mlp.2"), m.adaLN.load(st, "adaLN_modulation.1");
    m.input.load(st, "input_layer"), m.output.load(st, "out_layer");
    m.C = m.input.out;
    m.heads = int(st.shape("blocks.0.self_attn.q_rms_norm.gamma")[0]);
    for (int i = 0;; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        if (!st.has(p + ".modulation")) break;
        TBlock b;
        b.load(st, p, m.heads, lora.get());
        m.blocks.push_back(std::move(b));
    }
}
TrellisFlow::~TrellisFlow() {
    impl.reset();
    releaseIdleMemory();
}
int TrellisFlow::inChannels() const { return impl->input.in; }
bool TrellisFlow::hasCamEmbed() const { return impl->hasCam; }
std::vector<float> TrellisFlow::encodeMultiViewCond(const std::vector<TrellisCamView>& views, int& totalTokensOut) const {
    const Impl& m = *impl;
    totalTokensOut = 0;
    size_t totalFloats = 0;
    for (const TrellisCamView& v : views) {
        totalTokensOut += v.tokens;
        totalFloats += v.cond.size();
    }
    std::vector<float> out;
    out.reserve(totalFloats);
    for (const TrellisCamView& v : views) {
        if (v.tokens <= 0 || v.cond.empty()) continue;
        const int dim = int(v.cond.size() / size_t(v.tokens));
        std::vector<float> emb;
        if (m.hasCam) emb = encodeCamPoseHost(m.camFc1, m.camFc2, m.camOctaves, v.camDir, v.upDir);
        const size_t base = out.size();
        out.resize(base + v.cond.size());
        if (!emb.empty() && int(emb.size()) == dim) {
            for (int t = 0; t < v.tokens; ++t) {
                const float* src = &v.cond[size_t(t) * size_t(dim)];
                float* dst = &out[base + size_t(t) * size_t(dim)];
                for (int c = 0; c < dim; ++c) dst[c] = src[c] + emb[size_t(c)];
            }
        } else {
            std::memcpy(&out[base], v.cond.data(), v.cond.size() * sizeof(float));
        }
    }
    return out;
}

struct TrellisStructure::Impl {
    std::unique_ptr<TrellisFlow> flow;
    std::vector<int> grid; // 16^3 coords
    int res{16};
    // decoder
    Conv3 dIn, dOut;
    std::vector<Res3> dMiddle;
    struct Stage {
        std::vector<Res3> res;
        Conv3 up; // empty on the last stage
        bool hasUp{};
    };
    std::vector<Stage> stages;
    Norm dOutNorm;
};

TrellisStructure::TrellisStructure(const std::string& flowPath, const std::string& decPath, const std::string& loraPath) : impl(std::make_unique<Impl>()) {
    Impl& m = *impl;
    m.flow = std::make_unique<TrellisFlow>(flowPath, loraPath);
    for (int x = 0; x < m.res; ++x)
        for (int y = 0; y < m.res; ++y)
            for (int z = 0; z < m.res; ++z) m.grid.insert(m.grid.end(), {x, y, z});
    {
        Safetensors st(decPath);
        m.dIn.load(st, "input_layer");
        for (int i = 0; st.has("middle_block." + std::to_string(i) + ".conv1.weight"); ++i) {
            Res3 r;
            r.load(st, "middle_block." + std::to_string(i));
            m.dMiddle.push_back(std::move(r));
        }
        Impl::Stage cur;
        for (int i = 0;; ++i) {
            const std::string p = "blocks." + std::to_string(i);
            if (st.has(p + ".conv1.weight")) {
                Res3 r;
                r.load(st, p);
                cur.res.push_back(std::move(r));
            } else if (st.has(p + ".conv.weight")) {
                cur.up.load(st, p + ".conv"), cur.hasUp = true;
                m.stages.push_back(std::move(cur));
                cur = Impl::Stage();
            } else {
                break;
            }
        }
        m.stages.push_back(std::move(cur));
        m.dOutNorm.load(st, "out_layer.0");
        m.dOut.load(st, "out_layer.2");
    }
}
TrellisStructure::~TrellisStructure() {
    impl.reset();
    releaseIdleMemory();
}
bool TrellisStructure::hasCamEmbed() const { return impl->flow->hasCamEmbed(); }
std::vector<float> TrellisStructure::encodeMultiViewCond(const std::vector<TrellisCamView>& views, int& totalTokensOut) const {
    return impl->flow->encodeMultiViewCond(views, totalTokensOut);
}

namespace {
// TRELLIS's TimestepEmbedder: sinusoid [cos | sin] of 256 frequencies, then the MLP
std::vector<float> trellisTimestep(float t, const HostLinear& a, const HostLinear& b) {
    std::vector<float> f(256);
    for (int i = 0; i < 128; ++i) {
        const double fr = std::exp(-std::log(10000.0) * i / 128.0) * t;
        f[size_t(i)] = float(std::cos(fr)), f[size_t(128 + i)] = float(std::sin(fr));
    }
    return b.run(siluHost(a.run(f)));
}
} // namespace

std::vector<float> TrellisFlow::velocity(const std::vector<float>& tokens, const std::vector<int>& coords, const std::vector<float>& cond, int condTokens,
                                         float t) {
    Impl& m = *impl;
    Device& d = dev();
    const int L = int(coords.size() / 3), C = m.C, B = 1, Cin = m.input.in;
    if (m.ropeCoords != coords) { // 3D RoPE phases for these voxels
        std::vector<std::array<int, 3>> cc(static_cast<size_t>(L));
        for (int i = 0; i < L; ++i) cc[size_t(i)] = {coords[size_t(i) * 3], coords[size_t(i) * 3 + 1], coords[size_t(i) * 3 + 2]};
        m.rope = arr<float>(0);
        m.rope.upload(rope3Table(cc, C / m.heads));
        m.ropeCoords = coords;
    }
    std::vector<half_t> xin(size_t(L) * Cin);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = floatToHalf(tokens[i]);
    HA xh = arr<half_t>(xin.size()), hh = arr<half_t>(size_t(L) * C);
    xh.upload(xin);
    m.input.run(xh, hh, L);
    FA h = arr<float>(size_t(L) * C);
    d.toF(hh, h, size_t(L) * C, 1.0f);
    // modulation per block (host): adaLN(SiLU(t_emb)) + block.modulation
    const std::vector<float> shared = m.adaLN.run(siluHost(trellisTimestep(t, m.t1, m.t2)));
    std::vector<float> mods(m.blocks.size() * shared.size());
    for (size_t b = 0; b < m.blocks.size(); ++b)
        for (size_t i = 0; i < shared.size(); ++i) mods[b * shared.size() + i] = shared[i] + m.blocks[b].modulation[i];
    FA modD = arr<float>(mods.size());
    modD.upload(mods);
    std::vector<half_t> ch(cond.size());
    for (size_t i = 0; i < cond.size(); ++i) ch[i] = floatToHalf(cond[i]);
    HA ctx = arr<half_t>(ch.size());
    ctx.upload(ch);
    // FORGE_AI_DUMP=DIR: the residual stream after the input layer and after each of the first 3 blocks (raw fp32), for
    // layer-by-layer comparison with a reference
    const char* dumpDir = std::getenv("FORGE_AI_DUMP");
    static bool dumped = false; // the first call only
    const bool dumpNow = dumpDir && !dumped;
    dumped = dumped || dumpNow;
    auto dump = [&](int k) {
        if (!dumpNow) return;
        const std::vector<float> hv = h.download(size_t(L) * C);
        std::ofstream(std::string(dumpDir) + "/h" + std::to_string(k) + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(hv.data()), std::streamsize(hv.size() * 4));
    };
    dump(0);
    for (size_t b = 0; b < m.blocks.size(); ++b) {
        std::string dd = dumpDir ? dumpDir : "";
        gBlockDump = dumpNow && b == 0 ? &dd : nullptr;
        m.blocks[b].run(h, B, L, ctx, condTokens, modD + b * shared.size(), m.rope, m.scratch);
        gBlockDump = nullptr;
        if (b < 3) dump(int(b) + 1);
    }
    HA normed = arr<half_t>(size_t(L) * C), out = arr<half_t>(size_t(L) * m.output.out);
    d.layerNormF(h, normed, FV{}, FV{}, L, C, 1e-5f);
    m.output.run(normed, out, L);
    const std::vector<half_t> oh = out.download(size_t(L) * m.output.out);
    std::vector<float> v(oh.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = halfToFloat(oh[i]);
    return v;
}

std::vector<float> TrellisFlow::sample(const std::vector<float>& noise, const std::vector<int>& coords, const std::vector<float>& cond, int condTokens,
                                       const Settings& st) {
    const double sigmaMin = 1e-5;
    std::vector<float> x = noise;
    const std::vector<float> zero(cond.size(), 0.0f);
    std::vector<double> ts(size_t(st.steps) + 1);
    for (int i = 0; i <= st.steps; ++i) {
        const double t = 1.0 - double(i) / st.steps;
        ts[size_t(i)] = st.rescaleT * t / (1 + (st.rescaleT - 1) * t);
    }
    for (int i = 0; i < st.steps; ++i) {
        const double t = ts[size_t(i)], tp = ts[size_t(i) + 1];
        std::vector<float> pred = velocity(x, coords, cond, condTokens, float(1000 * t));
        if (t >= st.intervalLo && t <= st.intervalHi && st.guidance != 1.0f) {
            const std::vector<float> neg = velocity(x, coords, zero, condTokens, float(1000 * t));
            std::vector<float> cfg(pred.size());
            for (size_t k = 0; k < pred.size(); ++k) cfg[k] = st.guidance * pred[k] + (1 - st.guidance) * neg[k];
            if (st.rescale > 0) {
                const double a = 1 - sigmaMin, bcoef = sigmaMin + (1 - sigmaMin) * t;
                auto stdOf = [&](const std::vector<float>& p) {
                    double s1 = 0, s2 = 0;
                    for (size_t k = 0; k < p.size(); ++k) {
                        const double x0 = a * x[k] - bcoef * p[k];
                        s1 += x0, s2 += x0 * x0;
                    }
                    const double n = double(p.size());
                    return std::sqrt(std::max(0.0, (s2 - s1 * s1 / n) / (n - 1))); // unbiased, as torch.std
                };
                const double ratio = stdOf(pred) / std::max(1e-12, stdOf(cfg));
                for (size_t k = 0; k < cfg.size(); ++k) {
                    const double x0c = a * x[k] - bcoef * cfg[k];
                    const double x0 = st.rescale * x0c * ratio + (1 - st.rescale) * x0c;
                    cfg[k] = float((a * x[k] - x0) / bcoef);
                }
            }
            pred = std::move(cfg);
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] = float(x[k] - (t - tp) * pred[k]);
    }
    return x;
}

std::vector<float> TrellisFlow::sampleMulti(const std::vector<float>& noise, const std::vector<int>& coords,
                                            const std::vector<std::vector<float>>& conds, const std::vector<int>& condTokens,
                                            const std::vector<float>& earlyWeights, const std::vector<float>& lateWeights,
                                            const std::vector<float>& tokenWeights, const Settings& st) {
    if (conds.empty()) throw std::invalid_argument("TrellisFlow::sampleMulti: no image conditions provided");
    if (conds.size() == 1) return sample(noise, coords, conds[0], condTokens[0], st);
    const size_t M = conds.size();
    const size_t L = coords.size() / 3;
    const size_t C = L > 0 ? (noise.size() / L) : 0;
    const bool hasTokW = (tokenWeights.size() == L * M);
    const double sigmaMin = 1e-5;
    std::vector<float> x = noise;
    const std::vector<float> zero(conds[0].size(), 0.0f);
    std::vector<double> ts(size_t(st.steps) + 1);
    for (int i = 0; i <= st.steps; ++i) {
        const double t = 1.0 - double(i) / st.steps;
        ts[size_t(i)] = st.rescaleT * t / (1 + (st.rescaleT - 1) * t);
    }
    for (int i = 0; i < st.steps; ++i) {
        const double t = ts[size_t(i)], tp = ts[size_t(i) + 1];
        const double aLin = std::clamp((1.0 - t) / 0.35, 0.0, 1.0);
        const double alpha = aLin * aLin * (3.0 - 2.0 * aLin);
        std::vector<float> pred(x.size(), 0.0f);
        std::vector<float> wAcc(hasTokW ? L : 1, 0.0f);
        for (size_t m = 0; m < M; ++m) {
            const float ew = m < earlyWeights.size() ? earlyWeights[m] : 1.0f;
            const float lw = m < lateWeights.size() ? lateWeights[m] : ew;
            const float maxWm = std::max(ew, lw);
            if (maxWm <= 1e-6f) continue;
            const std::vector<float> vm = velocity(x, coords, conds[m], condTokens[m], float(1000 * t));
            if (hasTokW) {
                for (size_t l = 0; l < L; ++l) {
                    const float wm = float((1.0 - alpha) * double(ew) + alpha * double(lw) * double(tokenWeights[l * M + m]));
                    wAcc[l] += wm;
                    const size_t off = l * C;
                    for (size_t c = 0; c < C; ++c) pred[off + c] += wm * vm[off + c];
                }
            } else {
                const float wm = float((1.0 - alpha) * double(ew) + alpha * double(lw));
                wAcc[0] += wm;
                for (size_t k = 0; k < x.size(); ++k) pred[k] += wm * vm[k];
            }
        }
        if (hasTokW) {
            for (size_t l = 0; l < L; ++l) {
                const float invW = 1.0f / std::max(1e-6f, wAcc[l]);
                const size_t off = l * C;
                for (size_t c = 0; c < C; ++c) pred[off + c] *= invW;
            }
        } else {
            const float invW = 1.0f / std::max(1e-6f, wAcc[0]);
            for (float& v : pred) v *= invW;
        }
        if (t >= st.intervalLo && t <= st.intervalHi && st.guidance != 1.0f) {
            const std::vector<float> neg = velocity(x, coords, zero, condTokens[0], float(1000 * t));
            std::vector<float> cfg(pred.size());
            for (size_t k = 0; k < pred.size(); ++k) cfg[k] = st.guidance * pred[k] + (1 - st.guidance) * neg[k];
            if (st.rescale > 0) {
                const double a = 1 - sigmaMin, bcoef = sigmaMin + (1 - sigmaMin) * t;
                auto stdOf = [&](const std::vector<float>& p) {
                    double s1 = 0, s2 = 0;
                    for (size_t k = 0; k < p.size(); ++k) {
                        const double x0 = a * x[k] - bcoef * p[k];
                        s1 += x0, s2 += x0 * x0;
                    }
                    const double n = double(p.size());
                    return std::sqrt(std::max(0.0, (s2 - s1 * s1 / n) / (n - 1)));
                };
                const double ratio = stdOf(pred) / std::max(1e-12, stdOf(cfg));
                for (size_t k = 0; k < cfg.size(); ++k) {
                    const double x0c = a * x[k] - bcoef * cfg[k];
                    const double x0 = st.rescale * x0c * ratio + (1 - st.rescale) * x0c;
                    cfg[k] = float((a * x[k] - x0) / bcoef);
                }
            }
            pred = std::move(cfg);
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] = float(x[k] - (t - tp) * pred[k]);
    }
    return x;
}

// stage 1 works channel-first like the reference (8 x 16^3)
std::vector<float> TrellisStructure::velocity(const std::vector<float>& x, const std::vector<float>& cond, int condTokens, float t) {
    Impl& m = *impl;
    const int L = m.res * m.res * m.res, Cin = int(x.size() / size_t(L));
    std::vector<float> tok(x.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) tok[size_t(i) * Cin + c] = x[size_t(c) * L + i];
    const std::vector<float> v = m.flow->velocity(tok, m.grid, cond, condTokens, t);
    std::vector<float> out(v.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) out[size_t(c) * L + i] = v[size_t(i) * Cin + c];
    return out;
}

std::vector<float> TrellisStructure::decode(const std::vector<float>& z) {
    Impl& m = *impl;
    Device& d = dev();
    int D = m.res;
    const int N0 = D * D * D, Cz = int(z.size() / size_t(N0));
    std::vector<half_t> zin(z.size());
    for (int c = 0; c < Cz; ++c)
        for (int i = 0; i < N0; ++i) zin[size_t(i) * Cz + c] = floatToHalf(z[size_t(c) * N0 + i]);
    HA x = arr<half_t>(zin.size()), cols, t1, t2;
    x.upload(zin);
    HA h = arr<half_t>(size_t(N0) * m.dIn.lin.out);
    m.dIn.run(x, h, D, cols);
    for (const Res3& r : m.dMiddle) r.run(h, D, t1, t2, cols);
    for (const Impl::Stage& sg : m.stages) {
        for (const Res3& r : sg.res) r.run(h, D, t1, t2, cols);
        if (sg.hasUp) {
            const int Cn = sg.up.lin.out / 8, N = D * D * D;
            t1.resize(size_t(N) * sg.up.lin.out);
            sg.up.run(h, t1, D, cols);
            HA nh = arr<half_t>(size_t(N) * 8 * Cn);
            d.pixelShuffle3(t1, nh, D, Cn);
            h = std::move(nh);
            D *= 2;
        }
    }
    const int N = D * D * D, C = m.dOutNorm.width();
    t1.resize(size_t(N) * C);
    m.dOutNorm.run(h, t1, N, C);
    d.silu(t1, size_t(N) * C);
    HA o = arr<half_t>(size_t(N) * m.dOut.lin.out);
    m.dOut.run(t1, o, D, cols);
    const std::vector<half_t> oh = o.download(size_t(N));
    std::vector<float> out(oh.size());
    for (size_t i = 0; i < oh.size(); ++i) out[i] = halfToFloat(oh[i]);
    return out;
}

std::vector<float> TrellisStructure::sample(const std::vector<float>& noise, const std::vector<float>& cond, int condTokens, const Settings& st,
                                            std::vector<float>* latentOut) {
    Impl& m = *impl;
    const int L = m.res * m.res * m.res, Cin = int(noise.size() / size_t(L));
    std::vector<float> tok(noise.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) tok[size_t(i) * Cin + c] = noise[size_t(c) * L + i];
    TrellisFlow::Settings fs;
    fs.steps = st.steps, fs.guidance = st.guidance, fs.rescale = st.rescale, fs.intervalLo = st.intervalLo, fs.intervalHi = st.intervalHi,
    fs.rescaleT = st.rescaleT;
    const std::vector<float> outTok = m.flow->sample(tok, m.grid, cond, condTokens, fs);
    std::vector<float> x(outTok.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) x[size_t(c) * L + i] = outTok[size_t(i) * Cin + c];
    if (latentOut) *latentOut = x;
    return decode(x);
}

std::vector<float> TrellisStructure::sampleMulti(const std::vector<float>& noise, const std::vector<std::vector<float>>& conds,
                                                 const std::vector<int>& condTokens, const std::vector<float>& earlyWeights,
                                                 const std::vector<float>& lateWeights, const Settings& st, std::vector<float>* latentOut) {
    if (conds.size() == 1) return sample(noise, conds[0], condTokens[0], st, latentOut);
    Impl& m = *impl;
    const int L = m.res * m.res * m.res, Cin = int(noise.size() / size_t(L));
    std::vector<float> tok(noise.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) tok[size_t(i) * Cin + c] = noise[size_t(c) * L + i];
    TrellisFlow::Settings fs;
    fs.steps = st.steps, fs.guidance = st.guidance, fs.rescale = st.rescale, fs.intervalLo = st.intervalLo, fs.intervalHi = st.intervalHi,
    fs.rescaleT = st.rescaleT;
    const std::vector<float> outTok = m.flow->sampleMulti(tok, m.grid, conds, condTokens, earlyWeights, lateWeights, {}, fs);
    std::vector<float> x(outTok.size());
    for (int c = 0; c < Cin; ++c)
        for (int i = 0; i < L; ++i) x[size_t(c) * L + i] = outTok[size_t(i) * Cin + c];
    if (latentOut) *latentOut = x;
    return decode(x);
}

// ---- TRELLIS.2 stage 3: sparse shape decoder -------------------------------------------------------------------
namespace {
// open-addressing hash of voxel coordinates -> index
struct CoordHash {
    std::vector<uint64_t> keys;
    std::vector<int32_t> vals;
    uint64_t mask{};
    static uint64_t key(int x, int y, int z) { return (uint64_t(uint32_t(x)) << 42) | (uint64_t(uint32_t(y)) << 21) | uint64_t(uint32_t(z)); }
    static uint64_t mix(uint64_t k) {
        k ^= k >> 33, k *= 0xff51afd7ed558ccdULL, k ^= k >> 33, k *= 0xc4ceb9fe1a85ec53ULL, k ^= k >> 33;
        return k;
    }
    explicit CoordHash(const std::vector<int>& coords) {
        const size_t n = coords.size() / 3;
        size_t cap = 16;
        while (cap < n * 2) cap <<= 1;
        keys.assign(cap, UINT64_MAX), vals.assign(cap, -1), mask = cap - 1;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t k = key(coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2]);
            uint64_t h = mix(k) & mask;
            while (keys[h] != UINT64_MAX && keys[h] != k) h = (h + 1) & mask;
            keys[h] = k, vals[h] = int32_t(i);
        }
    }
    int32_t find(int x, int y, int z) const {
        if (x < 0 || y < 0 || z < 0) return -1;
        const uint64_t k = key(x, y, z);
        uint64_t h = mix(k) & mask;
        while (keys[h] != UINT64_MAX) {
            if (keys[h] == k) return vals[h];
            h = (h + 1) & mask;
        }
        return -1;
    }
};
// submanifold 3^3 neighbour table, FlexGEMM's order: v = kx * 9 + ky * 3 + kz <-> offset (kx-1, ky-1, kz-1)
std::vector<int32_t> neighbourTable(const std::vector<int>& coords) {
    const CoordHash hash(coords);
    const size_t n = coords.size() / 3;
    std::vector<int32_t> nb(n * 27);
    parallelFor(n, [&](size_t i) {
        const int x = coords[i * 3], y = coords[i * 3 + 1], z = coords[i * 3 + 2];
        for (int v = 0; v < 27; ++v) nb[i * 27 + size_t(v)] = hash.find(x + v / 9 - 1, y + (v / 3) % 3 - 1, z + v % 3 - 1);
    });
    return nb;
}
struct SparseConv {
    Linear lin; // weight [out, 27 * in], columns (offset, channel)
    void load(Safetensors& st, const std::string& p) { lin.load(st, p); }
    // y [N][out] = conv(x [N][in]) over the neighbour table, in row chunks so the unfolded matrix stays bounded
    void run(HV x, HV y, const DArr<int32_t>& nb, int N, HA& cols) const {
        const int C = lin.in / 27;
        const int chunk = std::max(1, std::min(N, int((size_t(1) << 27) / (size_t(lin.in) * 2)))); // ~128 MB of fp16 columns
        cols.resize(size_t(chunk) * lin.in);
        for (int r0 = 0; r0 < N; r0 += chunk) {
            const int rows = std::min(chunk, N - r0);
            dev().sparseIm2col(x, nb.v() + size_t(r0) * 27, cols, rows, C);
            lin.run(cols, y + size_t(r0) * lin.out, rows);
        }
    }
};
struct ConvNeXt {
    SparseConv conv;
    Norm norm;
    Linear fc1, fc2;
    void load(Safetensors& st, const std::string& p) {
        conv.load(st, p + ".conv"), norm.load(st, p + ".norm", 1e-6f), fc1.load(st, p + ".mlp.0"), fc2.load(st, p + ".mlp.2");
    }
};
struct C2S {
    SparseConv conv1, conv2;
    Norm norm1;
    Linear toSubdiv;
    int cin{}, cout{};
    void load(Safetensors& st, const std::string& p) {
        conv1.load(st, p + ".conv1"), conv2.load(st, p + ".conv2"), norm1.load(st, p + ".norm1", 1e-6f), toSubdiv.load(st, p + ".to_subdiv");
        cin = norm1.width(), cout = conv2.lin.out;
    }
};
} // namespace

struct TrellisShapeDecoder::Impl {
    Linear fromLatent, output;
    std::vector<std::vector<ConvNeXt>> stages;
    std::vector<C2S> ups;
    float margin{0.5f};
};

TrellisShapeDecoder::TrellisShapeDecoder(const std::string& path) : impl(std::make_unique<Impl>()) {
    Safetensors st(path);
    Impl& m = *impl;
    m.fromLatent.load(st, "from_latent"), m.output.load(st, "output_layer");
    for (int i = 0; st.has("blocks." + std::to_string(i) + ".0.conv.weight") || st.has("blocks." + std::to_string(i) + ".0.conv1.weight"); ++i) {
        std::vector<ConvNeXt> stage;
        int j = 0;
        for (;; ++j) {
            const std::string p = "blocks." + std::to_string(i) + "." + std::to_string(j);
            if (!st.has(p + ".conv.weight")) break;
            ConvNeXt b;
            b.load(st, p);
            stage.push_back(std::move(b));
        }
        m.stages.push_back(std::move(stage));
        const std::string up = "blocks." + std::to_string(i) + "." + std::to_string(j);
        if (st.has(up + ".conv1.weight")) {
            C2S c;
            c.load(st, up);
            m.ups.push_back(std::move(c));
        }
    }
}
TrellisShapeDecoder::~TrellisShapeDecoder() {
    impl.reset();
    releaseIdleMemory();
}

TrellisShapeDecoder::Output TrellisShapeDecoder::decode(const std::vector<int>& coords0, const std::vector<float>& slat) {
    Impl& m = *impl;
    Device& d = dev();
    std::vector<int> coords = coords0;
    int N = int(coords.size() / 3), res = 64;
    Output out;
    // h = from_latent(slat)
    std::vector<half_t> sh(slat.size());
    for (size_t i = 0; i < sh.size(); ++i) sh[i] = floatToHalf(slat[i]);
    HA x = arr<half_t>(sh.size()), cols, t1, t2, hid;
    x.upload(sh);
    sh = {};
    HA h = arr<half_t>(size_t(N) * m.fromLatent.out);
    m.fromLatent.run(x, h, N);
    x.reset();
    DArr<int32_t> nb;
    nb.bind(d);
    nb.upload(neighbourTable(coords));
    for (size_t si = 0; si < m.stages.size(); ++si) {
        for (const ConvNeXt& b : m.stages[si]) { // h += mlp(norm(conv(h)))
            const int C = b.norm.width();
            t1.resize(size_t(N) * C), t2.resize(size_t(N) * C);
            b.conv.run(h, t1, nb, N, cols);
            b.norm.run(t1, t2, N, C);
            hid.resize(size_t(N) * b.fc1.out);
            b.fc1.run(t2, hid, N);
            d.silu(hid, size_t(N) * b.fc1.out);
            b.fc2.run(hid, t1, N);
            d.addH(h, t1, size_t(N) * C);
        }
        hid.reset();
        if (si >= m.ups.size()) continue;
        const C2S& u = m.ups[si];
        // which children exist
        HA logits = arr<half_t>(size_t(N) * 8);
        u.toSubdiv.run(h, logits, N);
        const std::vector<half_t> lg = logits.download(size_t(N) * 8);
        logits.reset();
        std::vector<int32_t> parent, sub;
        std::vector<int> child;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < 8; ++k)
                if (halfToFloat(lg[size_t(n) * 8 + k]) > 0) {
                    parent.push_back(n), sub.push_back(k);
                    child.push_back(coords[size_t(n) * 3] * 2 + (k & 1));
                    child.push_back(coords[size_t(n) * 3 + 1] * 2 + ((k >> 1) & 1));
                    child.push_back(coords[size_t(n) * 3 + 2] * 2 + ((k >> 2) & 1));
                }
        const int M = int(parent.size());
        if (M == 0) throw std::runtime_error("TRELLIS decoder: no voxel subdivided");
        DArr<int32_t> par, sb;
        par.bind(d), sb.bind(d);
        par.upload(parent), sb.upload(sub);
        parent = {}, sub = {};
        // h path: silu(norm1(h)) -> conv1 (C -> 8 Cout) on the parents -> children
        const int C = u.cin, Co = u.cout;
        t2.reset();
        t1.resize(size_t(N) * C);
        u.norm1.run(h, t1, N, C);
        d.silu(t1, size_t(N) * C);
        HA big = arr<half_t>(size_t(N) * 8 * Co);
        u.conv1.run(t1, big, nb, N, cols);
        t1.reset(), cols.reset(), nb.reset();
        HA hc = arr<half_t>(size_t(M) * Co);
        d.channelToSpace(big, par, sb, hc, M, Co, 8 * Co, 1);
        big.reset();
        // skip: the parent's channels split into 8 groups, each repeated to Cout
        HA xs = arr<half_t>(size_t(M) * Co);
        d.channelToSpace(h, par, sb, xs, M, C / 8, C, Co / (C / 8));
        h.reset(), par.reset(), sb.reset();
        d.sync(); // reclaim parent-level unified memory before allocating child-level buffers
        coords = std::move(child), N = M, res *= 2;
        nb.bind(d);
        nb.upload(neighbourTable(coords));
        // silu(norm2(h)) -> conv2 on the children, + skip
        t2.resize(size_t(N) * Co);
        d.layerNormH(hc, t2, FV{}, FV{}, N, Co, 1e-6f);
        hc.reset();
        d.silu(t2, size_t(N) * Co);
        h = arr<half_t>(size_t(N) * Co);
        u.conv2.run(t2, h, nb, N, cols);
        t2.reset(), cols.reset();
        d.addH(h, xs, size_t(N) * Co);
        xs.reset();
        d.sync();
        out.levelVoxels.push_back(N);
    }
    nb.reset(), cols.reset(), t2.reset();
    // F.layer_norm (no weights) -> output layer (7)
    const int C = m.output.in;
    t1.resize(size_t(N) * C);
    d.layerNormH(h, t1, FV{}, FV{}, N, C, 1e-5f);
    h.reset();
    HA o = arr<half_t>(size_t(N) * m.output.out);
    m.output.run(t1, o, N);
    t1.reset();
    const std::vector<half_t> oh = o.download(size_t(N) * m.output.out);
    o.reset();
    d.sync();
    out.resolution = res, out.coords = coords;
    out.raw.resize(oh.size());
    for (size_t i = 0; i < oh.size(); ++i) out.raw[i] = halfToFloat(oh[i]);
    out.vertex.resize(size_t(N) * 3), out.flags.assign(size_t(N), 0), out.split.resize(size_t(N));
    const int K = m.output.out;
    for (int i = 0; i < N; ++i) {
        const float* f = &out.raw[size_t(i) * K];
        for (int a = 0; a < 3; ++a) out.vertex[size_t(i) * 3 + a] = (1 + 2 * m.margin) / (1 + std::exp(-f[a])) - m.margin;
        for (int a = 0; a < 3; ++a)
            if (f[3 + a] > 0) out.flags[size_t(i)] |= uint8_t(1u << a);
        out.split[size_t(i)] = f[6] > 20 ? f[6] : std::log1p(std::exp(f[6]));
    }
    return out;
}

} // namespace forge::ai
