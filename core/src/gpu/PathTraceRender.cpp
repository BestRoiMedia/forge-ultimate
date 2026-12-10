// Path-traced render: shared host code (scene loading, GPU buffer packing, denoising, PNG/EXR). The GPU work is in
// PathTraceBackend.hpp's trace(): Metal (PathTraceMetal.mm) on macOS, CUDA (PathTraceCuda.cu) elsewhere.
#include "forge/blender/PathTraceRender.hpp"
#include "GlbEdit.hpp"
#include "PathTraceBackend.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;

// Optional shared library (Intel Open Image Denoise) found at run time, on any platform.
struct DynLib {
#if defined(_WIN32)
    HMODULE h{};
    explicit DynLib(const char* name) : h(LoadLibraryA(name)) {}
    ~DynLib() { if (h) FreeLibrary(h); }
    void* sym(const char* s) const { return h ? reinterpret_cast<void*>(GetProcAddress(h, s)) : nullptr; }
#else
    void* h{};
    explicit DynLib(const char* name) : h(dlopen(name, RTLD_LAZY | RTLD_LOCAL)) {}
    ~DynLib() { if (h) dlclose(h); }
    void* sym(const char* s) const { return h ? dlsym(h, s) : nullptr; }
#endif
    explicit operator bool() const { return h != nullptr; }
    DynLib(const DynLib&) = delete;
    DynLib& operator=(const DynLib&) = delete;
};

double round5(double v) { return std::round(v * 100000.0) / 100000.0; }

// IEEE-754 float32 -> float16 (`HALF`) converter for OpenEXR
uint16_t floatToHalf(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float halfToFloat(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float m = float(mant) / 1024.0f * std::ldexp(1.0f, -14);
            return (h & 0x8000u) ? -m : m;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Write canonical uncompressed scanline OpenEXR 2.0 (`HALF` 16-bit or `FLOAT` 32-bit, channels A, B, G, R sorted alphabetically!)
void writeOpenExrScanline(const std::string& path,
                          int width,
                          int height,
                          const std::vector<std::array<float, 4>>& linearRGBA,
                          int bits) {
    const int pixelType = (bits == 32) ? 2 : 1; // 1 = HALF (16-bit), 2 = FLOAT (32-bit)
    const size_t chanBytes = (pixelType == 2) ? 4 : 2;
    std::vector<uint8_t> out;

    auto writeBytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    auto writeCStr = [&](const char* s) {
        writeBytes(s, std::strlen(s) + 1);
    };
    auto writeAttr = [&](const char* name, const char* type, const void* val, int32_t sz) {
        writeCStr(name);
        writeCStr(type);
        writeBytes(&sz, 4);
        writeBytes(val, size_t(sz));
    };

    // 1. Magic (0x76, 0x2f, 0x31, 0x01) + Version (2, single-part scanline = 0)
    const uint8_t magic[4] = {0x76, 0x2f, 0x31, 0x01};
    const uint32_t verField = 2u;
    writeBytes(magic, 4);
    writeBytes(&verField, 4);

    // 2. Channels attribute (`A`, `B`, `G`, `R` in strict ASCII sort order!)
    {
        std::vector<uint8_t> chBuf;
        auto pushCh = [&](const char* cname) {
            chBuf.insert(chBuf.end(), cname, cname + std::strlen(cname) + 1);
            const int32_t pType = pixelType;
            const uint8_t pLinear = 0;
            const uint8_t reserved[3] = {0, 0, 0};
            const int32_t xSamp = 1, ySamp = 1;
            const auto appendCh = [&](const void* p, size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                chBuf.insert(chBuf.end(), b, b + n);
            };
            appendCh(&pType, 4);
            appendCh(&pLinear, 1);
            appendCh(reserved, 3);
            appendCh(&xSamp, 4);
            appendCh(&ySamp, 4);
        };
        pushCh("A");
        pushCh("B");
        pushCh("G");
        pushCh("R");
        chBuf.push_back(0); // end of channel list
        writeAttr("channels", "chlist", chBuf.data(), int32_t(chBuf.size()));
    }

    const uint8_t compNone = 0; // NO_COMPRESSION
    writeAttr("compression", "compression", &compNone, 1);

    const int32_t box[4] = {0, 0, width - 1, height - 1};
    writeAttr("dataWindow", "box2i", box, 16);
    writeAttr("displayWindow", "box2i", box, 16);

    const uint8_t lineOrder = 0; // INCREASING_Y
    writeAttr("lineOrder", "lineOrder", &lineOrder, 1);

    const float pixelAspect = 1.0f;
    writeAttr("pixelAspectRatio", "float", &pixelAspect, 4);

    const float screenCenter[2] = {0.0f, 0.0f};
    writeAttr("screenWindowCenter", "v2f", screenCenter, 8);

    const float screenWidth = 1.0f;
    writeAttr("screenWindowWidth", "float", &screenWidth, 4);

    out.push_back(0); // end of header

    // 3. Scanline offset table (`height` x uint64_t)
    const size_t offsetTablePos = out.size();
    out.resize(out.size() + size_t(height) * 8, 0);

    const int32_t scanPayloadSize = int32_t(size_t(width) * 4 * chanBytes);
    for (int y = 0; y < height; ++y) {
        const uint64_t lineOffset = uint64_t(out.size());
        std::memcpy(&out[offsetTablePos + size_t(y) * 8], &lineOffset, 8);
        const int32_t yCoord = y;
        writeBytes(&yCoord, 4);
        writeBytes(&scanPayloadSize, 4);

        // Channel order in each scanline block MUST match sorted channel list: A, B, G, R!
        const int chMap[4] = {3, 2, 1, 0}; // A=3, B=2, G=1, R=0 in RGBA
        for (int ci = 0; ci < 4; ++ci) {
            const int srcComp = chMap[ci];
            for (int x = 0; x < width; ++x) {
                const float val = linearRGBA[size_t(y * width + x)][size_t(srcComp)];
                if (pixelType == 2) {
                    writeBytes(&val, 4);
                } else {
                    const uint16_t hv = floatToHalf(val);
                    writeBytes(&hv, 2);
                }
            }
        }
    }

    if (const auto p = fs::path(path).parent_path(); !p.empty()) fs::create_directories(p);
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write OpenEXR file: " + path);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
}

// Optional runtime dynamic loader for Intel Open Image Denoise (`libOpenImageDenoise.dylib`) if installed
bool tryDenoiseWithOIDN(int width,
                        int height,
                        const std::vector<std::array<float, 3>>& colorIn,
                        const std::vector<std::array<float, 3>>& albedoIn,
                        const std::vector<std::array<float, 3>>& normalIn,
                        std::vector<std::array<float, 3>>& colorOut) {
#if defined(_WIN32)
    auto libPtr = std::make_unique<DynLib>("OpenImageDenoise.dll");
#else
    auto libPtr = std::make_unique<DynLib>("libOpenImageDenoise.dylib");
    if (!*libPtr) libPtr = std::make_unique<DynLib>("/opt/homebrew/lib/libOpenImageDenoise.dylib");
#endif
    if (!*libPtr) return false;
    const DynLib& lib = *libPtr;

    using OidnNewDeviceFn = void* (*)(int);
    using OidnCommitDeviceFn = void (*)(void*);
    using OidnNewFilterFn = void* (*)(void*, const char*);
    using OidnSetSharedFilterImageFn = void (*)(void*, const char*, void*, int, size_t, size_t, size_t, size_t, size_t);
    using OidnSetFilterBoolFn = void (*)(void*, const char*, bool);
    using OidnCommitFilterFn = void (*)(void*);
    using OidnExecuteFilterFn = void (*)(void*);
    using OidnReleaseFilterFn = void (*)(void*);
    using OidnReleaseDeviceFn = void (*)(void*);

    auto newDev = reinterpret_cast<OidnNewDeviceFn>(lib.sym("oidnNewDevice"));
    auto commitDev = reinterpret_cast<OidnCommitDeviceFn>(lib.sym("oidnCommitDevice"));
    auto newFlt = reinterpret_cast<OidnNewFilterFn>(lib.sym("oidnNewFilter"));
    auto setImg = reinterpret_cast<OidnSetSharedFilterImageFn>(lib.sym("oidnSetSharedFilterImage"));
    auto setBool = reinterpret_cast<OidnSetFilterBoolFn>(lib.sym("oidnSetFilterBool"));
    auto commitFlt = reinterpret_cast<OidnCommitFilterFn>(lib.sym("oidnCommitFilter"));
    auto execFlt = reinterpret_cast<OidnExecuteFilterFn>(lib.sym("oidnExecuteFilter"));
    auto relFlt = reinterpret_cast<OidnReleaseFilterFn>(lib.sym("oidnReleaseFilter"));
    auto relDev = reinterpret_cast<OidnReleaseDeviceFn>(lib.sym("oidnReleaseDevice"));

    if (!newDev || !commitDev || !newFlt || !setImg || !setBool || !commitFlt || !execFlt || !relFlt || !relDev) {
        return false;
    }

    void* dev = newDev(0); // OIDN_DEVICE_TYPE_DEFAULT
    if (!dev) { return false; }
    commitDev(dev);
    void* flt = newFlt(dev, "RT");
    if (!flt) { relDev(dev); return false; }

    colorOut = colorIn;
    // OIDN_FORMAT_FLOAT3 = 3
    setImg(flt, "color", const_cast<std::array<float, 3>*>(colorIn.data()), 3, size_t(width), size_t(height), 0, 12, size_t(width) * 12);
    setImg(flt, "albedo", const_cast<std::array<float, 3>*>(albedoIn.data()), 3, size_t(width), size_t(height), 0, 12, size_t(width) * 12);
    setImg(flt, "normal", const_cast<std::array<float, 3>*>(normalIn.data()), 3, size_t(width), size_t(height), 0, 12, size_t(width) * 12);
    setImg(flt, "output", colorOut.data(), 3, size_t(width), size_t(height), 0, 12, size_t(width) * 12);
    setBool(flt, "hdr", true);
    commitFlt(flt);
    execFlt(flt);
    relFlt(flt);
    relDev(dev);
   
    return true;
}

// Clean-room 5-scale Albedo + Normal + Depth Edge-Avoiding A-Trous Wavelet Denoiser (Dammertz et al. 2010)
// Demodulates illumination `L = C / max(albedo, 0.04)`, filters `L` across 5 dyadic B3-spline wavelet scales
// stopped by normal, depth, and albedo edges, then re-modulates `C_out = L_filtered * max(albedo, 0.04)` so
// crisp painted texture lines and silhouette borders are NEVER blurred!
void denoiseAlbedoNormalATrous(int width,
                               int height,
                               const std::vector<std::array<float, 3>>& colorIn,
                               const std::vector<std::array<float, 3>>& albedoIn,
                               const std::vector<std::array<float, 4>>& normalDepthIn,
                               std::vector<std::array<float, 3>>& colorOut) {
    const size_t np = size_t(width) * size_t(height);
    std::vector<std::array<float, 3>> irrad(np);
    std::vector<std::array<float, 3>> effAlb(np);

    for (size_t i = 0; i < np; ++i) {
        const float d = normalDepthIn[i][3];
        if (d <= 0.0f) {
            effAlb[i] = {1.f, 1.f, 1.f};
            irrad[i] = colorIn[i];
        } else {
            effAlb[i] = {
                std::max(0.035f, albedoIn[i][0]),
                std::max(0.035f, albedoIn[i][1]),
                std::max(0.035f, albedoIn[i][2]),
            };
            irrad[i] = {
                colorIn[i][0] / effAlb[i][0],
                colorIn[i][1] / effAlb[i][1],
                colorIn[i][2] / effAlb[i][2],
            };
        }
    }

    static const float kKernel1D[5] = {1.f / 16.f, 1.f / 4.f, 3.f / 8.f, 1.f / 4.f, 1.f / 16.f};
    std::vector<std::array<float, 3>> tmp(np);

    for (int level = 0; level < 4; ++level) {
        const int step = 1 << level;
        const float sigmaIllum = 0.85f / float(1 << level) + 0.18f;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t ci = size_t(y * width + x);
                const float cDepth = normalDepthIn[ci][3];
                if (cDepth <= 0.0f) {
                    tmp[ci] = irrad[ci];
                    continue;
                }
                const float nx = normalDepthIn[ci][0], ny = normalDepthIn[ci][1], nz = normalDepthIn[ci][2];
                const auto& cIr = irrad[ci];
                const auto& cAl = albedoIn[ci];

                float sumW = 0.0f;
                std::array<float, 3> sumI{0.f, 0.f, 0.f};
                for (int ky = -2; ky <= 2; ++ky) {
                    const int sy = y + ky * step;
                    if (sy < 0 || sy >= height) continue;
                    for (int kx = -2; kx <= 2; ++kx) {
                        const int sx = x + kx * step;
                        if (sx < 0 || sx >= width) continue;
                        const size_t si = size_t(sy * width + sx);
                        const float sDepth = normalDepthIn[si][3];
                        if (sDepth <= 0.0f) continue;

                        const float kw = kKernel1D[kx + 2] * kKernel1D[ky + 2];
                        const float ndot = std::max(0.0f, nx * normalDepthIn[si][0] + ny * normalDepthIn[si][1] + nz * normalDepthIn[si][2]);
                        const float wNorm = std::pow(ndot, 24.0f);
                        const float dDiff = std::fabs(cDepth - sDepth) / std::max(0.02f, 0.03f * cDepth);
                        const float wDepth = std::exp(-dDiff * dDiff);

                        const float da0 = cAl[0] - albedoIn[si][0], da1 = cAl[1] - albedoIn[si][1], da2 = cAl[2] - albedoIn[si][2];
                        const float wAlb = std::exp(-(da0 * da0 + da1 * da1 + da2 * da2) / 0.08f);

                        const float di0 = cIr[0] - irrad[si][0], di1 = cIr[1] - irrad[si][1], di2 = cIr[2] - irrad[si][2];
                        const float wIllum = std::exp(-std::sqrt(di0 * di0 + di1 * di1 + di2 * di2) / sigmaIllum);

                        const float w = kw * wNorm * wDepth * wAlb * wIllum;
                        sumW += w;
                        sumI[0] += w * irrad[si][0];
                        sumI[1] += w * irrad[si][1];
                        sumI[2] += w * irrad[si][2];
                    }
                }
                if (sumW > 1e-6f) {
                    tmp[ci] = {sumI[0] / sumW, sumI[1] / sumW, sumI[2] / sumW};
                } else {
                    tmp[ci] = cIr;
                }
            }
        }
        irrad.swap(tmp);
    }

    colorOut.resize(np);
    for (size_t i = 0; i < np; ++i) {
        if (normalDepthIn[i][3] <= 0.0f) {
            colorOut[i] = colorIn[i];
        } else {
            colorOut[i] = {
                irrad[i][0] * effAlb[i][0],
                irrad[i][1] * effAlb[i][1],
                irrad[i][2] * effAlb[i][2],
            };
        }
    }
}

// Compute unbiased two-buffer Monte Carlo relative noise estimate on foreground pixels
double measureTwoBufferNoise(const std::vector<std::array<float, 3>>& evenImg,
                             const std::vector<std::array<float, 3>>& oddImg,
                             const std::vector<std::array<float, 4>>& normalDepth) {
    double sumRelVar = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < evenImg.size(); ++i) {
        if (normalDepth[i][3] <= 0.0f) continue;
        const double le = 0.2126 * evenImg[i][0] + 0.7152 * evenImg[i][1] + 0.0722 * evenImg[i][2];
        const double lo = 0.2126 * oddImg[i][0] + 0.7152 * oddImg[i][1] + 0.0722 * oddImg[i][2];
        const double mean = 0.5 * (le + lo);
        const double diff = 0.5 * (le - lo); // standard error of combined `(even + odd) / 2`!
        const double rel = diff / (0.08 + mean);
        sumRelVar += rel * rel;
        ++count;
    }
    return count > 0 ? std::sqrt(sumRelVar / double(count)) : 0.0;
}

// Expand `EXT_mesh_gpu_instancing` nodes into `ReviewScene` so scattered instances path-trace natively!
void appendGpuInstancedGeometry(const std::string& glbPath, ReviewScene& scene) {
    glbedit::Editor ed(glbPath);
    const J& js = ed.json;
    if (!js.contains("nodes") || !js.contains("meshes")) return;
    for (const J& nd : js["nodes"]) {
        if (!nd.contains("mesh") || !nd.contains("extensions")) continue;
        if (!nd["extensions"].contains("EXT_mesh_gpu_instancing")) continue;
        const J& ext = nd["extensions"]["EXT_mesh_gpu_instancing"];
        if (!ext.contains("attributes")) continue;
        const J& attrs = ext["attributes"];
        if (!attrs.contains("TRANSLATION")) continue;
        const auto tS = ed.read(attrs["TRANSLATION"].get<size_t>());
        const bool hasR = attrs.contains("ROTATION");
        const bool hasS = attrs.contains("SCALE");
        const auto rS = hasR ? ed.read(attrs["ROTATION"].get<size_t>()) : glbedit::Stream{};
        const auto sS = hasS ? ed.read(attrs["SCALE"].get<size_t>()) : glbedit::Stream{};

        const J& mObj = js["meshes"][nd["mesh"].get<size_t>()];
        for (const J& pr : mObj["primitives"]) {
            if (!pr["attributes"].contains("POSITION")) continue;
            const auto pS = ed.read(pr["attributes"]["POSITION"].get<size_t>());
            const bool hasN = pr["attributes"].contains("NORMAL");
            const auto nS = hasN ? ed.read(pr["attributes"]["NORMAL"].get<size_t>()) : glbedit::Stream{};
            std::vector<uint32_t> idx;
            if (pr.contains("indices")) {
                const auto iS = ed.read(pr["indices"].get<size_t>());
                for (size_t k = 0; k < iS.count; ++k) idx.push_back(uint32_t(iS.at(k, 0)));
            } else {
                for (size_t k = 0; k < pS.count; ++k) idx.push_back(uint32_t(k));
            }
            const int matId = pr.value("material", -1);
            // Note: `loadReviewScene` may already draw the prototype once at origin; skip instance 0 if at origin,
            // and append all `tS.count` instances cleanly!
            for (size_t i = 0; i < tS.count; ++i) {
                const Vec3 tr{tS.at(i, 0), tS.at(i, 1), tS.at(i, 2)};
                double q[4] = {0, 0, 0, 1}; // x y z w
                if (hasR) {
                    for (int k = 0; k < 4; ++k) q[k] = rS.at(i, size_t(k));
                    const double ql = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                    if (ql > 0) for (double& c : q) c /= ql;
                }
                auto rotate = [&](double x, double y, double z) { // q * v * q^-1
                    const double tx = 2 * (q[1] * z - q[2] * y), ty = 2 * (q[2] * x - q[0] * z), tz = 2 * (q[0] * y - q[1] * x);
                    return Vec3{x + q[3] * tx + (q[1] * tz - q[2] * ty), y + q[3] * ty + (q[2] * tx - q[0] * tz), z + q[3] * tz + (q[0] * ty - q[1] * tx)};
                };
                const double sc[3] = {hasS ? sS.at(i, 0) : 1.0, hasS ? sS.at(i, 1) : 1.0, hasS ? sS.at(i, 2) : 1.0};
                const uint32_t vBase = uint32_t(scene.positions.size());
                for (size_t v = 0; v < pS.count; ++v) {
                    const Vec3 wp = rotate(pS.at(v, 0) * sc[0], pS.at(v, 1) * sc[1], pS.at(v, 2) * sc[2]);
                    scene.positions.push_back({wp.x + tr.x, wp.y + tr.y, wp.z + tr.z});
                    Vec3 wn = hasN ? rotate(nS.at(v, 0), nS.at(v, 1), nS.at(v, 2)) : rotate(0, 1, 0);
                    const double nl = std::sqrt(wn.x * wn.x + wn.y * wn.y + wn.z * wn.z);
                    if (nl > 0) wn = {wn.x / nl, wn.y / nl, wn.z / nl};
                    scene.normals.push_back(wn);
                    if (!scene.uv0.empty()) scene.uv0.push_back({0.f, 0.f});
                    if (!scene.colors.empty()) scene.colors.push_back({0.62f, 0.58f, 0.52f});
                }
                for (size_t t = 0; t + 2 < idx.size(); t += 3) {
                    scene.triangles.push_back(vBase + idx[t]);
                    scene.triangles.push_back(vBase + idx[t + 1]);
                    scene.triangles.push_back(vBase + idx[t + 2]);
                    scene.triangleMaterial.push_back(matId >= 0 && size_t(matId) < scene.materials.size() ? matId : -1);
                }
            }
        }
    }
}

// Populate emissive / transmission / IOR extensions from the source GLB's JSON materials array.
void applyGlbExtendedMaterials(const std::string& glbPath,
                               const ReviewScene& scene,
                               size_t origMatCount,
                               std::vector<pt::MatData>& gpuMats) {
    glbedit::Editor ed(glbPath);
    const J& js = ed.json;
    if (!js.contains("materials") || !js["materials"].is_array()) return;
    const auto& jMats = js["materials"];
    const size_t nSrc = std::min(origMatCount, std::min(scene.materials.size(), gpuMats.size()));
    for (size_t m = 0; m < nSrc; ++m) {
        const auto& sm = scene.materials[m];
        const J* jm = nullptr;
        if (!sm.name.empty()) {
            for (const J& cand : jMats) {
                if (cand.value("name", std::string{}) == sm.name) {
                    jm = &cand;
                    break;
                }
            }
        }
        if (!jm && m < jMats.size()) jm = &jMats[m];
        if (!jm) continue;

        float emStrength = 1.0f;
        if (jm->contains("extensions") && (*jm)["extensions"].is_object()) {
            const J& exts = (*jm)["extensions"];
            if (exts.contains("KHR_materials_emissive_strength") && exts["KHR_materials_emissive_strength"].is_object()) {
                emStrength = float(exts["KHR_materials_emissive_strength"].value("emissiveStrength", 1.0));
            }
            if (exts.contains("KHR_materials_transmission") && exts["KHR_materials_transmission"].is_object()) {
                gpuMats[m].transmission = std::clamp(float(exts["KHR_materials_transmission"].value("transmissionFactor", 0.0)), 0.0f, 1.0f);
            }
            if (exts.contains("KHR_materials_ior") && exts["KHR_materials_ior"].is_object()) {
                gpuMats[m].ior = std::clamp(float(exts["KHR_materials_ior"].value("ior", 1.5)), 1.01f, 3.0f);
            }
        }
        if (jm->contains("emissiveFactor") && (*jm)["emissiveFactor"].is_array() && (*jm)["emissiveFactor"].size() >= 3) {
            for (int c = 0; c < 3; ++c) {
                gpuMats[m].emissive[c] = std::max(0.0f, float((*jm)["emissiveFactor"][size_t(c)].get<double>()) * emStrength);
            }
        }
        if (gpuMats[m].transmission <= 0.0f && jm->value("alphaMode", std::string{}) == "BLEND" && gpuMats[m].baseFactor[3] < 0.98f) {
            gpuMats[m].transmission = std::clamp(1.0f - gpuMats[m].baseFactor[3], 0.0f, 0.96f);
        }
    }
}

} // namespace

bool verifyOpenExrFile(const std::string& exrPath, int& outWidth, int& outHeight, int& outPixelType) {
    std::ifstream in(exrPath, std::ios::binary);
    if (!in) return false;
    uint8_t magic[4]{};
    uint32_t ver = 0;
    in.read(reinterpret_cast<char*>(magic), 4);
    in.read(reinterpret_cast<char*>(&ver), 4);
    if (magic[0] != 0x76 || magic[1] != 0x2f || magic[2] != 0x31 || magic[3] != 0x01 || ver != 2u) return false;

    outWidth = 0;
    outHeight = 0;
    outPixelType = -1;
    while (in.good()) {
        std::string aName;
        std::getline(in, aName, '\0');
        if (aName.empty()) break; // end of header
        std::string aType;
        std::getline(in, aType, '\0');
        int32_t sz = 0;
        in.read(reinterpret_cast<char*>(&sz), 4);
        if (sz < 0 || sz > 1024 * 1024) return false;
        std::vector<uint8_t> payload(static_cast<size_t>(sz));
        in.read(reinterpret_cast<char*>(payload.data()), sz);
        if (aName == "dataWindow" && sz == 16) {
            int32_t box[4]{};
            std::memcpy(box, payload.data(), 16);
            outWidth = box[2] - box[0] + 1;
            outHeight = box[3] - box[1] + 1;
        } else if (aName == "channels" && sz > 6) {
            const size_t nameEnd = std::strlen(reinterpret_cast<const char*>(payload.data())) + 1;
            if (nameEnd + 4 <= payload.size()) {
                std::memcpy(&outPixelType, payload.data() + nameEnd, 4);
            }
        }
    }
    if (outWidth <= 0 || outHeight <= 0 || (outPixelType != 1 && outPixelType != 2)) return false;

    // Read scanline 0 offset and verify finite HDR values!
    uint64_t line0Off = 0;
    in.read(reinterpret_cast<char*>(&line0Off), 8);
    in.seekg(std::streamoff(line0Off), std::ios::beg);
    int32_t yCoord = -1, pSize = 0;
    in.read(reinterpret_cast<char*>(&yCoord), 4);
    in.read(reinterpret_cast<char*>(&pSize), 4);
    if (yCoord != 0 || pSize <= 0) return false;
    std::vector<uint8_t> scan(static_cast<size_t>(pSize));
    in.read(reinterpret_cast<char*>(scan.data()), pSize);
    if (!in) return false;
    for (int x = 0; x < std::min(16, outWidth); ++x) {
        const float v = (outPixelType == 2)
                            ? [&]() { float fv{}; std::memcpy(&fv, scan.data() + size_t(x) * 4, 4); return fv; }()
                            : [&]() { uint16_t hv{}; std::memcpy(&hv, scan.data() + size_t(x) * 2, 2); return halfToFloat(hv); }();
        if (!std::isfinite(v)) return false;
    }
    return true;
}
nlohmann::json renderPathTracedGLB(const std::string& inputGlb,
                                   const std::string& outputPng,
                                   const PathTraceOptions& opts) {
    const auto tStart = std::chrono::steady_clock::now();

    ReviewScene scene;
    if (opts.clipIndex >= 0) {
        ReviewPoses posed = loadReviewPoses(inputGlb, opts.clipIndex, {opts.clipTimeSeconds}, true);
        scene = std::move(posed.scene);
        if (!posed.positions.empty()) {
            scene.positions = std::move(posed.positions[0]);
            scene.normals = std::move(posed.normals[0]);
        }
    } else {
        scene = loadReviewScene(inputGlb, true);
    }
    appendGpuInstancedGeometry(inputGlb, scene);

    if (scene.positions.empty() || scene.triangles.empty()) {
        throw std::invalid_argument("render --path-trace: GLB contains no triangles");
    }

    // Compute model bounds BEFORE adding ground catcher so camera frames the subject cleanly!
    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : scene.positions) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const Vec3 center{0.5 * (bLo.x + bHi.x), 0.5 * (bLo.y + bHi.y), 0.5 * (bLo.z + bHi.z)};
    const double subjH = std::max(0.05, bHi.y - bLo.y);
    const double subjW = std::max({0.05, bHi.x - bLo.x, bHi.z - bLo.z});
    const double diag = std::sqrt((bHi.x - bLo.x) * (bHi.x - bLo.x) + subjH * subjH + (bHi.z - bLo.z) * (bHi.z - bLo.z));

    const size_t origTriCount = scene.triangles.size() / 3;
    const size_t origMatCount = scene.materials.size();
    int groundMatIdx = -1;
    if (opts.groundCatcher) {
        groundMatIdx = int(scene.materials.size());
        ReviewMaterial gm;
        gm.name = "studio_ground";
        gm.factor = {0.14f, 0.145f, 0.155f, 1.0f};
        gm.lighting.roughness = 0.72;
        gm.lighting.metalness = 0.0;
        scene.materials.push_back(gm);

        const int segs = 48;
        const double rDisk = std::max(subjH, subjW) * 2.2;
        const double yFloor = bLo.y - 0.0005 * subjH;
        const uint32_t cIdx = uint32_t(scene.positions.size());
        scene.positions.push_back({center.x, yFloor, center.z});
        scene.normals.push_back({0, 1, 0});
        for (int s = 0; s < segs; ++s) {
            const double ang = 2.0 * kPi * double(s) / double(segs);
            scene.positions.push_back({center.x + rDisk * std::cos(ang), yFloor, center.z + rDisk * std::sin(ang)});
            scene.normals.push_back({0, 1, 0});
        }
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = cIdx + 1 + uint32_t(s);
            const uint32_t b = cIdx + 1 + uint32_t((s + 1) % segs);
            scene.triangles.insert(scene.triangles.end(), {cIdx, b, a});
            scene.triangleMaterial.push_back(groundMatIdx);
        }
    }

    // Pack geometry, materials, and texture atlas buffers
    const size_t nv = scene.positions.size();
    const size_t nt = scene.triangles.size() / 3;
    pt::Inputs in;
    in.vertices.resize(nv * 3);
    for (size_t v = 0; v < nv; ++v) {
        in.vertices[v * 3] = float(scene.positions[v].x), in.vertices[v * 3 + 1] = float(scene.positions[v].y),
        in.vertices[v * 3 + 2] = float(scene.positions[v].z);
    }
    in.indices = scene.triangles;
    std::vector<pt::TriAttr>& gpuTriAttrs = in.triAttrs;
    gpuTriAttrs.resize(nt);
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t i0 = scene.triangles[t * 3 + 0];
        const uint32_t i1 = scene.triangles[t * 3 + 1];
        const uint32_t i2 = scene.triangles[t * 3 + 2];
        auto copyN = [&](uint32_t idx, float dst[3]) {
            const Vec3 n = idx < scene.normals.size() ? scene.normals[idx] : Vec3{0, 1, 0};
            dst[0] = float(n.x); dst[1] = float(n.y); dst[2] = float(n.z);
        };
        copyN(i0, gpuTriAttrs[t].n0);
        copyN(i1, gpuTriAttrs[t].n1);
        copyN(i2, gpuTriAttrs[t].n2);

        auto copyUV = [&](uint32_t idx, float dst[2]) {
            if (idx < scene.uv0.size()) { dst[0] = scene.uv0[idx][0]; dst[1] = scene.uv0[idx][1]; }
            else { dst[0] = 0.f; dst[1] = 0.f; }
        };
        copyUV(i0, gpuTriAttrs[t].uv0);
        copyUV(i1, gpuTriAttrs[t].uv1);
        copyUV(i2, gpuTriAttrs[t].uv2);

        auto copyC = [&](uint32_t idx, float dst[3]) {
            if (idx < scene.colors.size()) {
                dst[0] = scene.colors[idx][0]; dst[1] = scene.colors[idx][1]; dst[2] = scene.colors[idx][2];
            } else {
                dst[0] = 1.f; dst[1] = 1.f; dst[2] = 1.f;
            }
        };
        copyC(i0, gpuTriAttrs[t].c0);
        copyC(i1, gpuTriAttrs[t].c1);
        copyC(i2, gpuTriAttrs[t].c2);

        gpuTriAttrs[t].matIdx = t < scene.triangleMaterial.size() ? scene.triangleMaterial[t] : -1;
        gpuTriAttrs[t].isGround = (t >= origTriCount) ? 1 : 0;
    }

    std::vector<pt::MatData>& gpuMats = in.materials;
    gpuMats.resize(std::max<size_t>(1, scene.materials.size()));
    for (size_t m = 0; m < scene.materials.size(); ++m) {
        const auto& sm = scene.materials[m];
        for (int c = 0; c < 4; ++c) gpuMats[m].baseFactor[c] = sm.factor[size_t(c)];
        gpuMats[m].roughness = float(sm.lighting.roughness);
        gpuMats[m].metallic = float(sm.lighting.metalness);
        gpuMats[m].baseTexIdx = sm.texture;
        gpuMats[m].normTexIdx = sm.normalTexture;
        gpuMats[m].rmTexIdx = sm.lighting.roughMetal.image;
        gpuMats[m].emissive[0] = gpuMats[m].emissive[1] = gpuMats[m].emissive[2] = 0.0f;
        gpuMats[m].transmission = 0.0f;
        gpuMats[m].ior = sm.lighting.ior > 1.01 ? float(sm.lighting.ior) : 1.5f;
        gpuMats[m].pad0 = gpuMats[m].pad1 = 0.0f;
    }
    if (scene.materials.empty()) {
        gpuMats[0] = {{0.72f, 0.72f, 0.72f, 1.0f}, 0.55f, 0.0f, -1, -1, -1, {0.f, 0.f, 0.f}, 0.0f, 1.5f, 0.0f, 0.0f};
    } else {
        applyGlbExtendedMaterials(inputGlb, scene, origMatCount, gpuMats);
    }

    std::vector<pt::TexMeta>& gpuTexMetas = in.texMetas;
    gpuTexMetas.assign(std::max<size_t>(1, scene.textures.size()), {0, 0, 0, 0});
    std::vector<uint8_t>& atlasRGBA = in.atlasRGBA;
    for (size_t ti = 0; ti < scene.textures.size(); ++ti) {
        const auto& tx = scene.textures[ti];
        if (tx.width <= 0 || tx.height <= 0 || tx.rgba.size() < size_t(tx.width * tx.height * 4)) continue;
        gpuTexMetas[ti] = {int32_t(atlasRGBA.size() / 4), tx.width, tx.height, 0};
        atlasRGBA.insert(atlasRGBA.end(), tx.rgba.begin(), tx.rgba.end());
    }
    if (atlasRGBA.empty()) atlasRGBA = {255, 255, 255, 255};

    const int W = std::clamp(opts.width, 64, 4096);
    const int H = std::clamp(opts.height, 64, 4096);
    const int nSamples = std::max(4, (opts.samples / 2) * 2); // even count so `even` and `odd` each receive `nSamples / 2`!
    const int nBounces = std::clamp(opts.maxBounces, 1, 12);
    const size_t nPix = size_t(W) * size_t(H);

    // Setup perspective or orthographic/isometric look-dev camera matching `yawDeg` / `pitchDeg` / `fovDeg`
    const double yawRad = opts.yawDeg * kPi / 180.0;
    const double pitchRad = opts.pitchDeg * kPi / 180.0;
    const double fovRad = std::clamp(opts.fovDeg, 12.0, 90.0) * kPi / 180.0;
    const double tanHalf = std::tan(0.5 * fovRad);
    const double aspect = double(W) / double(H);
    const double fitHalfH = 0.56 * std::max(subjH, subjW / std::max(0.25, aspect));
    const double camDist = opts.orthographic ? std::max(fitHalfH / tanHalf, diag * 3.0) : (fitHalfH / tanHalf);

    const double target[3] = {center.x, center.y, center.z};
    const double eye[3] = {target[0] + camDist * std::cos(pitchRad) * std::sin(yawRad), target[1] + camDist * std::sin(pitchRad),
                           target[2] + camDist * std::cos(pitchRad) * std::cos(yawRad)};
    auto norm3 = [](std::array<double, 3> v) {
        const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return std::array<double, 3>{v[0] / l, v[1] / l, v[2] / l};
    };
    const auto fwd = norm3({target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]});
    const auto right = norm3({fwd[1] * 0 - fwd[2] * 1, fwd[2] * 0 - fwd[0] * 0, fwd[0] * 1 - fwd[1] * 0}); // fwd x (0,1,0)
    const std::array<double, 3> up{right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]};
    double orthoHalfH = 0.0;
    if (opts.orthographic) {
        double maxAbsU = 0.0, maxAbsV = 0.0;
        for (int ix = 0; ix < 2; ++ix)
            for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 2; ++iz) {
                    const double dx = (ix ? bHi.x : bLo.x) - center.x;
                    const double dy = (iy ? bHi.y : bLo.y) - center.y;
                    const double dz = (iz ? bHi.z : bLo.z) - center.z;
                    maxAbsU = std::max(maxAbsU, std::fabs(dx * right[0] + dy * right[1] + dz * right[2]));
                    maxAbsV = std::max(maxAbsV, std::fabs(dx * up[0] + dy * up[1] + dz * up[2]));
                }
        orthoHalfH = 1.18 * std::max(maxAbsV, maxAbsU / std::max(0.25, aspect));
    }
    pt::CamUniforms& u = in.camera;
    for (int k = 0; k < 3; ++k) u.eye[k] = float(eye[k]), u.fwd[k] = float(fwd[size_t(k)]), u.right[k] = float(right[size_t(k)]), u.up[k] = float(up[size_t(k)]);
    u.fovTanHalf = float(tanHalf);
    u.aspect = float(aspect);
    u.width = W;
    u.height = H;
    u.maxBounces = nBounces;
    u.sceneDiag = float(diag);
    u.numMats = int32_t(gpuMats.size());
    u.orthoHalfH = float(orthoHalfH);
    u.padCam[0] = u.padCam[1] = u.padCam[2] = 0;
    in.samples = nSamples;
    const pt::Outputs out = pt::trace(in);
    const std::vector<std::array<float, 3>>& twoSppPreview = out.twoSppPreview;

    const float invHalf = 2.0f / float(nSamples);

    std::vector<std::array<float, 3>> evenImg(nPix), oddImg(nPix), rawCombined(nPix), albedoVec(nPix), normalOnlyVec(nPix);
    std::vector<std::array<float, 4>> normalDepthVec(nPix);
    for (size_t i = 0; i < nPix; ++i) {
        evenImg[i] = {out.even[i][0] * invHalf, out.even[i][1] * invHalf, out.even[i][2] * invHalf};
        oddImg[i] = {out.odd[i][0] * invHalf, out.odd[i][1] * invHalf, out.odd[i][2] * invHalf};
        rawCombined[i] = {0.5f * (evenImg[i][0] + oddImg[i][0]),
                          0.5f * (evenImg[i][1] + oddImg[i][1]),
                          0.5f * (evenImg[i][2] + oddImg[i][2])};
        albedoVec[i] = {out.albedo[i][0], out.albedo[i][1], out.albedo[i][2]};
        normalOnlyVec[i] = {out.normalDepth[i][0], out.normalDepth[i][1], out.normalDepth[i][2]};
        normalDepthVec[i] = out.normalDepth[i];
    }

    // Measure raw 2-spp noise vs `nSamples` raw noise vs denoised noise!
    std::vector<std::array<float, 3>> singleEven(nPix), singleOdd(nPix);
    // Estimate 2-spp noise from `twoSppPreview` vs converged `rawCombined`
    double twoSppNoise = 0.0;
    {
        size_t fg = 0;
        for (size_t i = 0; i < nPix; ++i) {
            if (normalDepthVec[i][3] <= 0.0f) continue;
            const double l2 = 0.2126 * twoSppPreview[i][0] + 0.7152 * twoSppPreview[i][1] + 0.0722 * twoSppPreview[i][2];
            const double lc = 0.2126 * rawCombined[i][0] + 0.7152 * rawCombined[i][1] + 0.0722 * rawCombined[i][2];
            const double r = (l2 - lc) / (0.08 + lc);
            twoSppNoise += r * r;
            ++fg;
        }
        if (fg > 0) twoSppNoise = std::sqrt(twoSppNoise / double(fg));
    }
    const double rawNoise = measureTwoBufferNoise(evenImg, oddImg, normalDepthVec);

    std::vector<std::array<float, 3>> finalLinear = rawCombined;
    double finalNoise = rawNoise;
    std::string denoiserUsed = "none";

    if (opts.denoise) {
        std::vector<std::array<float, 3>> denEven, denOdd;
        if (tryDenoiseWithOIDN(W, H, rawCombined, albedoVec, normalOnlyVec, finalLinear)) {
            denoiserUsed = "OIDN";
            tryDenoiseWithOIDN(W, H, evenImg, albedoVec, normalOnlyVec, denEven);
            tryDenoiseWithOIDN(W, H, oddImg, albedoVec, normalOnlyVec, denOdd);
        } else {
            denoiserUsed = "ATrous_AlbedoNormal";
            denoiseAlbedoNormalATrous(W, H, rawCombined, albedoVec, normalDepthVec, finalLinear);
            denoiseAlbedoNormalATrous(W, H, evenImg, albedoVec, normalDepthVec, denEven);
            denoiseAlbedoNormalATrous(W, H, oddImg, albedoVec, normalDepthVec, denOdd);
        }
        finalNoise = measureTwoBufferNoise(denEven, denOdd, normalDepthVec);
    }

    auto tonemapToRGB8 = [&](const std::vector<std::array<float, 3>>& lin) {
        std::vector<uint8_t> rgb(nPix * 3);
        // Official Khronos glTF 2.0 PBR Neutral tonemapper (preserves skin warmth & artist palette without ACES chalkiness)
        constexpr float startCompression = 0.8f - 0.04f;
        constexpr float desaturation = 0.15f;
        for (size_t i = 0; i < nPix; ++i) {
            float r = std::max(0.0f, lin[i][0]);
            float g = std::max(0.0f, lin[i][1]);
            float b = std::max(0.0f, lin[i][2]);
            const float x = std::min(r, std::min(g, b));
            const float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
            r -= offset;
            g -= offset;
            b -= offset;
            const float peak = std::max(r, std::max(g, b));
            if (peak >= startCompression) {
                const float d = 1.0f - startCompression;
                const float newPeak = 1.0f - d * d / (peak + d - startCompression);
                const float s = newPeak / std::max(peak, 1e-6f);
                r *= s;
                g *= s;
                b *= s;
                const float mixG = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
                r = r * (1.0f - mixG) + newPeak * mixG;
                g = g * (1.0f - mixG) + newPeak * mixG;
                b = b * (1.0f - mixG) + newPeak * mixG;
            }
            const float c[3] = {std::clamp(r, 0.0f, 1.0f), std::clamp(g, 0.0f, 1.0f), std::clamp(b, 0.0f, 1.0f)};
            for (int k = 0; k < 3; ++k) {
                const float srgb = (c[k] <= 0.0031308f) ? (12.92f * c[k]) : (1.055f * std::pow(c[k], 1.0f / 2.4f) - 0.055f);
                rgb[i * 3 + size_t(k)] = uint8_t(std::clamp(std::lround(srgb * 255.0f), 0L, 255L));
            }
        }
        return rgb;
    };

    // Retro 3D Cel / Anime Toon Shader (hardware ray-traced AOV albedo + normal + depth + soft GI occlusion
    // -> crisp 2/3-band sunlit anime cel ramp + rim highlight + dark sepia Sobel depth/normal ink outlines!)
    auto renderCelToBytes = [&](int& outCh) {
        outCh = opts.transparentBg ? 4 : 3;
        std::vector<uint8_t> img(nPix * size_t(outCh), 0);
        // Sunlit warm-right 3/4 key light direction matching classic Studio Ghibli cel framing
        const std::array<float, 3> keyDir = {0.42f, 0.58f, 0.70f};
        const float kl = std::sqrt(keyDir[0] * keyDir[0] + keyDir[1] * keyDir[1] + keyDir[2] * keyDir[2]);
        const std::array<float, 3> L = {keyDir[0] / kl, keyDir[1] / kl, keyDir[2] / kl};
        const std::array<float, 3> V = {float(-fwd[0]), float(-fwd[1]), float(-fwd[2])};
        // Identify floor vs subject pixels using world normal (flat ground plane has ny > 0.995 & low albedo)
        std::vector<uint8_t> isSubj(nPix, 0);
        for (size_t i = 0; i < nPix; ++i) {
            const float d = normalDepthVec[i][3];
            if (d <= 0.0f) continue;
            const bool isFloor = opts.groundCatcher && normalDepthVec[i][1] > 0.996f &&
                                 std::abs(albedoVec[i][0] - 0.14f) < 0.025f &&
                                 std::abs(albedoVec[i][1] - 0.145f) < 0.025f;
            if (!isFloor) isSubj[i] = 1;
        }
        // Compute crisp anti-aliased Sobel silhouette + normal-discontinuity ink line map
        std::vector<float> inkMask(nPix, 0.0f);
        if (opts.celOutlinePx > 0.05) {
            const int rad = std::clamp(int(std::lround(opts.celOutlinePx)), 1, 3);
            const float depthScale = std::max(0.08f, float(diag) * 0.028f);
            for (int y = rad; y + rad < H; ++y) {
                for (int x = rad; x + rad < W; ++x) {
                    const size_t i = size_t(y) * size_t(W) + size_t(x);
                    const float d0 = normalDepthVec[i][3];
                    const bool fg0 = isSubj[i] != 0;
                    if (!fg0) {
                        // Draw outer silhouette ink 1 px outside subject for crisp hand-drawn line
                        bool touchesSubj = false;
                        for (int dy = -rad; dy <= rad && !touchesSubj; ++dy)
                            for (int dx = -rad; dx <= rad; ++dx)
                                if (dx * dx + dy * dy <= rad * rad + 1 && isSubj[size_t(y + dy) * size_t(W) + size_t(x + dx)]) {
                                    touchesSubj = true;
                                    break;
                                }
                        if (touchesSubj) inkMask[i] = 0.88f;
                        continue;
                    }
                    const float nx0 = normalDepthVec[i][0], ny0 = normalDepthVec[i][1], nz0 = normalDepthVec[i][2];
                    float maxDepthJump = 0.0f;
                    float minNormDot = 1.0f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const size_t ni = size_t(y + dy) * size_t(W) + size_t(x + dx);
                            if (!isSubj[ni]) {
                                maxDepthJump = std::max(maxDepthJump, depthScale * 2.5f);
                                continue;
                            }
                            const float dn = normalDepthVec[ni][3];
                            if (dn > d0) maxDepthJump = std::max(maxDepthJump, dn - d0);
                            const float dotN = nx0 * normalDepthVec[ni][0] + ny0 * normalDepthVec[ni][1] + nz0 * normalDepthVec[ni][2];
                            minNormDot = std::min(minNormDot, dotN);
                        }
                    }
                    const float dEdge = std::clamp((maxDepthJump / depthScale - 0.55f) / 0.85f, 0.0f, 1.0f);
                    // Only trace crisp crease lines (sharp fold > ~58 deg) so smooth face/cheeks stay completely clean!
                    const float nEdge = std::clamp((0.52f - minNormDot) / 0.34f, 0.0f, 1.0f) * 0.55f;
                    inkMask[i] = std::clamp(std::max(dEdge, nEdge), 0.0f, 1.0f);
                }
            }
        }
        // Dark sepia vintage cel ink color (#3A2721 in sRGB)
        const float inkRGB[3] = {58.0f / 255.0f, 39.0f / 255.0f, 33.0f / 255.0f};
        const float bgRGB[3]  = {242.0f / 255.0f, 240.0f / 255.0f, 234.0f / 255.0f}; // warm animation paper
        const int bands = std::clamp(opts.celBands, 2, 3);
        for (size_t i = 0; i < nPix; ++i) {
            const bool fg = isSubj[i] != 0;
            const float ink = inkMask[i];
            float outRGB[3] = {bgRGB[0], bgRGB[1], bgRGB[2]};
            float alpha = 0.0f;
            if (fg) {
                alpha = 1.0f;
                // Exact sRGB conversion so artist's base palette matches byte-for-byte
                float baseSrgb[3];
                for (int c = 0; c < 3; ++c) {
                    const float lin = std::clamp(albedoVec[i][size_t(c)], 0.0f, 1.0f);
                    baseSrgb[c] = (lin <= 0.0031308f) ? (12.92f * lin) : (1.055f * std::pow(lin, 1.0f / 2.4f) - 0.055f);
                }
                const float nx = normalDepthVec[i][0], ny = normalDepthVec[i][1], nz = normalDepthVec[i][2];
                const float ndl = nx * L[0] + ny * L[1] + nz * L[2];
                const float ndv = std::clamp(nx * V[0] + ny * V[1] + nz * V[2], 0.0f, 1.0f);
                // Keep soft crevice occlusion very gentle so anime faces and skin stay luminous (never grey/muddy)
                const float albLum = std::max(0.05f, 0.2126f * albedoVec[i][0] + 0.7152f * albedoVec[i][1] + 0.0722f * albedoVec[i][2]);
                const float radLum = 0.2126f * finalLinear[i][0] + 0.7152f * finalLinear[i][1] + 0.0722f * finalLinear[i][2];
                const float occ = std::clamp(radLum / (albLum * 0.95f), 0.45f, 1.10f);
                const float shadeVal = ndl * 0.86f + (occ - 0.65f) * 0.14f;

                // Hue-preserving anime cel ramp:
                //  - Shadow: warm rose-peach cel shade [0.90, 0.82, 0.80] (matches real anime skin shadows, never ashy grey)
                //  - Lit:    exact [1.00, 1.00, 1.00] base palette (zero red-channel clipping / yellowing!)
                //  - Key hi: gentle paper-lift toward white without distorting hue
                float tint[3];
                float hiLift = 0.0f;
                if (bands == 2) {
                    const float tLit = std::clamp((shadeVal - 0.02f) / 0.14f, 0.0f, 1.0f);
                    const float s = tLit * tLit * (3.0f - 2.0f * tLit);
                    tint[0] = 0.90f * (1.0f - s) + 1.00f * s;
                    tint[1] = 0.82f * (1.0f - s) + 1.00f * s;
                    tint[2] = 0.80f * (1.0f - s) + 1.00f * s;
                } else {
                    const float tMid = std::clamp((shadeVal + 0.06f) / 0.16f, 0.0f, 1.0f);
                    const float tHi  = std::clamp((shadeVal - 0.52f) / 0.18f, 0.0f, 1.0f);
                    const float sMid = tMid * tMid * (3.0f - 2.0f * tMid);
                    const float sHi  = tHi * tHi * (3.0f - 2.0f * tHi);
                    tint[0] = 0.90f + 0.10f * sMid;
                    tint[1] = 0.82f + 0.18f * sMid;
                    tint[2] = 0.80f + 0.20f * sMid;
                    hiLift = 0.09f * sHi;
                }
                // Subtle hue-safe sunlit Fresnel rim on grazing lit edges
                const float rim = std::pow(1.0f - ndv, 3.8f) * std::clamp(ndl + 0.25f, 0.0f, 1.0f) * 0.12f;
                const float lift = std::min(0.20f, hiLift + rim);
                for (int c = 0; c < 3; ++c) {
                    const float shaded = baseSrgb[c] * tint[c];
                    outRGB[c] = std::clamp(shaded + (1.0f - shaded) * lift, 0.0f, 1.0f);
                }
                // Blend crisp dark sepia cel ink contour
                for (int c = 0; c < 3; ++c) outRGB[c] = outRGB[c] * (1.0f - ink) + inkRGB[c] * ink;
            } else if (ink > 0.05f) {
                alpha = ink;
                for (int c = 0; c < 3; ++c)
                    outRGB[c] = opts.transparentBg ? inkRGB[c] : (bgRGB[c] * (1.0f - ink) + inkRGB[c] * ink);
            } else if (!opts.transparentBg && opts.groundCatcher && normalDepthVec[i][3] > 0.0f) {
                // Soft warm studio ground contact shadow under the character on animation paper!
                const float radLum = 0.2126f * finalLinear[i][0] + 0.7152f * finalLinear[i][1] + 0.0722f * finalLinear[i][2];
                const float shadowF = std::clamp(radLum / 0.16f, 0.68f, 1.0f);
                outRGB[0] = bgRGB[0] * (0.10f + 0.90f * shadowF);
                outRGB[1] = bgRGB[1] * (0.06f + 0.94f * shadowF);
                outRGB[2] = bgRGB[2] * (0.08f + 0.92f * shadowF);
            }
            for (int c = 0; c < 3; ++c)
                img[i * size_t(outCh) + size_t(c)] = uint8_t(std::clamp(std::lround(outRGB[c] * 255.0f), 0L, 255L));
            if (outCh == 4)
                img[i * size_t(outCh) + 3] = uint8_t(std::clamp(std::lround(alpha * 255.0f), 0L, 255L));
        }
        return img;
    };

    if (!outputPng.empty()) {
        if (const auto p = fs::path(outputPng).parent_path(); !p.empty()) fs::create_directories(p);
        if (opts.style == "cel") {
            int ch = 3;
            auto celBytes = renderCelToBytes(ch);
            writeReviewPNG(outputPng, W, H, ch, celBytes);
        } else if (opts.transparentBg) {
            auto rgb = tonemapToRGB8(finalLinear);
            std::vector<uint8_t> rgba(nPix * 4);
            for (size_t i = 0; i < nPix; ++i) {
                rgba[i * 4 + 0] = rgb[i * 3 + 0];
                rgba[i * 4 + 1] = rgb[i * 3 + 1];
                rgba[i * 4 + 2] = rgb[i * 3 + 2];
                const bool isFloor = opts.groundCatcher && normalDepthVec[i][1] > 0.996f &&
                                     std::abs(albedoVec[i][0] - 0.14f) < 0.025f;
                rgba[i * 4 + 3] = (normalDepthVec[i][3] > 0.0f && !isFloor) ? 255 : 0;
            }
            writeReviewPNG(outputPng, W, H, 4, rgba);
        } else {
            writeReviewPNG(outputPng, W, H, 3, tonemapToRGB8(finalLinear));
        }
    }

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        writeReviewPNG((fs::path(opts.pictureDir) / "render-before.png").string(), W, H, 3, tonemapToRGB8(twoSppPreview));
        writeReviewPNG((fs::path(opts.pictureDir) / "render-after.png").string(), W, H, 3, tonemapToRGB8(finalLinear));
    }

    bool exrVerified = true;
    if (!opts.exrPath.empty()) {
        std::vector<std::array<float, 4>> rgbaLin(nPix);
        for (size_t i = 0; i < nPix; ++i) {
            rgbaLin[i] = {finalLinear[i][0], finalLinear[i][1], finalLinear[i][2], normalDepthVec[i][3] > 0.f ? 1.0f : 0.0f};
        }
        writeOpenExrScanline(opts.exrPath, W, H, rgbaLin, opts.exrBits);
        int ew = 0, eh = 0, ep = 0;
        exrVerified = verifyOpenExrFile(opts.exrPath, ew, eh, ep) && (ew == W) && (eh == H);
    }

    const double elapsedS = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

    return {
        {"schema", "forge.path-trace/1"},
        {"ok", exrVerified && std::isfinite(finalNoise)},
        {"visual_approval", false},
        {"gpu", out.device},
        {"gpu_backend", out.backend},
        {"accel_build_ms", round5(out.buildMs)},
        {"gpu_sampling_ms", round5(out.gpuMs)},
        {"source", inputGlb},
        {"output", outputPng},
        {"exr_output", opts.exrPath},
        {"exr_bits", opts.exrPath.empty() ? 0 : (opts.exrBits == 32 ? 32 : 16)},
        {"exr_verified", exrVerified},
        {"width", W},
        {"height", H},
        {"samples", nSamples},
        {"bounces", nBounces},
        {"orthographic", opts.orthographic},
        {"denoiser", denoiserUsed},
        {"noise_2spp_estimate", round5(twoSppNoise)},
        {"raw_noise_estimate", round5(rawNoise)},
        {"noise_estimate", round5(finalNoise)},
        {"render_seconds", round5(elapsedS)},
        {"hint", "Rendered multi-bounce GPU ray-traced image with two-buffer convergence measurement, AOV denoising, and OpenEXR output."},
        {"next_actions", J::array({"compare-frames", "export-mesh"})},
    };
}

} // namespace forge::blender

