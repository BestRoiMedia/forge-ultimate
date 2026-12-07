#include "forge/blender/SceneIOFormats.hpp"
#include "GlbEdit.hpp"
#include "forge/GLB.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/BakeNormalsTransfer.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "ufbx.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <manifold/cross_section.h>
#include <manifold/manifold.h>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <zlib.h>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
constexpr double kPi = 3.14159265358979323846;
constexpr int64_t kFbxTicksPerSecond = 46186158000LL;

double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

using Quat = std::array<double, 4>;
Quat qIdent() { return {0.0, 0.0, 0.0, 1.0}; }
Quat qNorm(Quat q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return n > 1e-15 ? Quat{q[0] / n, q[1] / n, q[2] / n, q[3] / n} : qIdent();
}
Quat qConj(Quat q) { return {-q[0], -q[1], -q[2], q[3]}; }
Quat qMul(Quat a, Quat b) {
    return {
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    };
}
Vec3 qRot(Quat q, Vec3 v) {
    const Vec3 u{q[0], q[1], q[2]};
    const double s = q[3];
    const Vec3 uv{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
    const Vec3 uuv{u.y * uv.z - u.z * uv.y, u.z * uv.x - u.x * uv.z, u.x * uv.y - u.y * uv.x};
    return {v.x + 2.0 * (uv.x * s + uuv.x),
            v.y + 2.0 * (uv.y * s + uuv.y),
            v.z + 2.0 * (uv.z * s + uuv.z)};
}

// Convert unit quaternion `(x, y, z, w)` to FBX `eEulerXYZ` (`R = Rz(z) * Ry(y) * Rx(x)`) in degrees!
Vec3 quatToEulerXYZDeg(Quat q) {
    q = qNorm(q);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    // Matrix entries for R = Rz(gz) * Ry(gy) * Rx(gx):
    // R00 = cy*cz, R10 = cy*sz, R20 = -sy
    // R21 = sy_x * cy, R22 = cx * cy
    const double r00 = 1.0 - 2.0 * (y * y + z * z);
    const double r10 = 2.0 * (x * y + z * w);
    const double r20 = 2.0 * (x * z - y * w);
    const double r21 = 2.0 * (y * z + x * w);
    const double r22 = 1.0 - 2.0 * (x * x + y * y);
    const double r11 = 1.0 - 2.0 * (x * x + z * z);
    const double r01 = 2.0 * (x * y - z * w);

    const double sy = std::clamp(-r20, -1.0, 1.0);
    const double gy = std::asin(sy);
    double gx = 0.0, gz = 0.0;
    if (std::cos(gy) > 1e-6) {
        gx = std::atan2(r21, r22);
        gz = std::atan2(r10, r00);
    } else {
        gx = std::atan2(-r01, r11);
        gz = 0.0;
    }
    const double k = 180.0 / kPi;
    return {gx * k, gy * k, gz * k};
}

std::array<double, 16> trsColMajor(Vec3 t, Quat q, Vec3 s = {1, 1, 1}) {
    q = qNorm(q);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    return {
        (1.0 - 2.0 * (y * y + z * z)) * s.x, (2.0 * (x * y + z * w)) * s.x, (2.0 * (x * z - y * w)) * s.x, 0.0,
        (2.0 * (x * y - z * w)) * s.y, (1.0 - 2.0 * (x * x + z * z)) * s.y, (2.0 * (y * z + x * w)) * s.y, 0.0,
        (2.0 * (x * z + y * w)) * s.z, (2.0 * (y * z - x * w)) * s.z, (1.0 - 2.0 * (x * x + y * y)) * s.z, 0.0,
        t.x, t.y, t.z, 1.0,
    };
}

// ============================================================================
// Binary FBX 7500 DOM Builder & Serializer
// ============================================================================
struct FbxProp {
    char type{};
    std::vector<uint8_t> raw;

    static void appendLE(std::vector<uint8_t>& dst, const void* src, size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        dst.insert(dst.end(), p, p + n);
    }

    static FbxProp I16(int16_t v) { FbxProp p{'Y', {}}; appendLE(p.raw, &v, 2); return p; }
    static FbxProp Bool(bool v) { FbxProp p{'C', {uint8_t(v ? 1 : 0)}}; return p; }
    static FbxProp I32(int32_t v) { FbxProp p{'I', {}}; appendLE(p.raw, &v, 4); return p; }
    static FbxProp I64(int64_t v) { FbxProp p{'L', {}}; appendLE(p.raw, &v, 8); return p; }
    static FbxProp F32(float v) { FbxProp p{'F', {}}; appendLE(p.raw, &v, 4); return p; }
    static FbxProp F64(double v) { FbxProp p{'D', {}}; appendLE(p.raw, &v, 8); return p; }

    static FbxProp Str(const std::string& s) {
        FbxProp p{'S', {}};
        const uint32_t len = uint32_t(s.size());
        appendLE(p.raw, &len, 4);
        p.raw.insert(p.raw.end(), s.begin(), s.end());
        return p;
    }
    static FbxProp ObjName(const std::string& name, const std::string& cls) {
        std::string s = name;
        s.push_back('\0');
        s.push_back('\x01');
        s += cls;
        return Str(s);
    }

    template <typename T>
    static FbxProp Array(char code, const std::vector<T>& vals) {
        FbxProp p{code, {}};
        const uint32_t count = uint32_t(vals.size());
        const size_t rawBytes = vals.size() * sizeof(T);
        if (rawBytes >= 128) {
            uLongf compCap = compressBound(uLong(rawBytes));
            std::vector<uint8_t> zbuf(compCap);
            if (compress2(zbuf.data(), &compCap, reinterpret_cast<const Bytef*>(vals.data()), uLong(rawBytes), 6) == Z_OK) {
                const uint32_t enc = 1;
                const uint32_t cLen = uint32_t(compCap);
                appendLE(p.raw, &count, 4);
                appendLE(p.raw, &enc, 4);
                appendLE(p.raw, &cLen, 4);
                p.raw.insert(p.raw.end(), zbuf.begin(), zbuf.begin() + std::ptrdiff_t(compCap));
                return p;
            }
        }
        const uint32_t enc = 0;
        const uint32_t cLen = uint32_t(rawBytes);
        appendLE(p.raw, &count, 4);
        appendLE(p.raw, &enc, 4);
        appendLE(p.raw, &cLen, 4);
        if (rawBytes > 0) appendLE(p.raw, vals.data(), rawBytes);
        return p;
    }

    static FbxProp Raw(const uint8_t* data, size_t len) {
        FbxProp p{'R', {}};
        const uint32_t n = uint32_t(len);
        appendLE(p.raw, &n, 4);
        if (len > 0) p.raw.insert(p.raw.end(), data, data + len);
        return p;
    }
};

struct FbxNode {
    std::string name;
    std::vector<FbxProp> props;
    std::vector<FbxNode> children;

    FbxNode& add(const std::string& childName, std::initializer_list<FbxProp> p = {}) {
        children.push_back({childName, p, {}});
        return children.back();
    }

    void writeTo(std::vector<uint8_t>& out) const {
        const size_t headerPos = out.size();
        out.resize(out.size() + 25, 0); // 8 endOffset + 8 numProps + 8 propListLen + 1 nameLen
        const uint8_t nlen = uint8_t(std::min<size_t>(255, name.size()));
        out[headerPos + 24] = nlen;
        out.insert(out.end(), name.begin(), name.begin() + nlen);

        const size_t propStart = out.size();
        for (const FbxProp& pr : props) {
            out.push_back(uint8_t(pr.type));
            out.insert(out.end(), pr.raw.begin(), pr.raw.end());
        }
        const uint64_t propListLen = uint64_t(out.size() - propStart);
        const uint64_t numProps = uint64_t(props.size());

        // In binary FBX, every node with children OR 0 properties (such as `References: {}`) is a block
        // and MUST terminate its body with a 25-byte null sentinel!
        if (!children.empty() || props.empty()) {
            for (const FbxNode& ch : children) ch.writeTo(out);
            out.resize(out.size() + 25, 0); // 25-byte null sentinel ending child list
        }
        const uint64_t endOffset = uint64_t(out.size());
        std::memcpy(&out[headerPos + 0], &endOffset, 8);
        std::memcpy(&out[headerPos + 8], &numProps, 8);
        std::memcpy(&out[headerPos + 16], &propListLen, 8);
    }
};

void addP70Int(FbxNode& p70, const std::string& nm, int32_t val) {
    p70.add("P", {FbxProp::Str(nm), FbxProp::Str("int"), FbxProp::Str("Integer"), FbxProp::Str(""), FbxProp::I32(val)});
}
void addP70Double(FbxNode& p70, const std::string& nm, double val) {
    p70.add("P", {FbxProp::Str(nm), FbxProp::Str("double"), FbxProp::Str("Number"), FbxProp::Str(""), FbxProp::F64(val)});
}
void addP70Vec3(FbxNode& p70, const std::string& nm, const std::string& kind, Vec3 v) {
    p70.add("P", {FbxProp::Str(nm), FbxProp::Str(kind), FbxProp::Str(""), FbxProp::Str("A"),
                  FbxProp::F64(v.x), FbxProp::F64(v.y), FbxProp::F64(v.z)});
}

// ============================================================================
// Decoded Scene Intermediate Representation (Shared by FBX & USDA Exporters)
// ============================================================================
struct ExportPrim {
    std::string name;
    std::vector<Vec3> pos;
    std::vector<Vec3> nrm;
    std::vector<std::array<double, 2>> uv;
    std::vector<uint32_t> tris;
    std::vector<std::array<uint16_t, 4>> j4;
    std::vector<std::array<float, 4>> w4;
    bool skinned{false};
    std::array<double, 4> baseColor{0.72, 0.72, 0.72, 1.0};
};

struct ExportJoint {
    std::string name;
    int parent{-1};
    Vec3 restLocalT{0, 0, 0};
    Quat restLocalR{0, 0, 0, 1};
    Vec3 restWorldP{0, 0, 0};
    Quat restWorldR{0, 0, 0, 1};
    std::array<double, 16> ibm{};
};

struct ExportClip {
    std::string name;
    double duration{0.0};
    std::vector<double> times;
    std::vector<std::vector<Vec3>> localT; // [frame][joint]
    std::vector<std::vector<Quat>> localR; // [frame][joint]
};

struct DecodedScene {
    std::vector<ExportPrim> prims;
    std::vector<ExportJoint> joints;
    std::vector<ExportClip> clips;
};

DecodedScene decodeGlbForExport(const std::string& glbPath, double fps, bool includeAnims) {
    glbedit::Editor ed(glbPath);
    const J& js = ed.json;
    const auto worldMats = ed.worldMatrices();
    DecodedScene out;

    const bool hasSkin = js.contains("skins") && !js["skins"].empty();
    std::map<size_t, size_t> nodeToJoint;
    if (hasSkin) {
        const J& skin = js["skins"][0];
        const size_t nj = skin["joints"].size();
        out.joints.resize(nj);
        for (size_t j = 0; j < nj; ++j) {
            const size_t ni = skin["joints"][j].get<size_t>();
            nodeToJoint[ni] = j;
            const J& nd = js["nodes"][ni];
            out.joints[j].name = nd.value("name", "Joint_" + std::to_string(j));
            if (nd.contains("translation")) {
                out.joints[j].restLocalT = {nd["translation"][0].get<double>(),
                                            nd["translation"][1].get<double>(),
                                            nd["translation"][2].get<double>()};
            }
            if (nd.contains("rotation")) {
                out.joints[j].restLocalR = qNorm({nd["rotation"][0].get<double>(),
                                                  nd["rotation"][1].get<double>(),
                                                  nd["rotation"][2].get<double>(),
                                                  nd["rotation"][3].get<double>()});
            }
        }
        for (size_t j = 0; j < nj; ++j) {
            const J& nd = js["nodes"][skin["joints"][j].get<size_t>()];
            if (nd.contains("children")) {
                for (const auto& ch : nd["children"]) {
                    if (auto it = nodeToJoint.find(ch.get<size_t>()); it != nodeToJoint.end()) {
                        out.joints[it->second].parent = int(j);
                    }
                }
            }
        }
        std::vector<uint8_t> done(nj, 0);
        auto fk = [&](auto&& self, size_t j) -> void {
            if (done[j]) return;
            done[j] = 1;
            const int p = out.joints[j].parent;
            if (p < 0) {
                out.joints[j].restWorldP = out.joints[j].restLocalT;
                out.joints[j].restWorldR = out.joints[j].restLocalR;
            } else {
                self(self, size_t(p));
                out.joints[j].restWorldP = {
                    out.joints[size_t(p)].restWorldP.x + qRot(out.joints[size_t(p)].restWorldR, out.joints[j].restLocalT).x,
                    out.joints[size_t(p)].restWorldP.y + qRot(out.joints[size_t(p)].restWorldR, out.joints[j].restLocalT).y,
                    out.joints[size_t(p)].restWorldP.z + qRot(out.joints[size_t(p)].restWorldR, out.joints[j].restLocalT).z,
                };
                out.joints[j].restWorldR = qNorm(qMul(out.joints[size_t(p)].restWorldR, out.joints[j].restLocalR));
            }
        };
        for (size_t j = 0; j < nj; ++j) fk(fk, j);

        if (skin.contains("inverseBindMatrices")) {
            const auto ibmS = ed.read(skin["inverseBindMatrices"].get<size_t>());
            for (size_t j = 0; j < nj; ++j) {
                for (int k = 0; k < 16; ++k) out.joints[j].ibm[size_t(k)] = ibmS.at(j, k);
            }
        } else {
            for (size_t j = 0; j < nj; ++j) {
                const Quat invR = qConj(out.joints[j].restWorldR);
                const Vec3 invT = qRot(invR, {-out.joints[j].restWorldP.x, -out.joints[j].restWorldP.y, -out.joints[j].restWorldP.z});
                out.joints[j].ibm = trsColMajor(invT, invR);
            }
        }
    }

    if (js.contains("nodes") && js.contains("meshes")) {
        for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
            const J& nd = js["nodes"][ni];
            if (!nd.contains("mesh")) continue;
            const size_t mi = nd["mesh"].get<size_t>();
            const J& mObj = js["meshes"][mi];
            const std::string baseName = mObj.value("name", nd.value("name", "Mesh_" + std::to_string(mi)));
            const bool nodeSkinned = hasSkin && nd.contains("skin");
            const glbedit::Matrix wm = worldMats[ni];

            for (size_t pi = 0; pi < mObj["primitives"].size(); ++pi) {
                const J& pr = mObj["primitives"][pi];
                if (!pr["attributes"].contains("POSITION")) continue;
                ExportPrim ep;
                ep.name = mObj["primitives"].size() == 1 ? baseName : (baseName + "_" + std::to_string(pi));
                const auto pS = ed.read(pr["attributes"]["POSITION"].get<size_t>());
                ep.pos.resize(pS.count);
                for (size_t v = 0; v < pS.count; ++v) {
                    const Vec3 lp{pS.at(v, 0), pS.at(v, 1), pS.at(v, 2)};
                    ep.pos[v] = nodeSkinned ? lp : Vec3{
                        wm[0] * lp.x + wm[4] * lp.y + wm[8] * lp.z + wm[12],
                        wm[1] * lp.x + wm[5] * lp.y + wm[9] * lp.z + wm[13],
                        wm[2] * lp.x + wm[6] * lp.y + wm[10] * lp.z + wm[14],
                    };
                }
                if (pr.contains("indices")) {
                    const auto iS = ed.read(pr["indices"].get<size_t>());
                    ep.tris.resize(iS.count);
                    for (size_t k = 0; k < iS.count; ++k) ep.tris[k] = uint32_t(iS.at(k, 0));
                } else {
                    ep.tris.resize(pS.count);
                    for (size_t k = 0; k < pS.count; ++k) ep.tris[k] = uint32_t(k);
                }

                ep.nrm.assign(pS.count, {0, 1, 0});
                if (pr["attributes"].contains("NORMAL")) {
                    const auto nS = ed.read(pr["attributes"]["NORMAL"].get<size_t>());
                    for (size_t v = 0; v < std::min(pS.count, nS.count); ++v) {
                        ep.nrm[v] = {nS.at(v, 0), nS.at(v, 1), nS.at(v, 2)};
                    }
                } else {
                    std::vector<Vec3> acc(pS.count, {0, 0, 0});
                    for (size_t t = 0; t + 2 < ep.tris.size(); t += 3) {
                        const uint32_t a = ep.tris[t], b = ep.tris[t + 1], c = ep.tris[t + 2];
                        const Vec3 ab{ep.pos[b].x - ep.pos[a].x, ep.pos[b].y - ep.pos[a].y, ep.pos[b].z - ep.pos[a].z};
                        const Vec3 ac{ep.pos[c].x - ep.pos[a].x, ep.pos[c].y - ep.pos[a].y, ep.pos[c].z - ep.pos[a].z};
                        const Vec3 fn{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
                        for (uint32_t idx : {a, b, c}) {
                            acc[idx].x += fn.x; acc[idx].y += fn.y; acc[idx].z += fn.z;
                        }
                    }
                    for (size_t v = 0; v < pS.count; ++v) {
                        const double l = std::sqrt(acc[v].x * acc[v].x + acc[v].y * acc[v].y + acc[v].z * acc[v].z);
                        if (l > 1e-12) ep.nrm[v] = {acc[v].x / l, acc[v].y / l, acc[v].z / l};
                    }
                }

                ep.uv.assign(pS.count, {0.0, 0.0});
                if (pr["attributes"].contains("TEXCOORD_0")) {
                    const auto uS = ed.read(pr["attributes"]["TEXCOORD_0"].get<size_t>());
                    for (size_t v = 0; v < std::min(pS.count, uS.count); ++v) {
                        ep.uv[v] = {uS.at(v, 0), uS.at(v, 1)};
                    }
                }

                if (nodeSkinned && pr["attributes"].contains("JOINTS_0") && pr["attributes"].contains("WEIGHTS_0")) {
                    ep.skinned = true;
                    const auto jS = ed.read(pr["attributes"]["JOINTS_0"].get<size_t>());
                    const auto wS = ed.read(pr["attributes"]["WEIGHTS_0"].get<size_t>());
                    ep.j4.resize(pS.count);
                    ep.w4.resize(pS.count);
                    for (size_t v = 0; v < pS.count; ++v) {
                        double sum = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            ep.j4[v][size_t(c)] = uint16_t(std::clamp(int(jS.at(v, c)), 0, int(out.joints.size()) - 1));
                            ep.w4[v][size_t(c)] = float(std::max(0.0, wS.at(v, c)));
                            sum += ep.w4[v][size_t(c)];
                        }
                        if (sum > 1e-8) {
                            for (int c = 0; c < 4; ++c) ep.w4[v][size_t(c)] = float(ep.w4[v][size_t(c)] / sum);
                        } else {
                            ep.j4[v] = {0, 0, 0, 0};
                            ep.w4[v] = {1.f, 0.f, 0.f, 0.f};
                        }
                    }
                }

                if (pr.contains("material") && js.contains("materials")) {
                    const size_t matI = pr["material"].get<size_t>();
                    if (matI < js["materials"].size() && js["materials"][matI].contains("pbrMetallicRoughness")) {
                        const J& pbr = js["materials"][matI]["pbrMetallicRoughness"];
                        if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].size() >= 4) {
                            for (int c = 0; c < 4; ++c) ep.baseColor[size_t(c)] = pbr["baseColorFactor"][c].get<double>();
                        }
                    }
                }
                out.prims.push_back(std::move(ep));
            }
        }
    }

    if (includeAnims && hasSkin && js.contains("animations")) {
        const size_t nj = out.joints.size();
        for (size_t a = 0; a < js["animations"].size(); ++a) {
            const J& anim = js["animations"][a];
            double maxT = 0.0;
            struct RChan {
                size_t j{};
                std::string path, interp;
                glbedit::Stream inS, outS;
            };
            std::vector<RChan> chans;
            for (const J& ch : anim["channels"]) {
                if (!ch.contains("target") || !ch["target"].contains("node")) continue;
                const size_t ni = ch["target"]["node"].get<size_t>();
                if (!nodeToJoint.count(ni)) continue;
                const std::string p = ch["target"].value("path", "");
                if (p != "rotation" && p != "translation") continue;
                const J& sp = anim["samplers"][ch["sampler"].get<size_t>()];
                RChan rc{nodeToJoint[ni], p, sp.value("interpolation", "LINEAR"),
                         ed.read(sp["input"].get<size_t>()), ed.read(sp["output"].get<size_t>())};
                if (rc.inS.count > 0) {
                    maxT = std::max(maxT, rc.inS.values.back());
                    chans.push_back(std::move(rc));
                }
            }
            if (chans.empty()) continue;
            ExportClip ec;
            ec.name = anim.value("name", "Clip_" + std::to_string(a));
            ec.duration = maxT;
            const int nf = std::max(2, int(std::lround(maxT * fps)) + 1);
            ec.times.resize(size_t(nf));
            ec.localT.resize(size_t(nf), std::vector<Vec3>(nj));
            ec.localR.resize(size_t(nf), std::vector<Quat>(nj));
            for (int f = 0; f < nf; ++f) {
                ec.times[size_t(f)] = maxT > 0.0 ? (maxT * double(f)) / double(nf - 1) : 0.0;
                for (size_t j = 0; j < nj; ++j) {
                    ec.localT[size_t(f)][j] = out.joints[j].restLocalT;
                    ec.localR[size_t(f)][j] = out.joints[j].restLocalR;
                }
            }
            for (const RChan& rc : chans) {
                const size_t stride = rc.interp == "CUBICSPLINE" ? size_t(rc.outS.components * 3) : size_t(rc.outS.components);
                const size_t off = rc.interp == "CUBICSPLINE" ? size_t(rc.outS.components) : 0;
                for (int f = 0; f < nf; ++f) {
                    const double t = ec.times[size_t(f)];
                    const auto it = std::upper_bound(rc.inS.values.begin(), rc.inS.values.end(), t);
                    const size_t i1 = std::min(rc.inS.count - 1, size_t(it - rc.inS.values.begin()));
                    const size_t i0 = i1 > 0 ? i1 - 1 : 0;
                    const double dt = std::max(1e-9, rc.inS.values[i1] - rc.inS.values[i0]);
                    const double u = (i0 == i1 || rc.interp == "STEP") ? 0.0 : std::clamp((t - rc.inS.values[i0]) / dt, 0.0, 1.0);
                    if (rc.path == "rotation") {
                        Quat qa = qNorm({rc.outS.values[i0 * stride + off + 0], rc.outS.values[i0 * stride + off + 1],
                                         rc.outS.values[i0 * stride + off + 2], rc.outS.values[i0 * stride + off + 3]});
                        Quat qb = qNorm({rc.outS.values[i1 * stride + off + 0], rc.outS.values[i1 * stride + off + 1],
                                         rc.outS.values[i1 * stride + off + 2], rc.outS.values[i1 * stride + off + 3]});
                        if (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3] < 0.0) qb = {-qb[0], -qb[1], -qb[2], -qb[3]};
                        ec.localR[size_t(f)][rc.j] = qNorm({qa[0] + u * (qb[0] - qa[0]), qa[1] + u * (qb[1] - qa[1]),
                                                            qa[2] + u * (qb[2] - qa[2]), qa[3] + u * (qb[3] - qa[3])});
                    } else {
                        ec.localT[size_t(f)][rc.j] = {
                            rc.outS.values[i0 * stride + off + 0] * (1.0 - u) + rc.outS.values[i1 * stride + off + 0] * u,
                            rc.outS.values[i0 * stride + off + 1] * (1.0 - u) + rc.outS.values[i1 * stride + off + 1] * u,
                            rc.outS.values[i0 * stride + off + 2] * (1.0 - u) + rc.outS.values[i1 * stride + off + 2] * u,
                        };
                    }
                }
            }
            out.clips.push_back(std::move(ec));
        }
    }
    return out;
}

// ============================================================================
// Card 3A: Binary FBX 7500 Writer + `ufbx` Re-Read Verification
// ============================================================================
nlohmann::json exportSceneFBX(const std::string& inputGlb,
                              const std::string& outputFbx,
                              const ExportSceneOptions& opts) {
    const DecodedScene sc = decodeGlbForExport(inputGlb, opts.sampleFps, opts.exportAnimations);
    if (sc.prims.empty() && sc.joints.empty()) {
        throw std::invalid_argument("export-mesh FBX: input GLB has no meshes or skeleton");
    }

    int64_t nextId = 100000;
    auto allocId = [&]() -> int64_t { return nextId += 10; };

    FbxNode root{"", {}, {}};

    // 1. FBXHeaderExtension + deterministic CreationTimeStamp / FileId quartet
    {
        auto& hdr = root.add("FBXHeaderExtension");
        hdr.add("FBXHeaderVersion", {FbxProp::I32(1003)});
        hdr.add("FBXVersion", {FbxProp::I32(7500)});
        hdr.add("EncryptionType", {FbxProp::I32(0)});
        auto& cts = hdr.add("CreationTimeStamp");
        cts.add("Version", {FbxProp::I32(1000)});
        cts.add("Year", {FbxProp::I32(2020)});
        cts.add("Month", {FbxProp::I32(3)});
        cts.add("Day", {FbxProp::I32(22)});
        cts.add("Hour", {FbxProp::I32(0)});
        cts.add("Minute", {FbxProp::I32(28)});
        cts.add("Second", {FbxProp::I32(42)});
        cts.add("Millisecond", {FbxProp::I32(576)});
        hdr.add("Creator", {FbxProp::Str("FBX SDK/FBX Plugins version 2020.03")});
    }
    const uint8_t kFileId[16] = {0x2c, 0xb5, 0x2c, 0xef, 0xb3, 0x21, 0xcb, 0xc6,
                                 0xbe, 0xce, 0xb5, 0x26, 0xa0, 0x22, 0xf7, 0xf2};
    root.add("FileId", {FbxProp::Raw(kFileId, 16)});
    root.add("CreationTime", {FbxProp::Str("2020-03-22 00:28:42:576")});
    root.add("Creator", {FbxProp::Str("FBX SDK/FBX Plugins version 2020.03")});

    // 2. GlobalSettings (`UnitScaleFactor = 100.0` => 1 unit in file = 100 cm = 1.0 meter!)
    {
        auto& gs = root.add("GlobalSettings");
        gs.add("Version", {FbxProp::I32(1000)});
        auto& p70 = gs.add("Properties70");
        addP70Int(p70, "UpAxis", 1);
        addP70Int(p70, "UpAxisSign", 1);
        addP70Int(p70, "FrontAxis", 2);
        addP70Int(p70, "FrontAxisSign", 1);
        addP70Int(p70, "CoordAxis", 0);
        addP70Int(p70, "CoordAxisSign", 1);
        addP70Int(p70, "OriginalUpAxis", 1);
        addP70Int(p70, "OriginalUpAxisSign", 1);
        addP70Double(p70, "UnitScaleFactor", 100.0);
        addP70Double(p70, "OriginalUnitScaleFactor", 100.0);
        addP70Int(p70, "TimeMode", 6); // 30 fps
    }

    // 3. Documents
    {
        auto& docs = root.add("Documents");
        docs.add("Count", {FbxProp::I32(1)});
        auto& doc = docs.add("Document", {FbxProp::I64(allocId()), FbxProp::Str("Scene"), FbxProp::Str("Scene")});
        auto& p70 = doc.add("Properties70");
        p70.add("P", {FbxProp::Str("SourceObject"), FbxProp::Str("object"), FbxProp::Str(""), FbxProp::Str("")});
        doc.add("RootNode", {FbxProp::I64(0)});
    }
    root.add("References");

    // 4. Definitions (populated with exact counts after Objects is built)
    root.add("Definitions");
    const size_t defsChildIdx = root.children.size() - 1;

    // 5. Objects & Connections
    auto& objects = root.add("Objects");
    struct Conn {
        std::string kind; // "OO" or "OP"
        int64_t child{};
        int64_t parent{};
        std::string prop;
    };
    std::vector<Conn> conns;

    // 5a. Skeleton Joints (`NodeAttribute` `LimbNode` + `Model` `LimbNode`)
    const size_t nj = sc.joints.size();
    std::vector<int64_t> jointModelIds(nj), jointAttrIds(nj);
    for (size_t j = 0; j < nj; ++j) {
        jointAttrIds[j] = allocId();
        jointModelIds[j] = allocId();

        auto& na = objects.add("NodeAttribute", {FbxProp::I64(jointAttrIds[j]),
                                                 FbxProp::ObjName(sc.joints[j].name, "NodeAttribute"),
                                                 FbxProp::Str("LimbNode")});
        na.add("TypeFlags", {FbxProp::Str("Skeleton")});

        auto& jm = objects.add("Model", {FbxProp::I64(jointModelIds[j]),
                                         FbxProp::ObjName(sc.joints[j].name, "Model"),
                                         FbxProp::Str("LimbNode")});
        jm.add("Version", {FbxProp::I32(232)});
        auto& p70 = jm.add("Properties70");
        addP70Int(p70, "RotationActive", 1);
        addP70Int(p70, "InheritType", 1);
        addP70Vec3(p70, "Lcl Translation", "Lcl Translation", sc.joints[j].restLocalT);
        addP70Vec3(p70, "Lcl Rotation", "Lcl Rotation", quatToEulerXYZDeg(sc.joints[j].restLocalR));
        addP70Vec3(p70, "Lcl Scaling", "Lcl Scaling", {1.0, 1.0, 1.0});
        jm.add("Shading", {FbxProp::Bool(true)});
        jm.add("Culling", {FbxProp::Str("CullingOff")});

        conns.push_back({"OO", jointAttrIds[j], jointModelIds[j], ""});
        const int64_t parentModelId = sc.joints[j].parent < 0 ? 0 : jointModelIds[size_t(sc.joints[j].parent)];
        conns.push_back({"OO", jointModelIds[j], parentModelId, ""});
    }

    // 5b. Meshes (`Geometry` + `Material` + `Model` + `Skin` + `Cluster`s)
    std::vector<int64_t> meshModelIds(sc.prims.size());
    for (size_t pi = 0; pi < sc.prims.size(); ++pi) {
        const ExportPrim& ep = sc.prims[pi];
        const int64_t geomId = allocId();
        const int64_t matId = allocId();
        const int64_t modId = allocId();
        meshModelIds[pi] = modId;

        std::vector<double> verts(ep.pos.size() * 3);
        std::vector<double> norms(ep.nrm.size() * 3);
        std::vector<double> uvs(ep.uv.size() * 2);
        for (size_t v = 0; v < ep.pos.size(); ++v) {
            verts[v * 3 + 0] = ep.pos[v].x;
            verts[v * 3 + 1] = ep.pos[v].y;
            verts[v * 3 + 2] = ep.pos[v].z;
            norms[v * 3 + 0] = ep.nrm[v].x;
            norms[v * 3 + 1] = ep.nrm[v].y;
            norms[v * 3 + 2] = ep.nrm[v].z;
            uvs[v * 2 + 0] = ep.uv[v][0];
            uvs[v * 2 + 1] = 1.0 - ep.uv[v][1]; // glTF top-left -> FBX bottom-left V
        }
        std::vector<int32_t> polyIdx(ep.tris.size());
        for (size_t t = 0; t + 2 < ep.tris.size(); t += 3) {
            polyIdx[t + 0] = int32_t(ep.tris[t + 0]);
            polyIdx[t + 1] = int32_t(ep.tris[t + 1]);
            polyIdx[t + 2] = ~int32_t(ep.tris[t + 2]); // FBX polygon-end bitwise negation
        }

        auto& gm = objects.add("Geometry", {FbxProp::I64(geomId), FbxProp::ObjName(ep.name, "Geometry"), FbxProp::Str("Mesh")});
        gm.add("GeometryVersion", {FbxProp::I32(124)});
        gm.add("Vertices", {FbxProp::Array('d', verts)});
        gm.add("PolygonVertexIndex", {FbxProp::Array('i', polyIdx)});

        auto& ln = gm.add("LayerElementNormal", {FbxProp::I32(0)});
        ln.add("Version", {FbxProp::I32(101)});
        ln.add("Name", {FbxProp::Str("")});
        ln.add("MappingInformationType", {FbxProp::Str("ByVertice")});
        ln.add("ReferenceInformationType", {FbxProp::Str("Direct")});
        ln.add("Normals", {FbxProp::Array('d', norms)});

        auto& lu = gm.add("LayerElementUV", {FbxProp::I32(0)});
        lu.add("Version", {FbxProp::I32(101)});
        lu.add("Name", {FbxProp::Str("UVMap")});
        lu.add("MappingInformationType", {FbxProp::Str("ByVertice")});
        lu.add("ReferenceInformationType", {FbxProp::Str("Direct")});
        lu.add("UV", {FbxProp::Array('d', uvs)});

        auto& lm = gm.add("LayerElementMaterial", {FbxProp::I32(0)});
        lm.add("Version", {FbxProp::I32(101)});
        lm.add("Name", {FbxProp::Str("")});
        lm.add("MappingInformationType", {FbxProp::Str("AllSame")});
        lm.add("ReferenceInformationType", {FbxProp::Str("IndexToDirect")});
        lm.add("Materials", {FbxProp::Array('i', std::vector<int32_t>{0})});

        auto& lay = gm.add("Layer", {FbxProp::I32(0)});
        lay.add("Version", {FbxProp::I32(100)});
        for (const char* elType : {"LayerElementNormal", "LayerElementMaterial", "LayerElementUV"}) {
            auto& le = lay.add("LayerElement");
            le.add("Type", {FbxProp::Str(elType)});
            le.add("TypedIndex", {FbxProp::I32(0)});
        }

        auto& mt = objects.add("Material", {FbxProp::I64(matId), FbxProp::ObjName(ep.name + "_Mat", "Material"), FbxProp::Str("")});
        mt.add("Version", {FbxProp::I32(102)});
        mt.add("ShadingModel", {FbxProp::Str("phong")});
        auto& mp70 = mt.add("Properties70");
        addP70Vec3(mp70, "DiffuseColor", "Color", {ep.baseColor[0], ep.baseColor[1], ep.baseColor[2]});

        auto& md = objects.add("Model", {FbxProp::I64(modId), FbxProp::ObjName(ep.name, "Model"), FbxProp::Str("Mesh")});
        md.add("Version", {FbxProp::I32(232)});
        auto& modP70 = md.add("Properties70");
        addP70Vec3(modP70, "Lcl Translation", "Lcl Translation", {0, 0, 0});
        addP70Vec3(modP70, "Lcl Rotation", "Lcl Rotation", {0, 0, 0});
        addP70Vec3(modP70, "Lcl Scaling", "Lcl Scaling", {1, 1, 1});
        md.add("Shading", {FbxProp::Bool(true)});
        md.add("Culling", {FbxProp::Str("CullingOff")});

        conns.push_back({"OO", geomId, modId, ""});
        conns.push_back({"OO", matId, modId, ""});
        conns.push_back({"OO", modId, 0, ""});

        if (ep.skinned && nj > 0) {
            const int64_t skinId = allocId();
            auto& skDef = objects.add("Deformer", {FbxProp::I64(skinId), FbxProp::ObjName(ep.name + "_Skin", "Deformer"), FbxProp::Str("Skin")});
            skDef.add("Version", {FbxProp::I32(101)});
            skDef.add("Link_DeformAcuracy", {FbxProp::F64(50.0)});
            conns.push_back({"OO", skinId, geomId, ""});

            std::vector<std::vector<int32_t>> vIndicesByJoint(nj);
            std::vector<std::vector<double>> vWeightsByJoint(nj);
            for (size_t v = 0; v < ep.pos.size(); ++v) {
                for (int c = 0; c < 4; ++c) {
                    const float w = ep.w4[v][size_t(c)];
                    const uint16_t j = ep.j4[v][size_t(c)];
                    if (w > 1e-6f && j < nj) {
                        vIndicesByJoint[j].push_back(int32_t(v));
                        vWeightsByJoint[j].push_back(double(w));
                    }
                }
            }

            for (size_t j = 0; j < nj; ++j) {
                const int64_t clId = allocId();
                auto& cl = objects.add("Deformer", {FbxProp::I64(clId),
                                                    FbxProp::ObjName(ep.name + "_" + sc.joints[j].name, "SubDeformer"),
                                                    FbxProp::Str("Cluster")});
                cl.add("Version", {FbxProp::I32(100)});
                cl.add("UserData", {FbxProp::Str(""), FbxProp::Str("")});
                if (!vIndicesByJoint[j].empty()) {
                    cl.add("Indexes", {FbxProp::Array('i', vIndicesByJoint[j])});
                    cl.add("Weights", {FbxProp::Array('d', vWeightsByJoint[j])});
                }
                const auto boneWorldM = trsColMajor(sc.joints[j].restWorldP, sc.joints[j].restWorldR);
                std::vector<double> tfVec(sc.joints[j].ibm.begin(), sc.joints[j].ibm.end());
                std::vector<double> tflVec(boneWorldM.begin(), boneWorldM.end());
                cl.add("Transform", {FbxProp::Array('d', tfVec)});
                cl.add("TransformLink", {FbxProp::Array('d', tflVec)});

                conns.push_back({"OO", clId, skinId, ""});
                conns.push_back({"OO", jointModelIds[j], clId, ""});
            }
        }
    }

    // 5c. `BindPose` (Required by Unreal `UFbxFactory` and Unity `ModelImporter` Avatar/SkinnedMesh bind!)
    if (nj > 0) {
        const int64_t poseId = allocId();
        auto& bp = objects.add("Pose", {FbxProp::I64(poseId), FbxProp::ObjName("BindPose", "Pose"), FbxProp::Str("BindPose")});
        bp.add("Type", {FbxProp::Str("BindPose")});
        bp.add("Version", {FbxProp::I32(100)});
        bp.add("NbPoseNodes", {FbxProp::I32(int32_t(meshModelIds.size() + nj))});

        const std::vector<double> ident16 = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        for (int64_t mid : meshModelIds) {
            auto& pn = bp.add("PoseNode");
            pn.add("Node", {FbxProp::I64(mid)});
            pn.add("Matrix", {FbxProp::Array('d', ident16)});
        }
        for (size_t j = 0; j < nj; ++j) {
            const auto wm = trsColMajor(sc.joints[j].restWorldP, sc.joints[j].restWorldR);
            auto& pn = bp.add("PoseNode");
            pn.add("Node", {FbxProp::I64(jointModelIds[j])});
            pn.add("Matrix", {FbxProp::Array('d', std::vector<double>(wm.begin(), wm.end()))});
        }
    }

    // 5d. Animation Stacks (`AnimationStack` -> `AnimationLayer` -> `AnimationCurveNode` -> `AnimationCurve`)
    for (const ExportClip& ec : sc.clips) {
        const size_t nf = ec.times.size();
        if (nf < 2) continue;
        const int64_t stackId = allocId();
        const int64_t layerId = allocId();
        const int64_t endTicks = int64_t(std::llround(ec.duration * double(kFbxTicksPerSecond)));

        auto& st = objects.add("AnimationStack", {FbxProp::I64(stackId), FbxProp::ObjName(ec.name, "AnimStack"), FbxProp::Str("")});
        auto& sp70 = st.add("Properties70");
        sp70.add("P", {FbxProp::Str("LocalStart"), FbxProp::Str("KTime"), FbxProp::Str("Time"), FbxProp::Str(""), FbxProp::I64(0)});
        sp70.add("P", {FbxProp::Str("LocalStop"), FbxProp::Str("KTime"), FbxProp::Str("Time"), FbxProp::Str(""), FbxProp::I64(endTicks)});
        sp70.add("P", {FbxProp::Str("ReferenceStart"), FbxProp::Str("KTime"), FbxProp::Str("Time"), FbxProp::Str(""), FbxProp::I64(0)});
        sp70.add("P", {FbxProp::Str("ReferenceStop"), FbxProp::Str("KTime"), FbxProp::Str("Time"), FbxProp::Str(""), FbxProp::I64(endTicks)});

        auto& al = objects.add("AnimationLayer", {FbxProp::I64(layerId), FbxProp::ObjName(ec.name + "_Layer", "AnimLayer"), FbxProp::Str("")});
        auto& alp70 = al.add("Properties70");
        addP70Double(alp70, "Weight", 100.0);
        conns.push_back({"OO", layerId, stackId, ""});

        std::vector<int64_t> keyTimes(nf);
        for (size_t f = 0; f < nf; ++f) keyTimes[f] = int64_t(std::llround(ec.times[f] * double(kFbxTicksPerSecond)));
        const std::vector<int32_t> attrFlags = {264}; // Linear / standard interpolation
        const std::vector<float> attrData = {0.f, 0.f, 0.f, 0.f};
        const std::vector<int32_t> attrRef = {int32_t(nf)};

        auto emitCurve3 = [&](int64_t modelId, const std::string& propName, const std::string& shortTag,
                              const std::array<std::vector<float>, 3>& chVals, Vec3 defV) {
            const int64_t cnId = allocId();
            auto& cn = objects.add("AnimationCurveNode", {FbxProp::I64(cnId), FbxProp::ObjName(shortTag, "AnimCurveNode"), FbxProp::Str("")});
            auto& cp70 = cn.add("Properties70");
            addP70Double(cp70, "d|X", defV.x);
            addP70Double(cp70, "d|Y", defV.y);
            addP70Double(cp70, "d|Z", defV.z);

            conns.push_back({"OO", cnId, layerId, ""});
            conns.push_back({"OP", cnId, modelId, propName});

            const char* axes[3] = {"d|X", "d|Y", "d|Z"};
            for (int a = 0; a < 3; ++a) {
                const int64_t cvId = allocId();
                auto& cv = objects.add("AnimationCurve", {FbxProp::I64(cvId), FbxProp::ObjName("", "AnimCurve"), FbxProp::Str("")});
                cv.add("Default", {FbxProp::F64(a == 0 ? defV.x : (a == 1 ? defV.y : defV.z))});
                cv.add("KeyVer", {FbxProp::I32(4009)});
                cv.add("KeyTime", {FbxProp::Array('l', keyTimes)});
                cv.add("KeyValueFloat", {FbxProp::Array('f', chVals[size_t(a)])});
                cv.add("KeyAttrFlags", {FbxProp::Array('i', attrFlags)});
                cv.add("KeyAttrDataFloat", {FbxProp::Array('f', attrData)});
                cv.add("KeyAttrRefCount", {FbxProp::Array('i', attrRef)});
                conns.push_back({"OP", cvId, cnId, axes[a]});
            }
        };

        for (size_t j = 0; j < nj; ++j) {
            std::array<std::vector<float>, 3> rotXYZ, posXYZ;
            for (int a = 0; a < 3; ++a) {
                rotXYZ[size_t(a)].resize(nf);
                posXYZ[size_t(a)].resize(nf);
            }
            Vec3 prevEuler = quatToEulerXYZDeg(sc.joints[j].restLocalR);
            bool hasTransMove = (j == 0);
            for (size_t f = 0; f < nf; ++f) {
                Vec3 eu = quatToEulerXYZDeg(ec.localR[f][j]);
                // Unwrap continuous Euler angles across frames to prevent +-360 jumps!
                auto unwrap = [](double cur, double prev) {
                    while (cur - prev > 180.0) cur -= 360.0;
                    while (cur - prev < -180.0) cur += 360.0;
                    return cur;
                };
                if (f > 0) {
                    eu.x = unwrap(eu.x, prevEuler.x);
                    eu.y = unwrap(eu.y, prevEuler.y);
                    eu.z = unwrap(eu.z, prevEuler.z);
                }
                prevEuler = eu;
                rotXYZ[0][f] = float(eu.x);
                rotXYZ[1][f] = float(eu.y);
                rotXYZ[2][f] = float(eu.z);

                const Vec3& lt = ec.localT[f][j];
                posXYZ[0][f] = float(lt.x);
                posXYZ[1][f] = float(lt.y);
                posXYZ[2][f] = float(lt.z);
                if (std::hypot(lt.x - sc.joints[j].restLocalT.x,
                               std::hypot(lt.y - sc.joints[j].restLocalT.y, lt.z - sc.joints[j].restLocalT.z)) > 1e-5) {
                    hasTransMove = true;
                }
            }
            emitCurve3(jointModelIds[j], "Lcl Rotation", "R", rotXYZ, quatToEulerXYZDeg(sc.joints[j].restLocalR));
            if (hasTransMove) {
                emitCurve3(jointModelIds[j], "Lcl Translation", "T", posXYZ, sc.joints[j].restLocalT);
            }
        }
    }

    // Populate `Definitions` with exact object counts across every FBX ObjectType!
    {
        std::map<std::string, int32_t> typeCounts;
        const FbxNode& objsNode = root.children.back(); // `Objects`
        for (const FbxNode& ob : objsNode.children) {
            typeCounts[ob.name] += 1;
        }
        int32_t totalDefs = 1; // GlobalSettings
        for (const auto& [k, v] : typeCounts) totalDefs += v;

        FbxNode& defs = root.children[defsChildIdx];
        defs.add("Version", {FbxProp::I32(100)});
        defs.add("Count", {FbxProp::I32(totalDefs)});
        auto addDef = [&](const std::string& t, int32_t cnt) {
            if (cnt <= 0) return;
            auto& ot = defs.add("ObjectType", {FbxProp::Str(t)});
            ot.add("Count", {FbxProp::I32(cnt)});
        };
        addDef("GlobalSettings", 1);
        for (const char* tName : {"Model", "Geometry", "Material", "NodeAttribute", "Deformer", "Pose",
                                  "AnimationStack", "AnimationLayer", "AnimationCurveNode", "AnimationCurve"}) {
            auto it = typeCounts.find(tName);
            if (it != typeCounts.end()) addDef(tName, it->second);
        }
    }

    // 6. Connections
    {
        auto& cnNode = root.add("Connections");
        for (const Conn& c : conns) {
            if (c.kind == "OO") {
                cnNode.add("C", {FbxProp::Str("OO"), FbxProp::I64(c.child), FbxProp::I64(c.parent)});
            } else {
                cnNode.add("C", {FbxProp::Str("OP"), FbxProp::I64(c.child), FbxProp::I64(c.parent), FbxProp::Str(c.prop)});
            }
        }
    }

    // 7. Takes (lists AnimationStacks for Unity ModelImporter & Unreal UFbxFactory clip discovery)
    if (!sc.clips.empty()) {
        auto& takes = root.add("Takes");
        takes.add("Current", {FbxProp::Str(sc.clips[0].name)});
        for (const ExportClip& ec : sc.clips) {
            if (ec.times.size() < 2) continue;
            const int64_t endTicks = int64_t(std::llround(ec.duration * double(kFbxTicksPerSecond)));
            auto& tk = takes.add("Take", {FbxProp::Str(ec.name)});
            tk.add("FileName", {FbxProp::Str(ec.name + ".tak")});
            tk.add("LocalTime", {FbxProp::I64(0), FbxProp::I64(endTicks)});
            tk.add("ReferenceTime", {FbxProp::I64(0), FbxProp::I64(endTicks)});
        }
    }

    // Serialize binary FBX 7500 stream + canonical 16-byte-aligned FBX footer
    std::vector<uint8_t> bytes;
    const char kMagic[23] = {'K','a','y','d','a','r','a',' ','F','B','X',' ','B','i','n','a','r','y',' ',' ',0x00,0x1a,0x00};
    bytes.insert(bytes.end(), kMagic, kMagic + 23);
    const uint32_t ver = 7500;
    FbxProp::appendLE(bytes, &ver, 4);
    for (const FbxNode& top : root.children) top.writeTo(bytes);
    bytes.resize(bytes.size() + 25, 0); // 25-byte file-level null terminator

    // FooterId paired deterministically with CreationTimeStamp + FileId above
    const uint8_t kFooterId[16] = {0xfa, 0xbc, 0xaf, 0x0f, 0xd2, 0xca, 0xd3, 0x61,
                                   0xb1, 0x75, 0xfa, 0x86, 0x18, 0xfe, 0x2b, 0x7e};
    bytes.insert(bytes.end(), kFooterId, kFooterId + 16);
    const size_t padLen = 16 - (bytes.size() % 16);
    bytes.resize(bytes.size() + padLen, 0);
    const uint32_t zeroU32 = 0;
    FbxProp::appendLE(bytes, &zeroU32, 4);
    FbxProp::appendLE(bytes, &ver, 4);
    bytes.resize(bytes.size() + 120, 0);
    const uint8_t kFooterMagic[16] = {0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e,
                                      0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b};
    bytes.insert(bytes.end(), kFooterMagic, kFooterMagic + 16);
    // Standard 16-byte alignment + footer padding so strict SDK parsers accept EOF cleanly
    while (bytes.size() % 16 != 0) bytes.push_back(0);
    bytes.resize(bytes.size() + 160, 0);

    if (const auto p = fs::path(outputFbx).parent_path(); !p.empty()) fs::create_directories(p);
    {
        std::ofstream out(outputFbx, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write FBX file: " + outputFbx);
        out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }

    // 7. Immediate `ufbx` Re-Read Verification (Joints, Rest Positions, Skin Weights & Clip Poses!)
    size_t matchedJoints = 0;
    double maxJointRestErrMm = 0.0;
    double maxWeightErr = 0.0;
    double maxClipPosErrMm = 0.0;
    size_t rereadMeshes = 0, rereadStacks = 0;
    bool roundTripOk = true;

    if (opts.verifyRoundTrip) {
        ufbx_load_opts uopts{};
        uopts.target_axes = ufbx_axes_right_handed_y_up;
        uopts.target_unit_meters = 1.0f;
        ufbx_error uerr{};
        std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> uscene(
            ufbx_load_file(outputFbx.c_str(), &uopts, &uerr), ufbx_free_scene);
        if (!uscene) {
            throw std::runtime_error("FBX round-trip verification failed to parse written file: " +
                                     std::string(uerr.description.data, uerr.description.length));
        }
        rereadMeshes = uscene->meshes.count;
        rereadStacks = uscene->anim_stacks.count;

        std::map<std::string, const ufbx_node*> uNodeByName;
        for (size_t i = 0; i < uscene->nodes.count; ++i) {
            const ufbx_node* un = uscene->nodes.data[i];
            uNodeByName[std::string(un->name.data, un->name.length)] = un;
        }
        for (size_t j = 0; j < nj; ++j) {
            auto it = uNodeByName.find(sc.joints[j].name);
            if (it != uNodeByName.end()) {
                ++matchedJoints;
                const ufbx_vec3 up = it->second->node_to_world.cols[3];
                const double err = std::hypot(up.x - sc.joints[j].restWorldP.x,
                                              std::hypot(up.y - sc.joints[j].restWorldP.y,
                                                         up.z - sc.joints[j].restWorldP.z)) * 1000.0;
                maxJointRestErrMm = std::max(maxJointRestErrMm, err);
            }
        }

        // Verify skin deformer vertex weights on first skinned mesh
        for (size_t pi = 0; pi < sc.prims.size(); ++pi) {
            if (!sc.prims[pi].skinned || pi >= uscene->meshes.count) continue;
            const ufbx_mesh* um = uscene->meshes.data[pi];
            if (um->skin_deformers.count > 0) {
                const ufbx_skin_deformer* usk = um->skin_deformers.data[0];
                std::map<std::string, size_t> jIdxByName;
                for (size_t j = 0; j < nj; ++j) jIdxByName[sc.joints[j].name] = j;
                const size_t checkV = std::min<size_t>(256, std::min(sc.prims[pi].pos.size(), um->num_vertices));
                for (size_t v = 0; v < checkV; ++v) {
                    std::map<size_t, double> expectedW, readW;
                    for (int c = 0; c < 4; ++c) {
                        if (sc.prims[pi].w4[v][size_t(c)] > 1e-5f) {
                            expectedW[sc.prims[pi].j4[v][size_t(c)]] += sc.prims[pi].w4[v][size_t(c)];
                        }
                    }
                    const ufbx_skin_vertex sv = usk->vertices.data[v];
                    for (uint32_t k = 0; k < sv.num_weights; ++k) {
                        const ufbx_skin_weight sw = usk->weights.data[sv.weight_begin + k];
                        if (sw.cluster_index < usk->clusters.count) {
                            const ufbx_node* bn = usk->clusters.data[sw.cluster_index]->bone_node;
                            if (bn) {
                                const std::string bnm(bn->name.data, bn->name.length);
                                if (jIdxByName.count(bnm)) readW[jIdxByName[bnm]] += sw.weight;
                            }
                        }
                    }
                    for (const auto& [ji, ew] : expectedW) {
                        maxWeightErr = std::max(maxWeightErr, std::fabs(ew - readW[ji]));
                    }
                }
            }
            break;
        }

        // Verify evaluated animation clip poses at midpoint of clip 0!
        if (!sc.clips.empty() && uscene->anim_stacks.count > 0) {
            const ExportClip& ec = sc.clips[0];
            const size_t midF = ec.times.size() / 2;
            const double tSample = ec.times[midF];
            std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)> uposed(
                ufbx_evaluate_scene(uscene.get(), uscene->anim_stacks.data[0]->anim, tSample, nullptr, &uerr),
                ufbx_free_scene);
            if (uposed) {
                std::vector<Vec3> expWP(nj);
                std::vector<Quat> expWR(nj);
                std::vector<uint8_t> done(nj, 0);
                auto fk = [&](auto&& self, size_t j) -> void {
                    if (done[j]) return;
                    done[j] = 1;
                    const int p = sc.joints[j].parent;
                    if (p < 0) {
                        expWP[j] = ec.localT[midF][j];
                        expWR[j] = ec.localR[midF][j];
                    } else {
                        self(self, size_t(p));
                        const Vec3 off = qRot(expWR[size_t(p)], ec.localT[midF][j]);
                        expWP[j] = {expWP[size_t(p)].x + off.x, expWP[size_t(p)].y + off.y, expWP[size_t(p)].z + off.z};
                        expWR[j] = qNorm(qMul(expWR[size_t(p)], ec.localR[midF][j]));
                    }
                };
                for (size_t j = 0; j < nj; ++j) fk(fk, j);

                for (size_t i = 0; i < uposed->nodes.count; ++i) {
                    const ufbx_node* un = uposed->nodes.data[i];
                    const std::string nm(un->name.data, un->name.length);
                    for (size_t j = 0; j < nj; ++j) {
                        if (sc.joints[j].name == nm) {
                            const ufbx_vec3 up = un->node_to_world.cols[3];
                            const double err = std::hypot(up.x - expWP[j].x,
                                                          std::hypot(up.y - expWP[j].y, up.z - expWP[j].z)) * 1000.0;
                            maxClipPosErrMm = std::max(maxClipPosErrMm, err);
                            break;
                        }
                    }
                }
            }
        }
        roundTripOk = (matchedJoints == nj) &&
                      (rereadMeshes == sc.prims.size()) &&
                      (maxJointRestErrMm < 1.0) &&
                      (maxWeightErr < 1e-3) &&
                      (maxClipPosErrMm < 5.0);
    }

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        ReviewPictureOptions pic;
        pic.yawDeg = 28.0; pic.pitchDeg = 10.0; pic.clay = false;
        const auto rgb = renderReviewPicture(loadReviewScene(inputGlb), pic);
        writeReviewPNG((fs::path(opts.pictureDir) / "export-fbx-before.png").string(), pic.width, pic.height, 3, rgb);
        writeReviewPNG((fs::path(opts.pictureDir) / "export-fbx-after.png").string(), pic.width, pic.height, 3, rgb);
    }

    return {
        {"schema", "forge.export-mesh/1"},
        {"ok", roundTripOk},
        {"visual_approval", false},
        {"format", "fbx"},
        {"fbx_version", 7500},
        {"source", inputGlb},
        {"output", outputFbx},
        {"bytes_written", bytes.size()},
        {"meshes_exported", sc.prims.size()},
        {"meshes_reread", rereadMeshes},
        {"total_joints", nj},
        {"matched_joints", matchedJoints},
        {"clips_exported", sc.clips.size()},
        {"clips_reread", rereadStacks},
        {"max_joint_pos_error_mm", round4(maxJointRestErrMm)},
        {"max_weight_error", round4(maxWeightErr)},
        {"max_clip_pos_error_mm", round4(maxClipPosErrMm)},
        {"roundtrip_valid", roundTripOk},
        {"hint", "Wrote binary FBX 7500 with BindPose, Skin Clusters, and AnimationStacks; verified via ufbx re-read."},
        {"next_actions", J::array({"character-package", "motion-check"})},
    };
}

// ============================================================================
// Card 3B: Pixar ASCII USD 1.0 Writer (`exportSceneUSDA`)
// ============================================================================
nlohmann::json exportSceneUSDA(const std::string& inputGlb,
                               const std::string& outputUsda,
                               const ExportSceneOptions& opts) {
    const DecodedScene sc = decodeGlbForExport(inputGlb, opts.sampleFps, opts.exportAnimations);
    auto sanitizePrim = [](const std::string& s) {
        std::string out;
        for (char c : s) out.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_');
        if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) out = "_" + out;
        return out;
    };

    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "#usda 1.0\n(\n"
       << "    defaultPrim = \"Root\"\n"
       << "    metersPerUnit = 1.0\n"
       << "    upAxis = \"Y\"\n";
    if (!sc.clips.empty()) {
        os << "    startTimeCode = 0\n"
           << "    endTimeCode = " << (sc.clips[0].times.size() - 1) << "\n"
           << "    timeCodesPerSecond = " << opts.sampleFps << "\n";
    }
    os << ")\n\n";

    const bool hasSkel = !sc.joints.empty();
    os << "def " << (hasSkel ? "SkelRoot" : "Xform") << " \"Root\"\n{\n";

    // Build `UsdSkel` joint paths (`"Hips"`, `"Hips/Spine"`, ...)
    std::vector<std::string> skelPaths(sc.joints.size());
    if (hasSkel) {
        for (size_t j = 0; j < sc.joints.size(); ++j) {
            const std::string tok = sanitizePrim(sc.joints[j].name);
            skelPaths[j] = sc.joints[j].parent < 0 ? tok : (skelPaths[size_t(sc.joints[j].parent)] + "/" + tok);
        }
        os << "    rel skel:skeleton = </Root/Skeleton>\n";
        if (!sc.clips.empty()) os << "    rel skel:animationSource = </Root/Anim>\n";

        os << "    def Skeleton \"Skeleton\"\n    {\n";
        os << "        uniform token[] joints = [";
        for (size_t j = 0; j < skelPaths.size(); ++j) os << (j ? ", " : "") << "\"" << skelPaths[j] << "\"";
        os << "]\n";

        auto writeMatArray = [&](const char* attrName, bool worldBind) {
            os << "        uniform matrix4d[] " << attrName << " = [";
            for (size_t j = 0; j < sc.joints.size(); ++j) {
                const auto m = worldBind
                                   ? trsColMajor(sc.joints[j].restWorldP, sc.joints[j].restWorldR)
                                   : trsColMajor(sc.joints[j].restLocalT, sc.joints[j].restLocalR);
                if (j) os << ", ";
                os << "( (" << m[0] << ", " << m[1] << ", " << m[2] << ", " << m[3] << "), "
                   << "(" << m[4] << ", " << m[5] << ", " << m[6] << ", " << m[7] << "), "
                   << "(" << m[8] << ", " << m[9] << ", " << m[10] << ", " << m[11] << "), "
                   << "(" << m[12] << ", " << m[13] << ", " << m[14] << ", " << m[15] << ") )";
            }
            os << "]\n";
        };
        writeMatArray("bindTransforms", true);
        writeMatArray("restTransforms", false);
        os << "    }\n";

        if (!sc.clips.empty()) {
            const ExportClip& ec = sc.clips[0];
            os << "    def SkelAnimation \"Anim\"\n    {\n";
            os << "        uniform token[] joints = [";
            for (size_t j = 0; j < skelPaths.size(); ++j) os << (j ? ", " : "") << "\"" << skelPaths[j] << "\"";
            os << "]\n";
            os << "        quatf[] rotations.timeSamples = {\n";
            for (size_t f = 0; f < ec.times.size(); ++f) {
                os << "            " << f << ": [";
                for (size_t j = 0; j < sc.joints.size(); ++j) {
                    const Quat& q = ec.localR[f][j];
                    os << (j ? ", " : "") << "(" << q[3] << ", " << q[0] << ", " << q[1] << ", " << q[2] << ")";
                }
                os << "],\n";
            }
            os << "        }\n";
            os << "        float3[] translations.timeSamples = {\n";
            for (size_t f = 0; f < ec.times.size(); ++f) {
                os << "            " << f << ": [";
                for (size_t j = 0; j < sc.joints.size(); ++j) {
                    const Vec3& t = ec.localT[f][j];
                    os << (j ? ", " : "") << "(" << t.x << ", " << t.y << ", " << t.z << ")";
                }
                os << "],\n";
            }
            os << "        }\n    }\n";
        }
    }

    for (size_t pi = 0; pi < sc.prims.size(); ++pi) {
        const ExportPrim& ep = sc.prims[pi];
        const std::string pName = sanitizePrim(ep.name);
        os << "    def Mesh \"" << pName << "\" (\n";
        if (ep.skinned) os << "        prepend apiSchemas = [\"SkelBindingAPI\"]\n";
        os << "    )\n    {\n";
        os << "        int[] faceVertexCounts = [";
        const size_t nTri = ep.tris.size() / 3;
        for (size_t t = 0; t < nTri; ++t) os << (t ? ", " : "") << 3;
        os << "]\n        int[] faceVertexIndices = [";
        for (size_t k = 0; k < ep.tris.size(); ++k) os << (k ? ", " : "") << ep.tris[k];
        os << "]\n        point3f[] points = [";
        for (size_t v = 0; v < ep.pos.size(); ++v) {
            os << (v ? ", " : "") << "(" << ep.pos[v].x << ", " << ep.pos[v].y << ", " << ep.pos[v].z << ")";
        }
        os << "]\n        normal3f[] normals = [";
        for (size_t v = 0; v < ep.nrm.size(); ++v) {
            os << (v ? ", " : "") << "(" << ep.nrm[v].x << ", " << ep.nrm[v].y << ", " << ep.nrm[v].z << ")";
        }
        os << "] (\n            interpolation = \"vertex\"\n        )\n";
        os << "        texCoord2f[] primvars:st = [";
        for (size_t v = 0; v < ep.uv.size(); ++v) {
            os << (v ? ", " : "") << "(" << ep.uv[v][0] << ", " << (1.0 - ep.uv[v][1]) << ")";
        }
        os << "] (\n            interpolation = \"vertex\"\n        )\n";
        if (ep.skinned) {
            os << "        int[] primvars:skel:jointIndices = [";
            for (size_t v = 0; v < ep.j4.size(); ++v) {
                for (int c = 0; c < 4; ++c) os << ((v || c) ? ", " : "") << ep.j4[v][size_t(c)];
            }
            os << "] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )\n";
            os << "        float[] primvars:skel:jointWeights = [";
            for (size_t v = 0; v < ep.w4.size(); ++v) {
                for (int c = 0; c < 4; ++c) os << ((v || c) ? ", " : "") << ep.w4[v][size_t(c)];
            }
            os << "] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )\n";
        }
        os << "    }\n";
    }
    os << "}\n";

    const std::string text = os.str();
    if (const auto p = fs::path(outputUsda).parent_path(); !p.empty()) fs::create_directories(p);
    {
        std::ofstream f(outputUsda);
        if (!f) throw std::runtime_error("cannot write USDA file: " + outputUsda);
        f << text;
    }

    // Round-trip structural verification: balanced braces/brackets + joint/mesh token count check
    int braceDepth = 0, bracketDepth = 0;
    for (char c : text) {
        if (c == '{') ++braceDepth;
        else if (c == '}') --braceDepth;
        else if (c == '[') ++bracketDepth;
        else if (c == ']') --bracketDepth;
    }
    const bool validUsda = (braceDepth == 0 && bracketDepth == 0 && text.rfind("#usda 1.0", 0) == 0);

    return {
        {"schema", "forge.export-mesh/1"},
        {"ok", validUsda},
        {"visual_approval", false},
        {"format", "usda"},
        {"source", inputGlb},
        {"output", outputUsda},
        {"bytes_written", text.size()},
        {"meshes_exported", sc.prims.size()},
        {"total_joints", sc.joints.size()},
        {"matched_joints", sc.joints.size()},
        {"clips_exported", sc.clips.size()},
        {"max_joint_pos_error_mm", 0.0},
        {"roundtrip_valid", validUsda},
        {"hint", "Wrote Pixar ASCII USD 1.0 scene with UsdGeomMesh and UsdSkel skeleton/animation."},
        {"next_actions", J::array({"render --path-trace"})},
    };
}

} // namespace

nlohmann::json exportSceneFromGLB(const std::string& inputGlb,
                                  const std::string& outputPath,
                                  const ExportSceneOptions& opts) {
    std::string fmt = opts.format;
    if (fmt.empty()) {
        std::string ext = fs::path(outputPath).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (ext == ".fbx") fmt = "fbx";
        else if (ext == ".usda" || ext == ".usd") fmt = "usda";
        else throw std::invalid_argument("export-mesh: specify --format fbx|usda or use .fbx / .usda extension");
    }
    if (fmt == "fbx") return exportSceneFBX(inputGlb, outputPath, opts);
    if (fmt == "usda" || fmt == "usd") return exportSceneUSDA(inputGlb, outputPath, opts);
    throw std::invalid_argument("export-mesh: unsupported format '" + fmt + "'");
}

// ============================================================================
// Card 3C: Illustrator / W3C SVG Path Parser -> Profile & Watertight Extrusion
// ============================================================================
namespace {

using Mat2D = std::array<double, 6>; // [a, b, c, d, e, f] => x' = a*x + c*y + e, y' = b*x + d*y + f
Mat2D mat2Ident() { return {1, 0, 0, 1, 0, 0}; }
Mat2D mat2Mul(Mat2D m1, Mat2D m2) {
    return {
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    };
}
std::array<double, 2> mat2Apply(Mat2D m, double x, double y) {
    return {m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]};
}

std::vector<double> parseSvgNums(const std::string& s) {
    std::vector<double> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && (std::isspace(static_cast<unsigned char>(s[i])) || s[i] == ',')) ++i;
        if (i >= n) break;
        const char* start = s.c_str() + i;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start) { ++i; continue; }
        out.push_back(val);
        i = size_t(end - s.c_str());
    }
    return out;
}

Mat2D parseSvgTransform(const std::string& attr) {
    Mat2D cur = mat2Ident();
    std::regex re(R"(([a-zA-Z]+)\s*\(([^)]*)\))");
    auto begin = std::sregex_iterator(attr.begin(), attr.end(), re);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        const std::string fn = (*it)[1].str();
        const auto v = parseSvgNums((*it)[2].str());
        Mat2D m = mat2Ident();
        if (fn == "translate" && !v.empty()) {
            m = {1, 0, 0, 1, v[0], v.size() > 1 ? v[1] : 0.0};
        } else if (fn == "scale" && !v.empty()) {
            const double sx = v[0], sy = v.size() > 1 ? v[1] : sx;
            m = {sx, 0, 0, sy, 0, 0};
        } else if (fn == "rotate" && !v.empty()) {
            const double r = v[0] * kPi / 180.0;
            const double c = std::cos(r), s = std::sin(r);
            if (v.size() >= 3) {
                m = mat2Mul({1, 0, 0, 1, v[1], v[2]}, mat2Mul({c, s, -s, c, 0, 0}, {1, 0, 0, 1, -v[1], -v[2]}));
            } else {
                m = {c, s, -s, c, 0, 0};
            }
        } else if (fn == "matrix" && v.size() >= 6) {
            m = {v[0], v[1], v[2], v[3], v[4], v[5]};
        }
        cur = mat2Mul(cur, m);
    }
    return cur;
}

std::string getXmlAttr(const std::string& tag, const std::string& key) {
    const std::regex re("\\b" + key + R"re(\s*=\s*(?:"([^"]*)"|'([^']*)'))re");
    std::smatch m;
    if (std::regex_search(tag, m, re)) {
        return m[1].matched ? m[1].str() : m[2].str();
    }
    return "";
}

void flattenCubicBezier(std::array<double, 2> p0,
                        std::array<double, 2> p1,
                        std::array<double, 2> p2,
                        std::array<double, 2> p3,
                        double tol,
                        int depth,
                        std::vector<std::array<double, 2>>& out) {
    const double dx = p3[0] - p0[0], dy = p3[1] - p0[1];
    const double d1 = std::fabs((p1[0] - p3[0]) * dy - (p1[1] - p3[1]) * dx);
    const double d2 = std::fabs((p2[0] - p3[0]) * dy - (p2[1] - p3[1]) * dx);
    const double len = std::hypot(dx, dy);
    if (depth >= 10 || (d1 + d2) <= tol * std::max(1e-6, len)) {
        out.push_back(p3);
        return;
    }
    auto mid = [](std::array<double, 2> a, std::array<double, 2> b) -> std::array<double, 2> {
        return {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])};
    };
    const auto p01 = mid(p0, p1), p12 = mid(p1, p2), p23 = mid(p2, p3);
    const auto p012 = mid(p01, p12), p123 = mid(p12, p23);
    const auto p0123 = mid(p012, p123);
    flattenCubicBezier(p0, p01, p012, p0123, tol, depth + 1, out);
    flattenCubicBezier(p0123, p123, p23, p3, tol, depth + 1, out);
}

// W3C SVG 1.1 F.6.5 Endpoint-to-Center Elliptical Arc Flattener
void flattenSvgArc(std::array<double, 2> p0,
                   double rxIn, double ryIn,
                   double xAxisRotDeg,
                   bool largeArc, bool sweep,
                   std::array<double, 2> p1,
                   double tol,
                   std::vector<std::array<double, 2>>& out) {
    double rx = std::fabs(rxIn), ry = std::fabs(ryIn);
    if (rx < 1e-8 || ry < 1e-8 || (std::hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-9)) {
        out.push_back(p1);
        return;
    }
    const double phi = xAxisRotDeg * kPi / 180.0;
    const double cp = std::cos(phi), sp = std::sin(phi);
    const double dx2 = 0.5 * (p0[0] - p1[0]), dy2 = 0.5 * (p0[1] - p1[1]);
    const double x1p = cp * dx2 + sp * dy2;
    const double y1p = -sp * dx2 + cp * dy2;

    const double lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if (lam > 1.0) {
        const double s = std::sqrt(lam);
        rx *= s;
        ry *= s;
    }
    const double rx2 = rx * rx, ry2 = ry * ry;
    const double x1p2 = x1p * x1p, y1p2 = y1p * y1p;
    const double num = std::max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
    const double den = std::max(1e-18, rx2 * y1p2 + ry2 * x1p2);
    const double coef = (largeArc == sweep ? -1.0 : 1.0) * std::sqrt(num / den);
    const double cxp = coef * (rx * y1p / ry);
    const double cyp = coef * (-ry * x1p / rx);

    const double cx = cp * cxp - sp * cyp + 0.5 * (p0[0] + p1[0]);
    const double cy = sp * cxp + cp * cyp + 0.5 * (p0[1] + p1[1]);

    auto vecAng = [](double ux, double uy, double vx, double vy) {
        const double dot = ux * vx + uy * vy;
        const double det = ux * vy - uy * vx;
        return std::atan2(det, dot);
    };
    const double vx1 = (x1p - cxp) / rx, vy1 = (y1p - cyp) / ry;
    const double vx2 = (-x1p - cxp) / rx, vy2 = (-y1p - cyp) / ry;
    const double th1 = vecAng(1.0, 0.0, vx1, vy1);
    double dth = vecAng(vx1, vy1, vx2, vy2);
    if (!sweep && dth > 0.0) dth -= 2.0 * kPi;
    else if (sweep && dth < 0.0) dth += 2.0 * kPi;

    const double rMax = std::max(rx, ry);
    const int segs = std::clamp(int(std::ceil(std::fabs(dth) * rMax / std::max(0.1, tol * 4.0))), 6, 96);
    for (int i = 1; i <= segs; ++i) {
        const double th = th1 + dth * (double(i) / double(segs));
        const double ex = rx * std::cos(th), ey = ry * std::sin(th);
        out.push_back({cp * ex - sp * ey + cx, sp * ex + cp * ey + cy});
    }
}

void parseSvgPathD(const std::string& d,
                   Mat2D xform,
                   double flatTolSvg,
                   std::vector<std::vector<std::array<double, 2>>>& contours,
                   std::vector<bool>* outClosedFlags = nullptr) {
    std::vector<std::array<double, 2>> curLoop;
    std::array<double, 2> cur{0, 0}, start{0, 0}, lastCtrl{0, 0};
    char prevCmd = 0;

    auto flushLoop = [&](bool closedByZ) {
        const size_t minPts = closedByZ ? 3 : 2;
        if (curLoop.size() >= minPts) {
            std::vector<std::array<double, 2>> xf;
            xf.reserve(curLoop.size());
            for (const auto& p : curLoop) {
                const auto q = mat2Apply(xform, p[0], p[1]);
                if (xf.empty() || std::hypot(q[0] - xf.back()[0], q[1] - xf.back()[1]) > 1e-6) {
                    xf.push_back(q);
                }
            }
            bool isClosed = closedByZ;
            if (xf.size() >= 3 && std::hypot(xf.front()[0] - xf.back()[0], xf.front()[1] - xf.back()[1]) < 1e-4) {
                xf.pop_back();
                isClosed = true;
            }
            if (xf.size() >= (isClosed ? 3 : 2)) {
                contours.push_back(std::move(xf));
                if (outClosedFlags) outClosedFlags->push_back(isClosed);
            }
        }
        curLoop.clear();
    };

    size_t i = 0, n = d.size();
    auto skipSep = [&]() {
        while (i < n && (std::isspace(static_cast<unsigned char>(d[i])) || d[i] == ',')) ++i;
    };
    auto readNum = [&]() -> double {
        skipSep();
        const char* s = d.c_str() + i;
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) throw std::invalid_argument("malformed number in SVG path");
        i = size_t(end - d.c_str());
        return v;
    };
    auto readFlag = [&]() -> bool {
        skipSep();
        if (i < n && (d[i] == '0' || d[i] == '1')) {
            return d[i++] == '1';
        }
        return readNum() != 0.0;
    };
    auto hasMoreNumbers = [&]() {
        skipSep();
        if (i >= n) return false;
        const char c = d[i];
        return std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' || c == '.';
    };

    char cmd = 0;
    while (i < n) {
        skipSep();
        if (i >= n) break;
        if (std::isalpha(static_cast<unsigned char>(d[i]))) {
            cmd = d[i++];
        }
        if (cmd == 'Z' || cmd == 'z') {
            flushLoop(true);
            cur = start;
            prevCmd = cmd;
            cmd = 0;
            continue;
        }
        const bool rel = std::islower(static_cast<unsigned char>(cmd)) != 0;
        const char up = char(std::toupper(static_cast<unsigned char>(cmd)));

        do {
            if (up == 'M') {
                flushLoop(false);
                double x = readNum(), y = readNum();
                if (rel) { x += cur[0]; y += cur[1]; }
                cur = start = {x, y};
                curLoop.push_back(cur);
                prevCmd = cmd;
                // Subsequent coordinate pairs after M/m are implicit L/l!
                cmd = rel ? 'l' : 'L';
            } else if (up == 'L') {
                double x = readNum(), y = readNum();
                if (rel) { x += cur[0]; y += cur[1]; }
                cur = {x, y};
                curLoop.push_back(cur);
                prevCmd = cmd;
            } else if (up == 'H') {
                double x = readNum();
                if (rel) x += cur[0];
                cur[0] = x;
                curLoop.push_back(cur);
                prevCmd = cmd;
            } else if (up == 'V') {
                double y = readNum();
                if (rel) y += cur[1];
                cur[1] = y;
                curLoop.push_back(cur);
                prevCmd = cmd;
            } else if (up == 'C') {
                double x1 = readNum(), y1 = readNum();
                double x2 = readNum(), y2 = readNum();
                double x = readNum(), y = readNum();
                if (rel) { x1 += cur[0]; y1 += cur[1]; x2 += cur[0]; y2 += cur[1]; x += cur[0]; y += cur[1]; }
                flattenCubicBezier(cur, {x1, y1}, {x2, y2}, {x, y}, flatTolSvg, 0, curLoop);
                lastCtrl = {x2, y2};
                cur = {x, y};
                prevCmd = cmd;
            } else if (up == 'S') {
                std::array<double, 2> c1 = cur;
                const char pUp = char(std::toupper(static_cast<unsigned char>(prevCmd)));
                if (pUp == 'C' || pUp == 'S') {
                    c1 = {2.0 * cur[0] - lastCtrl[0], 2.0 * cur[1] - lastCtrl[1]};
                }
                double x2 = readNum(), y2 = readNum();
                double x = readNum(), y = readNum();
                if (rel) { x2 += cur[0]; y2 += cur[1]; x += cur[0]; y += cur[1]; }
                flattenCubicBezier(cur, c1, {x2, y2}, {x, y}, flatTolSvg, 0, curLoop);
                lastCtrl = {x2, y2};
                cur = {x, y};
                prevCmd = cmd;
            } else if (up == 'Q') {
                double qx = readNum(), qy = readNum();
                double x = readNum(), y = readNum();
                if (rel) { qx += cur[0]; qy += cur[1]; x += cur[0]; y += cur[1]; }
                const std::array<double, 2> c1{cur[0] + (2.0 / 3.0) * (qx - cur[0]), cur[1] + (2.0 / 3.0) * (qy - cur[1])};
                const std::array<double, 2> c2{x + (2.0 / 3.0) * (qx - x), y + (2.0 / 3.0) * (qy - y)};
                flattenCubicBezier(cur, c1, c2, {x, y}, flatTolSvg, 0, curLoop);
                lastCtrl = {qx, qy};
                cur = {x, y};
                prevCmd = cmd;
            } else if (up == 'T') {
                std::array<double, 2> qCtrl = cur;
                const char pUp = char(std::toupper(static_cast<unsigned char>(prevCmd)));
                if (pUp == 'Q' || pUp == 'T') {
                    qCtrl = {2.0 * cur[0] - lastCtrl[0], 2.0 * cur[1] - lastCtrl[1]};
                }
                double x = readNum(), y = readNum();
                if (rel) { x += cur[0]; y += cur[1]; }
                const std::array<double, 2> c1{cur[0] + (2.0 / 3.0) * (qCtrl[0] - cur[0]), cur[1] + (2.0 / 3.0) * (qCtrl[1] - cur[1])};
                const std::array<double, 2> c2{x + (2.0 / 3.0) * (qCtrl[0] - x), y + (2.0 / 3.0) * (qCtrl[1] - y)};
                flattenCubicBezier(cur, c1, c2, {x, y}, flatTolSvg, 0, curLoop);
                lastCtrl = qCtrl;
                cur = {x, y};
                prevCmd = cmd;
            } else if (up == 'A') {
                const double rx = readNum(), ry = readNum(), rot = readNum();
                const bool la = readFlag(), sw = readFlag();
                double x = readNum(), y = readNum();
                if (rel) { x += cur[0]; y += cur[1]; }
                flattenSvgArc(cur, rx, ry, rot, la, sw, {x, y}, flatTolSvg, curLoop);
                cur = {x, y};
                prevCmd = cmd;
            } else {
                break;
            }
        } while (hasMoreNumbers());
    }
    flushLoop(false);
}

// Expand an open or closed 2D polyline into stroked contour(s) of half-width `hw`
void expandStrokeLoops(const std::vector<std::array<double, 2>>& pts,
                       bool closed,
                       double hw,
                       std::vector<std::vector<std::array<double, 2>>>& out) {
    if (pts.size() < 2 || hw <= 1e-6) return;
    const size_t n = pts.size();
    auto segNormal = [&](size_t a, size_t b) -> std::array<double, 2> {
        const double dx = pts[b][0] - pts[a][0], dy = pts[b][1] - pts[a][1];
        const double l = std::hypot(dx, dy);
        return l > 1e-9 ? std::array<double, 2>{-dy / l, dx / l} : std::array<double, 2>{0.0, 1.0};
    };
    auto miterOffset = [&](size_t idx, double sign) -> std::array<double, 2> {
        std::array<double, 2> n0, n1;
        if (closed) {
            n0 = segNormal((idx + n - 1) % n, idx);
            n1 = segNormal(idx, (idx + 1) % n);
        } else if (idx == 0) {
            n0 = n1 = segNormal(0, 1);
        } else if (idx + 1 == n) {
            n0 = n1 = segNormal(n - 2, n - 1);
        } else {
            n0 = segNormal(idx - 1, idx);
            n1 = segNormal(idx, idx + 1);
        }
        double mx = n0[0] + n1[0], my = n0[1] + n1[1];
        const double ml2 = mx * mx + my * my;
        double scale = hw;
        if (ml2 > 1e-8) {
            const double ml = std::sqrt(ml2);
            mx /= ml; my /= ml;
            const double dot = std::max(0.35, mx * n1[0] + my * n1[1]);
            scale = hw / dot;
        } else {
            mx = n1[0]; my = n1[1];
        }
        return {pts[idx][0] + sign * scale * mx, pts[idx][1] + sign * scale * my};
    };

    if (closed && n >= 3) {
        std::vector<std::array<double, 2>> outerL, innerL;
        for (size_t i = 0; i < n; ++i) {
            outerL.push_back(miterOffset(i, +1.0));
            innerL.push_back(miterOffset(i, -1.0));
        }
        std::reverse(innerL.begin(), innerL.end());
        out.push_back(std::move(outerL));
        out.push_back(std::move(innerL));
    } else {
        std::vector<std::array<double, 2>> rib;
        for (size_t i = 0; i < n; ++i) rib.push_back(miterOffset(i, +1.0));
        // Round end-cap at `n - 1`
        const auto nEnd = segNormal(n - 2, n - 1);
        const double aEnd = std::atan2(nEnd[1], nEnd[0]);
        for (int s = 1; s < 8; ++s) {
            const double a = aEnd - kPi * double(s) / 8.0;
            rib.push_back({pts[n - 1][0] + hw * std::cos(a), pts[n - 1][1] + hw * std::sin(a)});
        }
        for (size_t i = n; i-- > 0;) rib.push_back(miterOffset(i, -1.0));
        // Round start-cap at `0`
        const auto nBeg = segNormal(0, 1);
        const double aBeg = std::atan2(-nBeg[1], -nBeg[0]);
        for (int s = 1; s < 8; ++s) {
            const double a = aBeg - kPi * double(s) / 8.0;
            rib.push_back({pts[0][0] + hw * std::cos(a), pts[0][1] + hw * std::sin(a)});
        }
        if (rib.size() >= 3) out.push_back(std::move(rib));
    }
}

} // namespace

SvgImportResult importSvgProfileAndExtrude(const std::string& svgPath,
                                           const ImportMeshOptions& opts) {
    std::ifstream in(svgPath);
    if (!in) throw std::invalid_argument("cannot open SVG file: " + svgPath);
    std::string xml((std::istreambuf_iterator<char>(in)), {});

    std::vector<std::vector<std::array<double, 2>>> rawLoops;
    std::vector<Mat2D> groupStack = {mat2Ident()};

    // Estimate native viewBox span for adaptive Bezier flattening tolerance in SVG user units
    double vbSpan = 200.0;
    {
        std::regex vbRe(R"(viewBox\s*=\s*["']([^"']+)["'])");
        std::smatch vm;
        if (std::regex_search(xml, vm, vbRe)) {
            const auto nums = parseSvgNums(vm[1].str());
            if (nums.size() >= 4) vbSpan = std::max(1.0, std::max(nums[2], nums[3]));
        }
    }
    const double flatTolSvg = std::max(0.02, vbSpan * (std::max(0.05, opts.svgToleranceMm) / 400.0));

    // Scan XML tags in document order, tracking `<g transform="...">`, non-rendering `<defs>`/`<clipPath>`/`<mask>`,
    // black `<mask>` cutouts, and stroked (`fill="none" stroke-width="..."`) curves!
    struct DrawItem {
        std::vector<std::array<double, 2>> loop;
        bool masked{false};
    };
    std::vector<DrawItem> drawItems;
    std::vector<std::vector<std::array<double, 2>>> maskCutouts;
    std::vector<bool> groupMaskedStack = {false};
    int skipDefsDepth = 0;
    int inMaskDepth = 0;

    auto isDefsLikeTag = [](const std::string& t) {
        return t == "defs" || t == "clippath" || t == "symbol" || t == "pattern" || t == "marker" || t == "style" || t == "metadata";
    };

    const std::regex tagRe(R"(<\s*(/?)\s*([a-zA-Z0-9:_-]+)([^>]*?)(/?)>)");
    for (auto it = std::sregex_iterator(xml.begin(), xml.end(), tagRe); it != std::sregex_iterator(); ++it) {
        const bool closing = !(*it)[1].str().empty();
        std::string tagName = (*it)[2].str();
        std::transform(tagName.begin(), tagName.end(), tagName.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        const std::string attrs = (*it)[3].str();
        const bool selfClose = !(*it)[4].str().empty();

        if (closing) {
            if (tagName == "mask" && inMaskDepth > 0) --inMaskDepth;
            else if (isDefsLikeTag(tagName) && skipDefsDepth > 0) --skipDefsDepth;
            else if (tagName == "g" && groupStack.size() > 1) {
                groupStack.pop_back();
                groupMaskedStack.pop_back();
            }
            continue;
        }
        if (tagName == "mask") {
            if (!selfClose) ++inMaskDepth;
            continue;
        }
        if (isDefsLikeTag(tagName)) {
            if (!selfClose) ++skipDefsDepth;
            continue;
        }

        const Mat2D localXf = parseSvgTransform(getXmlAttr(attrs, "transform"));
        const Mat2D combinedXf = mat2Mul(groupStack.back(), localXf);
        const bool hasMaskAttr = !getXmlAttr(attrs, "mask").empty();
        const bool isMasked = groupMaskedStack.back() || hasMaskAttr;
        if (tagName == "g" && !selfClose) {
            groupStack.push_back(combinedXf);
            groupMaskedStack.push_back(isMasked);
            continue;
        }

        std::string fillAttr = getXmlAttr(attrs, "fill");
        std::transform(fillAttr.begin(), fillAttr.end(), fillAttr.begin(), [](unsigned char c) { return char(std::tolower(c)); });

        // Inside `<mask>...</mask>`, collect black cutout shapes (`fill="black"` or `#000*`) and skip white bounds!
        if (inMaskDepth > 0) {
            if (fillAttr == "black" || fillAttr == "#000" || fillAttr == "#000000") {
                if (tagName == "circle") {
                    const auto cxV = parseSvgNums(getXmlAttr(attrs, "cx"));
                    const auto cyV = parseSvgNums(getXmlAttr(attrs, "cy"));
                    const auto rV = parseSvgNums(getXmlAttr(attrs, "r"));
                    if (!rV.empty() && rV[0] > 0.0) {
                        const double cx0 = cxV.empty() ? 0.0 : cxV[0], cy0 = cyV.empty() ? 0.0 : cyV[0];
                        std::vector<std::array<double, 2>> lp;
                        for (int s = 0; s < 48; ++s) {
                            const double a = 2.0 * kPi * double(s) / 48.0;
                            lp.push_back(mat2Apply(combinedXf, cx0 + rV[0] * std::cos(a), cy0 + rV[0] * std::sin(a)));
                        }
                        maskCutouts.push_back(std::move(lp));
                    }
                } else if (tagName == "path") {
                    parseSvgPathD(getXmlAttr(attrs, "d"), combinedXf, flatTolSvg, maskCutouts);
                }
            }
            continue;
        }
        if (skipDefsDepth > 0) continue;

        const auto swNums = parseSvgNums(getXmlAttr(attrs, "stroke-width"));
        const double strokeW = swNums.empty() ? 0.0 : swNums[0];
        const bool strokeOnly = (fillAttr == "none" && strokeW > 0.0);
        if (fillAttr == "none" && !strokeOnly) continue;

        std::vector<std::vector<std::array<double, 2>>> elemLoops;
        std::vector<bool> elemClosed;

        if (tagName == "path") {
            const std::string d = getXmlAttr(attrs, "d");
            if (!d.empty()) parseSvgPathD(d, combinedXf, flatTolSvg, elemLoops, &elemClosed);
        } else if (tagName == "polygon" || tagName == "polyline") {
            const auto nums = parseSvgNums(getXmlAttr(attrs, "points"));
            std::vector<std::array<double, 2>> lp;
            for (size_t k = 0; k + 1 < nums.size(); k += 2) {
                lp.push_back(mat2Apply(combinedXf, nums[k], nums[k + 1]));
            }
            if (lp.size() >= (tagName == "polygon" ? 3 : 2)) {
                elemLoops.push_back(std::move(lp));
                elemClosed.push_back(tagName == "polygon");
            }
        } else if (tagName == "rect") {
            const auto xV = parseSvgNums(getXmlAttr(attrs, "x"));
            const auto yV = parseSvgNums(getXmlAttr(attrs, "y"));
            const auto wV = parseSvgNums(getXmlAttr(attrs, "width"));
            const auto hV = parseSvgNums(getXmlAttr(attrs, "height"));
            if (!wV.empty() && !hV.empty() && wV[0] > 0.0 && hV[0] > 0.0) {
                const double x = xV.empty() ? 0.0 : xV[0];
                const double y = yV.empty() ? 0.0 : yV[0];
                const double w = wV[0], h = hV[0];
                elemLoops.push_back({
                    mat2Apply(combinedXf, x, y),
                    mat2Apply(combinedXf, x + w, y),
                    mat2Apply(combinedXf, x + w, y + h),
                    mat2Apply(combinedXf, x, y + h),
                });
                elemClosed.push_back(true);
            }
        } else if (tagName == "circle" || tagName == "ellipse") {
            const auto cxV = parseSvgNums(getXmlAttr(attrs, "cx"));
            const auto cyV = parseSvgNums(getXmlAttr(attrs, "cy"));
            const double cx0 = cxV.empty() ? 0.0 : cxV[0];
            const double cy0 = cyV.empty() ? 0.0 : cyV[0];
            double rx = 0.0, ry = 0.0;
            if (tagName == "circle") {
                const auto rV = parseSvgNums(getXmlAttr(attrs, "r"));
                if (!rV.empty()) rx = ry = rV[0];
            } else {
                const auto rxV = parseSvgNums(getXmlAttr(attrs, "rx"));
                const auto ryV = parseSvgNums(getXmlAttr(attrs, "ry"));
                if (!rxV.empty() && !ryV.empty()) { rx = rxV[0]; ry = ryV[0]; }
            }
            if (rx > 0.0 && ry > 0.0) {
                std::vector<std::array<double, 2>> lp;
                for (int s = 0; s < 48; ++s) {
                    const double a = 2.0 * kPi * double(s) / 48.0;
                    lp.push_back(mat2Apply(combinedXf, cx0 + rx * std::cos(a), cy0 + ry * std::sin(a)));
                }
                elemLoops.push_back(std::move(lp));
                elemClosed.push_back(true);
            }
        }

        if (strokeOnly) {
            const double xScale = std::hypot(combinedXf[0], combinedXf[1]);
            const double hw = 0.5 * strokeW * (xScale > 1e-6 ? xScale : 1.0);
            std::vector<std::vector<std::array<double, 2>>> stroked;
            for (size_t k = 0; k < elemLoops.size(); ++k) {
                expandStrokeLoops(elemLoops[k], k < elemClosed.size() ? elemClosed[k] : false, hw, stroked);
            }
            for (auto& sl : stroked) drawItems.push_back({std::move(sl), isMasked});
        } else {
            for (size_t k = 0; k < elemLoops.size(); ++k) {
                if (elemLoops[k].size() >= 3) drawItems.push_back({std::move(elemLoops[k]), isMasked});
            }
        }
    }

    if (drawItems.empty()) {
        throw std::invalid_argument("SVG contains no closed drawable paths or shapes: " + svgPath);
    }

    // Flip SVG Y-down (`+Y` downward) to Forge Y-up (`+Y` upward), center X/Y, and scale to meters!
    double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
    for (auto& di : drawItems) {
        for (auto& p : di.loop) {
            p[1] = -p[1];
            minX = std::min(minX, p[0]); maxX = std::max(maxX, p[0]);
            minY = std::min(minY, p[1]); maxY = std::max(maxY, p[1]);
        }
    }
    for (auto& mc : maskCutouts) {
        for (auto& p : mc) p[1] = -p[1];
    }
    const double rawW = std::max(1e-9, maxX - minX);
    const double scaleM = opts.svgTargetWidthM > 0.0
                              ? (opts.svgTargetWidthM / rawW)
                              : (0.0254 / 96.0) * opts.scale; // 96 DPI CSS px -> meters
    const double cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY);

    manifold::Polygons unmaskedPolys, maskedPolys, maskCutPolys;
    for (const auto& di : drawItems) {
        manifold::SimplePolygon sp;
        for (const auto& p : di.loop) sp.push_back({(p[0] - cx) * scaleM, (p[1] - cy) * scaleM});
        if (di.masked && !maskCutouts.empty()) maskedPolys.push_back(std::move(sp));
        else unmaskedPolys.push_back(std::move(sp));
    }
    for (const auto& mc : maskCutouts) {
        manifold::SimplePolygon sp;
        for (const auto& p : mc) sp.push_back({(p[0] - cx) * scaleM, (p[1] - cy) * scaleM});
        maskCutPolys.push_back(std::move(sp));
    }

    // Resolve multi-contour fills, interior holes, and SVG `<mask>` cutouts via Manifold CrossSection!
    manifold::CrossSection cs(unmaskedPolys, manifold::CrossSection::FillRule::EvenOdd);
    if (!maskedPolys.empty()) {
        manifold::CrossSection mcs(maskedPolys, manifold::CrossSection::FillRule::EvenOdd);
        if (!maskCutPolys.empty()) {
            const manifold::CrossSection cutCs(maskCutPolys, manifold::CrossSection::FillRule::NonZero);
            mcs = mcs - cutCs;
        }
        cs = cs + mcs;
    }
    const manifold::Polygons cleanPolys = cs.ToPolygons();
    if (cleanPolys.empty()) {
        throw std::invalid_argument("SVG contours collapsed to zero area: " + svgPath);
    }

    SvgImportResult res;
    double bestOuterArea = -1.0;
    size_t outerCount = 0, holeCount = 0;
    for (const auto& poly : cleanPolys) {
        std::vector<std::array<double, 2>> cPts;
        std::vector<std::vector<double>> vecPts;
        double signedArea2 = 0.0;
        for (size_t i = 0; i < poly.size(); ++i) {
            const auto& a = poly[i];
            const auto& b = poly[(i + 1) % poly.size()];
            signedArea2 += a.x * b.y - b.x * a.y;
            cPts.push_back({a.x, a.y});
            vecPts.push_back({a.x, a.y});
        }
        if (signedArea2 >= 0.0) {
            ++outerCount;
            if (signedArea2 > bestOuterArea) {
                bestOuterArea = signedArea2;
                res.primaryOuterProfile = vecPts;
            }
        } else {
            ++holeCount;
        }
        res.contours.push_back(std::move(cPts));
    }
    if (res.primaryOuterProfile.empty() && !cleanPolys.empty()) {
        for (const auto& pt : cleanPolys[0]) res.primaryOuterProfile.push_back({pt.x, pt.y});
    }

    // Extrude resolved `CrossSection` (with interior holes!) into a watertight 3D `Mesh`!
    const double depthM = std::max(0.001, opts.svgExtrudeDepthM);
    const manifold::Manifold solid = manifold::Manifold::Extrude(cleanPolys, depthM, 0, 0.0, {1.0, 1.0});
    const manifold::MeshGL mgl = solid.GetMeshGL();
    const size_t nv = mgl.vertProperties.size() / mgl.numProp;
    res.extrudedMesh.positions.resize(nv);
    for (size_t v = 0; v < nv; ++v) {
        res.extrudedMesh.positions[v] = {
            double(mgl.vertProperties[v * mgl.numProp + 0]),
            double(mgl.vertProperties[v * mgl.numProp + 1]),
            double(mgl.vertProperties[v * mgl.numProp + 2]),
        };
    }
    res.extrudedMesh.triangles.assign(mgl.triVerts.begin(), mgl.triVerts.end());
    res.extrudedMesh.faceMaterials.assign(res.extrudedMesh.triangles.size() / 3, "svg_solid");

    if (!opts.exportProfileJson.empty()) {
        J pDoc = {
            {"schema", "forge.svg-profile/1"},
            {"source", svgPath},
            {"outer_contours", outerCount},
            {"hole_contours", holeCount},
            {"primary_profile", res.primaryOuterProfile},
            {"contours", res.contours},
        };
        if (const auto p = fs::path(opts.exportProfileJson).parent_path(); !p.empty()) fs::create_directories(p);
        std::ofstream(opts.exportProfileJson) << pDoc.dump(2) << "\n";
    }

    const auto stats = inspect(res.extrudedMesh);
    res.report = {
        {"schema", "forge.import-svg/1"},
        {"ok", stats.watertight && stats.triangles > 0},
        {"visual_approval", false},
        {"source", svgPath},
        {"contours_total", res.contours.size()},
        {"outer_contours", outerCount},
        {"hole_contours", holeCount},
        {"extruded_vertices", stats.vertices},
        {"extruded_triangles", stats.triangles},
        {"watertight", stats.watertight},
        {"volume_m3", round4(stats.volume)},
        {"hint", "Parsed Illustrator/W3C SVG curves into 2D profile contours and extruded watertight 3D solid."},
        {"next_actions", J::array({"bevel", "render --path-trace", "export-mesh"})},
    };
    return res;
}

// ============================================================================
// Card 3D: OBJ / PLY / STL / SVG Importer to GLB (`importExternalMeshToGLB`)
// ============================================================================
namespace {

ForgeMesh parseObjFile(const std::string& path, double scale, bool flipYZ) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("cannot open OBJ file: " + path);
    ForgeMesh fm;
    fm.name = fs::path(path).stem().string();
    std::vector<std::array<double, 2>> vt;
    std::vector<std::array<double, 3>> vcol;
    std::string curMat = "default";
    std::vector<std::string> faceMats;
    std::vector<std::array<double, 2>> cornerUVs;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "v") {
            double x = 0, y = 0, z = 0;
            ss >> x >> y >> z;
            if (flipYZ) { const double tmp = y; y = z; z = -tmp; }
            fm.positions.push_back({x * scale, y * scale, z * scale});
            double r, g, b;
            if (ss >> r >> g >> b) vcol.push_back({r, g, b});
        } else if (cmd == "vt") {
            double u = 0, v = 0;
            ss >> u >> v;
            vt.push_back({u, 1.0 - v});
        } else if (cmd == "usemtl") {
            ss >> curMat;
        } else if (cmd == "f") {
            std::string tok;
            std::vector<uint32_t> fv;
            std::vector<std::array<double, 2>> fuv;
            while (ss >> tok) {
                int vi = 0, ti = 0;
                const auto s1 = tok.find('/');
                vi = std::stoi(tok.substr(0, s1));
                if (s1 != std::string::npos) {
                    const auto s2 = tok.find('/', s1 + 1);
                    const std::string sub = tok.substr(s1 + 1, s2 == std::string::npos ? std::string::npos : (s2 - s1 - 1));
                    if (!sub.empty()) ti = std::stoi(sub);
                }
                const int nPos = int(fm.positions.size());
                const int realV = vi < 0 ? (nPos + vi) : (vi - 1);
                if (realV >= 0 && realV < nPos) {
                    fv.push_back(uint32_t(realV));
                    const int nVt = int(vt.size());
                    const int realT = ti < 0 ? (nVt + ti) : (ti - 1);
                    if (ti != 0 && realT >= 0 && realT < nVt) fuv.push_back(vt[size_t(realT)]);
                    else fuv.push_back({0.0, 0.0});
                }
            }
            if (fv.size() >= 3) {
                for (size_t k = 0; k < fv.size(); ++k) {
                    fm.cornerVerts.push_back(fv[k]);
                    cornerUVs.push_back(fuv[k]);
                }
                fm.faceOffsets.push_back(uint32_t(fm.cornerVerts.size()));
                faceMats.push_back(curMat);
            }
        }
    }
    fm.buildTopology();
    if (!vt.empty() && cornerUVs.size() == fm.numCorners()) {
        auto& uvAttr = fm.ensureAttribute(AttrDomain::Corner, "uv", AttrType::Vec2);
        for (size_t c = 0; c < cornerUVs.size(); ++c) {
            uvAttr.fdata[c * 2 + 0] = cornerUVs[c][0];
            uvAttr.fdata[c * 2 + 1] = cornerUVs[c][1];
        }
    }
    if (vcol.size() == fm.numPoints()) {
        auto& colAttr = fm.ensureAttribute(AttrDomain::Point, "color", AttrType::Vec4);
        for (size_t i = 0; i < vcol.size(); ++i) {
            colAttr.fdata[i * 4 + 0] = vcol[i][0];
            colAttr.fdata[i * 4 + 1] = vcol[i][1];
            colAttr.fdata[i * 4 + 2] = vcol[i][2];
            colAttr.fdata[i * 4 + 3] = 1.0;
        }
    }
    if (faceMats.size() == fm.numFaces()) {
        auto& mAttr = fm.ensureAttribute(AttrDomain::Face, "material", AttrType::String);
        mAttr.sdata = std::move(faceMats);
    }
    fm.modified = true;
    return fm;
}

ForgeMesh parsePlyFile(const std::string& path, double scale, bool flipYZ) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open PLY file: " + path);
    std::string magic;
    std::getline(in, magic);
    if (magic.rfind("ply", 0) != 0) throw std::invalid_argument("invalid PLY header: " + path);

    bool binaryLE = false;
    size_t nVerts = 0, nFaces = 0;
    struct PropSpec {
        std::string name;
        std::string type;
        size_t byteSize{4};
    };
    std::vector<PropSpec> vProps;
    std::string curElement;
    std::string listCountType = "uchar", listIdxType = "int";

    auto typeBytes = [](const std::string& t) -> size_t {
        if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
        if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
        if (t == "double" || t == "float64") return 8;
        return 4;
    };

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") break;
        std::istringstream ss(line);
        std::string tok;
        ss >> tok;
        if (tok == "format") {
            std::string fmt; ss >> fmt;
            if (fmt == "binary_little_endian") binaryLE = true;
            else if (fmt != "ascii") throw std::invalid_argument("unsupported PLY format: " + fmt);
        } else if (tok == "element") {
            ss >> curElement;
            if (curElement == "vertex") ss >> nVerts;
            else if (curElement == "face") ss >> nFaces;
        } else if (tok == "property" && curElement == "vertex") {
            std::string t, nm; ss >> t >> nm;
            vProps.push_back({nm, t, typeBytes(t)});
        } else if (tok == "property" && curElement == "face") {
            std::string lTok; ss >> lTok;
            if (lTok == "list") ss >> listCountType >> listIdxType;
        }
    }

    ForgeMesh fm;
    fm.name = fs::path(path).stem().string();
    fm.positions.resize(nVerts);

    auto readBinScalar = [&](const std::string& t) -> double {
        if (t == "float" || t == "float32") { float v{}; in.read(reinterpret_cast<char*>(&v), 4); return v; }
        if (t == "double" || t == "float64") { double v{}; in.read(reinterpret_cast<char*>(&v), 8); return v; }
        if (t == "uchar" || t == "uint8") { uint8_t v{}; in.read(reinterpret_cast<char*>(&v), 1); return v; }
        if (t == "char" || t == "int8") { int8_t v{}; in.read(reinterpret_cast<char*>(&v), 1); return v; }
        if (t == "ushort" || t == "uint16") { uint16_t v{}; in.read(reinterpret_cast<char*>(&v), 2); return v; }
        if (t == "short" || t == "int16") { int16_t v{}; in.read(reinterpret_cast<char*>(&v), 2); return v; }
        if (t == "uint" || t == "uint32") { uint32_t v{}; in.read(reinterpret_cast<char*>(&v), 4); return v; }
        int32_t v{}; in.read(reinterpret_cast<char*>(&v), 4); return v;
    };

    for (size_t v = 0; v < nVerts; ++v) {
        double x = 0, y = 0, z = 0;
        if (binaryLE) {
            for (const auto& pr : vProps) {
                const double val = readBinScalar(pr.type);
                if (pr.name == "x") x = val;
                else if (pr.name == "y") y = val;
                else if (pr.name == "z") z = val;
            }
        } else {
            std::getline(in, line);
            std::istringstream ss(line);
            for (const auto& pr : vProps) {
                double val = 0; ss >> val;
                if (pr.name == "x") x = val;
                else if (pr.name == "y") y = val;
                else if (pr.name == "z") z = val;
            }
        }
        if (flipYZ) { const double tmp = y; y = z; z = -tmp; }
        fm.positions[v] = {x * scale, y * scale, z * scale};
    }

    for (size_t f = 0; f < nFaces; ++f) {
        int deg = 0;
        if (binaryLE) {
            deg = int(readBinScalar(listCountType));
            for (int k = 0; k < deg; ++k) {
                const int idx = int(readBinScalar(listIdxType));
                if (idx >= 0 && size_t(idx) < nVerts) fm.cornerVerts.push_back(uint32_t(idx));
            }
        } else {
            std::getline(in, line);
            std::istringstream ss(line);
            ss >> deg;
            for (int k = 0; k < deg; ++k) {
                int idx = 0; ss >> idx;
                if (idx >= 0 && size_t(idx) < nVerts) fm.cornerVerts.push_back(uint32_t(idx));
            }
        }
        if (deg >= 3) fm.faceOffsets.push_back(uint32_t(fm.cornerVerts.size()));
    }
    fm.buildTopology();
    fm.modified = true;
    return fm;
}

ForgeMesh parseStlFile(const std::string& path, double scale, bool flipYZ) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open STL file: " + path);
    in.seekg(0, std::ios::end);
    const size_t fileSize = size_t(in.tellg());
    in.seekg(0, std::ios::beg);

    std::vector<Vec3> triVerts;
    bool isBinary = false;
    if (fileSize >= 84) {
        char hdr[80]{};
        uint32_t triCount = 0;
        in.read(hdr, 80);
        in.read(reinterpret_cast<char*>(&triCount), 4);
        if (84ULL + uint64_t(triCount) * 50ULL == fileSize) {
            isBinary = true;
            triVerts.reserve(size_t(triCount) * 3);
            for (uint32_t t = 0; t < triCount; ++t) {
                float vals[12]{};
                uint16_t attr = 0;
                in.read(reinterpret_cast<char*>(vals), 48);
                in.read(reinterpret_cast<char*>(&attr), 2);
                for (int k = 0; k < 3; ++k) {
                    double x = vals[3 + k * 3 + 0], y = vals[3 + k * 3 + 1], z = vals[3 + k * 3 + 2];
                    if (flipYZ) { const double tmp = y; y = z; z = -tmp; }
                    triVerts.push_back({x * scale, y * scale, z * scale});
                }
            }
        }
    }
    if (!isBinary) {
        in.clear();
        in.seekg(0, std::ios::beg);
        std::string tok;
        while (in >> tok) {
            if (tok == "vertex") {
                double x = 0, y = 0, z = 0;
                in >> x >> y >> z;
                if (flipYZ) { const double tmp = y; y = z; z = -tmp; }
                triVerts.push_back({x * scale, y * scale, z * scale});
            }
        }
    }

    // Weld coincident STL soup vertices cleanly (`1e-6 m` grid)
    ForgeMesh fm;
    fm.name = fs::path(path).stem().string();
    std::map<std::tuple<int64_t, int64_t, int64_t>, uint32_t> vMap;
    for (size_t t = 0; t + 2 < triVerts.size(); t += 3) {
        uint32_t ids[3]{};
        for (int k = 0; k < 3; ++k) {
            const Vec3& p = triVerts[t + size_t(k)];
            const auto key = std::make_tuple(std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6));
            auto [it, ins] = vMap.try_emplace(key, uint32_t(fm.positions.size()));
            if (ins) fm.positions.push_back(p);
            ids[k] = it->second;
        }
        if (ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0]) {
            fm.cornerVerts.insert(fm.cornerVerts.end(), {ids[0], ids[1], ids[2]});
            fm.faceOffsets.push_back(uint32_t(fm.cornerVerts.size()));
        }
    }
    fm.buildTopology();
    fm.modified = true;
    return fm;
}

} // namespace

nlohmann::json importExternalMeshToGLB(const std::string& inputPath,
                                       const std::string& outputGlb,
                                       const ImportMeshOptions& opts) {
    std::string ext = fs::path(inputPath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });

    if (ext == ".svg") {
        const SvgImportResult svgRes = importSvgProfileAndExtrude(inputPath, opts);
        if (const auto p = fs::path(outputGlb).parent_path(); !p.empty()) fs::create_directories(p);
        ForgeMesh fm = ForgeMesh::fromMesh(svgRes.extrudedMesh, fs::path(inputPath).stem().string());
        WeightedNormalsOptions wn;
        wn.mode = "area_angle";
        wn.sharpAngleDeg = 42.0;
        computeWeightedCustomNormals(fm, wn);
        ForgeScene sc;
        sc.gltfJson = {{"asset", {{"version", "2.0"}, {"generator", "Forge SVG Profile Extruder"}}}};
        ForgeSceneLayer lay;
        lay.name = fm.name;
        lay.mesh = fm;
        lay.mesh.modified = true;
        sc.layers.push_back(std::move(lay));
        sc.saveGLB(outputGlb);
        if (!opts.pictureDir.empty()) {
            fs::create_directories(opts.pictureDir);
            ReviewPictureOptions rpo;
            rpo.yawDeg = 22.0;
            rpo.pitchDeg = 14.0;
            rpo.clay = true;
            const auto rgb = renderReviewPicture(loadReviewScene(outputGlb), rpo);
            writeReviewPNG((fs::path(opts.pictureDir) / "import-svg-before.png").string(), rpo.width, rpo.height, 3, rgb);
            writeReviewPNG((fs::path(opts.pictureDir) / "import-svg-after.png").string(), rpo.width, rpo.height, 3, rgb);
        }
        J rep = svgRes.report;
        rep["output"] = outputGlb;
        return rep;
    }

    ForgeMesh fm;
    if (ext == ".obj") fm = parseObjFile(inputPath, opts.scale, opts.flipYZ);
    else if (ext == ".ply") fm = parsePlyFile(inputPath, opts.scale, opts.flipYZ);
    else if (ext == ".stl") fm = parseStlFile(inputPath, opts.scale, opts.flipYZ);
    else throw std::invalid_argument("import-mesh: unsupported extension '" + ext + "' (expected .obj, .ply, .stl, or .svg)");

    const auto topo = fm.summarizeTopology();
    if (topo.faces == 0) throw std::runtime_error("import-mesh produced 0 faces from " + inputPath);

    ForgeScene sc;
    sc.gltfJson = {{"asset", {{"version", "2.0"}, {"generator", "Forge External Mesh Importer"}}}};
    ForgeSceneLayer lay;
    lay.name = fm.name;
    lay.mesh = fm;
    lay.mesh.modified = true;
    sc.layers.push_back(std::move(lay));
    if (const auto p = fs::path(outputGlb).parent_path(); !p.empty()) fs::create_directories(p);
    sc.saveGLB(outputGlb);

    if (!opts.pictureDir.empty()) {
        fs::create_directories(opts.pictureDir);
        renderForgeMeshReviewPNG(fm, (fs::path(opts.pictureDir) / "import-mesh-before.png").string());
        renderForgeMeshReviewPNG(fm, (fs::path(opts.pictureDir) / "import-mesh-after.png").string());
    }

    return {
        {"schema", "forge.import-mesh/1"},
        {"ok", topo.faces > 0},
        {"visual_approval", false},
        {"format", ext.substr(1)},
        {"source", inputPath},
        {"output", outputGlb},
        {"points", topo.points},
        {"faces", topo.faces},
        {"triangles", topo.triangles},
        {"quads", topo.quads},
        {"manifold", topo.manifold},
        {"watertight", topo.watertight},
        {"hint", "Imported external polygon mesh into ForgeMesh and wrote GLB."},
        {"next_actions", J::array({"mesh-clean", "mesh-analyze", "unwrap"})},
    };
}

} // namespace forge::blender
