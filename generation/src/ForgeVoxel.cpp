// Clean-room sparse voxel engine (`ForgeVoxel`), native `.vox` RIFF codec, SDF/CSG brushes,
// Mikola Lysenko greedy quad mesher with voxel AO, multi-material glTF 2.0 export, and mesh voxelizer.
#include "forge/blender/ForgeVoxel.hpp"
#include "GlbEdit.hpp"
#include "forge/Portable.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// Published MagicaVoxel default 256-color palette (ephtracy/voxel-model public spec, ABGR uint32 entries).
// Entry `i` here maps to voxel color index `i + 1` (`1..255`), matching the `.vox` `RGBA` chunk layout.
constexpr uint32_t kDefaultVoxPaletteABGR[256] = {
    0x00000000, 0xffffffff, 0xffccffff, 0xff99ffff, 0xff66ffff, 0xff33ffff, 0xff00ffff, 0xffffccff,
    0xffccccff, 0xff99ccff, 0xff66ccff, 0xff33ccff, 0xff00ccff, 0xffff99ff, 0xffcc99ff, 0xff9999ff,
    0xff6699ff, 0xff3399ff, 0xff0099ff, 0xffff66ff, 0xffcc66ff, 0xff9966ff, 0xff6666ff, 0xff3366ff,
    0xff0066ff, 0xffff33ff, 0xffcc33ff, 0xff9933ff, 0xff6633ff, 0xff3333ff, 0xff0033ff, 0xffff00ff,
    0xffcc00ff, 0xff9900ff, 0xff6600ff, 0xff3300ff, 0xff0000ff, 0xffffffcc, 0xffccffcc, 0xff99ffcc,
    0xff66ffcc, 0xff33ffcc, 0xff00ffcc, 0xffffcccc, 0xffcccccc, 0xff99cccc, 0xff66cccc, 0xff33cccc,
    0xff00cccc, 0xffff99cc, 0xffcc99cc, 0xff9999cc, 0xff6699cc, 0xff3399cc, 0xff0099cc, 0xffff66cc,
    0xffcc66cc, 0xff9966cc, 0xff6666cc, 0xff3366cc, 0xff0066cc, 0xffff33cc, 0xffcc33cc, 0xff9933cc,
    0xff6633cc, 0xff3333cc, 0xff0033cc, 0xffff00cc, 0xffcc00cc, 0xff9900cc, 0xff6600cc, 0xff3300cc,
    0xff0000cc, 0xffffff99, 0xffccff99, 0xff99ff99, 0xff66ff99, 0xff33ff99, 0xff00ff99, 0xffffcc99,
    0xffcccc99, 0xff99cc99, 0xff66cc99, 0xff33cc99, 0xff00cc99, 0xffff9999, 0xffcc9999, 0xff999999,
    0xff669999, 0xff339999, 0xff009999, 0xffff6699, 0xffcc6699, 0xff996699, 0xff666699, 0xff336699,
    0xff006699, 0xffff3399, 0xffcc3399, 0xff993399, 0xff663399, 0xff333399, 0xff003399, 0xffff0099,
    0xffcc0099, 0xff990099, 0xff660099, 0xff330099, 0xff000099, 0xffffff66, 0xffccff66, 0xff99ff66,
    0xff66ff66, 0xff33ff66, 0xff00ff66, 0xffffcc66, 0xffcccc66, 0xff99cc66, 0xff66cc66, 0xff33cc66,
    0xff00cc66, 0xffff9966, 0xffcc9966, 0xff999966, 0xff669966, 0xff339966, 0xff009966, 0xffff6666,
    0xffcc6666, 0xff996666, 0xff666666, 0xff336666, 0xff006666, 0xffff3366, 0xffcc3366, 0xff993366,
    0xff663366, 0xff333366, 0xff003366, 0xffff0066, 0xffcc0066, 0xff990066, 0xff660066, 0xff330066,
    0xff000066, 0xffffff33, 0xffccff33, 0xff99ff33, 0xff66ff33, 0xff33ff33, 0xff00ff33, 0xffffcc33,
    0xffcccc33, 0xff99cc33, 0xff66cc33, 0xff33cc33, 0xff00cc33, 0xffff9933, 0xffcc9933, 0xff999933,
    0xff669933, 0xff339933, 0xff009933, 0xffff6633, 0xffcc6633, 0xff996633, 0xff666633, 0xff336633,
    0xff006633, 0xffff3333, 0xffcc3333, 0xff993333, 0xff663333, 0xff333333, 0xff003333, 0xffff0033,
    0xffcc0033, 0xff990033, 0xff660033, 0xff330033, 0xff000033, 0xffffff00, 0xffccff00, 0xff99ff00,
    0xff66ff00, 0xff33ff00, 0xff00ff00, 0xffffcc00, 0xffcccc00, 0xff99cc00, 0xff66cc00, 0xff33cc00,
    0xff00cc00, 0xffff9900, 0xffcc9900, 0xff999900, 0xff669900, 0xff339900, 0xff009900, 0xffff6600,
    0xffcc6600, 0xff996600, 0xff666600, 0xff336600, 0xff006600, 0xffff3300, 0xffcc3300, 0xff993300,
    0xff663300, 0xff333300, 0xff003300, 0xffff0000, 0xffcc0000, 0xff990000, 0xff660000, 0xff330000,
    0xff0000ee, 0xff0000dd, 0xff0000bb, 0xff0000aa, 0xff000088, 0xff000077, 0xff000055, 0xff000044,
    0xff000022, 0xff000011, 0xff00ee00, 0xff00dd00, 0xff00bb00, 0xff00aa00, 0xff008800, 0xff007700,
    0xff005500, 0xff004400, 0xff002200, 0xff001100, 0xffee0000, 0xffdd0000, 0xffbb0000, 0xffaa0000,
    0xff880000, 0xff770000, 0xff550000, 0xff440000, 0xff220000, 0xff110000, 0xffeeeeee, 0xffdddddd,
    0xffbbbbbb, 0xffaaaaaa, 0xff888888, 0xff777777, 0xff555555, 0xff444444, 0xff222222, 0xff111111,
};

inline float srgbToLinear(uint8_t c) {
    return std::pow(std::clamp(float(c) / 255.0f, 0.0f, 1.0f), 2.2f);
}

inline uint8_t linearToSrgb(float v) {
    const float s = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / 2.2f);
    return uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
}

inline Vec3 toVec3(const J& a, Vec3 def = {0, 0, 0}) {
    if (!a.is_array() || a.size() < 3) return def;
    return {a[0].get<double>(), a[1].get<double>(), a[2].get<double>()};
}

inline VoxelCsgOp parseCsgOp(const std::string& s) {
    if (s == "subtract" || s == "carve" || s == "erase") return VoxelCsgOp::Subtract;
    if (s == "intersect" || s == "clip") return VoxelCsgOp::Intersect;
    if (s == "paint" || s == "recolor") return VoxelCsgOp::Paint;
    return VoxelCsgOp::Union;
}

inline std::array<uint8_t, 4> parseColorJson(const J& v) {
    if (v.is_string()) {
        std::string h = v.get<std::string>();
        if (!h.empty() && h[0] == '#') h.erase(0, 1);
        if (h.size() == 6 || h.size() == 8) {
            auto hex2 = [&](size_t off) -> uint8_t {
                return uint8_t(std::stoul(h.substr(off, 2), nullptr, 16));
            };
            return {hex2(0), hex2(2), hex2(4), h.size() == 8 ? hex2(6) : uint8_t(255)};
        }
    }
    if (v.is_array() && v.size() >= 3) {
        auto comp = [&](size_t i) -> uint8_t {
            const double d = v[i].get<double>();
            if (d <= 1.0 && (v[0].is_number_float() || v[1].is_number_float() || v[2].is_number_float())) {
                return uint8_t(std::clamp(int(std::lround(d * 255.0)), 0, 255));
            }
            return uint8_t(std::clamp(int(std::lround(d)), 0, 255));
        };
        return {comp(0), comp(1), comp(2), v.size() >= 4 ? comp(3) : uint8_t(255)};
    }
    return {200, 200, 200, 255};
}

// Generic SDF brush applier over integer bounding box `[bMin, bMax]`.
template <class SdfFn>
size_t applySdfBrush(VoxelGrid& grid,
                     std::array<int32_t, 3> bMin,
                     std::array<int32_t, 3> bMax,
                     VoxelCsgOp op,
                     uint8_t color,
                     SdfFn&& sdf) {
    size_t touched = 0;
    if (op == VoxelCsgOp::Intersect) {
        std::vector<std::tuple<int32_t, int32_t, int32_t, uint8_t>> toEraseOrPaint;
        grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t cur) {
            const double d = sdf(Vec3{double(x) + 0.5, double(y) + 0.5, double(z) + 0.5});
            if (d > 0.0) {
                toEraseOrPaint.emplace_back(x, y, z, uint8_t(0));
            } else if (color != 0 && cur != color) {
                toEraseOrPaint.emplace_back(x, y, z, color);
            }
        });
        for (const auto& [x, y, z, c] : toEraseOrPaint) {
            grid.set(x, y, z, c);
            ++touched;
        }
        return touched;
    }

    for (int32_t z = bMin[2]; z <= bMax[2]; ++z) {
        for (int32_t y = bMin[1]; y <= bMax[1]; ++y) {
            for (int32_t x = bMin[0]; x <= bMax[0]; ++x) {
                if (sdf(Vec3{double(x) + 0.5, double(y) + 0.5, double(z) + 0.5}) > 0.0) continue;
                if (op == VoxelCsgOp::Union) {
                    if (color != 0) {
                        grid.set(x, y, z, color);
                        ++touched;
                    }
                } else if (op == VoxelCsgOp::Subtract) {
                    if (grid.get(x, y, z) != 0) {
                        grid.set(x, y, z, 0);
                        ++touched;
                    }
                } else if (op == VoxelCsgOp::Paint) {
                    if (color != 0 && grid.get(x, y, z) != 0) {
                        grid.set(x, y, z, color);
                        ++touched;
                    }
                }
            }
        }
    }
    return touched;
}

// Binary stream helpers for `.vox` RIFF parsing & writing
struct BinReader {
    const uint8_t* data{};
    size_t size{};
    size_t pos{};

    bool ok(size_t n) const { return pos + n <= size; }
    int32_t readI32() {
        if (!ok(4)) throw std::runtime_error("unexpected EOF reading .vox int32");
        int32_t v = 0;
        std::memcpy(&v, data + pos, 4);
        pos += 4;
        return v;
    }
    uint8_t readU8() {
        if (!ok(1)) throw std::runtime_error("unexpected EOF reading .vox uint8");
        return data[pos++];
    }
    float readF32() {
        if (!ok(4)) throw std::runtime_error("unexpected EOF reading .vox float");
        float v = 0.0f;
        std::memcpy(&v, data + pos, 4);
        pos += 4;
        return v;
    }
    std::string readTag() {
        if (!ok(4)) throw std::runtime_error("unexpected EOF reading .vox tag");
        std::string s(reinterpret_cast<const char*>(data + pos), 4);
        pos += 4;
        return s;
    }
    std::string readVoxString() {
        const int32_t len = readI32();
        if (len < 0 || !ok(size_t(len))) throw std::runtime_error("invalid .vox string length");
        std::string s(reinterpret_cast<const char*>(data + pos), size_t(len));
        pos += size_t(len);
        return s;
    }
    std::map<std::string, std::string> readVoxDict() {
        std::map<std::string, std::string> d;
        const int32_t n = readI32();
        if (n < 0 || n > 65536) throw std::runtime_error("invalid .vox dict size");
        for (int32_t i = 0; i < n; ++i) {
            std::string k = readVoxString();
            std::string v = readVoxString();
            d[std::move(k)] = std::move(v);
        }
        return d;
    }
};

struct BinWriter {
    std::vector<uint8_t> buf;

    void writeBytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    void writeTag(const char tag[4]) { writeBytes(tag, 4); }
    void writeI32(int32_t v) { writeBytes(&v, 4); }
    void writeU8(uint8_t v) { buf.push_back(v); }
    void writeVoxString(const std::string& s) {
        writeI32(int32_t(s.size()));
        if (!s.empty()) writeBytes(s.data(), s.size());
    }
    void writeVoxDict(const std::vector<std::pair<std::string, std::string>>& pairs) {
        writeI32(int32_t(pairs.size()));
        for (const auto& [k, v] : pairs) {
            writeVoxString(k);
            writeVoxString(v);
        }
    }
    void writeChunk(const char tag[4], const std::vector<uint8_t>& content, const std::vector<uint8_t>& children = {}) {
        writeTag(tag);
        writeI32(int32_t(content.size()));
        writeI32(int32_t(children.size()));
        if (!content.empty()) writeBytes(content.data(), content.size());
        if (!children.empty()) writeBytes(children.data(), children.size());
    }
};

std::string fmtFloat(float v) {
    std::ostringstream oss;
    oss.precision(5);
    oss << v;
    return oss.str();
}

std::array<std::array<int32_t, 3>, 3> matMul3i(const std::array<std::array<int32_t, 3>, 3>& a,
                                               const std::array<std::array<int32_t, 3>, 3>& b) {
    std::array<std::array<int32_t, 3>, 3> out{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[size_t(r)][size_t(c)] = a[size_t(r)][0] * b[0][size_t(c)] + a[size_t(r)][1] * b[1][size_t(c)] + a[size_t(r)][2] * b[2][size_t(c)];
    return out;
}

std::array<int32_t, 3> matVec3i(const std::array<std::array<int32_t, 3>, 3>& m, const std::array<int32_t, 3>& v) {
    return {m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
}

// Emitted quad representation from Mikola Lysenko greedy mesher (in native `.vox` Z-up integer space)
struct EmittedQuad {
    std::array<std::array<double, 3>, 4> corners; // CCW outward order in `.vox` Z-up coordinates
    std::array<double, 3> normal;                 // outward unit normal in `.vox` Z-up coordinates
    std::array<uint8_t, 4> ao;                    // per-corner AO level [0..3]
    uint8_t colorIndex{1};
};

// Core greedy / culled mesher operating on any sparse `VoxelGrid`
std::vector<EmittedQuad> meshVoxelGridQuads(const VoxelGrid& grid,
                                            const VoxelPalette& palette,
                                            bool greedy,
                                            bool computeAO,
                                            size_t& outRawVisibleFaces) {
    outRawVisibleFaces = 0;
    std::vector<EmittedQuad> quads;
    std::array<int32_t, 3> bMin{}, bMax{};
    if (!grid.bounds(bMin, bMax)) return quads;

    auto isTransparent = [&](uint8_t c) -> bool {
        return c != 0 && palette.materials[c].type == VoxelMatType::Glass;
    };
    auto isOccluder = [&](int32_t x, int32_t y, int32_t z) -> int {
        const uint8_t c = grid.get(x, y, z);
        if (c == 0) return 0;
        const VoxelMatType t = palette.materials[c].type;
        return (t == VoxelMatType::Glass || t == VoxelMatType::Emit) ? 0 : 1;
    };

    // Cyclic right-handed axes: (0,1,2), (1,2,0), (2,0,1) -> e_u x e_v = +e_axis!
    for (int axis = 0; axis < 3; ++axis) {
        const int uAxis = (axis + 1) % 3;
        const int vAxis = (axis + 2) % 3;
        const int32_t aMin = bMin[size_t(axis)], aMax = bMax[size_t(axis)];
        const int32_t uMin = bMin[size_t(uAxis)], uMax = bMax[size_t(uAxis)];
        const int32_t vMin = bMin[size_t(vAxis)], vMax = bMax[size_t(vAxis)];
        const int32_t uLen = uMax - uMin + 1;
        const int32_t vLen = vMax - vMin + 1;

        std::vector<uint32_t> mask(size_t(uLen) * size_t(vLen), 0u);

        for (int dir : {-1, +1}) {
            for (int32_t a = aMin; a <= aMax; ++a) {
                std::fill(mask.begin(), mask.end(), 0u);
                bool anyInSlice = false;

                for (int32_t iv = 0; iv < vLen; ++iv) {
                    const int32_t v = vMin + iv;
                    for (int32_t iu = 0; iu < uLen; ++iu) {
                        const int32_t u = uMin + iu;
                        int32_t p[3]{};
                        p[axis] = a;
                        p[uAxis] = u;
                        p[vAxis] = v;
                        const uint8_t cSelf = grid.get(p[0], p[1], p[2]);
                        if (cSelf == 0) continue;

                        int32_t np[3] = {p[0], p[1], p[2]};
                        np[axis] += dir;
                        const uint8_t cNbr = grid.get(np[0], np[1], np[2]);

                        // Face visibility rules:
                        //   - Opaque facing air OR facing glass -> visible!
                        //   - Glass facing air OR facing different glass material -> visible!
                        //   - Glass facing opaque -> culled (opaque face is already drawn; avoids coplanar Z-fighting!)
                        //   - Glass facing same glass material -> culled (crystal-clear contiguous volume!)
                        bool visible = false;
                        const bool selfGlass = isTransparent(cSelf);
                        if (!selfGlass) {
                            visible = (cNbr == 0) || isTransparent(cNbr);
                        } else {
                            visible = (cNbr == 0) || (isTransparent(cNbr) && cNbr != cSelf);
                        }
                        if (!visible) continue;

                        ++outRawVisibleFaces;
                        anyInSlice = true;

                        uint8_t ao00 = 3, ao10 = 3, ao11 = 3, ao01 = 3;
                        const VoxelMatType selfType = palette.materials[cSelf].type;
                        if (computeAO && selfType != VoxelMatType::Glass && selfType != VoxelMatType::Emit) {
                            auto cornerAO = [&](int su, int sv) -> uint8_t {
                                int32_t q1[3] = {np[0], np[1], np[2]};
                                q1[uAxis] += su;
                                int32_t q2[3] = {np[0], np[1], np[2]};
                                q2[vAxis] += sv;
                                int32_t qc[3] = {np[0], np[1], np[2]};
                                qc[uAxis] += su;
                                qc[vAxis] += sv;
                                const int s1 = isOccluder(q1[0], q1[1], q1[2]);
                                const int s2 = isOccluder(q2[0], q2[1], q2[2]);
                                const int cr = isOccluder(qc[0], qc[1], qc[2]);
                                return uint8_t((s1 && s2) ? 0 : (3 - (s1 + s2 + cr)));
                            };
                            ao00 = cornerAO(-1, -1);
                            ao10 = cornerAO(+1, -1);
                            ao11 = cornerAO(+1, +1);
                            ao01 = cornerAO(-1, +1);
                        }
                        // Pack non-zero key: bits [0..7]=color, [8..9]=ao00, [10..11]=ao10, [12..13]=ao11, [14..15]=ao01
                        const uint32_t key = uint32_t(cSelf) | (uint32_t(ao00) << 8) | (uint32_t(ao10) << 10) |
                                             (uint32_t(ao11) << 12) | (uint32_t(ao01) << 14);
                        mask[size_t(iv * uLen + iu)] = key;
                    }
                }
                if (!anyInSlice) continue;

                const double planeCoord = double(a + (dir > 0 ? 1 : 0));
                std::array<double, 3> nrm{0.0, 0.0, 0.0};
                nrm[size_t(axis)] = double(dir);

                for (int32_t iv = 0; iv < vLen; ++iv) {
                    for (int32_t iu = 0; iu < uLen;) {
                        const uint32_t key = mask[size_t(iv * uLen + iu)];
                        if (key == 0u) {
                            ++iu;
                            continue;
                        }
                        int32_t w = 1, h = 1;
                        if (greedy) {
                            while (iu + w < uLen && mask[size_t(iv * uLen + (iu + w))] == key) ++w;
                            bool done = false;
                            while (iv + h < vLen && !done) {
                                for (int32_t k = 0; k < w; ++k) {
                                    if (mask[size_t((iv + h) * uLen + (iu + k))] != key) {
                                        done = true;
                                        break;
                                    }
                                }
                                if (!done) ++h;
                            }
                        }
                        for (int32_t dy = 0; dy < h; ++dy)
                            for (int32_t dx = 0; dx < w; ++dx) mask[size_t((iv + dy) * uLen + (iu + dx))] = 0u;

                        const double u0 = double(uMin + iu);
                        const double u1 = double(uMin + iu + w);
                        const double v0 = double(vMin + iv);
                        const double v1 = double(vMin + iv + h);

                        auto makePt = [&](double uu, double vv) {
                            std::array<double, 3> pt{0.0, 0.0, 0.0};
                            pt[size_t(axis)] = planeCoord;
                            pt[size_t(uAxis)] = uu;
                            pt[size_t(vAxis)] = vv;
                            return pt;
                        };

                        EmittedQuad q;
                        q.normal = nrm;
                        q.colorIndex = uint8_t(key & 0xFFu);
                        const uint8_t a00 = uint8_t((key >> 8) & 3u);
                        const uint8_t a10 = uint8_t((key >> 10) & 3u);
                        const uint8_t a11 = uint8_t((key >> 12) & 3u);
                        const uint8_t a01 = uint8_t((key >> 14) & 3u);
                        if (dir > 0) {
                            q.corners = {makePt(u0, v0), makePt(u1, v0), makePt(u1, v1), makePt(u0, v1)};
                            q.ao = {a00, a10, a11, a01};
                        } else {
                            q.corners = {makePt(u0, v0), makePt(u0, v1), makePt(u1, v1), makePt(u1, v0)};
                            q.ao = {a00, a01, a11, a10};
                        }
                        quads.push_back(q);
                        iu += w;
                    }
                }
            }
        }
    }
    return quads;
}

// Tomas Akenine-Möller (2001) Triangle-AABB Separating Axis Theorem intersection test
bool triIntersectsUnitBox(Vec3 v0, Vec3 v1, Vec3 v2, Vec3 boxCenter, double halfExt) {
    v0 = v0 - boxCenter;
    v1 = v1 - boxCenter;
    v2 = v2 - boxCenter;
    const Vec3 e0 = v1 - v0;
    const Vec3 e1 = v2 - v1;
    const Vec3 e2 = v0 - v2;

    auto axisTest = [&](double ax, double ay, double az) -> bool {
        const double p0 = ax * v0.x + ay * v0.y + az * v0.z;
        const double p1 = ax * v1.x + ay * v1.y + az * v1.z;
        const double p2 = ax * v2.x + ay * v2.y + az * v2.z;
        const double r = halfExt * (std::fabs(ax) + std::fabs(ay) + std::fabs(az));
        const double mn = std::min({p0, p1, p2});
        const double mx = std::max({p0, p1, p2});
        return !(mn > r || mx < -r);
    };

    // 3 AABB face normals
    if (std::min({v0.x, v1.x, v2.x}) > halfExt || std::max({v0.x, v1.x, v2.x}) < -halfExt) return false;
    if (std::min({v0.y, v1.y, v2.y}) > halfExt || std::max({v0.y, v1.y, v2.y}) < -halfExt) return false;
    if (std::min({v0.z, v1.z, v2.z}) > halfExt || std::max({v0.z, v1.z, v2.z}) < -halfExt) return false;

    // 9 edge x box-axis cross products
    const Vec3 edges[3] = {e0, e1, e2};
    for (const Vec3& e : edges) {
        if (!axisTest(0.0, -e.z, e.y)) return false;
        if (!axisTest(e.z, 0.0, -e.x)) return false;
        if (!axisTest(-e.y, e.x, 0.0)) return false;
    }

    // Triangle plane normal
    const Vec3 n = cross(e0, v2 - v0);
    const double d = dot(n, v0);
    const double r = halfExt * (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z));
    return std::fabs(d) <= r;
}

} // namespace

// ---- VoxelMaterial & VoxelPalette -----------------------------------------------------------------------------

float VoxelMaterial::emissiveStrength() const {
    if (type != VoxelMatType::Emit && emit <= 0.0f) return 0.0f;
    const float baseEmit = std::max(emit, type == VoxelMatType::Emit ? 0.85f : 0.0f);
    return baseEmit * std::pow(2.5f, std::clamp(flux, 0.0f, 4.0f));
}

VoxelPalette::VoxelPalette() {
    rgba[0] = {0, 0, 0, 0};
    for (int i = 1; i <= 255; ++i) {
        const uint32_t abgr = kDefaultVoxPaletteABGR[i - 1];
        rgba[size_t(i)] = {
            uint8_t((abgr >> 0) & 0xFFu),
            uint8_t((abgr >> 8) & 0xFFu),
            uint8_t((abgr >> 16) & 0xFFu),
            uint8_t((abgr >> 24) & 0xFFu),
        };
        materials[size_t(i)] = VoxelMaterial{};
    }
    hasCustomPalette = false;
}

VoxelPalette VoxelPalette::defaultVoxPalette() {
    return VoxelPalette{};
}

uint8_t VoxelPalette::findNearestColor(uint8_t r, uint8_t g, uint8_t b, VoxelMatType type) const {
    uint8_t bestIdx = 1;
    int64_t bestDist = std::numeric_limits<int64_t>::max();
    for (int i = 1; i <= 255; ++i) {
        if (materials[size_t(i)].type != type) continue;
        const int64_t dr = int64_t(rgba[size_t(i)][0]) - int64_t(r);
        const int64_t dg = int64_t(rgba[size_t(i)][1]) - int64_t(g);
        const int64_t db = int64_t(rgba[size_t(i)][2]) - int64_t(b);
        const int64_t d2 = dr * dr + dg * dg + db * db;
        if (d2 < bestDist) {
            bestDist = d2;
            bestIdx = uint8_t(i);
        }
    }
    return bestIdx;
}

// ---- Sparse 8x8x8 Brick VoxelGrid -----------------------------------------------------------------------------

int64_t VoxelGrid::packBrickKey(int32_t bx, int32_t by, int32_t bz) {
    constexpr int64_t kBias = 1LL << 20;
    const uint64_t ux = uint64_t(int64_t(bx) + kBias) & 0x1FFFFFULL;
    const uint64_t uy = uint64_t(int64_t(by) + kBias) & 0x1FFFFFULL;
    const uint64_t uz = uint64_t(int64_t(bz) + kBias) & 0x1FFFFFULL;
    return int64_t(ux | (uy << 21) | (uz << 42));
}

void VoxelGrid::unpackBrickKey(int64_t key, int32_t& bx, int32_t& by, int32_t& bz) {
    constexpr int64_t kBias = 1LL << 20;
    const uint64_t u = uint64_t(key);
    bx = int32_t(int64_t(u & 0x1FFFFFULL) - kBias);
    by = int32_t(int64_t((u >> 21) & 0x1FFFFFULL) - kBias);
    bz = int32_t(int64_t((u >> 42) & 0x1FFFFFULL) - kBias);
}

uint8_t VoxelGrid::get(int32_t x, int32_t y, int32_t z) const {
    const int64_t key = packBrickKey(floorDiv8(x), floorDiv8(y), floorDiv8(z));
    const auto it = bricks_.find(key);
    if (it == bricks_.end()) return 0;
    const size_t localIdx = size_t((mod8(z) << 6) | (mod8(y) << 3) | mod8(x));
    return it->second.voxels[localIdx];
}

void VoxelGrid::set(int32_t x, int32_t y, int32_t z, uint8_t colorIndex) {
    const int64_t key = packBrickKey(floorDiv8(x), floorDiv8(y), floorDiv8(z));
    const size_t localIdx = size_t((mod8(z) << 6) | (mod8(y) << 3) | mod8(x));
    if (colorIndex == 0) {
        auto it = bricks_.find(key);
        if (it == bricks_.end()) return;
        if (it->second.voxels[localIdx] != 0) {
            it->second.voxels[localIdx] = 0;
            --it->second.solidCount;
            --totalSolid_;
            if (it->second.solidCount == 0) bricks_.erase(it);
        }
        return;
    }
    Brick& brick = bricks_[key];
    const uint8_t prev = brick.voxels[localIdx];
    brick.voxels[localIdx] = colorIndex;
    if (prev == 0) {
        ++brick.solidCount;
        ++totalSolid_;
    }
}

void VoxelGrid::clear() {
    bricks_.clear();
    totalSolid_ = 0;
}

bool VoxelGrid::bounds(std::array<int32_t, 3>& minV, std::array<int32_t, 3>& maxV) const {
    if (totalSolid_ == 0) return false;
    minV = {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max()};
    maxV = {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min()};
    for (const auto& [key, brick] : bricks_) {
        int32_t bx = 0, by = 0, bz = 0;
        unpackBrickKey(key, bx, by, bz);
        const int32_t ox = bx << kBrickShift, oy = by << kBrickShift, oz = bz << kBrickShift;
        for (int32_t lz = 0; lz < kBrickSize; ++lz)
            for (int32_t ly = 0; ly < kBrickSize; ++ly)
                for (int32_t lx = 0; lx < kBrickSize; ++lx) {
                    if (brick.voxels[size_t((lz << 6) | (ly << 3) | lx)] == 0) continue;
                    const int32_t x = ox + lx, y = oy + ly, z = oz + lz;
                    minV[0] = std::min(minV[0], x);
                    minV[1] = std::min(minV[1], y);
                    minV[2] = std::min(minV[2], z);
                    maxV[0] = std::max(maxV[0], x);
                    maxV[1] = std::max(maxV[1], y);
                    maxV[2] = std::max(maxV[2], z);
                }
    }
    return true;
}

void VoxelGrid::forEachSolid(const std::function<void(int32_t, int32_t, int32_t, uint8_t)>& fn) const {
    for (const auto& [key, brick] : bricks_) {
        int32_t bx = 0, by = 0, bz = 0;
        unpackBrickKey(key, bx, by, bz);
        const int32_t ox = bx << kBrickShift, oy = by << kBrickShift, oz = bz << kBrickShift;
        for (int32_t lz = 0; lz < kBrickSize; ++lz)
            for (int32_t ly = 0; ly < kBrickSize; ++ly)
                for (int32_t lx = 0; lx < kBrickSize; ++lx) {
                    const uint8_t c = brick.voxels[size_t((lz << 6) | (ly << 3) | lx)];
                    if (c != 0) fn(ox + lx, oy + ly, oz + lz, c);
                }
    }
}

// Amanatides & Woo (1987) exact 3D DDA traversal against sparse voxel grid AABB
VoxelHit VoxelGrid::raycast(Vec3 origin, Vec3 dir, double maxDist) const {
    VoxelHit result;
    std::array<int32_t, 3> bMin{}, bMax{};
    if (!bounds(bMin, bMax)) return result;

    const double len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    if (len < 1e-12) return result;
    const double d[3] = {dir.x / len, dir.y / len, dir.z / len};
    const double o[3] = {origin.x, origin.y, origin.z};

    // Intersect ray with overall voxel AABB `[bMin, bMax + 1]`
    double tEnter = 0.0;
    double tExit = maxDist;
    int enterAxis = -1;
    for (int i = 0; i < 3; ++i) {
        const double lo = double(bMin[size_t(i)]);
        const double hi = double(bMax[size_t(i)] + 1);
        if (std::fabs(d[i]) < 1e-12) {
            if (o[i] < lo || o[i] > hi) return result;
        } else {
            double t0 = (lo - o[i]) / d[i];
            double t1 = (hi - o[i]) / d[i];
            if (t0 > t1) std::swap(t0, t1);
            if (t0 > tEnter) {
                tEnter = t0;
                enterAxis = i;
            }
            tExit = std::min(tExit, t1);
            if (tEnter > tExit) return result;
        }
    }

    const double tStart = std::max(0.0, tEnter);
    int32_t cell[3]{};
    int32_t step[3]{};
    double tMax[3]{};
    double tDelta[3]{};

    for (int i = 0; i < 3; ++i) {
        const double startPos = o[i] + d[i] * (tStart + 1e-7);
        cell[i] = std::clamp(int32_t(std::floor(startPos)), bMin[size_t(i)], bMax[size_t(i)]);
        if (d[i] > 1e-12) {
            step[i] = 1;
            tMax[i] = (double(cell[i] + 1) - o[i]) / d[i];
            tDelta[i] = 1.0 / d[i];
        } else if (d[i] < -1e-12) {
            step[i] = -1;
            tMax[i] = (double(cell[i]) - o[i]) / d[i];
            tDelta[i] = -1.0 / d[i];
        } else {
            step[i] = 0;
            tMax[i] = std::numeric_limits<double>::infinity();
            tDelta[i] = std::numeric_limits<double>::infinity();
        }
    }

    int lastAxis = enterAxis;
    double curT = tStart;
    const int maxSteps = (bMax[0] - bMin[0] + bMax[1] - bMin[1] + bMax[2] - bMin[2] + 8) * 2;
    for (int iter = 0; iter < maxSteps && curT <= tExit + 1e-6; ++iter) {
        const uint8_t c = get(cell[0], cell[1], cell[2]);
        if (c != 0) {
            result.hit = true;
            result.x = cell[0];
            result.y = cell[1];
            result.z = cell[2];
            result.color = c;
            result.t = curT;
            if (lastAxis >= 0 && lastAxis < 3) {
                int32_t n[3] = {0, 0, 0};
                n[lastAxis] = (d[lastAxis] > 0.0) ? -1 : 1;
                result.nx = n[0];
                result.ny = n[1];
                result.nz = n[2];
            }
            return result;
        }
        int nextAxis = 0;
        if (tMax[1] < tMax[nextAxis]) nextAxis = 1;
        if (tMax[2] < tMax[nextAxis]) nextAxis = 2;
        curT = tMax[nextAxis];
        cell[nextAxis] += step[nextAxis];
        tMax[nextAxis] += tDelta[nextAxis];
        lastAxis = nextAxis;
        if (cell[nextAxis] < bMin[size_t(nextAxis)] || cell[nextAxis] > bMax[size_t(nextAxis)]) break;
    }
    return result;
}

// ---- ephtracy `.vox` Rotation Byte Codec ----------------------------------------------------------------------

std::array<std::array<int32_t, 3>, 3> decodeVoxRotation(uint8_t r) {
    const int idx0 = int(r & 0x03u);
    const int idx1 = int((r >> 2) & 0x03u);
    if (idx0 > 2 || idx1 > 2 || idx0 == idx1) {
        return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    }
    const int idx2 = 3 - idx0 - idx1;
    std::array<std::array<int32_t, 3>, 3> m{};
    m[0][size_t(idx0)] = (r & (1u << 4)) ? -1 : 1;
    m[1][size_t(idx1)] = (r & (1u << 5)) ? -1 : 1;
    m[2][size_t(idx2)] = (r & (1u << 6)) ? -1 : 1;
    return m;
}

uint8_t encodeVoxRotation(const std::array<std::array<int32_t, 3>, 3>& mat) {
    int idx[3] = {0, 1, 2};
    int sgn[3] = {1, 1, 1};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            if (mat[size_t(row)][size_t(col)] != 0) {
                idx[row] = col;
                sgn[row] = mat[size_t(row)][size_t(col)] < 0 ? -1 : 1;
                break;
            }
        }
    }
    uint8_t r = uint8_t((idx[0] & 3) | ((idx[1] & 3) << 2));
    if (sgn[0] < 0) r |= (1u << 4);
    if (sgn[1] < 0) r |= (1u << 5);
    if (sgn[2] < 0) r |= (1u << 6);
    return r;
}

// ---- VoxelScene World Baking ----------------------------------------------------------------------------------

VoxelGrid VoxelScene::bakeWorldGrid() const {
    if (models.empty()) return {};
    if (instances.empty()) return models[0].grid;

    std::unordered_map<int32_t, bool> layerHidden;
    for (const auto& l : layers) layerHidden[l.id] = l.hidden;

    VoxelGrid world;
    for (const auto& inst : instances) {
        if (inst.hidden) continue;
        if (auto it = layerHidden.find(inst.layerId); it != layerHidden.end() && it->second) continue;
        if (inst.modelId < 0 || size_t(inst.modelId) >= models.size()) continue;
        const auto& mod = models[size_t(inst.modelId)];
        std::array<int32_t, 3> sz = mod.size;
        if (sz[0] <= 0 || sz[1] <= 0 || sz[2] <= 0) {
            std::array<int32_t, 3> mn{}, mx{};
            if (mod.grid.bounds(mn, mx)) {
                sz = {mx[0] - mn[0] + 1, mx[1] - mn[1] + 1, mx[2] - mn[2] + 1};
            }
        }
        const auto& R = inst.rotation;
        const int32_t rsx = std::abs(R[0][0]) * sz[0] + std::abs(R[0][1]) * sz[1] + std::abs(R[0][2]) * sz[2];
        const int32_t rsy = std::abs(R[1][0]) * sz[0] + std::abs(R[1][1]) * sz[1] + std::abs(R[1][2]) * sz[2];
        const int32_t rsz = std::abs(R[2][0]) * sz[0] + std::abs(R[2][1]) * sz[1] + std::abs(R[2][2]) * sz[2];
        const double ox = 0.5 * double(rsx & 1);
        const double oy = 0.5 * double(rsy & 1);
        const double oz = 0.5 * double(rsz & 1);

        mod.grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
            const double dx = (double(x) + 0.5) - 0.5 * double(sz[0]);
            const double dy = (double(y) + 0.5) - 0.5 * double(sz[1]);
            const double dz = (double(z) + 0.5) - 0.5 * double(sz[2]);
            const double rx = double(R[0][0]) * dx + double(R[0][1]) * dy + double(R[0][2]) * dz;
            const double ry = double(R[1][0]) * dx + double(R[1][1]) * dy + double(R[1][2]) * dz;
            const double rz = double(R[2][0]) * dx + double(R[2][1]) * dy + double(R[2][2]) * dz;
            const int32_t wx = int32_t(std::floor(rx + ox)) + inst.translation[0];
            const int32_t wy = int32_t(std::floor(ry + oy)) + inst.translation[1];
            const int32_t wz = int32_t(std::floor(rz + oz)) + inst.translation[2];
            world.set(wx, wy, wz, c);
        });
    }
    return world;
}

size_t VoxelScene::totalVoxels() const {
    return bakeWorldGrid().count();
}

// ---- Analytic SDF & Boolean Voxel Brushes ---------------------------------------------------------------------

size_t voxelBrushBox(VoxelGrid& grid, Vec3 lo, Vec3 hi, VoxelCsgOp op, uint8_t color, double roundRadius) {
    const Vec3 mn{std::min(lo.x, hi.x), std::min(lo.y, hi.y), std::min(lo.z, hi.z)};
    const Vec3 mx{std::max(lo.x, hi.x), std::max(lo.y, hi.y), std::max(lo.z, hi.z)};
    const Vec3 ctr = (mn + mx) * 0.5;
    const double r = std::max(0.0, roundRadius);
    const Vec3 half{std::max(0.0, (mx.x - mn.x) * 0.5 - r),
                    std::max(0.0, (mx.y - mn.y) * 0.5 - r),
                    std::max(0.0, (mx.z - mn.z) * 0.5 - r)};
    const std::array<int32_t, 3> bMin{int32_t(std::floor(mn.x)) - 1, int32_t(std::floor(mn.y)) - 1, int32_t(std::floor(mn.z)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(mx.x)) + 1, int32_t(std::ceil(mx.y)) + 1, int32_t(std::ceil(mx.z)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 q{std::fabs(p.x - ctr.x) - half.x, std::fabs(p.y - ctr.y) - half.y, std::fabs(p.z - ctr.z) - half.z};
        const Vec3 out{std::max(q.x, 0.0), std::max(q.y, 0.0), std::max(q.z, 0.0)};
        return std::sqrt(out.x * out.x + out.y * out.y + out.z * out.z) + std::min(std::max({q.x, q.y, q.z}), 0.0) - r;
    });
}

size_t voxelBrushSphere(VoxelGrid& grid, Vec3 center, double radius, VoxelCsgOp op, uint8_t color) {
    const double r = std::max(0.0, radius);
    const std::array<int32_t, 3> bMin{int32_t(std::floor(center.x - r)) - 1, int32_t(std::floor(center.y - r)) - 1,
                                      int32_t(std::floor(center.z - r)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(center.x + r)) + 1, int32_t(std::ceil(center.y + r)) + 1,
                                      int32_t(std::ceil(center.z + r)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 d = p - center;
        return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - r;
    });
}

size_t voxelBrushEllipsoid(VoxelGrid& grid, Vec3 center, Vec3 radii, VoxelCsgOp op, uint8_t color) {
    const Vec3 r{std::max(1e-4, radii.x), std::max(1e-4, radii.y), std::max(1e-4, radii.z)};
    const std::array<int32_t, 3> bMin{int32_t(std::floor(center.x - r.x)) - 1, int32_t(std::floor(center.y - r.y)) - 1,
                                      int32_t(std::floor(center.z - r.z)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(center.x + r.x)) + 1, int32_t(std::ceil(center.y + r.y)) + 1,
                                      int32_t(std::ceil(center.z + r.z)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const double ux = (p.x - center.x) / r.x;
        const double uy = (p.y - center.y) / r.y;
        const double uz = (p.z - center.z) / r.z;
        return std::sqrt(ux * ux + uy * uy + uz * uz) - 1.0;
    });
}

size_t voxelBrushCylinder(VoxelGrid& grid, Vec3 a, Vec3 b, double radius, VoxelCsgOp op, uint8_t color) {
    const Vec3 ba = b - a;
    const double len2 = std::max(1e-8, dot(ba, ba));
    const double len = std::sqrt(len2);
    const double r = std::max(0.0, radius);
    const std::array<int32_t, 3> bMin{int32_t(std::floor(std::min(a.x, b.x) - r)) - 1,
                                      int32_t(std::floor(std::min(a.y, b.y) - r)) - 1,
                                      int32_t(std::floor(std::min(a.z, b.z) - r)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(std::max(a.x, b.x) + r)) + 1,
                                      int32_t(std::ceil(std::max(a.y, b.y) + r)) + 1,
                                      int32_t(std::ceil(std::max(a.z, b.z) + r)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 pa = p - a;
        const double t = dot(pa, ba) / len2;
        const double axial = (std::fabs(t - 0.5) - 0.5) * len;
        const Vec3 perp = pa - ba * t;
        const double radial = std::sqrt(dot(perp, perp)) - r;
        return std::max(axial, radial);
    });
}

size_t voxelBrushCapsule(VoxelGrid& grid, Vec3 a, Vec3 b, double radius, VoxelCsgOp op, uint8_t color) {
    const Vec3 ba = b - a;
    const double len2 = std::max(1e-8, dot(ba, ba));
    const double r = std::max(0.0, radius);
    const std::array<int32_t, 3> bMin{int32_t(std::floor(std::min(a.x, b.x) - r)) - 1,
                                      int32_t(std::floor(std::min(a.y, b.y) - r)) - 1,
                                      int32_t(std::floor(std::min(a.z, b.z) - r)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(std::max(a.x, b.x) + r)) + 1,
                                      int32_t(std::ceil(std::max(a.y, b.y) + r)) + 1,
                                      int32_t(std::ceil(std::max(a.z, b.z) + r)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 pa = p - a;
        const double t = std::clamp(dot(pa, ba) / len2, 0.0, 1.0);
        const Vec3 d = pa - ba * t;
        return std::sqrt(dot(d, d)) - r;
    });
}

size_t voxelBrushCone(VoxelGrid& grid, Vec3 base, Vec3 apex, double rBase, double rApex, VoxelCsgOp op, uint8_t color) {
    const Vec3 ba = apex - base;
    const double len2 = std::max(1e-8, dot(ba, ba));
    const double len = std::sqrt(len2);
    const double maxR = std::max({0.0, rBase, rApex});
    const std::array<int32_t, 3> bMin{int32_t(std::floor(std::min(base.x, apex.x) - maxR)) - 1,
                                      int32_t(std::floor(std::min(base.y, apex.y) - maxR)) - 1,
                                      int32_t(std::floor(std::min(base.z, apex.z) - maxR)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(std::max(base.x, apex.x) + maxR)) + 1,
                                      int32_t(std::ceil(std::max(base.y, apex.y) + maxR)) + 1,
                                      int32_t(std::ceil(std::max(base.z, apex.z) + maxR)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 pa = p - base;
        const double t = dot(pa, ba) / len2;
        const double axial = (std::fabs(t - 0.5) - 0.5) * len;
        const double tc = std::clamp(t, 0.0, 1.0);
        const double rAtT = rBase + (rApex - rBase) * tc;
        const Vec3 perp = pa - ba * t;
        const double radial = std::sqrt(dot(perp, perp)) - rAtT;
        return std::max(axial, radial);
    });
}

size_t voxelBrushTorus(VoxelGrid& grid, Vec3 center, double majorR, double minorR, int axis, VoxelCsgOp op, uint8_t color) {
    const double ext = majorR + minorR;
    const std::array<int32_t, 3> bMin{int32_t(std::floor(center.x - ext)) - 1, int32_t(std::floor(center.y - ext)) - 1,
                                      int32_t(std::floor(center.z - ext)) - 1};
    const std::array<int32_t, 3> bMax{int32_t(std::ceil(center.x + ext)) + 1, int32_t(std::ceil(center.y + ext)) + 1,
                                      int32_t(std::ceil(center.z + ext)) + 1};
    return applySdfBrush(grid, bMin, bMax, op, color, [&](Vec3 p) {
        const Vec3 d = p - center;
        double ax = d.z, u = d.x, v = d.y;
        if (axis == 0) { ax = d.x; u = d.y; v = d.z; }
        else if (axis == 1) { ax = d.y; u = d.x; v = d.z; }
        const double qx = std::sqrt(u * u + v * v) - majorR;
        return std::sqrt(qx * qx + ax * ax) - minorR;
    });
}

size_t voxelHollow(VoxelGrid& grid, int thickness) {
    const int t = std::max(1, thickness);
    std::vector<std::array<int32_t, 3>> interior;
    grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t) {
        for (int k = 1; k <= t; ++k) {
            if (grid.get(x + k, y, z) == 0 || grid.get(x - k, y, z) == 0 ||
                grid.get(x, y + k, z) == 0 || grid.get(x, y - k, z) == 0 ||
                grid.get(x, y, z + k) == 0 || grid.get(x, y, z - k) == 0) {
                return;
            }
        }
        interior.push_back({x, y, z});
    });
    for (const auto& p : interior) grid.erase(p[0], p[1], p[2]);
    return interior.size();
}

size_t voxelMirror(VoxelGrid& grid, int axis, int32_t pivotCoord) {
    const int ax = std::clamp(axis, 0, 2);
    std::vector<std::tuple<int32_t, int32_t, int32_t, uint8_t>> toAdd;
    grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
        int32_t p[3] = {x, y, z};
        p[ax] = 2 * pivotCoord - p[ax];
        if (grid.get(p[0], p[1], p[2]) == 0) {
            toAdd.emplace_back(p[0], p[1], p[2], c);
        }
    });
    for (const auto& [x, y, z, c] : toAdd) grid.set(x, y, z, c);
    return toAdd.size();
}

size_t voxelDilate(VoxelGrid& grid, uint8_t fillColor) {
    static constexpr int32_t kDirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    std::vector<std::tuple<int32_t, int32_t, int32_t, uint8_t>> frontier;
    grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
        for (const auto& d : kDirs) {
            const int32_t nx = x + d[0], ny = y + d[1], nz = z + d[2];
            if (grid.get(nx, ny, nz) == 0) {
                frontier.emplace_back(nx, ny, nz, fillColor != 0 ? fillColor : c);
            }
        }
    });
    size_t added = 0;
    for (const auto& [x, y, z, c] : frontier) {
        if (grid.get(x, y, z) == 0) {
            grid.set(x, y, z, c);
            ++added;
        }
    }
    return added;
}

size_t voxelErode(VoxelGrid& grid) {
    static constexpr int32_t kDirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    std::vector<std::array<int32_t, 3>> shell;
    grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t) {
        for (const auto& d : kDirs) {
            if (grid.get(x + d[0], y + d[1], z + d[2]) == 0) {
                shell.push_back({x, y, z});
                return;
            }
        }
    });
    for (const auto& p : shell) grid.erase(p[0], p[1], p[2]);
    return shell.size();
}

// ---- Declarative JSON Sculpt Script Runner --------------------------------------------------------------------

nlohmann::json applyVoxelScriptOps(VoxelScene& scene, const nlohmann::json& script) {
    if (scene.models.empty()) scene.models.emplace_back();

    // 1. Optional palette & material table overrides
    if (script.contains("palette") && script["palette"].is_array()) {
        scene.palette.hasCustomPalette = true;
        for (const J& entry : script["palette"]) {
            const int idx = entry.value("index", 0);
            if (idx < 1 || idx > 255) continue;
            if (entry.contains("color")) {
                scene.palette.rgba[size_t(idx)] = parseColorJson(entry["color"]);
            }
            VoxelMaterial& m = scene.palette.materials[size_t(idx)];
            const std::string t = entry.value("type", std::string{"diffuse"});
            if (t == "metal") {
                m.type = VoxelMatType::Metal;
                m.metallic = entry.value("metallic", 0.92f);
                m.roughness = entry.value("roughness", 0.22f);
                m.weight = entry.value("weight", 0.92f);
            } else if (t == "glass") {
                m.type = VoxelMatType::Glass;
                m.transmission = entry.value("transmission", 0.92f);
                m.ior = entry.value("ior", 1.48f);
                m.roughness = entry.value("roughness", 0.04f);
                m.weight = entry.value("weight", 0.92f);
            } else if (t == "emit") {
                m.type = VoxelMatType::Emit;
                m.emit = entry.value("emit", 0.90f);
                m.flux = entry.value("flux", 2.0f);
                m.roughness = entry.value("roughness", 0.35f);
                m.weight = entry.value("weight", 0.90f);
            } else {
                m.type = VoxelMatType::Diffuse;
                m.roughness = entry.value("roughness", 0.65f);
                m.metallic = entry.value("metallic", 0.0f);
            }
            if (entry.contains("roughness")) m.roughness = entry["roughness"].get<float>();
            if (entry.contains("metallic")) m.metallic = entry["metallic"].get<float>();
            if (entry.contains("transmission")) m.transmission = entry["transmission"].get<float>();
            if (entry.contains("ior")) m.ior = entry["ior"].get<float>();
            if (entry.contains("emit")) m.emit = entry["emit"].get<float>();
            if (entry.contains("flux")) m.flux = entry["flux"].get<float>();
        }
    }

    VoxelGrid& grid = scene.models[0].grid;
    size_t opsApplied = 0;
    size_t totalTouched = 0;

    if (script.contains("ops") && script["ops"].is_array()) {
        for (const J& opj : script["ops"]) {
            const std::string shape = opj.value("shape", opj.value("op", std::string{}));
            const VoxelCsgOp csg = parseCsgOp(opj.value("csg", opj.value("mode", std::string{"union"})));
            const uint8_t color = uint8_t(std::clamp(opj.value("color", 1), 0, 255));
            size_t touched = 0;

            if (shape == "box") {
                touched = voxelBrushBox(grid, toVec3(opj.at("min")), toVec3(opj.at("max")), csg, color, opj.value("round", 0.0));
            } else if (shape == "sphere") {
                touched = voxelBrushSphere(grid, toVec3(opj.at("center")), opj.at("radius").get<double>(), csg, color);
            } else if (shape == "ellipsoid") {
                touched = voxelBrushEllipsoid(grid, toVec3(opj.at("center")), toVec3(opj.at("radii")), csg, color);
            } else if (shape == "cylinder") {
                touched = voxelBrushCylinder(grid, toVec3(opj.at("a")), toVec3(opj.at("b")), opj.at("radius").get<double>(), csg, color);
            } else if (shape == "capsule") {
                touched = voxelBrushCapsule(grid, toVec3(opj.at("a")), toVec3(opj.at("b")), opj.at("radius").get<double>(), csg, color);
            } else if (shape == "cone") {
                touched = voxelBrushCone(grid, toVec3(opj.at("base")), toVec3(opj.at("apex")), opj.at("r_base").get<double>(),
                                         opj.value("r_apex", 0.0), csg, color);
            } else if (shape == "torus") {
                touched = voxelBrushTorus(grid, toVec3(opj.at("center")), opj.at("major_r").get<double>(),
                                          opj.at("minor_r").get<double>(), opj.value("axis", 2), csg, color);
            } else if (shape == "voxel") {
                const Vec3 p = toVec3(opj.at("pos"));
                grid.set(int32_t(std::lround(p.x)), int32_t(std::lround(p.y)), int32_t(std::lround(p.z)),
                         csg == VoxelCsgOp::Subtract ? uint8_t(0) : color);
                touched = 1;
            } else if (shape == "hollow") {
                touched = voxelHollow(grid, opj.value("thickness", 1));
            } else if (shape == "mirror") {
                touched = voxelMirror(grid, opj.value("axis", 0), opj.value("pivot", 0));
            } else if (shape == "dilate") {
                touched = voxelDilate(grid, uint8_t(std::clamp(opj.value("color", 0), 0, 255)));
            } else if (shape == "erode") {
                touched = voxelErode(grid);
            } else if (shape == "checker_paint") {
                const Vec3 mn = toVec3(opj.at("min"));
                const Vec3 mx = toVec3(opj.at("max"));
                const int step = std::max(1, opj.value("step", 2));
                const uint8_t cA = uint8_t(std::clamp(opj.value("color_a", int(color)), 1, 255));
                const uint8_t cB = uint8_t(std::clamp(opj.value("color_b", int(color)), 1, 255));
                for (int32_t z = int32_t(std::floor(mn.z)); z <= int32_t(std::ceil(mx.z)); ++z)
                    for (int32_t y = int32_t(std::floor(mn.y)); y <= int32_t(std::ceil(mx.y)); ++y)
                        for (int32_t x = int32_t(std::floor(mn.x)); x <= int32_t(std::ceil(mx.x)); ++x) {
                            if (grid.get(x, y, z) == 0) continue;
                            const int parity = ((x / step) + (y / step) + (z / step)) & 1;
                            grid.set(x, y, z, parity ? cB : cA);
                            ++touched;
                        }
            } else if (shape == "masonry_paint") {
                const Vec3 mn = toVec3(opj.at("min"));
                const Vec3 mx = toVec3(opj.at("max"));
                const uint8_t cBase = uint8_t(std::clamp(opj.value("color_a", int(color)), 1, 255));
                const uint8_t cAlt = uint8_t(std::clamp(opj.value("color_b", int(color)), 1, 255));
                const uint8_t cMortar = uint8_t(std::clamp(opj.value("color_c", int(cBase)), 1, 255));
                for (int32_t z = int32_t(std::floor(mn.z)); z <= int32_t(std::ceil(mx.z)); ++z)
                    for (int32_t y = int32_t(std::floor(mn.y)); y <= int32_t(std::ceil(mx.y)); ++y)
                        for (int32_t x = int32_t(std::floor(mn.x)); x <= int32_t(std::ceil(mx.x)); ++x) {
                            if (grid.get(x, y, z) == 0) continue;
                            const int course = (z / 2) & 1;
                            const int bx = (x + course * 2) / 4;
                            const int by = (y + course * 2) / 4;
                            const uint32_t h = uint32_t(bx * 73856093 ^ by * 19349663 ^ z * 83492791);
                            uint8_t col = cBase;
                            if ((h % 5u) == 0u) col = cAlt;
                            else if ((h % 7u) == 0u) col = cMortar;
                            grid.set(x, y, z, col);
                            ++touched;
                        }
            } else {
                throw std::invalid_argument("unknown voxel op '" + shape + "'");
            }
            ++opsApplied;
            totalTouched += touched;
        }
    }

    // Update model bounding size cleanly
    std::array<int32_t, 3> bMin{}, bMax{};
    if (grid.bounds(bMin, bMax)) {
        scene.models[0].size = {bMax[0] - bMin[0] + 1, bMax[1] - bMin[1] + 1, bMax[2] - bMin[2] + 1};
    } else {
        scene.models[0].size = {0, 0, 0};
    }

    return {
        {"ops_applied", opsApplied},
        {"voxels_touched", totalTouched},
        {"solid_voxels", grid.count()},
        {"bricks", grid.brickCount()},
    };
}

// ---- Native `.vox` RIFF Loader & Saver (ephtracy public spec) -------------------------------------------------

VoxelScene loadVoxFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open .vox file: " + path);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < 20) throw std::invalid_argument("truncated .vox file: " + path);

    BinReader r{bytes.data(), bytes.size(), 0};
    if (r.readTag() != "VOX ") throw std::invalid_argument("invalid .vox magic header: " + path);
    const int32_t version = r.readI32();
    (void)version;

    const std::string mainTag = r.readTag();
    if (mainTag != "MAIN") throw std::invalid_argument("missing MAIN chunk in .vox: " + path);
    const int32_t mainContent = r.readI32();
    const int32_t mainChildren = r.readI32();
    r.pos += size_t(std::max(0, mainContent));
    const size_t endPos = std::min(bytes.size(), r.pos + size_t(std::max(0, mainChildren)));

    VoxelScene scene;
    std::array<int32_t, 3> pendingSize{0, 0, 0};
    bool hasPendingSize = false;

    struct TrnNode {
        int32_t id{-1}, childId{-1}, layerId{0};
        std::array<int32_t, 3> trans{0, 0, 0};
        std::array<std::array<int32_t, 3>, 3> rot{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        bool hidden{false};
        std::string name;
    };
    struct GrpNode {
        int32_t id{-1};
        std::vector<int32_t> children;
    };
    struct ShpNode {
        int32_t id{-1};
        std::vector<int32_t> modelIds;
    };
    std::unordered_map<int32_t, TrnNode> trnNodes;
    std::unordered_map<int32_t, GrpNode> grpNodes;
    std::unordered_map<int32_t, ShpNode> shpNodes;

    while (r.pos + 12 <= endPos) {
        const std::string tag = r.readTag();
        const int32_t cSize = r.readI32();
        const int32_t chSize = r.readI32();
        const size_t cStart = r.pos;
        const size_t cEnd = std::min(endPos, cStart + size_t(std::max(0, cSize)));

        if (tag == "SIZE" && cSize >= 12) {
            pendingSize = {r.readI32(), r.readI32(), r.readI32()};
            hasPendingSize = true;
        } else if (tag == "XYZI" && cSize >= 4) {
            VoxelModel mod;
            mod.size = hasPendingSize ? pendingSize : std::array<int32_t, 3>{0, 0, 0};
            hasPendingSize = false;
            const int32_t nVox = r.readI32();
            for (int32_t i = 0; i < nVox && r.pos + 4 <= cEnd; ++i) {
                const uint8_t vx = r.readU8();
                const uint8_t vy = r.readU8();
                const uint8_t vz = r.readU8();
                const uint8_t ci = r.readU8();
                if (ci != 0) mod.grid.set(int32_t(vx), int32_t(vy), int32_t(vz), ci);
            }
            scene.models.push_back(std::move(mod));
        } else if (tag == "RGBA" && cSize >= 1024) {
            scene.palette.hasCustomPalette = true;
            for (int i = 0; i < 256; ++i) {
                const uint8_t cr = r.readU8(), cg = r.readU8(), cb = r.readU8(), ca = r.readU8();
                if (i < 255) scene.palette.rgba[size_t(i + 1)] = {cr, cg, cb, ca};
            }
        } else if (tag == "MATL" && cSize >= 8) {
            const int32_t matId = r.readI32();
            const auto dict = r.readVoxDict();
            if (matId >= 1 && matId <= 255) {
                VoxelMaterial& m = scene.palette.materials[size_t(matId)];
                auto getF = [&](const std::string& k, float def) {
                    auto it = dict.find(k);
                    if (it == dict.end()) return def;
                    try { return std::stof(it->second); } catch (...) { return def; }
                };
                const std::string t = dict.count("_type") ? dict.at("_type") : "_diffuse";
                m.weight = getF("_weight", m.weight);
                m.roughness = getF("_rough", m.roughness);
                m.specular = getF("_spec", m.specular);
                if (dict.count("_ior")) {
                    const float iorRaw = getF("_ior", 0.5f);
                    // ephtracy stores `_ior` as `(ri - 1.0)` in some versions (`0.5` -> `1.5`), or direct `ri` (`>= 1.01`)
                    m.ior = (iorRaw >= 1.01f) ? iorRaw : (1.0f + std::max(0.01f, iorRaw));
                }
                if (dict.count("_ri")) m.ior = std::max(1.01f, getF("_ri", m.ior));
                m.emit = getF("_emit", m.emit);
                m.flux = getF("_flux", m.flux);
                if (t == "_metal") {
                    m.type = VoxelMatType::Metal;
                    m.metallic = dict.count("_metal") ? getF("_metal", 0.9f) : std::max(0.75f, m.weight);
                } else if (t == "_glass") {
                    m.type = VoxelMatType::Glass;
                    m.transmission = dict.count("_alpha") ? getF("_alpha", 0.9f) : std::max(0.75f, m.weight);
                } else if (t == "_emit") {
                    m.type = VoxelMatType::Emit;
                    if (m.emit <= 0.0f) m.emit = std::max(0.5f, m.weight);
                } else if (t == "_blend") {
                    const float alpha = getF("_alpha", 0.0f);
                    const float metal = getF("_metal", 0.0f);
                    if (m.emit > 0.05f) m.type = VoxelMatType::Emit;
                    else if (alpha > 0.05f) { m.type = VoxelMatType::Glass; m.transmission = alpha; }
                    else if (metal > 0.25f) { m.type = VoxelMatType::Metal; m.metallic = metal; }
                    else m.type = VoxelMatType::Diffuse;
                } else {
                    m.type = VoxelMatType::Diffuse;
                    m.metallic = getF("_metal", 0.0f);
                }
            }
        } else if (tag == "MATT" && cSize >= 16) {
            const int32_t matId = r.readI32();
            const int32_t matType = r.readI32();
            const float weight = r.readF32();
            const int32_t propBits = r.readI32();
            if (matId >= 1 && matId <= 255) {
                VoxelMaterial& m = scene.palette.materials[size_t(matId)];
                m.weight = weight;
                if (matType == 1) { m.type = VoxelMatType::Metal; m.metallic = std::max(0.75f, weight); }
                else if (matType == 2) { m.type = VoxelMatType::Glass; m.transmission = std::max(0.75f, weight); }
                else if (matType == 3) { m.type = VoxelMatType::Emit; m.emit = std::max(0.5f, weight); }
                else m.type = VoxelMatType::Diffuse;
                for (int b = 0; b < 8 && r.pos + 4 <= cEnd; ++b) {
                    if (!(propBits & (1 << b))) continue;
                    const float pv = r.readF32();
                    if (b == 1) m.roughness = pv;
                    else if (b == 2) m.specular = pv;
                    else if (b == 3) m.ior = pv >= 1.01f ? pv : (1.0f + std::max(0.01f, pv));
                    else if (b == 5) m.flux = pv;
                }
            }
        } else if (tag == "nTRN" && cSize >= 24) {
            TrnNode tn;
            tn.id = r.readI32();
            const auto attr = r.readVoxDict();
            tn.name = attr.count("_name") ? attr.at("_name") : "";
            tn.hidden = attr.count("_hidden") && attr.at("_hidden") == "1";
            tn.childId = r.readI32();
            (void)r.readI32(); // reserved -1
            tn.layerId = r.readI32();
            const int32_t nFrames = r.readI32();
            for (int32_t fi = 0; fi < nFrames && r.pos < cEnd; ++fi) {
                const auto fdict = r.readVoxDict();
                if (fi == 0) {
                    if (fdict.count("_r")) {
                        try { tn.rot = decodeVoxRotation(uint8_t(std::stoi(fdict.at("_r")))); } catch (...) {}
                    }
                    if (fdict.count("_t")) {
                        std::istringstream iss(fdict.at("_t"));
                        iss >> tn.trans[0] >> tn.trans[1] >> tn.trans[2];
                    }
                }
            }
            trnNodes[tn.id] = std::move(tn);
        } else if (tag == "nGRP" && cSize >= 12) {
            GrpNode gn;
            gn.id = r.readI32();
            (void)r.readVoxDict();
            const int32_t nCh = r.readI32();
            for (int32_t i = 0; i < nCh && r.pos + 4 <= cEnd; ++i) gn.children.push_back(r.readI32());
            grpNodes[gn.id] = std::move(gn);
        } else if (tag == "nSHP" && cSize >= 12) {
            ShpNode sn;
            sn.id = r.readI32();
            (void)r.readVoxDict();
            const int32_t nMod = r.readI32();
            for (int32_t i = 0; i < nMod && r.pos < cEnd; ++i) {
                const int32_t mid = r.readI32();
                (void)r.readVoxDict();
                sn.modelIds.push_back(mid);
            }
            shpNodes[sn.id] = std::move(sn);
        } else if (tag == "LAYR" && cSize >= 12) {
            VoxelLayer ly;
            ly.id = r.readI32();
            const auto attr = r.readVoxDict();
            ly.name = attr.count("_name") ? attr.at("_name") : "";
            ly.hidden = attr.count("_hidden") && attr.at("_hidden") == "1";
            scene.layers.push_back(std::move(ly));
        }

        r.pos = std::min(endPos, cEnd + size_t(std::max(0, chSize)));
    }

    // Flatten `.vox` scene graph (`nTRN -> nGRP -> nSHP`) into `scene.instances`
    if (!trnNodes.empty() && !shpNodes.empty()) {
        const std::array<std::array<int32_t, 3>, 3> kEye{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        std::function<void(int32_t, std::array<std::array<int32_t, 3>, 3>, std::array<int32_t, 3>, int32_t, bool, const std::string&, int)> visit =
            [&](int32_t nodeId, std::array<std::array<int32_t, 3>, 3> curR, std::array<int32_t, 3> curT, int32_t curLayer, bool curHidden,
                const std::string& curName, int depth) {
                if (depth > 64) return;
                if (auto it = trnNodes.find(nodeId); it != trnNodes.end()) {
                    const auto& tn = it->second;
                    const auto nextT = matVec3i(curR, tn.trans);
                    const std::array<int32_t, 3> combinedT{curT[0] + nextT[0], curT[1] + nextT[1], curT[2] + nextT[2]};
                    const auto combinedR = matMul3i(curR, tn.rot);
                    const int32_t nextLayer = tn.layerId >= 0 ? tn.layerId : curLayer;
                    visit(tn.childId, combinedR, combinedT, nextLayer, curHidden || tn.hidden, tn.name.empty() ? curName : tn.name, depth + 1);
                } else if (auto itG = grpNodes.find(nodeId); itG != grpNodes.end()) {
                    for (int32_t cid : itG->second.children) visit(cid, curR, curT, curLayer, curHidden, curName, depth + 1);
                } else if (auto itS = shpNodes.find(nodeId); itS != shpNodes.end()) {
                    for (int32_t mid : itS->second.modelIds) {
                        VoxelInstance inst;
                        inst.modelId = mid;
                        inst.rotation = curR;
                        inst.translation = curT;
                        inst.layerId = curLayer;
                        inst.hidden = curHidden;
                        inst.name = curName;
                        scene.instances.push_back(std::move(inst));
                    }
                }
            };
        visit(0, kEye, {0, 0, 0}, 0, false, "", 0);
    }

    return scene;
}

void saveVoxFile(const VoxelScene& scene, const std::string& path) {
    // Prepare models & instances ensuring every written model fits inside `[0..255]^3` (`.vox` uint8 XYZI spec!).
    std::vector<VoxelModel> outModels;
    std::vector<VoxelInstance> outInstances;
    bool writeSceneGraph = !scene.instances.empty();

    if (scene.instances.empty() && scene.models.size() == 1) {
        std::array<int32_t, 3> bMin{}, bMax{};
        if (scene.models[0].grid.bounds(bMin, bMax)) {
            const bool fitsDirect = (bMin[0] >= 0 && bMin[1] >= 0 && bMin[2] >= 0 &&
                                     bMax[0] <= 255 && bMax[1] <= 255 && bMax[2] <= 255);
            if (fitsDirect) {
                VoxelModel m;
                m.size = {std::max(1, bMax[0] + 1), std::max(1, bMax[1] + 1), std::max(1, bMax[2] + 1)};
                m.grid = scene.models[0].grid;
                outModels.push_back(std::move(m));
            } else {
                // Split arbitrary world-space grid into 256^3 tiles positioned via `nTRN` `_t`!
                writeSceneGraph = true;
                std::map<std::array<int32_t, 3>, VoxelGrid> tiles;
                auto tileDiv = [](int32_t v) -> int32_t { return v >= 0 ? (v / 256) : -(((-v - 1) / 256) + 1); };
                scene.models[0].grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
                    const int32_t tx = tileDiv(x), ty = tileDiv(y), tz = tileDiv(z);
                    tiles[{tx, ty, tz}].set(x - tx * 256, y - ty * 256, z - tz * 256, c);
                });
                for (auto& [tk, tgrid] : tiles) {
                    std::array<int32_t, 3> tMin{}, tMax{};
                    if (!tgrid.bounds(tMin, tMax)) continue;
                    VoxelModel m;
                    m.size = {tMax[0] - tMin[0] + 1, tMax[1] - tMin[1] + 1, tMax[2] - tMin[2] + 1};
                    tgrid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
                        m.grid.set(x - tMin[0], y - tMin[1], z - tMin[2], c);
                    });
                    VoxelInstance inst;
                    inst.modelId = int32_t(outModels.size());
                    inst.translation = {tk[0] * 256 + tMin[0] + m.size[0] / 2,
                                        tk[1] * 256 + tMin[1] + m.size[1] / 2,
                                        tk[2] * 256 + tMin[2] + m.size[2] / 2};
                    outModels.push_back(std::move(m));
                    outInstances.push_back(std::move(inst));
                }
            }
        } else {
            VoxelModel emptyM;
            emptyM.size = {1, 1, 1};
            outModels.push_back(std::move(emptyM));
        }
    } else {
        outModels = scene.models;
        outInstances = scene.instances;
        for (auto& m : outModels) {
            if (m.size[0] <= 0 || m.size[1] <= 0 || m.size[2] <= 0) {
                std::array<int32_t, 3> bMin{}, bMax{};
                if (m.grid.bounds(bMin, bMax)) {
                    m.size = {std::clamp(bMax[0] + 1, 1, 256), std::clamp(bMax[1] + 1, 1, 256), std::clamp(bMax[2] + 1, 1, 256)};
                } else {
                    m.size = {1, 1, 1};
                }
            }
        }
        if (outModels.empty()) {
            VoxelModel emptyM;
            emptyM.size = {1, 1, 1};
            outModels.push_back(std::move(emptyM));
        }
    }

    BinWriter children;

    // 1. SIZE + XYZI chunks for every model
    for (const auto& mod : outModels) {
        BinWriter sizeC;
        sizeC.writeI32(std::clamp(mod.size[0], 1, 256));
        sizeC.writeI32(std::clamp(mod.size[1], 1, 256));
        sizeC.writeI32(std::clamp(mod.size[2], 1, 256));
        children.writeChunk("SIZE", sizeC.buf);

        std::vector<std::array<uint8_t, 4>> voxels;
        voxels.reserve(mod.grid.count());
        mod.grid.forEachSolid([&](int32_t x, int32_t y, int32_t z, uint8_t c) {
            if (x >= 0 && x <= 255 && y >= 0 && y <= 255 && z >= 0 && z <= 255 && c != 0) {
                voxels.push_back({uint8_t(x), uint8_t(y), uint8_t(z), c});
            }
        });
        BinWriter xyziC;
        xyziC.writeI32(int32_t(voxels.size()));
        for (const auto& v : voxels) xyziC.writeBytes(v.data(), 4);
        children.writeChunk("XYZI", xyziC.buf);
    }

    // 2. Optional scene graph (`nTRN` root -> `nGRP` -> per-instance `nTRN` -> `nSHP`)
    if (writeSceneGraph && !outInstances.empty()) {
        // Node 0: root nTRN -> Node 1: root nGRP
        {
            BinWriter c;
            c.writeI32(0); // nodeId
            c.writeVoxDict({});
            c.writeI32(1);  // childId (group)
            c.writeI32(-1); // reserved
            c.writeI32(-1); // layer
            c.writeI32(1);  // 1 frame
            c.writeVoxDict({});
            children.writeChunk("nTRN", c.buf);
        }
        std::vector<int32_t> childTrnIds;
        for (size_t i = 0; i < outInstances.size(); ++i) childTrnIds.push_back(int32_t(2 + i * 2));
        {
            BinWriter c;
            c.writeI32(1); // group nodeId
            c.writeVoxDict({});
            c.writeI32(int32_t(childTrnIds.size()));
            for (int32_t cid : childTrnIds) c.writeI32(cid);
            children.writeChunk("nGRP", c.buf);
        }
        for (size_t i = 0; i < outInstances.size(); ++i) {
            const auto& inst = outInstances[i];
            const int32_t trnId = int32_t(2 + i * 2);
            const int32_t shpId = trnId + 1;
            {
                BinWriter c;
                c.writeI32(trnId);
                std::vector<std::pair<std::string, std::string>> nattr;
                if (!inst.name.empty()) nattr.emplace_back("_name", inst.name);
                if (inst.hidden) nattr.emplace_back("_hidden", "1");
                c.writeVoxDict(nattr);
                c.writeI32(shpId);
                c.writeI32(-1);
                c.writeI32(inst.layerId);
                c.writeI32(1);
                std::vector<std::pair<std::string, std::string>> fattr;
                const uint8_t rByte = encodeVoxRotation(inst.rotation);
                if (rByte != 4u) fattr.emplace_back("_r", std::to_string(int(rByte)));
                if (inst.translation[0] != 0 || inst.translation[1] != 0 || inst.translation[2] != 0) {
                    fattr.emplace_back("_t", std::to_string(inst.translation[0]) + " " + std::to_string(inst.translation[1]) + " " +
                                                 std::to_string(inst.translation[2]));
                }
                c.writeVoxDict(fattr);
                children.writeChunk("nTRN", c.buf);
            }
            {
                BinWriter c;
                c.writeI32(shpId);
                c.writeVoxDict({});
                c.writeI32(1);
                c.writeI32(inst.modelId);
                c.writeVoxDict({});
                children.writeChunk("nSHP", c.buf);
            }
        }
    }

    // 3. `LAYR` chunks
    for (const auto& ly : scene.layers) {
        BinWriter c;
        c.writeI32(ly.id);
        std::vector<std::pair<std::string, std::string>> lattr;
        if (!ly.name.empty()) lattr.emplace_back("_name", ly.name);
        if (ly.hidden) lattr.emplace_back("_hidden", "1");
        c.writeVoxDict(lattr);
        c.writeI32(-1);
        children.writeChunk("LAYR", c.buf);
    }

    // 4. `RGBA` 256-entry palette chunk (entry 0 -> color index 1 ... entry 254 -> color index 255)
    {
        BinWriter rgbaC;
        for (int i = 0; i < 256; ++i) {
            const auto col = (i < 255) ? scene.palette.rgba[size_t(i + 1)] : std::array<uint8_t, 4>{0, 0, 0, 255};
            rgbaC.writeBytes(col.data(), 4);
        }
        children.writeChunk("RGBA", rgbaC.buf);
    }

    // 5. `MATL` chunks for every non-default material
    for (int idx = 1; idx <= 255; ++idx) {
        const VoxelMaterial& m = scene.palette.materials[size_t(idx)];
        const bool isDefault = (m.type == VoxelMatType::Diffuse && std::fabs(m.roughness - 0.55f) < 1e-4f && m.metallic < 1e-4f &&
                                m.transmission < 1e-4f && m.emit < 1e-4f);
        if (isDefault) continue;
        BinWriter matC;
        matC.writeI32(idx);
        std::vector<std::pair<std::string, std::string>> props;
        if (m.type == VoxelMatType::Metal) {
            props.emplace_back("_type", "_metal");
            props.emplace_back("_weight", fmtFloat(std::max(m.weight, m.metallic)));
            props.emplace_back("_metal", fmtFloat(m.metallic));
            props.emplace_back("_rough", fmtFloat(m.roughness));
            props.emplace_back("_spec", fmtFloat(m.specular));
        } else if (m.type == VoxelMatType::Glass) {
            props.emplace_back("_type", "_glass");
            props.emplace_back("_weight", fmtFloat(std::max(m.weight, m.transmission)));
            props.emplace_back("_alpha", fmtFloat(m.transmission));
            props.emplace_back("_rough", fmtFloat(m.roughness));
            props.emplace_back("_ior", fmtFloat(m.ior));
        } else if (m.type == VoxelMatType::Emit) {
            props.emplace_back("_type", "_emit");
            props.emplace_back("_weight", fmtFloat(std::max(m.weight, m.emit)));
            props.emplace_back("_emit", fmtFloat(m.emit));
            props.emplace_back("_flux", fmtFloat(m.flux));
            props.emplace_back("_rough", fmtFloat(m.roughness));
        } else {
            props.emplace_back("_type", "_diffuse");
            props.emplace_back("_rough", fmtFloat(m.roughness));
            if (m.metallic > 0.0f) props.emplace_back("_metal", fmtFloat(m.metallic));
        }
        matC.writeVoxDict(props);
        children.writeChunk("MATL", matC.buf);
    }

    BinWriter file;
    file.writeTag("VOX ");
    file.writeI32(150);
    file.writeChunk("MAIN", {}, children.buf);

    if (const auto parent = fs::path(path).parent_path(); !parent.empty()) fs::create_directories(parent);
    const std::string staged = path + ".staged.vox";
    {
        std::ofstream out(staged, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write .vox file: " + path);
        out.write(reinterpret_cast<const char*>(file.buf.data()), std::streamsize(file.buf.size()));
    }
    forge::renameReplacing(staged, path);
}

// ---- Multi-Material glTF 2.0 `.glb` Export & `ForgeMesh` Conversion -------------------------------------------

VoxelMeshStats voxelSceneToGLB(const VoxelScene& scene, const std::string& outGlbPath, const VoxelMeshOptions& opts) {
    const VoxelGrid world = scene.bakeWorldGrid();
    VoxelMeshStats stats;
    stats.solidVoxels = world.count();
    if (world.empty()) throw std::invalid_argument("voxelSceneToGLB: voxel scene contains no solid voxels");

    std::array<int32_t, 3> bMin{}, bMax{};
    world.bounds(bMin, bMax);
    const double cx = opts.centerXY ? 0.5 * double(bMin[0] + bMax[0] + 1) : 0.0;
    const double cy = opts.centerXY ? 0.5 * double(bMin[1] + bMax[1] + 1) : 0.0;
    const double zBase = opts.centerXY ? double(bMin[2]) : 0.0;
    const double scale = std::max(1e-5, opts.voxelScale);

    const std::vector<EmittedQuad> quads = meshVoxelGridQuads(world, scene.palette, opts.greedy, opts.vertexAO, stats.rawVisibleFaces);
    stats.mergedQuads = quads.size();
    stats.quadCompressionRatio = stats.mergedQuads > 0 ? double(stats.rawVisibleFaces) / double(stats.mergedQuads) : 1.0;

    // Group geometry by palette color index into separate PBR material primitives!
    struct PrimBuf {
        std::vector<float> pos;
        std::vector<float> nrm;
        std::vector<float> col;
        std::vector<uint32_t> idx;
    };
    std::map<uint8_t, PrimBuf> primsByColor;
    static constexpr float kAoCurve[4] = {0.48f, 0.68f, 0.85f, 1.0f};

    for (const auto& q : quads) {
        PrimBuf& pb = primsByColor[q.colorIndex];
        const uint32_t baseV = uint32_t(pb.pos.size() / 3);
        // Convert `.vox` Z-up `(x, y, z)` -> glTF Y-up `(x, z, -y)` (`det = +1`, preserves CCW winding!)
        const float nx = float(q.normal[0]);
        const float ny = float(q.normal[2]);
        const float nz = float(-q.normal[1]);
        for (int ci = 0; ci < 4; ++ci) {
            const double vx = (q.corners[size_t(ci)][0] - cx) * scale;
            const double vy = (q.corners[size_t(ci)][2] - zBase) * scale;
            const double vz = -(q.corners[size_t(ci)][1] - cy) * scale;
            pb.pos.push_back(float(vx));
            pb.pos.push_back(float(vy));
            pb.pos.push_back(float(vz));
            pb.nrm.push_back(nx);
            pb.nrm.push_back(ny);
            pb.nrm.push_back(nz);
            const float ao = kAoCurve[std::min<uint8_t>(3, q.ao[size_t(ci)])];
            pb.col.push_back(ao);
            pb.col.push_back(ao);
            pb.col.push_back(ao);
        }
        // Anisotropy-free diagonal split matching AO corner sums
        if (int(q.ao[0]) + int(q.ao[2]) >= int(q.ao[1]) + int(q.ao[3])) {
            pb.idx.insert(pb.idx.end(), {baseV + 0, baseV + 1, baseV + 2, baseV + 0, baseV + 2, baseV + 3});
        } else {
            pb.idx.insert(pb.idx.end(), {baseV + 1, baseV + 2, baseV + 3, baseV + 1, baseV + 3, baseV + 0});
        }
    }

    glbedit::Editor ed;
    ed.json["materials"] = J::array();
    J primitives = J::array();
    bool usedEmissiveExt = false, usedTransExt = false, usedIorExt = false;

    for (const auto& [colorIdx, pb] : primsByColor) {
        const auto rgba = scene.palette.rgba[colorIdx];
        const VoxelMaterial& vm = scene.palette.materials[colorIdx];
        const float lr = srgbToLinear(rgba[0]);
        const float lg = srgbToLinear(rgba[1]);
        const float lb = srgbToLinear(rgba[2]);

        char nameBuf[32];
        std::snprintf(nameBuf, sizeof(nameBuf), "vox_mat_%03d", int(colorIdx));
        J mat = {
            {"name", std::string(nameBuf)},
            {"pbrMetallicRoughness",
             {
                 {"baseColorFactor", J::array({lr, lg, lb, 1.0f})},
                 {"roughnessFactor", std::clamp(vm.roughness, 0.02f, 1.0f)},
                 {"metallicFactor", vm.type == VoxelMatType::Metal ? std::clamp(std::max(0.75f, vm.metallic), 0.0f, 1.0f)
                                                                   : std::clamp(vm.metallic, 0.0f, 1.0f)},
             }},
            {"doubleSided", vm.type == VoxelMatType::Glass},
        };
        J exts = J::object();
        if (vm.type == VoxelMatType::Emit || vm.emit > 0.01f) {
            const float strength = std::max(0.5f, vm.emissiveStrength());
            mat["emissiveFactor"] = J::array({lr, lg, lb});
            exts["KHR_materials_emissive_strength"] = {{"emissiveStrength", strength}};
            usedEmissiveExt = true;
        }
        if (vm.type == VoxelMatType::Glass || vm.transmission > 0.01f) {
            const float trans = std::clamp(vm.transmission > 0.01f ? vm.transmission : 0.90f, 0.0f, 1.0f);
            const float ior = std::clamp(vm.ior > 1.01f ? vm.ior : 1.48f, 1.01f, 3.0f);
            exts["KHR_materials_transmission"] = {{"transmissionFactor", trans}};
            exts["KHR_materials_ior"] = {{"ior", ior}};
            usedTransExt = true;
            usedIorExt = true;
        }
        if (!exts.empty()) mat["extensions"] = exts;

        const size_t matIdx = ed.json["materials"].size();
        ed.json["materials"].push_back(std::move(mat));

        const size_t posAcc = ed.addFloats(pb.pos, "VEC3", 34962, true);
        const size_t nrmAcc = ed.addFloats(pb.nrm, "VEC3", 34962, false);
        const size_t colAcc = ed.addFloats(pb.col, "VEC3", 34962, false);
        const size_t idxAcc = ed.addIndices(pb.idx, pb.pos.size() / 3);

        primitives.push_back({
            {"attributes", {{"POSITION", posAcc}, {"NORMAL", nrmAcc}, {"COLOR_0", colAcc}}},
            {"indices", idxAcc},
            {"material", matIdx},
        });
        stats.vertices += pb.pos.size() / 3;
        stats.triangles += pb.idx.size() / 3;
    }

    stats.materials = ed.json["materials"].size();
    J extUsed = J::array();
    if (usedEmissiveExt) extUsed.push_back("KHR_materials_emissive_strength");
    if (usedTransExt) extUsed.push_back("KHR_materials_transmission");
    if (usedIorExt) extUsed.push_back("KHR_materials_ior");
    if (!extUsed.empty()) ed.json["extensionsUsed"] = extUsed;

    ed.json["meshes"].push_back({{"name", "voxel_mesh"}, {"primitives", std::move(primitives)}});
    ed.json["nodes"].push_back({{"name", "voxel_scene"}, {"mesh", 0}});
    ed.json["scenes"][0]["nodes"].push_back(0);

    if (const auto parent = fs::path(outGlbPath).parent_path(); !parent.empty()) fs::create_directories(parent);
    const std::string staged = outGlbPath + ".staged.glb";
    if (fs::exists(staged)) fs::remove(staged);
    ed.write(staged);
    forge::renameReplacing(staged, outGlbPath);
    return stats;
}

ForgeMesh voxelGridToForgeMesh(const VoxelGrid& grid, const VoxelPalette& palette, const VoxelMeshOptions& opts, VoxelMeshStats* statsOut) {
    ForgeMesh fm;
    fm.name = "voxel_mesh";
    VoxelMeshStats stats;
    stats.solidVoxels = grid.count();
    if (grid.empty()) {
        if (statsOut) *statsOut = stats;
        return fm;
    }

    std::array<int32_t, 3> bMin{}, bMax{};
    grid.bounds(bMin, bMax);
    const double cx = opts.centerXY ? 0.5 * double(bMin[0] + bMax[0] + 1) : 0.0;
    const double cy = opts.centerXY ? 0.5 * double(bMin[1] + bMax[1] + 1) : 0.0;
    const double zBase = opts.centerXY ? double(bMin[2]) : 0.0;
    const double scale = std::max(1e-5, opts.voxelScale);

    const std::vector<EmittedQuad> quads = meshVoxelGridQuads(grid, palette, opts.greedy, opts.vertexAO, stats.rawVisibleFaces);
    stats.mergedQuads = quads.size();
    stats.quadCompressionRatio = stats.mergedQuads > 0 ? double(stats.rawVisibleFaces) / double(stats.mergedQuads) : 1.0;

    // Weld shared integer voxel vertices so `ForgeMesh` forms a clean watertight manifold quad mesh!
    struct IntKey {
        int32_t x, y, z;
        bool operator<(const IntKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
    };
    std::map<IntKey, uint32_t> vertMap;
    auto getVert = [&](const std::array<double, 3>& c) -> uint32_t {
        const IntKey k{int32_t(std::llround(c[0])), int32_t(std::llround(c[1])), int32_t(std::llround(c[2]))};
        if (auto it = vertMap.find(k); it != vertMap.end()) return it->second;
        const uint32_t idx = fm.appendPoint({(c[0] - cx) * scale, (c[2] - zBase) * scale, -(c[1] - cy) * scale});
        vertMap[k] = idx;
        return idx;
    };

    for (const auto& q : quads) {
        char matName[32];
        std::snprintf(matName, sizeof(matName), "vox_mat_%03d", int(q.colorIndex));
        fm.appendFace({getVert(q.corners[0]), getVert(q.corners[1]), getVert(q.corners[2]), getVert(q.corners[3])}, matName);
    }
    fm.buildTopology();
    stats.vertices = fm.numPoints();
    stats.triangles = fm.numFaces() * 2;
    if (statsOut) *statsOut = stats;
    return fm;
}

// ---- Triangle-AABB SAT Mesh Voxelizer (`voxelizeGLBToVox`) ----------------------------------------------------

nlohmann::json voxelizeGLBToVox(const std::string& inGlbPath, const std::string& outVoxPath, const VoxelizeOptions& opts) {
    const ReviewScene scene = loadReviewScene(inGlbPath, true);
    if (scene.positions.empty() || scene.triangles.empty()) {
        throw std::invalid_argument("voxelizeGLBToVox: GLB has no triangles");
    }
    const int res = std::clamp(opts.resolution, 8, 255);

    // Transform Forge Y-up `(x, y, z)` -> `.vox` Z-up `(x, -z, y)` (`det = +1`)
    auto toVoxCoord = [](Vec3 p) -> Vec3 { return {p.x, -p.z, p.y}; };
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const Vec3& p : scene.positions) {
        const Vec3 vp = toVoxCoord(p);
        lo = {std::min(lo.x, vp.x), std::min(lo.y, vp.y), std::min(lo.z, vp.z)};
        hi = {std::max(hi.x, vp.x), std::max(hi.y, vp.y), std::max(hi.z, vp.z)};
    }
    const double extent = std::max({1e-6, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
    const double scale = double(res - 1) / extent;
    const int sx = std::clamp(int(std::ceil((hi.x - lo.x) * scale)) + 1, 1, 255);
    const int sy = std::clamp(int(std::ceil((hi.y - lo.y) * scale)) + 1, 1, 255);
    const int sz = std::clamp(int(std::ceil((hi.z - lo.z) * scale)) + 1, 1, 255);

    auto sampleTriColor = [&](size_t tIdx) -> std::array<uint8_t, 3> {
        const uint32_t i0 = scene.triangles[tIdx * 3 + 0];
        const uint32_t i1 = scene.triangles[tIdx * 3 + 1];
        const uint32_t i2 = scene.triangles[tIdx * 3 + 2];
        float r = 1.f, g = 1.f, b = 1.f;
        if (i0 < scene.colors.size() && i1 < scene.colors.size() && i2 < scene.colors.size()) {
            r = (scene.colors[i0][0] + scene.colors[i1][0] + scene.colors[i2][0]) / 3.0f;
            g = (scene.colors[i0][1] + scene.colors[i1][1] + scene.colors[i2][1]) / 3.0f;
            b = (scene.colors[i0][2] + scene.colors[i1][2] + scene.colors[i2][2]) / 3.0f;
        }
        const int matId = tIdx < scene.triangleMaterial.size() ? scene.triangleMaterial[tIdx] : -1;
        if (matId >= 0 && size_t(matId) < scene.materials.size()) {
            const auto& sm = scene.materials[size_t(matId)];
            r *= sm.factor[0];
            g *= sm.factor[1];
            b *= sm.factor[2];
            if (sm.texture >= 0 && size_t(sm.texture) < scene.textures.size() &&
                i0 < scene.uv0.size() && i1 < scene.uv0.size() && i2 < scene.uv0.size()) {
                const auto& tx = scene.textures[size_t(sm.texture)];
                if (tx.width > 0 && tx.height > 0 && tx.rgba.size() >= size_t(tx.width * tx.height * 4)) {
                    const float u = (scene.uv0[i0][0] + scene.uv0[i1][0] + scene.uv0[i2][0]) / 3.0f;
                    const float v = (scene.uv0[i0][1] + scene.uv0[i1][1] + scene.uv0[i2][1]) / 3.0f;
                    const float uw = u - std::floor(u), vw = v - std::floor(v);
                    const int px = std::clamp(int(uw * float(tx.width)), 0, tx.width - 1);
                    const int py = std::clamp(int(vw * float(tx.height)), 0, tx.height - 1);
                    const size_t off = size_t((py * tx.width + px) * 4);
                    r *= srgbToLinear(tx.rgba[off + 0]);
                    g *= srgbToLinear(tx.rgba[off + 1]);
                    b *= srgbToLinear(tx.rgba[off + 2]);
                }
            }
        }
        return {linearToSrgb(r), linearToSrgb(g), linearToSrgb(b)};
    };

    // Accumulate per-voxel linear RGB sums in flat 3D buffer for fast palette quantization & solid fill
    const size_t vol = size_t(sx) * size_t(sy) * size_t(sz);
    std::vector<uint8_t> occ(vol, 0);
    std::vector<std::array<uint32_t, 4>> rgbAccum(vol, {0, 0, 0, 0});
    auto vIdx = [&](int x, int y, int z) -> size_t { return size_t((z * sy + y) * sx + x); };

    const size_t nTris = scene.triangles.size() / 3;
    for (size_t t = 0; t < nTris; ++t) {
        const Vec3 a = (toVoxCoord(scene.positions[scene.triangles[t * 3 + 0]]) - lo) * scale;
        const Vec3 b = (toVoxCoord(scene.positions[scene.triangles[t * 3 + 1]]) - lo) * scale;
        const Vec3 c = (toVoxCoord(scene.positions[scene.triangles[t * 3 + 2]]) - lo) * scale;
        const int x0 = std::clamp(int(std::floor(std::min({a.x, b.x, c.x}))), 0, sx - 1);
        const int x1 = std::clamp(int(std::ceil(std::max({a.x, b.x, c.x}))), 0, sx - 1);
        const int y0 = std::clamp(int(std::floor(std::min({a.y, b.y, c.y}))), 0, sy - 1);
        const int y1 = std::clamp(int(std::ceil(std::max({a.y, b.y, c.y}))), 0, sy - 1);
        const int z0 = std::clamp(int(std::floor(std::min({a.z, b.z, c.z}))), 0, sz - 1);
        const int z1 = std::clamp(int(std::ceil(std::max({a.z, b.z, c.z}))), 0, sz - 1);
        const auto srgb = sampleTriColor(t);
        for (int z = z0; z <= z1; ++z)
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    if (triIntersectsUnitBox(a, b, c, {double(x) + 0.5, double(y) + 0.5, double(z) + 0.5}, 0.52)) {
                        const size_t id = vIdx(x, y, z);
                        occ[id] = 1;
                        rgbAccum[id][0] += srgb[0];
                        rgbAccum[id][1] += srgb[1];
                        rgbAccum[id][2] += srgb[2];
                        rgbAccum[id][3] += 1;
                    }
                }
    }

    // Build adaptive 4-4-4 quantized palette (up to 255 most frequent colors) for crisp fidelity
    std::map<uint16_t, std::array<uint64_t, 4>> colorBuckets;
    for (size_t i = 0; i < vol; ++i) {
        if (!occ[i] || rgbAccum[i][3] == 0) continue;
        const uint8_t r = uint8_t(rgbAccum[i][0] / rgbAccum[i][3]);
        const uint8_t g = uint8_t(rgbAccum[i][1] / rgbAccum[i][3]);
        const uint8_t b = uint8_t(rgbAccum[i][2] / rgbAccum[i][3]);
        const uint16_t qk = uint16_t(((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4));
        auto& bk = colorBuckets[qk];
        bk[0] += r;
        bk[1] += g;
        bk[2] += b;
        bk[3] += 1;
    }
    std::vector<std::pair<uint64_t, std::array<uint8_t, 3>>> ranked;
    ranked.reserve(colorBuckets.size());
    for (const auto& [qk, bk] : colorBuckets) {
        ranked.push_back({bk[3], {uint8_t(bk[0] / bk[3]), uint8_t(bk[1] / bk[3]), uint8_t(bk[2] / bk[3])}});
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    VoxelScene voxScene;
    voxScene.palette = VoxelPalette::defaultVoxPalette();
    voxScene.palette.hasCustomPalette = true;
    const size_t nCustom = std::min<size_t>(255, ranked.size());
    for (size_t i = 0; i < nCustom; ++i) {
        voxScene.palette.rgba[i + 1] = {ranked[i].second[0], ranked[i].second[1], ranked[i].second[2], 255};
    }

    // Assign surface voxels to nearest palette entry
    std::vector<uint8_t> colorGrid(vol, 0);
    size_t surfaceVoxels = 0;
    for (size_t i = 0; i < vol; ++i) {
        if (!occ[i] || rgbAccum[i][3] == 0) continue;
        const uint8_t r = uint8_t(rgbAccum[i][0] / rgbAccum[i][3]);
        const uint8_t g = uint8_t(rgbAccum[i][1] / rgbAccum[i][3]);
        const uint8_t b = uint8_t(rgbAccum[i][2] / rgbAccum[i][3]);
        uint8_t best = 1;
        int64_t bestD = std::numeric_limits<int64_t>::max();
        const size_t lim = std::max<size_t>(1, nCustom);
        for (size_t pi = 1; pi <= lim; ++pi) {
            const int64_t dr = int64_t(voxScene.palette.rgba[pi][0]) - r;
            const int64_t dg = int64_t(voxScene.palette.rgba[pi][1]) - g;
            const int64_t db = int64_t(voxScene.palette.rgba[pi][2]) - b;
            const int64_t d2 = dr * dr + dg * dg + db * db;
            if (d2 < bestD) { bestD = d2; best = uint8_t(pi); }
        }
        colorGrid[i] = best;
        ++surfaceVoxels;
    }

    // Optional solid interior fill via 6-connected exterior air flood-fill on padded `(sx+2)x(sy+2)x(sz+2)` grid
    size_t interiorFilled = 0;
    if (opts.solidFill && surfaceVoxels > 0) {
        const int px = sx + 2, py = sy + 2, pz = sz + 2;
        auto pIdx = [&](int x, int y, int z) -> size_t { return size_t((z * py + y) * px + x); };
        std::vector<uint8_t> outside(size_t(px) * size_t(py) * size_t(pz), 0);
        std::queue<std::array<int, 3>> q;
        outside[pIdx(0, 0, 0)] = 1;
        q.push({0, 0, 0});
        static constexpr int kD6[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        while (!q.empty()) {
            const auto cur = q.front();
            q.pop();
            for (const auto& d : kD6) {
                const int nx = cur[0] + d[0], ny = cur[1] + d[1], nz = cur[2] + d[2];
                if (nx < 0 || ny < 0 || nz < 0 || nx >= px || ny >= py || nz >= pz) continue;
                const size_t pid = pIdx(nx, ny, nz);
                if (outside[pid]) continue;
                if (nx >= 1 && nx <= sx && ny >= 1 && ny <= sy && nz >= 1 && nz <= sz) {
                    if (occ[vIdx(nx - 1, ny - 1, nz - 1)]) continue;
                }
                outside[pid] = 1;
                q.push({nx, ny, nz});
            }
        }
        const uint8_t fillColor = nCustom > 0 ? uint8_t(1) : uint8_t(1);
        for (int z = 0; z < sz; ++z)
            for (int y = 0; y < sy; ++y)
                for (int x = 0; x < sx; ++x) {
                    if (!occ[vIdx(x, y, z)] && !outside[pIdx(x + 1, y + 1, z + 1)]) {
                        colorGrid[vIdx(x, y, z)] = fillColor;
                        ++interiorFilled;
                    }
                }
    }

    VoxelModel mod;
    mod.size = {sx, sy, sz};
    for (int z = 0; z < sz; ++z)
        for (int y = 0; y < sy; ++y)
            for (int x = 0; x < sx; ++x) {
                const uint8_t c = colorGrid[vIdx(x, y, z)];
                if (c != 0) mod.grid.set(x, y, z, c);
            }
    voxScene.models.push_back(std::move(mod));
    saveVoxFile(voxScene, outVoxPath);

    return {
        {"schema", "forge.vox-export/1"},
        {"ok", surfaceVoxels > 0},
        {"in", inGlbPath},
        {"out", outVoxPath},
        {"grid_size", J::array({sx, sy, sz})},
        {"source_triangles", nTris},
        {"surface_voxels", surfaceVoxels},
        {"interior_filled", interiorFilled},
        {"total_voxels", surfaceVoxels + interiorFilled},
        {"palette_colors", nCustom},
    };
}

} // namespace forge::blender
