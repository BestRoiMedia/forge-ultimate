#pragma once
#include "forge/Core.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

// Clean-room sparse voxel engine (`ForgeVoxel`):
//   - Native MagicaVoxel `.vox` RIFF import/export from ephtracy's public `.vox` format specification
//     (`MAIN`, `PACK`, `SIZE`, `XYZI`, `RGBA`, `MATL`, `MATT`, `nTRN`, `nGRP`, `nSHP`, `LAYR`).
//   - Sparse 8x8x8 brick grid (`VoxelGrid`) with Amanatides & Woo (1987) exact 3D DDA ray casting.
//   - Analytic SDF & CSG voxel brushes (Union, Subtract, Intersect, Paint, Hollow, Mirror, Dilate, Erode).
//   - Mikola Lysenko (2012) greedy quad meshing with per-vertex voxel AO and multi-material glTF 2.0 `.glb` export.
//   - Triangle-AABB SAT mesh voxelization (`voxelizeGLBToVox`) with optional solid interior fill.
namespace forge::blender {

enum class VoxelMatType : uint8_t {
    Diffuse = 0,
    Metal = 1,
    Glass = 2,
    Emit = 3,
};

struct VoxelMaterial {
    VoxelMatType type{VoxelMatType::Diffuse};
    float weight{0.0f};       // blend weight [0..1]
    float roughness{0.55f};   // PBR roughness [0..1]
    float metallic{0.0f};     // PBR metalness [0..1]
    float specular{0.5f};     // dielectric specular [0..1]
    float ior{1.5f};          // index of refraction (glass/water)
    float transmission{0.0f}; // [0..1] glass transparency
    float emit{0.0f};         // emissive factor [0..1]
    float flux{0.0f};         // emissive power exponent [0..4]

    float emissiveStrength() const;
};

struct VoxelPalette {
    // Index 0 is reserved for empty air; indices 1..255 are solid palette entries (sRGB 0..255).
    std::array<std::array<uint8_t, 4>, 256> rgba{};
    std::array<VoxelMaterial, 256> materials{};
    bool hasCustomPalette{false};

    VoxelPalette();
    static VoxelPalette defaultVoxPalette();
    uint8_t findNearestColor(uint8_t r, uint8_t g, uint8_t b, VoxelMatType type = VoxelMatType::Diffuse) const;
};

struct VoxelHit {
    bool hit{false};
    int32_t x{0}, y{0}, z{0};
    int32_t nx{0}, ny{0}, nz{0};
    uint8_t color{0};
    double t{0.0};
};

// Sparse 8x8x8 brick grid supporting signed 3D integer coordinates (Z-up in native `.vox` space).
class VoxelGrid {
  public:
    static constexpr int kBrickShift = 3;
    static constexpr int kBrickSize = 1 << kBrickShift; // 8
    static constexpr int kBrickMask = kBrickSize - 1;
    static constexpr int kBrickVolume = kBrickSize * kBrickSize * kBrickSize; // 512

    struct Brick {
        std::array<uint8_t, kBrickVolume> voxels{};
        uint16_t solidCount{0};
    };

    uint8_t get(int32_t x, int32_t y, int32_t z) const;
    void set(int32_t x, int32_t y, int32_t z, uint8_t colorIndex);
    void erase(int32_t x, int32_t y, int32_t z) { set(x, y, z, 0); }
    void clear();

    size_t count() const { return totalSolid_; }
    size_t brickCount() const { return bricks_.size(); }
    bool empty() const { return totalSolid_ == 0; }

    // Inclusive integer bounds `[minV, maxV]`. Returns false when empty.
    bool bounds(std::array<int32_t, 3>& minV, std::array<int32_t, 3>& maxV) const;

    // Iterate over every non-empty voxel `(x, y, z, colorIndex)`.
    void forEachSolid(const std::function<void(int32_t, int32_t, int32_t, uint8_t)>& fn) const;

    // Amanatides & Woo (1987) exact 3D DDA ray cast in voxel coordinates (voxel `(x,y,z)` spans `[x,x+1] x [y,y+1] x [z,z+1]`).
    VoxelHit raycast(Vec3 origin, Vec3 dir, double maxDist = 1e6) const;

  private:
    static int64_t packBrickKey(int32_t bx, int32_t by, int32_t bz);
    static void unpackBrickKey(int64_t key, int32_t& bx, int32_t& by, int32_t& bz);
    static int32_t floorDiv8(int32_t v) { return v >= 0 ? (v >> kBrickShift) : -(((-v - 1) >> kBrickShift) + 1); }
    static int32_t mod8(int32_t v) { return v & kBrickMask; }

    std::unordered_map<int64_t, Brick> bricks_;
    size_t totalSolid_{0};
};

struct VoxelModel {
    std::array<int32_t, 3> size{0, 0, 0};
    VoxelGrid grid;
};

struct VoxelInstance {
    int32_t modelId{0};
    std::array<int32_t, 3> translation{0, 0, 0};
    // Orthonormal signed permutation matrix (rows of 3x3 rotation, ephtracy `_r` convention).
    std::array<std::array<int32_t, 3>, 3> rotation{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    int32_t layerId{0};
    bool hidden{false};
    std::string name;
};

struct VoxelLayer {
    int32_t id{0};
    std::string name;
    bool hidden{false};
};

struct VoxelScene {
    std::vector<VoxelModel> models;
    std::vector<VoxelInstance> instances;
    std::vector<VoxelLayer> layers;
    VoxelPalette palette;

    // Flatten all visible instances (applying `_r` rotation and `_t` translation) into a single world-space grid.
    VoxelGrid bakeWorldGrid() const;
    size_t totalVoxels() const;
};

enum class VoxelCsgOp : uint8_t {
    Union = 0,     // overwrite/add solid voxels
    Subtract = 1,  // carve voxels to 0
    Intersect = 2, // keep only existing voxels inside primitive (optionally recolor if color > 0)
    Paint = 3,     // recolor existing solid voxels inside primitive
};

// Analytic SDF / Boolean voxel sculpting brushes (coordinates in native `.vox` Z-up grid space)
size_t voxelBrushBox(VoxelGrid& grid, Vec3 lo, Vec3 hi, VoxelCsgOp op, uint8_t color, double roundRadius = 0.0);
size_t voxelBrushSphere(VoxelGrid& grid, Vec3 center, double radius, VoxelCsgOp op, uint8_t color);
size_t voxelBrushEllipsoid(VoxelGrid& grid, Vec3 center, Vec3 radii, VoxelCsgOp op, uint8_t color);
size_t voxelBrushCylinder(VoxelGrid& grid, Vec3 a, Vec3 b, double radius, VoxelCsgOp op, uint8_t color);
size_t voxelBrushCapsule(VoxelGrid& grid, Vec3 a, Vec3 b, double radius, VoxelCsgOp op, uint8_t color);
size_t voxelBrushCone(VoxelGrid& grid, Vec3 base, Vec3 apex, double rBase, double rApex, VoxelCsgOp op, uint8_t color);
size_t voxelBrushTorus(VoxelGrid& grid, Vec3 center, double majorR, double minorR, int axis, VoxelCsgOp op, uint8_t color);
size_t voxelHollow(VoxelGrid& grid, int thickness = 1);
size_t voxelMirror(VoxelGrid& grid, int axis, int32_t pivotCoord);
size_t voxelDilate(VoxelGrid& grid, uint8_t fillColor = 0); // 0 = inherit neighbor color
size_t voxelErode(VoxelGrid& grid);

// Declarative JSON voxel sculpting script runner (palette definitions + CSG/SDF/morph/paint ops)
nlohmann::json applyVoxelScriptOps(VoxelScene& scene, const nlohmann::json& script);

// Native `.vox` RIFF I/O (ephtracy public spec)
VoxelScene loadVoxFile(const std::string& path);
void saveVoxFile(const VoxelScene& scene, const std::string& path);

// Meshing & GLB conversion
struct VoxelMeshOptions {
    bool greedy{true};         // Mikola Lysenko greedy quad merging (vs per-face culled quads)
    bool vertexAO{true};       // 4-level voxel corner ambient occlusion baked into linear COLOR_0
    double voxelScale{0.05};   // meters per voxel in output Y-up glTF space
    bool centerXY{true};       // center X/Y horizontally and ground minZ at y = 0
};

struct VoxelMeshStats {
    size_t solidVoxels{0};
    size_t rawVisibleFaces{0};
    size_t mergedQuads{0};
    size_t triangles{0};
    size_t vertices{0};
    size_t materials{0};
    double quadCompressionRatio{1.0};
};

// Export a `VoxelScene` to multi-material glTF 2.0 `.glb` (preserving PBR diffuse, metal, glass, emissive materials).
VoxelMeshStats voxelSceneToGLB(const VoxelScene& scene, const std::string& outGlbPath, const VoxelMeshOptions& opts = {});

// Convert a `VoxelGrid` to an in-memory polygonal `ForgeMesh` (quads in Y-up Forge space).
ForgeMesh voxelGridToForgeMesh(const VoxelGrid& grid, const VoxelPalette& palette, const VoxelMeshOptions& opts = {}, VoxelMeshStats* statsOut = nullptr);

// Voxelize any `.glb` triangle mesh into a `.vox` scene via triangle-AABB SAT rasterization + optional solid flood fill.
struct VoxelizeOptions {
    int resolution{64}; // target voxels along longest AABB axis [8..255]
    bool solidFill{true};
};

nlohmann::json voxelizeGLBToVox(const std::string& inGlbPath, const std::string& outVoxPath, const VoxelizeOptions& opts = {});

// Rotation byte helpers for ephtracy `.vox` `nTRN` `_r` field
std::array<std::array<int32_t, 3>, 3> decodeVoxRotation(uint8_t r);
uint8_t encodeVoxRotation(const std::array<std::array<int32_t, 3>, 3>& mat);

} // namespace forge::blender
