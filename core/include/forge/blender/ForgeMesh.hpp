#pragma once
#include "forge/Core.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Clean-room polygonal radial/half-edge editable mesh (`ForgeMesh`) and multi-layer GLB scene bridge.
// References: Weiler (1985) Radial-Edge Structure; Botsch et al. (2010) Polygon Mesh Processing.
namespace forge::blender {

enum class AttrDomain : uint8_t {
    Point = 0,
    Edge = 1,
    Face = 2,
    Corner = 3,
};

enum class AttrType : uint8_t {
    Float = 0,
    Int = 1,
    Bool = 2,
    Vec2 = 3,
    Vec3 = 4,
    Vec4 = 5,
    String = 6,
};

int attrComponents(AttrType type);
std::string domainName(AttrDomain d);
AttrDomain parseDomain(const std::string& s);

struct AttributeLayer {
    std::string name;
    AttrDomain domain{AttrDomain::Point};
    AttrType type{AttrType::Float};
    std::vector<double> fdata;      // Float(1), Vec2(2), Vec3(3), Vec4(4)
    std::vector<int32_t> idata;     // Int(1), Bool(1)
    std::vector<std::string> sdata; // String(1)

    void resize(size_t count);
    size_t count() const;
};

struct MeshEdge {
    uint32_t v0{}, v1{};
    int32_t firstCorner{-1}; // head of radial-next corner cycle incident to this undirected edge
    uint32_t valence{};      // 0 = loose, 1 = boundary, 2 = manifold interior, >=3 = non-manifold
};

struct TopologySummary {
    size_t points{};
    size_t edges{};
    size_t faces{};
    size_t corners{};
    size_t triangles{};
    size_t quads{};
    size_t ngons{};
    size_t boundaryEdges{};
    size_t nonManifoldEdges{};
    size_t loosePoints{};
    bool manifold{true};
    bool watertight{true};
    nlohmann::json toJson() const;
};

struct ForgeMeshExtras; // subdivision levels, sculpt-layer settings (forge/blender/Multires.hpp); kept in NAME.forgemesh

class ForgeMesh {
  public:
    std::string name{"mesh"};
    std::vector<Vec3> positions;
    // Face `f` owns corners `[faceOffsets[f], faceOffsets[f + 1])`.
    std::vector<uint32_t> faceOffsets{0};
    std::vector<uint32_t> cornerVerts;

    // Built/maintained by `buildTopology()`:
    std::vector<MeshEdge> edges;
    std::vector<uint32_t> cornerEdges;
    std::vector<int32_t> cornerRadialNext;
    std::vector<std::vector<uint32_t>> pointEdges;
    std::vector<std::vector<uint32_t>> pointFaces;

    // Optional 4-influence skinning per point (preserved & interpolated across topology/subdiv/remesh ops):
    std::vector<std::array<uint16_t, 4>> skinJoints;
    std::vector<std::array<float, 4>> skinWeights;

    // Named attributes keyed by `domain:name` (accessible via helper methods below):
    std::map<std::string, AttributeLayer> attributes;

    bool modified{false};

    // Optional data that is not per-element: subdivision levels and sculpt-layer settings. Shared between copies;
    // writers replace the pointer (copy-on-write) instead of editing the shared object.
    std::shared_ptr<const ForgeMeshExtras> extras;

    size_t numPoints() const { return positions.size(); }
    size_t numEdges() const { return edges.size(); }
    size_t numFaces() const { return faceOffsets.empty() ? 0 : faceOffsets.size() - 1; }
    size_t numCorners() const { return cornerVerts.size(); }
    size_t domainSize(AttrDomain d) const;

    uint32_t faceDegree(uint32_t f) const { return faceOffsets[f + 1] - faceOffsets[f]; }
    uint32_t faceCornerStart(uint32_t f) const { return faceOffsets[f]; }
    uint32_t cornerNextInFace(uint32_t f, uint32_t c) const {
        const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
        return (c + 1 < e) ? (c + 1) : s;
    }
    uint32_t cornerPrevInFace(uint32_t f, uint32_t c) const {
        const uint32_t s = faceOffsets[f], e = faceOffsets[f + 1];
        return (c > s) ? (c - 1) : (e - 1);
    }

    Vec3 faceNormal(uint32_t f) const;
    double faceArea(uint32_t f) const;
    Vec3 faceCentroid(uint32_t f) const;
    std::vector<Vec3> computePointNormals() const;
    double edgeDihedralAngleRad(uint32_t e) const;
    int32_t findEdge(uint32_t va, uint32_t vb) const;

    // Rebuild undirected edge table, radial-edge corner cycles, and point incidence lists.
    void buildTopology();
    TopologySummary summarizeTopology() const;

    // Attribute management & automatic domain conversion (Point <-> Face <-> Edge <-> Corner):
    static std::string attrKey(AttrDomain d, const std::string& attrName);
    AttributeLayer& ensureAttribute(AttrDomain d, const std::string& attrName, AttrType type);
    const AttributeLayer* findAttribute(AttrDomain d, const std::string& attrName) const;
    AttributeLayer* findAttribute(AttrDomain d, const std::string& attrName);
    bool hasAttribute(AttrDomain d, const std::string& attrName) const;
    AttributeLayer convertAttributeDomain(const AttributeLayer& src, AttrDomain targetDomain) const;

    // Named boolean selection regions (`region:<name>`):
    void setRegionMask(AttrDomain d, const std::string& regionName, const std::vector<uint8_t>& mask);
    std::vector<uint8_t> getRegionMask(AttrDomain d, const std::string& regionName) const;
    std::vector<std::string> listRegions() const;

    // Append a new vertex whose position, skin weights, and Point attributes are interpolated from `sources` (`(vIdx, weight)`).
    uint32_t appendInterpolatedPoint(const std::vector<std::pair<uint32_t, double>>& sources);
    uint32_t appendPoint(Vec3 p);
    uint32_t appendFace(const std::vector<uint32_t>& verts, const std::string& material = "");

    // Lossless conversion to/from Forge's triangle `Mesh`:
    static ForgeMesh fromMesh(const Mesh& triMesh, const std::string& meshName = "mesh");
    Mesh toMesh() const;
};

// Multi-mesh GLB scene bridge that preserves skeletons, animations, materials, textures, and extras,
// and guarantees byte-identical GLB output when no layer was modified.
struct ForgeSceneLayer {
    int meshIndex{-1};
    // A layer made in this session (meshIndex -1) is written as a new mesh + node that copies this source mesh's
    // material, skin and transform (e.g. a part separated from a layer).
    int newFromMeshIndex{-1};
    int primitiveIndex{0};
    std::string name;
    ForgeMesh mesh;

    // Baseline snapshots recorded on `loadGLB` so non-destructive / regional edits never
    // overwrite untouched shading normals, tangents, UVs, colors, skin weights, or positions.
    std::vector<Vec3> origPositions;
    std::vector<uint32_t> origFaceOffsets;
    std::vector<uint32_t> origCornerVerts;
    std::vector<double> origNormalsF;
    std::vector<double> origTangentsF;
    std::vector<double> origUvF;
    std::vector<double> origUv1F;
    std::vector<double> origColorF;
    std::vector<std::array<uint16_t, 4>> origSkinJoints;
    std::vector<std::array<float, 4>> origSkinWeights;
    bool hadOrigNormals{false};
    bool hadOrigTangents{false};
    bool hadOrigUv{false};
    bool hadOrigUv1{false};
    bool hadOrigColor{false};
    bool hadOrigSkin{false};
};

class ForgeScene {
  public:
    std::string sourcePath;
    std::vector<uint8_t> originalBytes;
    std::vector<ForgeSceneLayer> layers;
    nlohmann::json gltfJson;

    static ForgeScene loadGLB(const std::string& path);
    ForgeSceneLayer* findLayer(const std::string& name);
    const ForgeSceneLayer* findLayer(const std::string& name) const;
    void saveGLB(const std::string& outPath) const;

    // Combine all layers (or one named layer) into a single `ForgeMesh` for whole-character analysis.
    ForgeMesh mergedMesh(const std::string& onlyPart = "") const;
};

// Round-trip verification helper: loads every layer of `inputGlb` into `ForgeMesh`, builds radial-edge
// topology, verifies 0-ULP attribute & index round-trip, writes `outputGlb`, and returns SHA-256 / topology metrics.
nlohmann::json roundTripForgeSceneGLB(const std::string& inputGlb, const std::string& outputGlb);

} // namespace forge::blender
