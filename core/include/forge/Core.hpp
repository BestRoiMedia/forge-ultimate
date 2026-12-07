#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
namespace forge {
struct Vec3 {
    double x{}, y{}, z{};
};
struct Mesh {
    std::vector<Vec3> positions;
    std::vector<uint32_t> triangles;
    std::vector<uint8_t> cutFaces;
    std::vector<std::string> faceMaterials;
    std::vector<uint32_t> faceIDs;
    // Optional linear RGB per position, from an imported texture. Previews use it in place
    // of the face material's flat colour.
    std::vector<std::array<float, 3>> vertexColors;
};
struct MeshBounds {
    Vec3 minimum, maximum;
};
struct Metrics {
    double volume{}, surfaceArea{};
    Vec3 minimum, maximum;
    size_t vertices{}, triangles{}, components{};
    bool watertight{};
};
struct MassProperties {
    double volumeM3{}, massKg{}, densityKgM3{};
    Vec3 centerOfMass{};
    std::array<double, 9> inertiaTensor{};
    double convexHullVolumeM3{}, enclosureRatio{1.0};
    bool watertight{}, hollow{};
};
Mesh box(Vec3 dimensions, double bevel = 0);
Mesh sculptStone(Vec3 dimensions, uint32_t seed = 1, double detail = .015, double weathering = .6);
Mesh painted(Mesh input, const std::string& material);
Mesh booleanOp(const Mesh& a, const Mesh& b, const std::string& operation);
Mesh transformed(const Mesh& input, Vec3 translation = {}, Vec3 rotationDegrees = {},
                 Vec3 scale = {1, 1, 1});
Mesh mirrored(const Mesh& input, Vec3 normal);
Mesh extrude(const std::vector<std::vector<double>>& profile, double height, int divisions = 0,
             double twist = 0, double taper = 1);
Mesh revolve(const std::vector<std::vector<double>>& profile, int segments = 64,
             double degrees = 360);
Mesh hull(const std::vector<Mesh>& inputs);
Mesh convexHullPoints(const std::vector<Vec3>& points);
std::vector<Mesh> convexDecomposition(const Mesh& input, int maxHulls = 8,
                                      double concavityTolerance = 0.025);
MassProperties computeMassProperties(const Mesh& input, double densityKgM3 = 600.0);
Mesh weathered(const Mesh& input, double age, uint32_t seed = 1);
std::vector<Mesh> fractureSolid(const Mesh& input, int pieces, uint32_t seed = 42,
                                Vec3 grain = {0, 1, 0});
Mesh combineDisjointMeshes(const std::vector<Mesh>& parts);
std::vector<std::vector<Vec3>> slice(const Mesh& input, double z);
Mesh subtractBox(const Mesh& input, Vec3 dimensions, Vec3 center);
std::pair<Mesh, Mesh> split(const Mesh& input, Vec3 normal, double offset);
// Checks coordinates and triangle indices without constructing a solid.
MeshBounds meshBounds(const Mesh& input);
Metrics inspect(const Mesh& input);
void writeOBJ(const Mesh& mesh, const std::string& path, bool replace = false);
} // namespace forge
