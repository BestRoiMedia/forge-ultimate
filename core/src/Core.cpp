#include "forge/Core.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <manifold/cross_section.h>
#include <manifold/manifold.h>
#include <map>
#include <numeric>
#include <stdexcept>
namespace forge {
using manifold::Manifold;
using manifold::MeshGL;
using manifold::vec3;

static vec3 v(Vec3 p) { return {p.x, p.y, p.z}; }

static void validDimensions(Vec3 p) {
    if (!std::isfinite(p.x + p.y + p.z) || std::min({p.x, p.y, p.z}) <= 0 ||
        std::max({p.x, p.y, p.z}) > 10000) {
        throw std::invalid_argument("dimensions must be finite positive metres, maximum 10000");
    }
}

struct Regions {
    std::map<uint32_t, std::string> names;
};

static Manifold solid(const Mesh& mesh, Regions& regions) {
    if (mesh.positions.empty() || mesh.triangles.empty() || mesh.triangles.size() % 3 ||
        mesh.triangles.size() > 6000000) {
        throw std::invalid_argument("invalid or excessive triangle data");
    }
    size_t nf = mesh.triangles.size() / 3;
    if (!mesh.faceMaterials.empty() && mesh.faceMaterials.size() != nf) {
        throw std::invalid_argument("material metadata length mismatch");
    }
    if (!mesh.faceIDs.empty() && mesh.faceIDs.size() != nf) {
        throw std::invalid_argument("face metadata length mismatch");
    }
    MeshGL raw;
    raw.numProp = 3;
    for (auto p : mesh.positions) {
        if (!std::isfinite(p.x + p.y + p.z)) {
            throw std::invalid_argument("nonfinite vertex");
        }
        raw.vertProperties.insert(raw.vertProperties.end(), {float(p.x), float(p.y), float(p.z)});
    }
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t f = 0; f < nf; f++) {
        groups[mesh.faceMaterials.empty() ? "unassigned" : mesh.faceMaterials[f]].push_back(f);
    }
    uint32_t next = Manifold::ReserveIDs(uint32_t(groups.size()));
    for (const auto& [name, faces] : groups) {
        raw.runIndex.push_back(uint32_t(raw.triVerts.size()));
        raw.runOriginalID.push_back(next);
        regions.names[next++] = name;
        for (auto face : faces) {
            for (int k = 0; k < 3; k++) {
                auto index = mesh.triangles[face * 3 + k];
                if (index >= mesh.positions.size()) {
                    throw std::invalid_argument("triangle index out of range");
                }
                raw.triVerts.push_back(index);
            }
            raw.faceID.push_back(mesh.faceIDs.empty() ? uint32_t(face) : mesh.faceIDs[face]);
        }
    }
    raw.runIndex.push_back(uint32_t(raw.triVerts.size()));
    raw.Merge();
    Manifold result(raw);
    if (result.Status() != Manifold::Error::NoError) {
        throw std::invalid_argument("input mesh must be an oriented watertight solid");
    }
    return result;
}

static Manifold solid(const Mesh& mesh) {
    Regions regions;
    return solid(mesh, regions);
}

static Mesh mesh(const Manifold& object, const Regions& regions = {},
                 const std::string& generatedMaterial = "unassigned") {
    if (object.Status() != Manifold::Error::NoError) {
        throw std::runtime_error("geometry operation failed manifold validation");
    }
    auto raw = object.GetMeshGL();
    Mesh result;
    result.triangles = raw.triVerts;
    for (size_t i = 0; i < raw.vertProperties.size(); i += raw.numProp) {
        result.positions.push_back(
            {raw.vertProperties[i], raw.vertProperties[i + 1], raw.vertProperties[i + 2]});
    }
    size_t nf = result.triangles.size() / 3;
    result.cutFaces.resize(nf, generatedMaterial == "fresh_cut" ||
                                   generatedMaterial == "splinter_grain");
    result.faceMaterials.resize(nf, generatedMaterial);
    result.faceIDs = raw.faceID;
    if (result.faceIDs.size() != nf) {
        result.faceIDs.resize(nf);
        std::iota(result.faceIDs.begin(), result.faceIDs.end(), 0);
    }
    for (size_t run = 0; run < raw.runOriginalID.size(); run++) {
        auto it = regions.names.find(raw.runOriginalID[run]);
        if (it == regions.names.end()) {
            continue;
        }
        size_t end = run + 1 < raw.runIndex.size() ? raw.runIndex[run + 1] : raw.triVerts.size();
        for (size_t i = raw.runIndex[run]; i < end; i += 3) {
            result.faceMaterials[i / 3] = it->second;
            result.cutFaces[i / 3] = (it->second == "fresh_cut" || it->second == "splinter_grain");
        }
    }
    return result;
}

Mesh painted(Mesh input, const std::string& material) {
    if (material.empty() || material.size() > 128) {
        throw std::invalid_argument("material name must be 1-128 characters");
    }
    input.faceMaterials.assign(input.triangles.size() / 3, material);
    input.cutFaces.assign(input.triangles.size() / 3,
                          material == "fresh_cut" || material == "splinter_grain");
    return input;
}

Mesh box(Vec3 dimensions, double bevel) {
    validDimensions(dimensions);
    if (!std::isfinite(bevel) || bevel < 0 ||
        bevel >= std::min({dimensions.x, dimensions.y, dimensions.z}) * .45) {
        throw std::invalid_argument("bevel must be smaller than 45% of the narrowest dimension");
    }
    Manifold object = Manifold::Cube(v(dimensions), true);
    if (bevel > 0) {
        object = Manifold::Cube(v(dimensions) - vec3(2 * bevel), true)
                     .MinkowskiSum(Manifold::Sphere(bevel, 12));
    }
    return mesh(object);
}

Mesh booleanOp(const Mesh& a, const Mesh& b, const std::string& operation) {
    Regions regions;
    auto left = solid(a, regions), right = solid(b, regions);
    if (operation == "union") {
        return mesh(left + right, regions);
    }
    if (operation == "subtract") {
        return mesh(left - right, regions);
    }
    if (operation == "intersect") {
        return mesh(left ^ right, regions);
    }
    throw std::invalid_argument("boolean operation must be union, subtract or intersect");
}

Mesh transformed(const Mesh& input, Vec3 translation, Vec3 rotation, Vec3 scale) {
    if (!std::isfinite(translation.x + translation.y + translation.z + rotation.x + rotation.y +
                       rotation.z + scale.x + scale.y + scale.z) ||
        std::min({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z)}) < 1e-8) {
        throw std::invalid_argument("invalid transform");
    }
    Regions regions;
    auto object = solid(input, regions);
    return mesh(
        object.Scale(v(scale)).Rotate(rotation.x, rotation.y, rotation.z).Translate(v(translation)),
        regions);
}

Mesh mirrored(const Mesh& input, Vec3 normal) {
    if (!std::isfinite(normal.x + normal.y + normal.z) ||
        normal.x * normal.x + normal.y * normal.y + normal.z * normal.z < 1e-12) {
        throw std::invalid_argument("invalid mirror normal");
    }
    Regions regions;
    return mesh(solid(input, regions).Mirror(v(normal)), regions);
}

static manifold::Polygons polygon(const std::vector<std::vector<double>>& profile) {
    if (profile.size() < 3 || profile.size() > 10000) {
        throw std::invalid_argument("profile needs 3-10000 points");
    }
    manifold::SimplePolygon points;
    for (auto& p : profile) {
        if (p.size() != 2 || !std::isfinite(p[0] + p[1])) {
            throw std::invalid_argument("profile points require two finite coordinates");
        }
        points.push_back({p[0], p[1]});
    }
    return manifold::CrossSection(manifold::Polygons{points}).ToPolygons();
}

Mesh extrude(const std::vector<std::vector<double>>& profile, double height, int divisions,
             double twist, double taper) {
    if (!std::isfinite(height + twist + taper) || height <= 0 || divisions < 0 || divisions > 256 ||
        taper < 0) {
        throw std::invalid_argument("invalid extrusion");
    }
    return mesh(Manifold::Extrude(polygon(profile), height, divisions, twist, {taper, taper}));
}

Mesh revolve(const std::vector<std::vector<double>>& profile, int segments, double degrees) {
    if (segments < 3 || segments > 4096 || !std::isfinite(degrees) || degrees <= 0 ||
        degrees > 360) {
        throw std::invalid_argument("invalid revolve");
    }
    return mesh(Manifold::Revolve(polygon(profile), segments, degrees));
}

Mesh hull(const std::vector<Mesh>& inputs) {
    if (inputs.empty() || inputs.size() > 256) {
        throw std::invalid_argument("hull requires 1-256 inputs");
    }
    std::vector<Manifold> solids;
    for (const auto& input : inputs) {
        solids.push_back(solid(input));
    }
    return mesh(Manifold::Hull(solids));
}

Mesh convexHullPoints(const std::vector<Vec3>& points) {
    if (points.size() < 4) {
        throw std::invalid_argument("convex hull requires at least 4 points");
    }
    std::vector<vec3> pts;
    pts.reserve(points.size());
    for (auto p : points) {
        if (!std::isfinite(p.x + p.y + p.z)) {
            throw std::invalid_argument("nonfinite point in convex hull");
        }
        pts.push_back(v(p));
    }
    return mesh(Manifold::Hull(pts));
}

std::vector<Mesh> convexDecomposition(const Mesh& input, int maxHulls, double concavityTolerance) {
    if (maxHulls < 1 || maxHulls > 64 || !std::isfinite(concavityTolerance) ||
        concavityTolerance < 0) {
        throw std::invalid_argument("invalid convex decomposition parameters");
    }
    if (input.positions.empty()) {
        throw std::invalid_argument("cannot decompose empty mesh");
    }
    auto stats = inspect(input);
    if (!stats.watertight) {
        return {convexHullPoints(input.positions)};
    }
    struct Piece {
        Manifold solidPart;
        Manifold hullPart;
        double concavity;
    };
    auto makePiece = [](Manifold s) -> Piece {
        Manifold h = s.Hull();
        double hv = std::max(1e-12, h.Volume());
        double sv = std::max(0.0, s.Volume());
        return {std::move(s), std::move(h), std::max(0.0, (hv - sv) / hv)};
    };
    std::vector<Piece> pieces;
    for (auto& comp : solid(input).Decompose()) {
        if (comp.Volume() > 1e-12) {
            pieces.push_back(makePiece(std::move(comp)));
        }
    }
    if (pieces.empty()) {
        return {convexHullPoints(input.positions)};
    }
    while (int(pieces.size()) < maxHulls) {
        auto worstIt =
            std::max_element(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) {
                return a.concavity < b.concavity;
            });
        if (worstIt == pieces.end() || worstIt->concavity <= concavityTolerance) {
            break;
        }
        Manifold deficit = worstIt->hullPart - worstIt->solidPart;
        auto boxS = worstIt->solidPart.BoundingBox();
        vec3 pivot = (boxS.min + boxS.max) * 0.5;
        if (!deficit.IsEmpty()) {
            auto boxD = deficit.BoundingBox();
            pivot = (boxD.min + boxD.max) * 0.5;
        }
        double bestScore = std::numeric_limits<double>::infinity();
        std::pair<Manifold, Manifold> bestSplit;
        bool foundSplit = false;
        const std::array<vec3, 3> axes = {vec3{1, 0, 0}, vec3{0, 1, 0}, vec3{0, 0, 1}};
        for (const auto& axis : axes) {
            double offset = axis.x * pivot.x + axis.y * pivot.y + axis.z * pivot.z;
            auto halves = worstIt->solidPart.SplitByPlane(axis, offset);
            double v1 = halves.first.Volume(), v2 = halves.second.Volume();
            if (v1 <= 1e-9 || v2 <= 1e-9) {
                offset = axis.x * (boxS.min.x + boxS.max.x) * 0.5 +
                         axis.y * (boxS.min.y + boxS.max.y) * 0.5 +
                         axis.z * (boxS.min.z + boxS.max.z) * 0.5;
                halves = worstIt->solidPart.SplitByPlane(axis, offset);
                v1 = halves.first.Volume();
                v2 = halves.second.Volume();
            }
            if (v1 > 1e-9 && v2 > 1e-9) {
                double score =
                    (halves.first.Hull().Volume() - v1) + (halves.second.Hull().Volume() - v2);
                if (score < bestScore) {
                    bestScore = score;
                    bestSplit = std::move(halves);
                    foundSplit = true;
                }
            }
        }
        if (!foundSplit) {
            break;
        }
        Piece left = makePiece(std::move(bestSplit.first));
        Piece right = makePiece(std::move(bestSplit.second));
        *worstIt = std::move(left);
        pieces.push_back(std::move(right));
    }
    std::vector<Mesh> hulls;
    hulls.reserve(pieces.size());
    for (const auto& p : pieces) {
        hulls.push_back(painted(mesh(p.hullPart), "collision_hull"));
    }
    return hulls;
}

MassProperties computeMassProperties(const Mesh& input, double densityKgM3) {
    if (!std::isfinite(densityKgM3) || densityKgM3 <= 0) {
        throw std::invalid_argument("density must be finite positive kg/m^3");
    }
    auto stats = inspect(input);
    MassProperties prop;
    prop.densityKgM3 = densityKgM3;
    prop.watertight = stats.watertight;
    Vec3 ref{(stats.minimum.x + stats.maximum.x) * 0.5, (stats.minimum.y + stats.maximum.y) * 0.5,
             (stats.minimum.z + stats.maximum.z) * 0.5};
    if (!stats.watertight || input.triangles.empty()) {
        prop.volumeM3 = std::max(1e-6, stats.surfaceArea * 0.005);
        prop.massKg = prop.volumeM3 * densityKgM3;
        prop.centerOfMass = ref;
        double dx = stats.maximum.x - stats.minimum.x;
        double dy = stats.maximum.y - stats.minimum.y;
        double dz = stats.maximum.z - stats.minimum.z;
        prop.inertiaTensor = {(prop.massKg / 12.0) * (dy * dy + dz * dz), 0, 0, 0,
                              (prop.massKg / 12.0) * (dx * dx + dz * dz), 0, 0, 0,
                              (prop.massKg / 12.0) * (dx * dx + dy * dy)};
        if (input.positions.size() >= 4) {
            prop.convexHullVolumeM3 = inspect(convexHullPoints(input.positions)).volume;
        }
        return prop;
    }

    double volSum = 0.0;
    Vec3 weightedCom{};
    for (size_t i = 0; i < input.triangles.size(); i += 3) {
        Vec3 a = input.positions[input.triangles[i]];
        Vec3 b = input.positions[input.triangles[i + 1]];
        Vec3 c = input.positions[input.triangles[i + 2]];
        vec3 p0{a.x - ref.x, a.y - ref.y, a.z - ref.z};
        vec3 p1{b.x - ref.x, b.y - ref.y, b.z - ref.z};
        vec3 p2{c.x - ref.x, c.y - ref.y, c.z - ref.z};
        double tetVol = manifold::la::dot(p0, manifold::la::cross(p1, p2)) / 6.0;
        volSum += tetVol;
        weightedCom.x += tetVol * (p0.x + p1.x + p2.x) * 0.25;
        weightedCom.y += tetVol * (p0.y + p1.y + p2.y) * 0.25;
        weightedCom.z += tetVol * (p0.z + p1.z + p2.z) * 0.25;
    }
    prop.volumeM3 = std::abs(volSum);
    prop.massKg = prop.volumeM3 * densityKgM3;
    if (std::abs(volSum) > 1e-12) {
        prop.centerOfMass = {ref.x + weightedCom.x / volSum, ref.y + weightedCom.y / volSum,
                             ref.z + weightedCom.z / volSum};
    } else {
        prop.centerOfMass = ref;
    }

    double ixx = 0, iyy = 0, izz = 0, ixy = 0, iyz = 0, izx = 0;
    for (size_t i = 0; i < input.triangles.size(); i += 3) {
        Vec3 va = input.positions[input.triangles[i]];
        Vec3 vb = input.positions[input.triangles[i + 1]];
        Vec3 vc = input.positions[input.triangles[i + 2]];
        vec3 p0{va.x - prop.centerOfMass.x, va.y - prop.centerOfMass.y, va.z - prop.centerOfMass.z};
        vec3 p1{vb.x - prop.centerOfMass.x, vb.y - prop.centerOfMass.y, vb.z - prop.centerOfMass.z};
        vec3 p2{vc.x - prop.centerOfMass.x, vc.y - prop.centerOfMass.y, vc.z - prop.centerOfMass.z};
        double tetVol = manifold::la::dot(p0, manifold::la::cross(p1, p2)) / 6.0;
        auto sqIntegral = [&](double u0, double u1, double u2) {
            return (tetVol / 10.0) * (u0 * u0 + u1 * u1 + u2 * u2 + u0 * u1 + u1 * u2 + u2 * u0);
        };
        auto prodIntegral = [&](double u0, double u1, double u2, double w0, double w1, double w2) {
            return (tetVol / 20.0) * (2.0 * (u0 * w0 + u1 * w1 + u2 * w2) + u0 * w1 + u1 * w0 +
                                      u1 * w2 + u2 * w1 + u2 * w0 + u0 * w2);
        };
        double intX2 = sqIntegral(p0.x, p1.x, p2.x);
        double intY2 = sqIntegral(p0.y, p1.y, p2.y);
        double intZ2 = sqIntegral(p0.z, p1.z, p2.z);
        ixx += densityKgM3 * (intY2 + intZ2);
        iyy += densityKgM3 * (intX2 + intZ2);
        izz += densityKgM3 * (intX2 + intY2);
        ixy -= densityKgM3 * prodIntegral(p0.x, p1.x, p2.x, p0.y, p1.y, p2.y);
        iyz -= densityKgM3 * prodIntegral(p0.y, p1.y, p2.y, p0.z, p1.z, p2.z);
        izx -= densityKgM3 * prodIntegral(p0.z, p1.z, p2.z, p0.x, p1.x, p2.x);
    }
    double sign = volSum >= 0 ? 1.0 : -1.0;
    prop.inertiaTensor = {sign * ixx, sign * ixy, sign * izx, sign * ixy, sign * iyy,
                          sign * iyz, sign * izx, sign * iyz, sign * izz};
    if (input.positions.size() >= 4) {
        prop.convexHullVolumeM3 = std::max(prop.volumeM3, inspect(hull({input})).volume);
        prop.enclosureRatio =
            prop.convexHullVolumeM3 > 1e-12 ? prop.volumeM3 / prop.convexHullVolumeM3 : 1.0;
        prop.hollow = prop.enclosureRatio < 0.55;
    }
    return prop;
}

static double hash01(uint32_t x, uint32_t seed) {
    uint32_t h = x ^ (seed * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return double(h) / double(std::numeric_limits<uint32_t>::max());
}

Mesh sculptStone(Vec3 dimensions, uint32_t seed, double detail, double weathering) {
    validDimensions(dimensions);
    if (!std::isfinite(detail) || detail <= 0 || !std::isfinite(weathering) || weathering < 0 ||
        weathering > 1)
        throw std::invalid_argument("stone detail must be positive and weathering within 0..1");
    double cells = 1;
    for (double d : {dimensions.x, dimensions.y, dimensions.z})
        cells *= std::ceil(d * 1.25 / detail) + 3;
    if (cells > 8000000 || detail > std::min({dimensions.x, dimensions.y, dimensions.z}) / 3)
        throw std::invalid_argument(
            "stone sampling requires 3+ cells per narrow axis and at most 8 million cells");
    vec3 half = v(dimensions) * .5;
    double scale = std::min({half.x, half.y, half.z});
    std::vector<std::pair<vec3, double>> planes;
    for (int x : {-1, 1})
        for (int y : {-1, 1})
            for (int z : {-1, 1}) {
                uint32_t k = uint32_t(planes.size() * 7);
                vec3 normal = manifold::la::normalize(vec3{x * (.7 + hash01(k + 1, seed)),
                                                           y * (.7 + hash01(k + 2, seed)),
                                                           z * (.7 + hash01(k + 3, seed))});
                planes.push_back({normal, 1.03 + .22 * hash01(k + 4, seed)});
            }
    auto noise = [seed](vec3 p) {
        int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
        vec3 f = p - vec3{double(ix), double(iy), double(iz)};
        f = f * f * (vec3(3.0) - 2.0 * f);
        double value = 0;
        for (int x = 0; x < 2; x++)
            for (int y = 0; y < 2; y++)
                for (int z = 0; z < 2; z++) {
                    uint32_t h = uint32_t(ix + x) * 73856093u ^ uint32_t(iy + y) * 19349663u ^
                                 uint32_t(iz + z) * 83492791u;
                    value += (hash01(h, seed) * 2 - 1) * (x ? f.x : 1 - f.x) * (y ? f.y : 1 - f.y) *
                             (z ? f.z : 1 - f.z);
                }
        return value;
    };
    auto field = [=](vec3 p) {
        vec3 q = p / half;
        double distance =
            std::min({half.x - std::abs(p.x), half.y - std::abs(p.y), half.z - std::abs(p.z)});
        for (auto [normal, offset] : planes)
            distance = std::min(distance, (offset - manifold::la::dot(normal, q)) * scale);
        double erosion = noise(q * 5.1) * .050 + noise(q * 14.3) * .021 + noise(q * 31.7) * .008;
        double fissure =
            std::exp(-std::pow(
                std::sin(q.x * 3.1 + q.y * 4.3 + q.z * 1.9 + hash01(73, seed) * 6.28) * 13, 2)) *
            .022;
        return distance + scale * weathering * (erosion - fissure);
    };
    auto object =
        Manifold::LevelSet(field, manifold::Box(-half * 1.2, half * 1.2), detail, 0, -1, false);
    auto result = mesh(object);
    auto bounds = inspect(result);
    if (!bounds.watertight || bounds.volume <= 0)
        throw std::runtime_error("stone field did not produce a closed solid");
    Vec3 center{(bounds.minimum.x + bounds.maximum.x) / 2,
                (bounds.minimum.y + bounds.maximum.y) / 2,
                (bounds.minimum.z + bounds.maximum.z) / 2};
    Vec3 extent{bounds.maximum.x - bounds.minimum.x, bounds.maximum.y - bounds.minimum.y,
                bounds.maximum.z - bounds.minimum.z};
    for (auto& p : result.positions) {
        p.x = (p.x - center.x) * dimensions.x / extent.x;
        p.y = (p.y - center.y) * dimensions.y / extent.y;
        p.z = (p.z - center.z) * dimensions.z / extent.z;
    }
    return result;
}

Mesh weathered(const Mesh& input, double age, uint32_t seed) {
    if (!std::isfinite(age) || age < 0.0 || age > 1.0) {
        throw std::invalid_argument("weathering age must be between 0.0 and 1.0");
    }
    auto stats = inspect(input);
    if (age <= 1e-6 || input.triangles.empty()) {
        return input;
    }
    Mesh out = input;
    size_t nf = out.triangles.size() / 3;
    if (out.faceMaterials.size() != nf) {
        out.faceMaterials.assign(nf, "unassigned");
    }
    if (out.cutFaces.size() != nf) {
        out.cutFaces.assign(nf, 0);
    }
    if (out.faceIDs.size() != nf) {
        out.faceIDs.resize(nf);
        std::iota(out.faceIDs.begin(), out.faceIDs.end(), 0);
    }

    std::vector<vec3> normals(nf);
    std::vector<vec3> centroids(nf);
    std::map<std::pair<uint32_t, uint32_t>, size_t> halfEdges;
    for (size_t f = 0; f < nf; f++) {
        uint32_t i0 = out.triangles[f * 3];
        uint32_t i1 = out.triangles[f * 3 + 1];
        uint32_t i2 = out.triangles[f * 3 + 2];
        vec3 a = v(out.positions[i0]), b = v(out.positions[i1]), c = v(out.positions[i2]);
        vec3 cr = manifold::la::cross(b - a, c - a);
        double len = manifold::la::length(cr);
        normals[f] = len > 1e-12 ? cr / len : vec3{0, 1, 0};
        centroids[f] = (a + b + c) / 3.0;
        halfEdges[{i0, i1}] = f;
        halfEdges[{i1, i2}] = f;
        halfEdges[{i2, i0}] = f;
    }

    double diag = manifold::la::length(v(stats.maximum) - v(stats.minimum));
    bool canRaycast = stats.watertight;
    Manifold raySolid;
    if (canRaycast) {
        raySolid = solid(out);
    }

    for (size_t f = 0; f < nf; f++) {
        double maxConvexity = 0.0;
        double maxConcavity = 0.0;
        for (int k = 0; k < 3; k++) {
            uint32_t u = out.triangles[f * 3 + k];
            uint32_t w = out.triangles[f * 3 + ((k + 1) % 3)];
            auto opp = halfEdges.find({w, u});
            if (opp == halfEdges.end()) {
                continue;
            }
            size_t nf2 = opp->second;
            vec3 edgeDir = v(out.positions[w]) - v(out.positions[u]);
            double elen = manifold::la::length(edgeDir);
            if (elen < 1e-10) {
                continue;
            }
            edgeDir /= elen;
            double cosAngle = std::clamp(manifold::la::dot(normals[f], normals[nf2]), -1.0, 1.0);
            double angle = std::acos(cosAngle);
            double sign = manifold::la::dot(manifold::la::cross(normals[f], normals[nf2]), edgeDir);
            if (sign > 0.0) {
                maxConvexity = std::max(maxConvexity, angle / 3.141592653589793);
            } else if (sign < 0.0) {
                maxConcavity = std::max(maxConcavity, angle / 3.141592653589793);
            }
        }

        double occlusion = maxConcavity;
        if (canRaycast && diag > 1e-6) {
            vec3 origin = centroids[f] + normals[f] * (diag * 1e-4);
            vec3 endpoint = origin + normals[f] * (diag * 0.35);
            auto hits = raySolid.RayCast(origin, endpoint);
            if (!hits.empty()) {
                occlusion = std::max(occlusion, 0.75);
            }
        }

        double jitter = 0.80 + 0.40 * hash01(uint32_t(f), seed);
        double edgeScore = maxConvexity * age * jitter;
        double creviceScore = occlusion * age * jitter;
        double upScore = std::max(0.0, normals[f].y) * age * jitter;

        if (creviceScore > 0.22) {
            out.faceMaterials[f] = "crevice_dirt";
            out.cutFaces[f] = 0;
        } else if (edgeScore > 0.14) {
            out.faceMaterials[f] = "weathered_edge";
            out.cutFaces[f] = 0;
        } else if (upScore > 0.48) {
            out.faceMaterials[f] = age > 0.65 ? "top_moss" : "top_dust";
            out.cutFaces[f] = 0;
        }
    }
    return out;
}

std::vector<Mesh> fractureSolid(const Mesh& input, int pieces, uint32_t seed, Vec3 grain) {
    if (pieces < 2 || pieces > 64) {
        throw std::invalid_argument("fracture requires 2-64 pieces");
    }
    Regions regions;
    Manifold base = solid(input, regions);
    auto bounds = base.BoundingBox();
    vec3 span = bounds.max - bounds.min;

    vec3 g{grain.x, grain.y, grain.z};
    double glen = manifold::la::length(g);
    bool anisotropic = std::isfinite(glen) && glen > 1e-6;
    if (anisotropic) {
        g /= glen;
    }
    // Linear metric M compresses along grain axis by alpha=0.35 so Voronoi cells elongate along g.
    // M^2(v) = v - (1 - alpha^2) * dot(v, g) * g.
    const double alphaSq = 0.35 * 0.35;
    auto applyM2 = [&](vec3 d) -> vec3 {
        if (!anisotropic) {
            return d;
        }
        return d - g * ((1.0 - alphaSq) * manifold::la::dot(d, g));
    };

    std::vector<vec3> sites;
    sites.reserve(size_t(pieces));
    for (int i = 0; i < pieces; i++) {
        double rx = 0.12 + 0.76 * hash01(uint32_t(i * 3 + 1), seed);
        double ry = 0.12 + 0.76 * hash01(uint32_t(i * 3 + 2), seed);
        double rz = 0.12 + 0.76 * hash01(uint32_t(i * 3 + 3), seed);
        sites.push_back(
            {bounds.min.x + span.x * rx, bounds.min.y + span.y * ry, bounds.min.z + span.z * rz});
    }

    std::vector<Mesh> shards;
    for (size_t i = 0; i < sites.size(); i++) {
        Manifold cell = base;
        for (size_t j = 0; j < sites.size(); j++) {
            if (i == j) {
                continue;
            }
            vec3 diff = sites[i] - sites[j];
            vec3 n = applyM2(diff);
            double len = manifold::la::length(n);
            if (len < 1e-9) {
                continue;
            }
            vec3 mid = (sites[i] + sites[j]) * 0.5;
            vec3 unitN = n / len;
            double offset = manifold::la::dot(unitN, mid);
            cell = cell.SplitByPlane(unitN, offset).first;
            if (cell.IsEmpty()) {
                break;
            }
        }
        if (cell.IsEmpty() || cell.Volume() <= 1e-10) {
            continue;
        }
        // Original-ID runs preserve the bark/skin of each fragment. Only faces
        // generated by the Voronoi planes receive a cut-surface material.
        shards.push_back(mesh(cell, regions, anisotropic ? "splinter_grain" : "fresh_cut"));
    }
    if (shards.empty()) {
        throw std::runtime_error("fracture produced no valid shards");
    }
    return shards;
}

Mesh combineDisjointMeshes(const std::vector<Mesh>& parts) {
    Mesh combined;
    for (const auto& part : parts) {
        uint32_t base = uint32_t(combined.positions.size());
        combined.positions.insert(combined.positions.end(), part.positions.begin(),
                                  part.positions.end());
        for (auto idx : part.triangles) {
            combined.triangles.push_back(base + idx);
        }
        size_t nf = part.triangles.size() / 3;
        for (size_t f = 0; f < nf; f++) {
            combined.cutFaces.push_back(f < part.cutFaces.size() ? part.cutFaces[f] : 0);
            combined.faceMaterials.push_back(f < part.faceMaterials.size() ? part.faceMaterials[f]
                                                                           : "unassigned");
            combined.faceIDs.push_back(uint32_t(combined.faceIDs.size()));
        }
    }
    return combined;
}

std::vector<std::vector<Vec3>> slice(const Mesh& input, double z) {
    if (!std::isfinite(z)) {
        throw std::invalid_argument("invalid slice");
    }
    auto loops = solid(input).Slice(z);
    std::vector<std::vector<Vec3>> result;
    for (auto& loop : loops) {
        result.emplace_back();
        for (auto p : loop) {
            result.back().push_back({p.x, p.y, z});
        }
    }
    return result;
}

Mesh subtractBox(const Mesh& input, Vec3 dimensions, Vec3 center) {
    validDimensions(dimensions);
    return booleanOp(input, transformed(painted(box(dimensions), "fresh_cut"), center), "subtract");
}

std::pair<Mesh, Mesh> split(const Mesh& input, Vec3 normal, double offset) {
    double length = std::sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    if (!std::isfinite(length) || length < 1e-8 || !std::isfinite(offset)) {
        throw std::invalid_argument("cut plane must be finite with a nonzero normal");
    }
    normal = {normal.x / length, normal.y / length, normal.z / length};
    offset /= length;
    Regions regions;
    const auto original = solid(input, regions);
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (auto p : input.positions) {
        double d = manifold::la::dot(v(p), v(normal));
        low = std::min(low, d);
        high = std::max(high, d);
    }
    // A plane merely touching the exterior exposes no new material.
    if (low >= offset)
        return {input, Mesh{}};
    if (high <= offset)
        return {Mesh{}, input};
    auto pair = original.SplitByPlane(v(normal), offset);
    return {mesh(pair.first, regions, "fresh_cut"), mesh(pair.second, regions, "fresh_cut")};
}

MeshBounds meshBounds(const Mesh& input) {
    MeshBounds bounds;
    if (input.positions.empty() && input.triangles.empty()) {
        return bounds;
    }
    if (input.positions.empty() || input.triangles.size() % 3 || input.triangles.size() > 6000000) {
        throw std::invalid_argument("invalid mesh topology");
    }
    bounds.minimum = bounds.maximum = input.positions.front();
    for (auto p : input.positions) {
        if (!std::isfinite(p.x + p.y + p.z)) {
            throw std::invalid_argument("nonfinite vertex");
        }
        bounds.minimum = {std::min(bounds.minimum.x, p.x), std::min(bounds.minimum.y, p.y),
                          std::min(bounds.minimum.z, p.z)};
        bounds.maximum = {std::max(bounds.maximum.x, p.x), std::max(bounds.maximum.y, p.y),
                          std::max(bounds.maximum.z, p.z)};
    }
    for (auto index : input.triangles) {
        if (index >= input.positions.size()) {
            throw std::invalid_argument("triangle index outside mesh");
        }
    }
    return bounds;
}

Metrics inspect(const Mesh& input) {
    auto bounds = meshBounds(input);
    Metrics m;
    m.minimum = bounds.minimum;
    m.maximum = bounds.maximum;
    m.vertices = input.positions.size();
    m.triangles = input.triangles.size() / 3;
    if (input.positions.empty()) {
        m.watertight = true;
        return m;
    }
    for (size_t i = 0; i < input.triangles.size(); i += 3) {
        auto a = v(input.positions[input.triangles[i]]),
             b = v(input.positions[input.triangles[i + 1]]),
             c = v(input.positions[input.triangles[i + 2]]);
        m.surfaceArea += manifold::la::length(manifold::la::cross(b - a, c - a)) * .5;
    }
    try {
        auto object = solid(input);
        m.watertight = true;
        m.volume = object.Volume();
        m.components = object.Decompose().size();
    } catch (const std::invalid_argument&) {
        m.watertight = false;
    }
    return m;
}

static void destination(const std::string& path, bool replace) {
    auto p = std::filesystem::path(path);
    if (p.empty()) {
        throw std::invalid_argument("empty export path");
    }
    if (!replace && std::filesystem::exists(p)) {
        throw std::invalid_argument("destination exists; use replace:true explicitly");
    }
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
}

void writeOBJ(const Mesh& mesh, const std::string& path, bool replace) {
    destination(path, replace);
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write OBJ");
    }
    out << std::setprecision(9);
    for (auto p : mesh.positions) {
        out << "v " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
        out << "f " << mesh.triangles[i] + 1 << ' ' << mesh.triangles[i + 1] + 1 << ' '
            << mesh.triangles[i + 2] + 1 << '\n';
    }
    if (!out) {
        throw std::runtime_error("incomplete OBJ write");
    }
}
} // namespace forge
