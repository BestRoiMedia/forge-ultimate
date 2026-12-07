#pragma once
#include "RigMath.hpp"
#include <limits>
#include <numeric>

// Shared rest-pose nearest triangle with stable face provenance across UV seams.
namespace forge::detail::proximity {
using namespace rigmath;
inline double axis(Vec3 p, unsigned i) { return i == 0 ? p.x : i == 1 ? p.y : p.z; }

struct Bounds {
    Vec3 low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};

    void include(Vec3 p) {
        low = {std::min(p.x, low.x), std::min(p.y, low.y), std::min(p.z, low.z)};
        high = {std::max(p.x, high.x), std::max(p.y, high.y), std::max(p.z, high.z)};
    }

    double distanceSquared(Vec3 p) const {
        Vec3 q{std::clamp(p.x, low.x, high.x), std::clamp(p.y, low.y, high.y),
               std::clamp(p.z, low.z, high.z)};
        return dot(p - q, p - q);
    }
};

struct Contact {
    Vec3 point, normal;
    std::array<double, 3> bary{};
    uint32_t face = UINT32_MAX;
    double squared = std::numeric_limits<double>::infinity();
};

class TriangleSurface {
    struct Face {
        uint32_t index;
        Vec3 centroid;
        Bounds bounds;
    };
    struct Node {
        Bounds bounds;
        size_t start, count;
        size_t left = 0, right = 0;
    };
    const Mesh& source;
    std::vector<Face> faces;
    std::vector<Node> nodes;

    size_t split(size_t start, size_t end) {
        Bounds b;
        for (size_t i = start; i < end; ++i) {
            b.include(faces[i].bounds.low);
            b.include(faces[i].bounds.high);
        }
        size_t index = nodes.size();
        nodes.push_back({b, start, end - start});
        if (end - start <= 12)
            return index;
        Vec3 extent = b.high - b.low;
        unsigned dim = extent.x >= extent.y && extent.x >= extent.z ? 0
                       : extent.y >= extent.z                       ? 1
                                                                    : 2;
        size_t middle = std::midpoint(start, end);
        std::nth_element(faces.begin() + start, faces.begin() + middle, faces.begin() + end,
                         [dim](const Face& a, const Face& b) {
                             double av = axis(a.centroid, dim), bv = axis(b.centroid, dim);
                             return av == bv ? a.index < b.index : av < bv;
                         });
        auto left = split(start, middle);
        auto right = split(middle, end);
        nodes[index].left = left;
        nodes[index].right = right;
        return index;
    }

    void testFace(uint32_t face, Vec3 point, Contact& best) const {
        const auto* tri = source.triangles.data() + size_t(face) * 3;
        std::array<Vec3, 3> v{source.positions[tri[0]], source.positions[tri[1]],
                              source.positions[tri[2]]};
        Vec3 e1 = v[1] - v[0], e2 = v[2] - v[0], r = point - v[0], n = cross(e1, e2);
        double n2 = dot(n, n);
        auto consider = [&](Vec3 hit, std::array<double, 3> bary) {
            double d2 = dot(point - hit, point - hit);
            if (d2 < best.squared || (d2 == best.squared && face < best.face))
                best = {hit, n * (1. / std::sqrt(n2)), bary, face, d2};
        };
        double u = dot(cross(r, e2), n) / n2, w = dot(cross(e1, r), n) / n2;
        if (u >= 0 && w >= 0 && u + w <= 1) {
            consider(v[0] + e1 * u + e2 * w, {1 - u - w, u, w});
            return;
        }
        for (unsigned i = 0; i < 3; ++i) {
            unsigned j = (i + 1) % 3;
            Vec3 e = v[j] - v[i];
            double t = std::clamp(dot(point - v[i], e) / dot(e, e), 0., 1.);
            std::array<double, 3> bary{};
            bary[i] = 1. - t;
            bary[j] = t;
            consider(v[i] + e * t, bary);
        }
    }

    void visit(size_t index, Vec3 point, Contact& best) const {
        const auto& node = nodes[index];
        if (node.bounds.distanceSquared(point) > best.squared)
            return;
        if (!node.left) {
            for (size_t i = node.start; i < node.start + node.count; ++i)
                testFace(faces[i].index, point, best);
            return;
        }
        size_t first = node.left, second = node.right;
        if (nodes[second].bounds.distanceSquared(point) <
            nodes[first].bounds.distanceSquared(point))
            std::swap(first, second);
        visit(first, point, best);
        visit(second, point, best);
    }

  public:
    explicit TriangleSurface(const Mesh& mesh) : source(mesh) {
        meshBounds(
            mesh); // Validate finite positions and indices before dereferencing any triangle.
        if (mesh.triangles.empty() || mesh.triangles.size() % 3)
            throw std::invalid_argument("surface requires triangle faces");
        if (mesh.triangles.size() / 3 >= UINT32_MAX)
            throw std::invalid_argument("surface exceeds 32-bit face indices");
        faces.reserve(mesh.triangles.size() / 3);
        for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
            Vec3 a = mesh.positions[mesh.triangles[i]], b = mesh.positions[mesh.triangles[i + 1]],
                 c = mesh.positions[mesh.triangles[i + 2]];
            Vec3 n = cross(b - a, c - a);
            if (!(dot(n, n) > 0))
                continue;
            Bounds bounds;
            bounds.include(a);
            bounds.include(b);
            bounds.include(c);
            faces.push_back({uint32_t(i / 3), (a + b + c) * (1. / 3.), bounds});
        }
        if (faces.empty())
            throw std::invalid_argument("surface has no nondegenerate triangles");
        split(0, faces.size());
    }

    Contact nearest(Vec3 p, double limit = std::numeric_limits<double>::infinity()) const {
        Contact hit;
        hit.squared = limit * limit;
        visit(0, p, hit);
        return hit;
    }
};

} // namespace forge::detail::proximity
