#include "forge/Semantic.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
namespace forge {
static Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 mul(Vec3 a, double t) { return {a.x * t, a.y * t, a.z * t}; }
static double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 unit(Vec3 a) {
    double l = std::sqrt(dot(a, a));
    if (!std::isfinite(l) || l < 1e-10) {
        throw std::invalid_argument("socket axes must be finite, nonzero and independent");
    }
    return mul(a, 1.0 / l);
}

std::array<Vec3, 3> socketAxes(const Socket& s) {
    auto y = unit(s.normal);
    Vec3 cand = s.tangent;
    double clen = std::sqrt(dot(cand, cand));
    if (!std::isfinite(clen) || clen < 1e-8 || std::abs(dot(unit(cand), y)) > 0.999) {
        cand = std::abs(y.x) > 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    }
    auto x = unit(sub(cand, mul(y, dot(cand, y))));
    return {x, y, cross(x, y)};
}

Asset anchored(Mesh mesh) {
    auto b = meshBounds(mesh);
    auto lo = b.minimum, hi = b.maximum;
    Vec3 c = mul(add(lo, hi), .5);
    Asset a;
    a.mesh = std::move(mesh);
    a.sockets["center"] = {c};
    a.sockets["top"] = {{c.x, hi.y, c.z}};
    a.sockets["bottom"] = {{c.x, lo.y, c.z}, {0, -1, 0}};
    a.sockets["left"] = {{lo.x, c.y, c.z}, {-1, 0, 0}, {0, 0, 1}};
    a.sockets["right"] = {{hi.x, c.y, c.z}, {1, 0, 0}, {0, 0, -1}};
    a.sockets["front"] = {{c.x, c.y, lo.z}, {0, 0, -1}};
    a.sockets["back"] = {{c.x, c.y, hi.z}, {0, 0, 1}};
    for (int x = 0; x < 2; x++) {
        for (int z = 0; z < 2; z++) {
            a.sockets["bottom.corner." + std::to_string(x) + std::to_string(z)] = {
                {x ? hi.x : lo.x, lo.y, z ? hi.z : lo.z}, {0, -1, 0}};
        }
    }
    return a;
}

Asset attach(const Asset& source, const std::string& sa, const Asset& target, const std::string& sb,
             double gap) {
    if (!std::isfinite(gap)) {
        throw std::invalid_argument("nonfinite gap");
    }
    const auto& s = source.sockets.at(sa);
    const auto& t = target.sockets.at(sb);
    auto sourceAxes = socketAxes(s);
    Socket desired = t;
    desired.normal = mul(t.normal, -1);
    auto targetAxes = socketAxes(desired);
    auto rotate = [&](Vec3 v) {
        Vec3 result{};
        for (int i = 0; i < 3; i++) {
            result = add(result, mul(targetAxes[i], dot(v, sourceAxes[i])));
        }
        return result;
    };
    Vec3 destination = add(t.position, mul(unit(t.normal), gap));
    auto point = [&](Vec3 p) { return add(destination, rotate(sub(p, s.position))); };
    Asset out = source;
    for (auto& p : out.mesh.positions) {
        p = point(p);
    }
    for (auto& shard : out.shards) {
        for (auto& p : shard.positions) {
            p = point(p);
        }
    }
    for (auto& [_, socket] : out.sockets) {
        socket.position = point(socket.position);
        socket.normal = rotate(socket.normal);
        socket.tangent = rotate(socket.tangent);
    }
    return out;
}

Asset grounded(const Asset& input, double floor) {
    if (!std::isfinite(floor)) {
        throw std::invalid_argument("nonfinite floor");
    }
    Asset result = input;
    double dy = floor - meshBounds(input.mesh).minimum.y;
    for (auto& p : result.mesh.positions) {
        p.y += dy;
    }
    for (auto& shard : result.shards) {
        for (auto& p : shard.positions) {
            p.y += dy;
        }
    }
    for (auto& [_, s] : result.sockets) {
        s.position.y += dy;
    }
    return result;
}

static Mesh orientedToolBox(const Socket& s, Vec3 dimensions, Vec3 localOffset,
                            const std::string& material) {
    Mesh tool = painted(box(dimensions), material);
    auto ax = socketAxes(s);
    for (auto& p : tool.positions) {
        Vec3 local = add(p, localOffset);
        p = add(s.position,
                add(mul(ax[0], local.x), add(mul(ax[1], local.y), mul(ax[2], local.z))));
    }
    return tool;
}

Asset cutMortise(const Asset& input, const std::string& socketName, Vec3 dimensions, Vec3 offset) {
    const auto& base = input.sockets.at(socketName);
    Socket shifted = base;
    auto ax = socketAxes(base);
    shifted.position = add(
        base.position, add(mul(ax[0], offset.x), add(mul(ax[1], offset.y), mul(ax[2], offset.z))));
    // Cut inward from the socket plane by dimensions.y, protruding slightly outward to pierce
    // cleanly
    double depth = dimensions.y;
    Mesh cutter = orientedToolBox(shifted, {dimensions.x, depth + 0.002, dimensions.z},
                                  {0.0, -depth * 0.5 + 0.001, 0.0}, "fresh_cut");
    Asset out = input;
    out.mesh = booleanOp(input.mesh, cutter, "subtract");
    out.sockets[socketName + ".mortise"] = shifted;
    Socket bottom = shifted;
    bottom.position = add(shifted.position, mul(ax[1], -depth));
    out.sockets[socketName + ".mortise_bottom"] = bottom;
    return out;
}

Asset addTenon(const Asset& input, const std::string& socketName, Vec3 dimensions, Vec3 offset) {
    const auto& base = input.sockets.at(socketName);
    Socket shifted = base;
    auto ax = socketAxes(base);
    shifted.position = add(
        base.position, add(mul(ax[0], offset.x), add(mul(ax[1], offset.y), mul(ax[2], offset.z))));
    std::string mat = input.mesh.faceMaterials.empty() ? "unassigned" : input.mesh.faceMaterials[0];
    double length = dimensions.y;
    // Embed 1mm into parent solid so Manifold union fuses cleanly
    Mesh projection = orientedToolBox(shifted, {dimensions.x, length + 0.001, dimensions.z},
                                      {0.0, length * 0.5 - 0.0005, 0.0}, mat);
    Asset out = input;
    out.mesh = booleanOp(input.mesh, projection, "union");
    out.sockets[socketName + ".tenon_shoulder"] = shifted;
    Socket tip = shifted;
    tip.position = add(shifted.position, mul(ax[1], length));
    out.sockets[socketName + ".tenon_tip"] = tip;
    return out;
}

double socketGap(const Asset& a, const std::string& sa, const Asset& b, const std::string& sb) {
    auto d = sub(a.sockets.at(sa).position, b.sockets.at(sb).position);
    return std::sqrt(dot(d, d));
}

double overlapVolume(const Asset& a, const Asset& b) {
    return inspect(booleanOp(a.mesh, b.mesh, "intersect")).volume;
}
} // namespace forge
