#pragma once
#include "forge/Animate.hpp"
#include "forge/Rigging.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
// Bake a character's clips into textures so an engine can draw hundreds of copies without
// running a skeleton for each one. Every texel column is a vertex and every row block a
// frame; the vertex shader looks its own position up. The model is reduced to a triangle
// budget first.
struct CrowdClip {
    std::string name;
    const RigAnimationClip* clip{};
};
struct CrowdBakeOptions {
    std::string name{"crowd"};
    double fps{15.0};
    size_t maxTriangles{2500};
    double heightM{0.0};      // 0 keeps the rig's own size
    size_t maxTextureWidth{4096};
};
struct CrowdBake {
    struct Span {
        std::string name;
        size_t start{}, frames{};
        bool loop{false};
        Vec3 travelPerSecond{}; // what was taken out of the clip; the game moves the unit by it
    };
    std::string name;
    nlohmann::json manifest;
    std::map<std::string, std::vector<uint8_t>> files; // file name -> contents
    Mesh mesh;                             // reduced model in its rest pose
    std::vector<std::vector<Vec3>> frames; // positions as an engine will decode them
    std::vector<Span> clips;
    double fps{15.0};
    AnimationReport report; // value: largest decoding error in metres
};
CrowdBake bakeCrowd(const RiggedModel& rig, const std::vector<CrowdClip>& clips, const CrowdBakeOptions& options = {});
// The reduced model at a time on the baked timeline (all clips played one after another).
Mesh crowdBakeAt(const CrowdBake& bake, double seconds);
void writeCrowdBake(const CrowdBake& bake, const std::string& directory);
} // namespace forge
