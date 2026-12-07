#pragma once
#include "forge/Animate.hpp"
#include "forge/Rigging.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
// One folder holding a finished character for a game engine: the textured, skinned model
// with any held prop, every clip, and a manifest that names the clips and records what was
// checked. The same content is written as a standard GLB and as raw arrays for importers
// that have no glTF reader.
struct PackageClip {
    std::string name;
    const RigAnimationClip* clip{};
    // The rig the clip was made on, when it is the same character at another size
    // (motion_match works at real height, retarget at the model's own).
    const RiggedModel* rig{};
};
struct CharacterPackageOptions {
    std::string name{"character"};
    double heightM{0.0};  // 0 keeps the rig's own size
    bool inPlace{false};  // take steady travel out of every clip and report it instead
};
struct CharacterPackage {
    std::string name;
    nlohmann::json manifest;
    std::map<std::string, std::vector<uint8_t>> files;
    RiggedModel rig;                     // at package size, feet on the floor
    std::vector<RigAnimationClip> clips; // as packaged
    AnimationReport report;              // details carry each clip's joint-range result
};
CharacterPackage packCharacter(const RiggedModel& rig, const std::vector<PackageClip>& clips,
                               const CharacterPackageOptions& options = {});
void writeCharacterPackage(const CharacterPackage& package, const std::string& directory);
} // namespace forge
