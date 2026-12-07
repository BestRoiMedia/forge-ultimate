#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge {

struct CreatureRigOptions {
    std::string archetype{"auto"}; // "auto", "quadruped", "winged", "arachnid"
    std::string specPath;          // optional reference-loft SPEC.json if not already in asset.extras
    std::vector<std::string> rigid;
    bool trialClips{true};
    std::string picturesDirectory;
};

// Texture- and material-preserving multi-archetype creature rigger for .glb models
// (four-legged animals, birds/winged creatures, arachnids/crawlers).
// Preserves all UVs, colour maps, normal maps, and separate parts while building an
// anatomical skeleton, geodesic surface-distance skin weights, and procedural trial clips.
nlohmann::json rigCreatureModel(const std::string& inputPath, const std::string& outputPath,
                                const CreatureRigOptions& options = {});

} // namespace forge
