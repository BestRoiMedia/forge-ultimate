#pragma once
#include <nlohmann/json.hpp>
#include "forge/Core.hpp"
#include <string>
#include <vector>
namespace forge {
// Write an FBX file's skeleton and one animation as a motion-only GLB: every node keeps
// its name and parent, positions are in metres with +Y up, and each node's translation and
// rotation are sampled at `fps`. `clip` selects an animation stack by name or index; empty
// takes the first. Returns the clip name, duration, frame and node counts.
nlohmann::json convertFBXMotionToGLB(const std::string& fbxPath, const std::string& glbPath,
                                     const std::string& clip = "", double fps = 30.0);
// A GLB path is returned unchanged. An FBX path is converted once into the system's
// temporary directory and that GLB is returned; the copy is refreshed when the FBX changes.
std::string motionSourceAsGLB(const std::string& path);
bool isFBXPath(const std::string& path);

// World positions of every node of an FBX animation, sampled at `fps`, in metres with +Y up.
struct FBXMotionSamples {
    std::vector<std::string> names;
    std::vector<int> parents;
    double durationSeconds{};
    size_t frames{};
    std::vector<Vec3> positions; // frames x names
};
FBXMotionSamples sampleFBXMotion(const std::string& fbxPath, double fps = 30.0);
} // namespace forge
