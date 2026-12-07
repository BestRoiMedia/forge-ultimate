#pragma once
#include "forge/ReferenceReview.hpp"
#include <array>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// `layer-rig`: give a layered, static character a skeleton without its layers coming apart.
//
// A character built as a body with separate cloth and gear on top tears when every part is
// skinned on its own. Here only the body is bound to the skeleton. Each cloth vertex then takes
// the weights of the body surface directly beneath it, so cloth follows the limb it lies on, and
// each hard part (a sword, a shell, a buckle band) follows one bone as a rigid piece.
// Joints are placed from the body's own outline: where the legs part, where the arms leave the
// torso, how far the hands hang. Every part keeps its node, name, material and textures.
namespace forge {
struct LayerRigOptions {
    std::string body;               // the part to bind; the largest part when empty
    std::vector<std::string> rigid; // parts that must not bend (besides nodes marked as props)
    std::map<std::string, std::string> rigidJoint; // part -> joint name, to choose its bone by hand
    std::string picturesDirectory;  // when set, pose sheets and a short video are written here
    // Hard areas of the body's own surface (a shell, a breastplate that was not built as a part of
    // its own): everything one drawing sees inside the outline follows one bone and does not bend.
    struct HardRegion {
        std::string name;
        ReviewCamera camera;                        // the drawing the outline was traced on
        std::vector<std::array<double, 2>> outline; // in that camera's own pixels
    };
    std::vector<HardRegion> hardRegions;
    // Lines traced on a front or rear drawing where a limb lies against the body (the same lines
    // the carve parted the body along). Outside the line is limb, inside is body, exactly.
    struct Parting {
        ReviewCamera camera;
        std::vector<std::array<double, 2>> line; // in that camera's own pixels
    };
    std::vector<Parting> partings;
    std::vector<std::string> cloth; // soft parts that hang free: they get their own joints and swing
    bool digits{true};              // give fingers and toes joints where the body has separate ones
    bool helperBones{true};         // three twist bones along each limb and a half-way bone at elbow, knee and hip
    bool trialClips{true};          // add the test motions: a walk on the spot, a stretch, and each joint alone
};
nlohmann::json rigLayeredModel(const std::string& inputGLB, const std::string& outputGLB, const LayerRigOptions& options = {});

// `layer-motion`: put motion from a clip (FBX or GLB, such as one from the animation library)
// onto a model rigged by `layer-rig`, as one more motion in the file. Cloth joints are swung
// afresh for each clip.
struct LayerMotionOptions {
    std::vector<std::string> sources; // clip files
    std::vector<std::string> names;   // names for them in the file; the file name when missing
    std::string picturesDirectory;
    bool lockFeet{true};
};
nlohmann::json addMotionToLayerRig(const std::string& inputGLB, const std::string& outputGLB, const LayerMotionOptions& options);
} // namespace forge
