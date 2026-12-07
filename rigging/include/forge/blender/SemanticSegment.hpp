#pragma once
#include "forge/Core.hpp"
#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge::blender {

// Automatic semantic mesh segmentation classes driving per-region physical deformation:
//   Body            -> DQS skeletal deformation + collision hull
//   DeformableCloth -> Anti-stretch cloth skinning & NeDO/XPBD penetration-free cloth simulation
//   RigidAttachment -> 100% single-bone rigid attachment (weapons, belts, pouches, hats, eyes)
//   Armor           -> Rigid/semi-rigid plate attachment (helmets, pauldrons, bracers, greaves)
//   Hair            -> Cranial secondary motion / Cosserat strand weighting
//   Tail            -> Articulated posterior Tail1..Tail4 bone chain
//   SoftAccessory   -> Elastic secondary follow (straps, tassels, ears)
enum class SemanticClass : uint8_t {
    Body            = 0,
    DeformableCloth = 1,
    RigidAttachment = 2,
    Armor           = 3,
    Hair            = 4,
    Tail            = 5,
    SoftAccessory   = 6,
};

inline const char* semanticClassName(SemanticClass c) {
    switch (c) {
        case SemanticClass::Body:            return "body";
        case SemanticClass::DeformableCloth: return "deformable_cloth";
        case SemanticClass::RigidAttachment: return "rigid_attachment";
        case SemanticClass::Armor:           return "armor";
        case SemanticClass::Hair:            return "hair";
        case SemanticClass::Tail:            return "tail";
        case SemanticClass::SoftAccessory:   return "soft_accessory";
    }
    return "body";
}

struct SemanticPrimInput {
    std::string meshName;
    size_t meshIdx{0};
    size_t primIdx{0};
    std::vector<Vec3> worldPos;
    std::vector<std::array<uint32_t, 3>> tris;
};

struct SemanticLandmarks {
    Vec3 lo{0, 0, 0}, hi{0, 1, 0};
    double cx{0.0}, cz{0.0};
    double W{0.5}, H{1.7}, D{0.3};
    double hipY{0.85}, hipZ{0.0};
    double spine1Y{1.22}, spine1Z{0.0};
    double neckY{1.42}, neckZ{0.0};
    double headY{1.58}, headZ{0.0};
    double shoulderY{1.36}, shoulderHalfW{0.18};
    double hipHalfW{0.11};
    double kneeY{0.46}, ankleY{0.09};
    double fwdSign{1.0}; // +1 if character faces +Z, -1 if character faces -Z
};

struct SemanticPrimResult {
    std::vector<SemanticClass> vertClass;     // per-vertex semantic class
    std::vector<uint8_t> clothZone;           // 0=none, 1=lower_skirt, 2=upper_drape
    std::vector<std::string> rigidAnchor;     // optional anatomical bone name for rigid/armor verts ("" = auto)
    SemanticClass dominantClass{SemanticClass::Body};
    size_t islandCount{0};
};

struct DetectedTailChain {
    bool detected{false};
    std::vector<Vec3> joints; // 4 centerline stations: Tail1 -> Tail2 -> Tail3 -> Tail4
    size_t vertexCount{0};
    double lengthM{0.0};
};

struct DetectedDigitLobe {
    Vec3 basePos;
    Vec3 midPos;
    Vec3 tipPos;
    double latCoord{0.0}; // projection along uThumb (+ = thumb side, - = pinky side)
    size_t vertCount{0};
};

struct DetectedHandAnatomy {
    int side{0};                // 0 = Left (+X), 1 = Right (-X)
    int detectedDigits{5};      // 0 (mitten), 3 (e.g. turtle/creature), 4 (cartoon), 5 (human)
    bool isMitten{false};
    std::vector<DetectedDigitLobe> lobes; // sorted from thumb (+uThumb) to pinky (-uThumb)
    size_t distalVertCount{0};
};

struct SemanticSegmentResult {
    std::vector<SemanticPrimResult> prims;
    DetectedTailChain tail;
    bool fusedSkirtDetected{false};
    double fusedSkirtBottomY{0.0};
    bool fusedCapeDetected{false};
    std::array<size_t, 7> classVertexCounts{0, 0, 0, 0, 0, 0, 0};
    nlohmann::json summary;
};

// Analyze all primitives of a character (named OR completely unnamed/fused single-shell meshes)
// into the 7 semantic deformation regions + optional posterior tail centerline.
SemanticSegmentResult analyzeSemanticCharacter(const std::vector<SemanticPrimInput>& prims,
                                               const SemanticLandmarks& lm);

// Detect actual separated anatomical digits on one hand (`0` mitten, `3` creature, `4` cartoon, `5` human)
// from distal hand geometry & topology.
DetectedHandAnatomy detectHandDigitAnatomy(const std::vector<SemanticPrimInput>& prims,
                                           int side,
                                           const Vec3& handPos,
                                           const Vec3& armDir,
                                           const Vec3& uThumb,
                                           const Vec3& uPalm,
                                           double handLen,
                                           double charHeight);

struct SemanticSegmentOptions {
    bool visualizeColors{false}; // write distinct RGB class colors to COLOR_0 for visual inspection
    bool splitRegions{false};    // optionally split fused cloth/rigid/tail faces into named sub-primitives
    int digitOverride{-1};       // -1=auto, 0/3/4/5 override
};

// CLI entry point (`forge-ultimate segment-mesh IN.glb OUT.glb [--visualize-colors] [--split-regions]`)
// Writes `_FORGE_SEMANTIC` per-vertex uint8 class IDs and `asset.extras.forge_semantic` JSON.
nlohmann::json segmentMeshSemanticGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const SemanticSegmentOptions& opts = {});

} // namespace forge::blender
