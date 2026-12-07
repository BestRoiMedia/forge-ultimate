#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

// Subdivision levels that hold detail (ZBrush plan P2), sculpt-layer settings, and detail projection.
//
// A layer with levels keeps a welded base cage plus, for every level k >= 1, a displacement per point stored in the
// point's local frame (normal, tangent, bitangent of the smooth Catmull-Clark surface). Level k is rebuilt as
// CatmullClark(level k-1) + frame * detail[k], so editing a low level moves the broad form and the finer detail rides
// along, as in ZBrush. The mesh on the layer is always the current level, split at UV seams like any GLB layer; it is
// the truth for that level and is taken back into the stack ("absorbed") before any level change.
// Everything travels in the NAME.forgemesh side file.
namespace forge::blender {

struct MultiresStack {
    ForgeMesh base;                          // welded level 0; UVs per corner (corner attribute "uv") when present
    std::vector<double> baseCrease;          // per base edge, in levels (DeRose); kept edges can be made sharp
    int levels{0};                           // number of subdivision levels above the base
    int current{0};                          // level the layer mesh shows
    std::vector<std::vector<double>> detail; // detail[k] for k = 1..levels: 3 doubles per welded point of level k
    std::string currentFingerprint;          // topology of the split layer mesh at `current`
};

struct ForgeMeshExtras {
    std::optional<MultiresStack> multires;
    nlohmann::json meta = nlohmann::json::object(); // e.g. "sculpt_layers": {name: {"intensity": 1, "recording": false}}
};

// Topology fingerprint of a mesh (point count, faces, corners); positions do not count.
std::string meshTopologyFingerprint(const ForgeMesh& mesh);

// Welded mesh of level k (positions from the stack, corner UVs subdivided linearly). Topology built.
ForgeMesh multiresWeldedLevel(const MultiresStack& stack, int k);

// Split a welded mesh at its UV seams (one point per distinct (point, uv)) for the layer; `splitToWelded` is filled.
ForgeMesh multiresSplitForLayer(const ForgeMesh& welded, std::vector<uint32_t>* splitToWelded = nullptr);

// Takes the layer mesh's current-level positions into the stack (copy-on-write). False with a reason if the layer's
// topology no longer matches the stack (a tool changed topology, so the levels no longer apply).
bool multiresAbsorb(ForgeMesh& mesh, std::string* why = nullptr);

struct LevelOptions {
    bool creaseKeptEdges{false}; // edges marked `feature` (kept by tessimate / density-remesh) stay sharp at every level
};

// `levels` operations. Each returns a JSON report; the mesh is left at the level the report names.
nlohmann::json multiresAddLevels(ForgeMesh& mesh, int count, const LevelOptions& opts = {});
nlohmann::json multiresGoToLevel(ForgeMesh& mesh, int level);
nlohmann::json multiresDeleteLevels(ForgeMesh& mesh, bool lower); // lower: current becomes the base; else drop above
nlohmann::json multiresInfo(const ForgeMesh& mesh);

// Detail projection (ZBrush Project / ProjectAll): moves the layer's points onto a source surface.
struct ProjectOptions {
    std::string mode{"normal"}; // normal (nearest hit along +-normal), outer, inner, farthest, closest
    double maxDistanceMm{30.0};
    int smoothPasses{1};        // relax + re-project passes against noise
    bool allLevels{false};      // with levels: project at each level from 1 to top, low to high
    std::string region;         // only points in this point region move
    // Point attributes to take from the source at the same time (e.g. "color"), sampled where each point lands.
    // With levels they are set on the level shown; other levels keep their own (from the base).
    std::vector<std::string> takeAttributes;
    bool movePoints{true}; // false: only take attributes (points stay where they are)
};
nlohmann::json projectDetail(ForgeMesh& mesh, const ForgeMesh& source, const ProjectOptions& opts = {});

// Sculpt layers (ZBrush Layers): record what a pass of sculpting did, then dial it, drop it or bake it.
// `begin NAME` snapshots positions; run any sculpt tools; `end NAME` stores the change as point attribute
// `sculpt_layer:NAME` at intensity 1. `set NAME=V` changes its intensity (0 hides it), `delete` removes its effect,
// `bake` keeps the effect and forgets the layer, `list` reports every layer. Layers belong to the level they were
// recorded at; `levels --go` refuses while layers exist.
nlohmann::json sculptLayer(ForgeMesh& mesh, const std::string& action, const std::string& name = "", double value = 1.0);

// Bake maps from subdivision levels (ZBrush: maps from the lowest to the highest level, no cage needed because both
// come from the same cage). Needs UVs on the base (unwrap before `levels --add`).
struct BakeLevelsOptions {
    int lowLevel{0};
    int highLevel{-1};                  // -1 = top
    std::vector<std::string> maps{"normal", "displacement"}; // normal, displacement, vector
    int size{2048};
    std::string format{"png16"};        // png16, png8, exr
    int padding{8};
};
nlohmann::json bakeFromLevels(const ForgeMesh& mesh, const BakeLevelsOptions& opts, const std::string& outDir);

} // namespace forge::blender
