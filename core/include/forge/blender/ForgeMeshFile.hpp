#pragma once
#include "forge/blender/ForgeMesh.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

// Forge mesh side file (`NAME.forgemesh` beside `NAME.glb`).
//
// GLB can only carry triangles and a few standard vertex streams, so quads, n-gons, edge creases, float masks,
// subdivision levels, sculpt layers and every other ForgeMesh attribute used to vanish between two commands.
// `ForgeScene::saveGLB` now also writes this side file for every layer that holds something GLB would lose,
// and `ForgeScene::loadGLB` restores those layers exactly (double precision, all attributes).
//
// Safety: each stored layer carries a fingerprint of the triangles the GLB holds for it. If the GLB was changed by
// anything else (another tool, an export, a hand edit), the fingerprint no longer matches and that layer is loaded
// from the GLB as before. GLB output is never changed by this file. Set FORGE_MESH_FILE=0 to switch it off.
namespace forge::blender {

std::string forgeMeshSidecarPath(const std::string& glbPath);

// True when the layer holds data a GLB save would lose (non-triangle faces or non-standard attributes).
bool forgeMeshNeedsSidecar(const ForgeMesh& mesh);

// Writes (or removes a stale) side file for a GLB that has just been written. Returns a small report.
nlohmann::json writeForgeMeshSidecar(const ForgeScene& scene, const std::string& glbPath);

// Replaces matching layers of a just-loaded scene with their stored ForgeMesh. Returns a small report.
nlohmann::json applyForgeMeshSidecar(ForgeScene& scene, const std::string& glbPath);

// `forge-ultimate mesh-file IN.glb`: what the side file holds and whether each layer still matches the GLB.
nlohmann::json inspectForgeMeshSidecar(const std::string& glbPath);

// CLI: `forge-ultimate mesh-file IN.glb` prints inspectForgeMeshSidecar as JSON. nullopt for other verbs.
std::optional<int> forgeMeshFileCommand(int argc, char** argv);

// Writes the side file when `ForgeScene::saveGLB` returns normally (any return path), never on an exception.
class ForgeMeshSidecarOnSave {
  public:
    ForgeMeshSidecarOnSave(const ForgeScene& scene, std::string glbPath);
    ~ForgeMeshSidecarOnSave();
    ForgeMeshSidecarOnSave(const ForgeMeshSidecarOnSave&) = delete;
    ForgeMeshSidecarOnSave& operator=(const ForgeMeshSidecarOnSave&) = delete;

  private:
    const ForgeScene& scene_;
    std::string glbPath_;
    int exceptionsAtStart_;
};

} // namespace forge::blender
