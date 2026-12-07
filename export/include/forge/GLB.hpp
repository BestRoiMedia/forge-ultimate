#pragma once
#include "forge/Materials.hpp"
#include "forge/Morphs.hpp"
#include "forge/Semantic.hpp"
#include "forge/UV.hpp"
#include <nlohmann/json.hpp>
namespace forge {
Asset importGLB(const std::string& path, const std::string& clip = "", double seconds = 0,
                bool loop = false);
Asset importGLB(const std::string& path, const std::string& clip, double seconds, bool loop,
                bool reprojectPBR);
nlohmann::json auditGLBMotion(const std::string& path, const std::string& clip);
nlohmann::json auditGLBMotion(const std::string& path, const std::string& clip,
                              double maxWristBendDeg);
SourceTexturedMesh extractGLBTexturedSurface(const std::string& path);
nlohmann::json applyClothReferenceGLB(const std::string& input, const std::string& meshName,
                                      const nlohmann::json& guide, const std::string& output,
                                      const std::string& integrityContract = "");
Metrics restBoundsGLB(const std::string& path);
nlohmann::json describeGLB(const std::string& path);
nlohmann::json prepareGLB(const std::string& path, const std::string& destination,
                          double targetHeight = 0);
void writeMeshGLB(const Mesh& mesh, const std::string& path, bool replace = true,
                  const std::vector<MorphTarget>& morphTargets = {});
void writeBakedPBRGLB(const UnwrappedMesh& mesh, const std::vector<uint8_t>& baseColorPNG,
                      const std::vector<uint8_t>& normalPNG, const std::vector<uint8_t>& ormPNG,
                      const std::string& path, bool replace = true,
                      const std::vector<uint8_t>& emissivePNG = {});
} // namespace forge
