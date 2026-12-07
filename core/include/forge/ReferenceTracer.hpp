#pragma once
#include "forge/Core.hpp"
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace forge {

struct ReferenceTraceV2Options {
    double radiusPx{10.0};
    std::string markId;
};

struct ReconstructedPart3D {
    std::string id;
    std::string kind;
    std::string material;
    std::string parentSocket;
    Vec3 attachPointM{};
    Mesh mesh;
};

// Tracer V2 Layer 1:
// 2D Narrow-Band Region Graph-Cut + Marching-Squares Jordan Contour (for closed regions,
// mathematically guaranteed free of self-intersections on sharp cloth tears and collars) and
// 2D Dijkstra Geodesic Livewire (for open edges/creases), fusing RGB + clay + 16-bit normals +
// 16-bit ordinal depth + line ink when present on the board.
nlohmann::json traceReferenceContourV2(const std::vector<uint8_t>& rgb, int width, int height,
                                       const nlohmann::json& points, bool closed, double radiusPx,
                                       const std::vector<uint8_t>& lineInk = {},
                                       const std::vector<uint16_t>& normal16 = {},
                                       const std::vector<uint16_t>& depth16 = {});

// Review all eligible marks on a board with Tracer V2, optionally writing an updated board with
// clean non-self-intersecting proposed contours.
nlohmann::json reviewReferenceBoardV2(const nlohmann::json& board, const std::string& boardPath,
                                      const ReferenceTraceV2Options& options = {},
                                      const std::string& outBoardPath = {});

// Tracer V2 Layers 2 & 3:
// Reconstruct standalone, watertight 3D rigid props & conformal retaining bands/straps from
// calibrated multi-view reference specifications:
//   - Bridges occluded spans where foreground straps/bands cross in front of rods/scabbards
//   - Audits and corrects rear-view turnaround chirality flips (ImageGen screen-side preservation)
//   - Preserves sharp step features (sword collars/tsuba, pommel caps, ferrules) without melting
//   - Wraps retaining straps over target props/shells with explicit clearance and design-prior or
//     calibrated two-face thickness
//   - Exports a multi-node named-mesh GLB (zero smoothUnion fusion into the body) + JSON report.
nlohmann::json reconstructReferenceProps3D(const nlohmann::json& spec, const std::string& baseDir,
                                           const std::string& outGLBPath,
                                           const std::string& outReportPath = {},
                                           std::vector<ReconstructedPart3D>* outParts = nullptr);

} // namespace forge
