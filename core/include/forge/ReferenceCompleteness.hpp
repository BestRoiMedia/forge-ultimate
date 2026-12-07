#pragma once
#include <nlohmann/json.hpp>
#include <string>

// Native C++20 "Eyes on the Finished Product" 24-corner 360-degree visual audit and multi-pass
// targeted completion repair engine (`forge-ultimate complete-audit`).
//
// Inspects ANY finished GLB from 24 auto-framed corners (head/top, extremities/hands, core/armpits/
// crotch pockets, rear overhangs/base) in pure C++20 (zero Blender/Python dependencies), writing:
//   - 4 labeled multi-modal inspection contact sheets (Clay | Lit PBR | Defect Heatmap PNGs)
//   - `completeness-report.json` with 7 objective completeness gates, 3D defect hotspots, pass
//     history, `ready_for_user` verdict, and a step-by-step `agent_walkthrough` checklist.
//
// When `passes > 1` (or `fixOutPath` is requested and defects are found), automatically performs
// multi-pass targeted completion repair (localized Bilateral Face-Normal Polish-by-Features on
// rough/spiky clay zones, harvested material-swatch 3D triplanar albedo + micro-normal synthesis
// on flat-filled texels, and real 16-ray BVH Ambient Occlusion baking into ORM.R) and re-audits
// until `ready_for_user == true` or `passes` completes.
namespace forge {

struct CompletenessOptions {
    int passes{1};           // 1 = audit only; 2..4 = multi-pass audit + targeted auto-repair -> re-audit
    int tileSizePx{320};     // per-view tile size in pixels inside the 4 contact sheets
    std::string outDir;      // output directory for contact sheets and completeness-report.json
    std::string fixOutPath;  // optional repaired GLB output path (required if passes > 1 and not in-place)
    bool renderSheets{true}; // write all 4 multi-modal PNG contact sheets
    bool forceRepair{false}; // run targeted repair pass even when all numerical gates already pass
};

nlohmann::json auditAndCompleteModel(const std::string& glbPath, const CompletenessOptions& options);

} // namespace forge
