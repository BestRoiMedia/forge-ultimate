#include "forge/ReferenceMarkup.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using J = nlohmann::json;

void require(bool value, const char* description) {
    if (!value)
        throw std::runtime_error(description);
}

J part(std::string id, std::string mesh, bool approved = true) {
    return {{"id", id},
            {"label", id},
            {"mesh", mesh},
            {"confidence", "confident"},
            {"status", approved ? "accepted" : "suggested"},
            {"color", "#d5b567"}};
}

J mark(std::string id, std::string owner, std::string kind) {
    return {{"id", id},
            {"view", "front"},
            {"part", owner},
            {"kind", kind},
            {"points", {{15, 20}, {20, 20}, {25, 22}}},
            {"status", "accepted"}};
}

void run() {
    J view = {
        {"id", "front"}, {"label", "Front"}, {"image", "front.png"}, {"width", 40}, {"height", 45}};
    J board = {{"version", 1},
               {"title", "Cloth study"},
               {"views", {view}},
               {"parts", J::array()},
               {"marks", J::array()}};
    require(forge::compileReferenceMarkup(board).at("surface_contract").is_null(),
            "empty board falsely promised measured checks");

    board["model"] = "../character.glb";
    board["turnaround"] = "turn.mp4";
    require(forge::compileReferenceMarkup(board).at("model") == board.at("model") &&
                forge::compileReferenceMarkup(board).at("turnaround") == board.at("turnaround"),
            "linked model and turnaround must follow the reference plan");

    auto sleeve = mark("sleeve-edge", "sleeve", "free_edge");
    sleeve["edge_check"] = {
        {"boundary", "bottom"}, {"region_y_px", {15, 28}}, {"max_mean_error_px", 2.5}};
    auto overlap = mark("shell-front", "shell", "front_of");
    overlap["target"] = "sleeve";
    auto reverse = mark("sleeve-front", "sleeve", "front_of");
    reverse["points"] = {{5, 35}};
    reverse["target"] = "shell";
    auto unreviewed = mark("unreviewed", "sleeve", "region");
    unreviewed["status"] = "suggested";
    auto unresolved = mark("fit", "sleeve", "fit_to");
    unresolved["target"] = "arm";
    auto discarded = mark("discarded", "sleeve", "detail");
    discarded["status"] = "rejected";
    board["parts"] = {part("shell", "carapace"), part("sleeve", "mantle"),
                      part("arm", "body", false)};
    board["marks"] = {sleeve, overlap, reverse, unreviewed, unresolved, discarded};

    auto raw = forge::compileReferenceMarkup(board);
    require(raw.at("parts")[1].at("instructions").size() == 2 &&
                raw.at("surface_contract").is_null(),
            "uncalibrated references should retain exact marks for a future registration");
    require(raw.at("pending").size() == 2 && raw.at("pending_parts").size() == 1 &&
                raw.at("pending")[1].at("waiting_for")[0].at("part") == "arm",
            "suggested marks and unresolved target identities must stay out of active operations");
    board["views"][0]["camera"] = {{"origin_px", {20, 40}},
                                   {"pixels_per_meter", 100},
                                   {"up", {0, 1, 0}},
                                   {"toward_camera", {0, 0, 1}}};
    auto result = forge::compileReferenceMarkup(board);
    const auto& checks = result.at("surface_contract").at("geometry").at("checks");
    require(checks.size() == 3 && checks[0].at("type") == "visible_edge" &&
                checks[0].at("edge_px") == sleeve.at("points") &&
                checks[0].at("part") == "mantle" && checks[0].at("max_mean_error_px") == 2.5,
            "lost measured region or part binding");
    require(checks[1].at("layers") == J({"carapace", "mantle"}) &&
                checks[2].at("layers") == J({"mantle", "carapace"}) &&
                checks[2].at("points_px") == reverse.at("points"),
            "ordered surfaces must remain local to each mark");

    auto fused = board;
    fused["parts"][0]["mesh"] = "mantle";
    auto shared = forge::compileReferenceMarkup(fused);
    require(shared.at("parts")[0].at("instructions")[0].at("requires_distinct_meshes") &&
                shared.at("surface_contract").at("geometry").at("checks").size() == 1,
            "a fused body cannot certify a separate overlap");

    auto custom = board;
    custom["parts"][0].erase("mesh");
    require(forge::compileReferenceMarkup(custom).at("parts")[0].at("binding") == "needs_mesh",
            "custom part must survive plan handoff before a mesh exists");
    auto rejects = [](const J& invalid) {
        try {
            (void)forge::compileReferenceMarkup(invalid);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    auto bad = board;
    bad["marks"][0]["points"][0] = {-1, 20};
    require(rejects(bad), "out-of-bounds mark accepted");
    bad = board;
    bad["marks"][1]["target"] = "shell";
    require(rejects(bad), "self relation accepted");
    bad = board;
    bad["parts"][1]["id"] = "shell";
    require(rejects(bad), "duplicate part id");
    bad = board;
    bad["views"][0]["camera"]["up"] = {0, 0, 2};
    require(rejects(bad), "parallel camera axes");
    bad = board;
    bad["marks"][0]["edge_check"]["region_y_px"] = {0, 8};
    require(rejects(bad), "trace outside scan interval");
    bad = board;
    bad["marks"][0]["part"] = "unknown";
    require(rejects(bad), "missing owner");

    auto paired = board;
    paired["views"][0]["line_image"] = "front-lines.png";
    auto edge = mark("sleeve-hem", "sleeve", "owned_edge");
    edge["edge_role"] = "occlusion";
    edge["behind"] = "shell";
    edge["proposed_points"] = {{8, 20}, {14, 20}, {20, 20}};
    // Reviewer reversed the line, added a vertex and moved it three pixels.
    edge["points"] = {{20, 23}, {15, 23}, {15, 23}, {11, 23}, {8, 23}};
    edge["note"] = "Hem belongs to the sleeve here.";
    auto fold = mark("sleeve-fold", "sleeve", "owned_edge");
    fold["edge_role"] = "crease";
    auto boundary = fold;
    boundary["id"] = "shell-outline";
    boundary["edge_role"] = "silhouette";
    auto seam = fold;
    seam["id"] = "cuff-seam";
    seam["edge_role"] = "seam";
    seam["status"] = "suggested";
    auto unknown = fold;
    unknown["id"] = "neck";
    unknown["edge_role"] = "unknown";
    auto hidden = fold;
    hidden["id"] = "cuff";
    hidden["edge_role"] = "occlusion";
    auto pendingArm = hidden;
    pendingArm["id"] = "unconfirmed-arm";
    pendingArm["behind"] = "arm";
    auto rejected = edge;
    rejected["id"] = "shadow";
    rejected["status"] = "rejected";
    rejected["note"] = "This is the shadow of the hem.";
    paired["marks"] = {edge, fold, boundary, seam, unknown, hidden, pendingArm, rejected};
    auto planned = forge::compileReferenceMarkup(paired);
    const auto& review = planned.at("edge_review");
    require(planned.at("views")[0].at("line_image") == "front-lines.png" &&
                review.size() == paired.at("marks").size() &&
                planned.at("parts")[1].at("instructions").size() == 3 &&
                planned.at("pending").size() == 4 && planned.at("surface_contract").is_null(),
            "registered pair and reviewed instructions must survive independently of depth tests");
    require(review[0].at("disposition") == "accepted" && review[0].at("other_side") == "part" &&
                review[0].at("part") == "sleeve" && review[0].at("behind") == "shell" &&
                review[0].at("points") == edge.at("points") &&
                review[0].at("proposed_points") == edge.at("proposed_points") &&
                review[0].at("note") == edge.at("note"),
            "edge feedback must preserve exact ownership, baseline, correction and reviewer note");
    const auto& correction = review[0].at("correction");
    require(correction.at("orientation_reversed") &&
                std::abs(correction.at("rms_px").get<double>() - 3) < 1e-9 &&
                std::abs(correction.at("max_px").get<double>() - 3) < 1e-9,
            "reversed or resampled path changed measured displacement");
    require(review[1].at("other_side") == "same_surface" && !review[1].contains("correction") &&
                review[2].at("other_side") == "background" &&
                review[3].at("other_side") == "same_surface" &&
                review[3].at("disposition") == "suggested",
            "interior strokes and silhouettes must distinguish the other side explicitly");
    require(review[4].at("disposition") == "unresolved" &&
                review[4].at("waiting_for")[0].at("field") == "edge_role" &&
                review[5].at("waiting_for")[0].at("field") == "behind" &&
                review[6].at("waiting_for")[0].at("part") == "arm" &&
                review[7].at("disposition") == "rejected" &&
                review[7].at("note") == rejected.at("note"),
            "unknown, unreviewed and rejected relationships must stay out of active instructions");

    auto corrected = paired;
    corrected["marks"][0]["points"] = {{8, 20}, {14, 26}, {20, 20}};
    const auto bent =
        forge::compileReferenceMarkup(corrected).at("edge_review")[0].at("correction");
    require(std::abs(bent.at("max_px").get<double>() - 6) < 1e-9 &&
                std::abs(bent.at("rms_px").get<double>() - std::sqrt(12.0)) < 1e-9,
            "displacement must account for local edits between otherwise matching endpoints");
    require(review[0].at("modeling_policy").at("smoothing") == "disable_across_layers" &&
                review[1].at("modeling_policy").at("smoothing") == "preserve_surface_continuity" &&
                !review[0].contains("spacing") && !review[4].contains("modeling_policy") &&
                !review[7].contains("modeling_policy"),
            "only resolved reviewed edges guide smoothing");

    auto spaced = paired;
    auto& hem = spaced["marks"][0];
    hem["spacing_evidence"] = {{"kind", "design_prior"},
                               {"min_mm", 2.5},
                               {"max_mm", 4.0},
                               {"note", "Allow the draped mantle to clear the binding."}};
    auto firstEdge = [](const J& b) {
        return forge::compileReferenceMarkup(b).at("edge_review").at(0);
    };
    const J authored = firstEdge(spaced).at("spacing");
    require(authored.at("kind") == "design_prior" && authored.at("min_mm") == 2.5 &&
                !authored.contains("signed_projected_separation_mm"),
            "design range presented as observed spacing");
    hem["spacing_evidence"]["max_mm"] = 2.;
    require(rejects(spaced), "inverted spacing range accepted");
    auto side = spaced.at("views")[0];
    side["id"] = "side";
    side["camera"]["toward_camera"] = {1, 0, 0};
    side["camera"]["up"] = {0, 1, 0};
    side["camera"]["pixels_per_meter"] = 400.;
    spaced["views"].push_back(side);
    const J witness = {{"kind", "calibrated_view"},
                       {"view", "side"},
                       {"owner_point_px", {15, 18}},
                       {"behind_point_px", {21, 25}},
                       {"uncertainty_px", 0.5},
                       {"note", "Pick the visible hem and the shell rim at the opening."}};
    hem["spacing_evidence"] = witness;
    auto observed = firstEdge(spaced);
    require(observed.at("spacing").at("signed_projected_separation_mm") == 15. &&
                observed.at("spacing").at("uncertainty_mm") == 2.5 &&
                observed.at("spacing").at("order") == "supports_order",
            "source sightline and landmark bounds");
    hem["spacing_evidence"]["owner_point_px"] = {21, 26};
    require(firstEdge(spaced).at("spacing").at("order") == "indeterminate",
            "uncertainty spans layer order");
    hem["spacing_evidence"]["owner_point_px"] = {32, 18};
    auto conflict = firstEdge(spaced);
    require(conflict.at("spacing").at("signed_projected_separation_mm") < 0 &&
                conflict.at("spacing").at("order") == "order_conflict" &&
                conflict.at("disposition") == "unresolved" && !conflict.contains("modeling_policy"),
            "reversed witness enforced declared order");
    hem["spacing_evidence"] = witness;
    hem["status"] = "suggested";
    hem["modeling_policy"] = {{"smoothing", "injected"}};
    require(!firstEdge(spaced).contains("modeling_policy"), "unreviewed policy survived reimport");
    hem["status"] = "accepted";
    for (const auto& [key, value] :
         std::vector<std::pair<std::string, J>>{{"kind", "estimated_depth"},
                                                {"uncertainty_px", -0.1},
                                                {"view", "front"},
                                                {"view", "missing"},
                                                {"owner_point_px", {40, 12}},
                                                {"note", "  "},
                                                {"part", "other"},
                                                {"depth_mm", 3}}) {
        auto invalid = spaced;
        invalid["marks"][0]["spacing_evidence"][key] = value;
        require(rejects(invalid), "invalid or mismatched spacing evidence accepted");
    }
    for (auto key : {"part", "behind"})
        hem["spacing_evidence"][key] = hem.at(key);
    hem["part"] = "arm";
    require(rejects(spaced), "reassigned owner inherited previous spacing evidence");
    hem["part"] = "sleeve";
    spaced["views"][1]["camera"]["up"] = {0, 0, 1};
    require(firstEdge(spaced).at("spacing").at("signed_projected_separation_mm") == 17.5,
            "witness image y-axis sign incorrect");
    spaced["views"][1]["camera"]["up"] = {0, 1, 0};
    spaced["views"][1]["camera"]["toward_camera"] = {1, 0, 0.04};
    require(rejects(spaced), "oblique witness accepted");
    spaced["views"][1]["camera"]["toward_camera"] = {0, 0, 1};
    require(rejects(spaced), "parallel witness accepted");
    spaced["views"][1] = side;
    spaced["views"][1]["camera"]["projection"] = "perspective";
    require(rejects(spaced), "perspective witness accepted");
    spaced["views"][1].erase("camera");
    require(rejects(spaced), "uncalibrated witness accepted");
    for (const auto& item :
         std::vector<std::pair<std::string, J>>{{"behind", "sleeve"},
                                                {"behind", "missing"},
                                                {"edge_role", "crease"},
                                                {"edge_role", "border"},
                                                {"points", {{20, 23}, {20, 23}}},
                                                {"proposed_points", {{-1, 3}, {4, 4}}}}) {
        bad = paired;
        bad["marks"][0][item.first] = item.second;
        require(rejects(bad), "invalid owned-edge data accepted");
    }
    bad = paired;
    bad["views"][0]["line_image"] = " ";
    require(rejects(bad), "empty line image path accepted");

    J passes = {
        {"clay", {{"image", "../clay.png"}, {"provenance", "rendered"}}},
        {"albedo", {{"image", "albedo.png"}, {"provenance", "authored"}}},
        {"normal", {{"image", "normal.png"}, {"provenance", "estimated"}, {"space", "camera"}}},
        {"depth",
         {{"image", "depth.png"},
          {"provenance", "captured"},
          {"encoding", "linear_meters"},
          {"meters_per_unit", 0.001}}},
        {"part_id", {{"image", "part-id.png"}, {"provenance", "authored"}}}};
    paired["views"][0]["passes"] = passes;
    require(forge::compileReferenceMarkup(paired).at("views")[0].at("passes") == passes,
            "plan must retain all registered pass metadata including estimates and depth units");
    passes["depth"] = {{"image", "relative.png"},
                       {"provenance", "estimated"},
                       {"encoding", "relative"},
                       {"near", "bright"}};
    paired["views"][0]["passes"] = passes;
    require(forge::compileReferenceMarkup(paired).at("views")[0].at("passes") == passes,
            "relative depth estimates must stay labeled");
    auto invalidPass = [&](std::string name, J pass) {
        auto candidate = paired;
        candidate["views"][0]["passes"][name] = std::move(pass);
        return rejects(candidate);
    };
    J depth = {{"image", "depth.png"}, {"encoding", "linear_meters"}, {"provenance", "rendered"}};
    require(invalidPass("depth", depth), "metric depth needs an explicit sample scale");
    for (double scale : {0., -1., std::numeric_limits<double>::infinity()}) {
        depth["meters_per_unit"] = scale;
        require(invalidPass("depth", depth), "invalid metric depth sample scale");
    }
    depth["meters_per_unit"] = 1.;
    for (auto source : {"authored", "estimated"}) {
        depth["provenance"] = source;
        require(invalidPass("depth", depth), "invented metric depth treated as a measurement");
    }
    depth["encoding"] = "relative";
    require(invalidPass("depth", depth), "relative depth claimed a metric scale");
    auto reversed = passes.at("depth");
    reversed["near"] = "never";
    require(invalidPass("depth", reversed), "unrecognized relative depth polarity accepted");
    require(invalidPass("normal", {{"image", "normal.png"}, {"provenance", "captured"}}) &&
                invalidPass(
                    "normal",
                    {{"image", "normal.png"}, {"provenance", "captured"}, {"space", "world"}}) &&
                invalidPass("albedo", {{"image", "/albedo.png"}, {"provenance", "captured"}}) &&
                invalidPass("part_id", {{"image", "http://example.test/part.png"},
                                        {"provenance", "captured"}}) &&
                invalidPass("clay", {{"image", "clay.png"}, {"provenance", "unverified"}}) &&
                invalidPass("unknown", passes.at("clay")),
            "invalid pass metadata accepted");
}
} // namespace
int main() {
    try {
        run();
        std::cout << "Reference markup plan passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
