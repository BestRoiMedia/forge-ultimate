#include "forge/Portable.hpp"
#include "forge/CreatureLayerRig.hpp"
#include "forge/GameWeight.hpp"
#include "forge/LayerRig.hpp"
#include "forge/RigReady.hpp"
#include "forge/StandIn.hpp"
#include "forge/ReferenceAutoPlan.hpp"
#include "forge/ReferenceCompleteness.hpp"
#include "forge/ReferenceCritique.hpp"
#include "forge/ReferenceEmboss.hpp"
#include "forge/ReferenceFinish.hpp"
#include "forge/ReferenceHull.hpp"
#include "forge/ReferenceLoft.hpp"
#include "forge/ReferencePanel.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/SculptLevelsHook.hpp"
#include "forge/ShadowLift.hpp"
#include "forge/SurfaceCheck.hpp"
#include <cmath>
#include <functional>
#include <map>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace forge {
namespace {
using J = nlohmann::json;

J readJSON(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open " + path);
    return J::parse(in);
}

// The short answer for the terminal: totals, named regions, one line per view.
J agreementSummary(const J& report) {
    J views = J::array();
    for (const auto& view : report["views"])
        views.push_back({{"name", view["name"]}, {"silhouette_iou", view["silhouette_iou"]}, {"sculpted_score", view["sculpted_score"]},
                         {"sculpted", view["sculpted"]}, {"painted_only", view["painted_only"]}, {"missing", view["missing"]},
                         {"model_shape_not_in_drawing", view["model_shape_not_in_drawing"]},
                         {"colour_darker_than_real_materials", view["colour_darker_than_real_materials"]},
                         {"surface_relief_mm", view.value("surface_relief_mm", 0.0)},
                         {"picture", view.value("picture", "")}});
    return {{"overall", report["overall"]}, {"regions", report["regions"]}, {"views", views}};
}
} // namespace

std::optional<int> referenceReviewCommand(int argc, char** argv) {
    if (argc < 2) return std::nullopt;
    const std::string command = argv[1];
    if (command == "complete-audit") {
        const std::string usage = "Usage: complete-audit MODEL.glb --out DIR [--passes N] [--fix-out FIXED.glb] "
                                  "[--tile-px 320] [--no-sheets] [--force-repair] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        CompletenessOptions options;
        std::string reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-sheets") {
                options.renderSheets = false;
                continue;
            }
            if (flag == "--force-repair") {
                options.forceRepair = true;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--out") options.outDir = value;
            else if (flag == "--passes") options.passes = std::stoi(value);
            else if (flag == "--fix-out") options.fixOutPath = value;
            else if (flag == "--tile-px") options.tileSizePx = std::stoi(value);
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = auditAndCompleteModel(argv[2], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "game-weight") {
        const std::string usage = "Usage: game-weight MODEL.glb LIGHTER.glb [--triangles N] [--part NAME=N]... [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        GameWeightOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--triangles") options.triangles = size_t(std::stoull(value));
            else if (flag == "--report") reportPath = value;
            else if (flag == "--part") {
                const size_t equals = value.rfind('=');
                if (equals == std::string::npos) throw std::invalid_argument("--part takes NAME=TRIANGLES");
                options.partBudget[value.substr(0, equals)] = size_t(std::stoull(value.substr(equals + 1)));
            } else
                throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = makeGameWeight(argv[2], argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "shadow-lift") {
        const std::string usage = "Usage: shadow-lift MODEL.glb LIFTED.glb [--mesh NAME]... [--strength X] [--max-gain X] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        ShadowLiftOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--mesh") options.meshes.push_back(value);
            else if (flag == "--strength") options.strength = std::stod(value);
            else if (flag == "--max-gain") options.maxGain = std::stod(value);
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = liftPaintedShadow(argv[2], argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "propose-plan" || command == "character-propose") {
        const std::string usage = "Usage: propose-plan SHEET.png --roles front,profile,rear,three-quarter --out DIR "
                                  "[--height M] [--splits X,X,X] [--regions N] [--voxel-mm N] [--no-coarse-hull] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        SheetViewsOptions sheet;
        ProposePlanOptions opts;
        std::string out, reportPath;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-coarse-hull") {
                opts.buildCoarseHull = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--roles") sheet.roles = list(value);
            else if (flag == "--out") out = value;
            else if (flag == "--height") sheet.heightM = std::stod(value);
            else if (flag == "--regions") opts.targetRegionsPerView = std::stoi(value);
            else if (flag == "--voxel-mm") opts.coarseVoxelMm = std::stod(value);
            else if (flag == "--report") reportPath = value;
            else if (flag == "--splits")
                for (const std::string& item : list(value)) sheet.splits.push_back(std::stoi(item));
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (out.empty()) throw std::invalid_argument(usage);
        const J proposal = proposeCharacterPlan(argv[2], sheet, out, opts);
        if (!reportPath.empty()) std::ofstream(reportPath) << proposal.dump(2) << "\n";
        J summaryViews = J::array();
        for (const auto& vp : proposal.at("views")) {
            summaryViews.push_back({{"view", vp["view"]},
                                    {"region_count", vp["region_count"]},
                                    {"overlay_png", vp["overlay_png"]},
                                    {"overlap_edges", vp["overlap_graph"]["edges"].size()},
                                    {"amodal_links", vp["overlap_graph"]["amodal_links"].size()}});
        }
        std::cout << J{{"ok", true},
                       {"out", std::filesystem::absolute(out).string()},
                       {"proposal", "proposal.json"},
                       {"labels_template", "labels-template.json"},
                       {"coarse_hull", proposal["coarse_hull"]},
                       {"pose", proposal.contains("parting") ? proposal["parting"].value("pose", std::string()) : std::string()},
                       {"parting_candidates", proposal.contains("parting") ? proposal["parting"]["candidates"].size() : size_t(0)},
                       {"hardware_crops", proposal["hardware_crops"].size()},
                       {"views", summaryViews},
                       {"next", "Inspect som/regions-*.png and som/parting-candidates.png, refine labels-template.json into labels.json, then run: compile-plan DIR --labels labels.json --out DIR/plan.json"}}
                         .dump(2)
                  << std::endl;
        return 0;
    }
    if (command == "compile-plan" || command == "character-compile-plan") {
        const std::string usage = "Usage: compile-plan PROPOSAL_DIR --labels LABELS.json [--out PLAN.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string labelsPath, outPlanPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--labels") labelsPath = value;
            else if (flag == "--out") outPlanPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (labelsPath.empty()) throw std::invalid_argument(usage);
        if (outPlanPath.empty()) outPlanPath = (std::filesystem::absolute(argv[2]) / "plan.json").string();
        const J compiled = compileCharacterPlan(argv[2], readJSON(labelsPath), outPlanPath);
        std::cout << J{{"ok", true},
                       {"plan", outPlanPath},
                       {"pose", compiled["pose"]},
                       {"parts", compiled["parts"].size()},
                       {"kept_clear", compiled["kept_clear"].size()},
                       {"has_body_sections", compiled.contains("body_sections")},
                       {"has_scute_relief", compiled.contains("scute_relief")},
                       {"has_layered_straps", compiled.contains("layered_straps")},
                       {"has_pouch_flaps", compiled.contains("pouch_flaps")},
                       {"has_carried_assemblies", compiled.contains("carried_assemblies")},
                       {"has_carrier_faces", compiled.contains("carrier_faces")},
                       {"has_plate_facets", compiled.contains("plate_facets")},
                       {"metallic_parts", compiled["light_checks"]["metallic_parts"]}}
                         .dump(2)
                  << std::endl;
        return 0;
    }
    if (command == "auto-plan" || command == "character-auto-plan") {
        const std::string usage = "Usage: auto-plan SHEET.png --roles front,profile,rear,three-quarter --out DIR "
                                  "[--plan PLAN.json] [--height M] [--splits X,X,X] [--regions N] [--voxel-mm N]";
        if (argc < 3) throw std::invalid_argument(usage);
        SheetViewsOptions sheet;
        ProposePlanOptions opts;
        std::string out, outPlanPath;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--roles") sheet.roles = list(value);
            else if (flag == "--out") out = value;
            else if (flag == "--plan") outPlanPath = value;
            else if (flag == "--height") sheet.heightM = std::stod(value);
            else if (flag == "--regions") opts.targetRegionsPerView = std::stoi(value);
            else if (flag == "--voxel-mm") opts.coarseVoxelMm = std::stod(value);
            else if (flag == "--splits")
                for (const std::string& item : list(value)) sheet.splits.push_back(std::stoi(item));
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (out.empty()) throw std::invalid_argument(usage);
        const auto absOut = std::filesystem::absolute(out);
        if (outPlanPath.empty()) outPlanPath = (absOut / "plan.json").string();
        const J compiled = autoPlanCharacterFromSheet(argv[2], sheet, absOut.string(), outPlanPath, opts);
        std::cout << J{{"ok", true},
                       {"out", absOut.string()},
                       {"plan", outPlanPath},
                       {"expected_owners", (absOut / "expected-owners.json").string()},
                       {"expected_overlaps", (absOut / "expected-overlaps.json").string()},
                       {"pose", compiled["pose"]},
                       {"has_body_sections", compiled.contains("body_sections")},
                       {"parts", compiled["parts"].size()},
                       {"attachment_bands", compiled.value("attachment_bands", J::array()).size()}}
                         .dump(2)
                  << std::endl;
        return 0;
    }
    if (command == "closeup-check" || command == "closeup-repair") {
        const bool doRepair = (command == "closeup-repair");
        const std::string usage = doRepair
                                      ? "Usage: closeup-repair INPUT.glb OUTPUT.glb [--views VIEWS.json] [--spec PLAN.json] [--out DIR] [--report REPORT.json]"
                                      : "Usage: closeup-check MODEL.glb [--views VIEWS.json] [--spec PLAN.json] [--out DIR] [--report REPORT.json]";
        if (argc < (doRepair ? 4 : 3)) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, outDir, reportPath;
        for (int i = (doRepair ? 4 : 3); i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--out") outDir = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = doRepair
                             ? enforceCloseUpDeliveryGate(argv[2], viewsDoc, base, specDoc, argv[3], outDir, 2)
                             : inspectCloseUpFeatures(argv[2], viewsDoc, base, specDoc, outDir);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return report.value("ok", false) ? 0 : 2;
    }
    if (command == "sheet-unmirror") {
        // A sheet whose view is drawn mirrored (e.g. a rear view flipped so the weapons sit on the shoulder the other views
        // put them on the other side of): writes a copy with that figure flipped back, so every later step can treat it
        // as a true camera view. Use the copy for model-plan, model-from-sheet, reference-paint and the rest.
        const std::string usage = "Usage: sheet-unmirror SHEET.png OUT.png --roles front,profile,rear,three-quarter --mirrored rear [--height M] [--splits X,X,X] [--plan PLAN.json --plan-out OUT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        SheetViewsOptions sheet;
        std::string planIn, planOut;
        std::vector<std::string> mirroredRoles;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--roles") sheet.roles = list(value);
            else if (flag == "--mirrored") mirroredRoles = list(value);
            else if (flag == "--height") sheet.heightM = std::stod(value);
            else if (flag == "--plan") planIn = value;
            else if (flag == "--plan-out") planOut = value;
            else if (flag == "--splits")
                for (const std::string& item : list(value)) sheet.splits.push_back(std::stoi(item));
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (planIn.empty() != planOut.empty()) throw std::invalid_argument("sheet-unmirror: --plan and --plan-out go together. " + usage);
        if (mirroredRoles.empty()) throw std::invalid_argument("sheet-unmirror: --mirrored names the view(s) to flip. " + usage);
        const J views = viewsFromSheet(argv[2], sheet);
        ReviewImage image = loadReviewImage(argv[2]);
        J flipped = J::array();
        for (const auto& view : views["views"]) {
            const std::string name = view["name"];
            if (std::find(mirroredRoles.begin(), mirroredRoles.end(), name) == mirroredRoles.end()) continue;
            const int x0 = view["crop_px"][0], y0 = view["crop_px"][1], x1 = view["crop_px"][2], y1 = view["crop_px"][3];
            for (int y = y0; y < y1; ++y)
                for (int a = x0, b = x1 - 1; a < b; ++a, --b)
                    for (int c = 0; c < 4; ++c)
                        std::swap(image.rgba[(size_t(y) * size_t(image.width) + size_t(a)) * 4 + size_t(c)],
                                  image.rgba[(size_t(y) * size_t(image.width) + size_t(b)) * 4 + size_t(c)]);
            flipped.push_back({{"view", name}, {"crop_px", view["crop_px"]}});
        }
        if (flipped.size() != mirroredRoles.size()) throw std::invalid_argument("sheet-unmirror: a --mirrored name is not one of --roles");
        writeReviewPNG(argv[3], image.width, image.height, 4, image.rgba);
        J planReport = nullptr;
        if (!planIn.empty()) {
            // A plan traced on the mirrored sheet: every entry tagged with a flipped view has its pixel coordinates
            // mirrored inside that view's crop (x -> x0 + x1 - 1 - x), direction vectors negated in x and boxes
            // re-ordered, so the plan keeps matching the corrected sheet.
            std::map<std::string, std::pair<double, double>> span;
            for (const J& f : flipped) span[f["view"].get<std::string>()] = {f["crop_px"][0].get<double>(), f["crop_px"][2].get<double>()};
            std::map<std::string, int> keysFlipped;
            int entries = 0;
            std::function<void(J&, const std::string&, double)> flipValue = [&](J& v, const std::string& key, double m) {
                if (!v.is_array()) {
                    if (v.is_object())
                        for (auto it = v.begin(); it != v.end(); ++it) flipValue(it.value(), it.key(), m);
                    return;
                }
                const bool numeric = !v.empty() && std::all_of(v.begin(), v.end(), [](const J& e) { return e.is_number(); });
                if (numeric) {
                    if (key == "axis" || key == "direction" || key == "normal") {
                        v[0] = -v[0].get<double>();
                    } else if (key == "window_px" || key == "box_px" || key == "crop_px") {
                        if (v.size() == 4) {
                            const double a = v[0].get<double>(), b = v[2].get<double>();
                            v[0] = m - b;
                            v[2] = m - a;
                        }
                    } else if (v.size() == 2 || v.size() == 3) {
                        v[0] = m - v[0].get<double>();
                    } else {
                        return;
                    }
                    ++keysFlipped[key];
                    return;
                }
                for (J& e : v) flipValue(e, key, m);
            };
            std::function<void(J&)> walk = [&](J& node) {
                if (node.is_object()) {
                    auto view = node.find("view");
                    if (view != node.end() && view->is_string() && span.count(view->get<std::string>())) {
                        const auto [x0, x1] = span[view->get<std::string>()];
                        for (auto it = node.begin(); it != node.end(); ++it)
                            if (it.key() != "view") flipValue(it.value(), it.key(), x0 + x1 - 1.0);
                        ++entries;
                        return;
                    }
                    for (auto it = node.begin(); it != node.end(); ++it) walk(it.value());
                } else if (node.is_array()) {
                    for (J& e : node) walk(e);
                }
            };
            J plan = readJSON(planIn);
            walk(plan);
            std::ofstream(planOut) << plan.dump(2) << "\n";
            planReport = {{"in", planIn}, {"out", planOut}, {"entries_flipped", entries}, {"coordinate_keys", keysFlipped},
                          {"check", "Names that say left/right in the flipped view's entries now describe the other side; reread them."}};
        }
        std::cout << J{{"schema", "forge.sheet-unmirror/1"}, {"ok", true}, {"out", argv[3]}, {"flipped", flipped}, {"plan", planReport},
                       {"hint", "Use OUT for every later step (model-plan, model-from-sheet, reference-paint); its views are now true camera views."}}
                         .dump(2)
                  << "\n";
        return 0;
    }
    if (command == "character-plan" || command == "model-plan") {
        // The look before the build: calibrated views, gridded close-ups to trace on, and a plan to fill in.
        const std::string usage = "Usage: character-plan SHEET.png --roles front,profile,rear,three-quarter --out DIR [--height M] [--splits X,X,X] [--propose]";
        if (argc < 3) throw std::invalid_argument(usage);
        SheetViewsOptions sheet;
        std::string out;
        bool alsoPropose = false;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--propose") {
                alsoPropose = true;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--roles") sheet.roles = list(value);
            else if (flag == "--out") out = value;
            else if (flag == "--height") sheet.heightM = std::stod(value);
            else if (flag == "--splits")
                for (const std::string& item : list(value)) sheet.splits.push_back(std::stoi(item));
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (out.empty()) throw std::invalid_argument(usage);
        namespace fs = std::filesystem;
        const fs::path dir = fs::absolute(out);
        fs::create_directories(dir / "look");
        const fs::path sheetCopy = dir / ("reference" + fs::path(argv[2]).extension().string());
        if (!fs::exists(sheetCopy) || !fs::equivalent(sheetCopy, argv[2])) fs::copy_file(argv[2], sheetCopy, fs::copy_options::overwrite_existing);
        J views = viewsFromSheet(sheetCopy.string(), sheet);
        views["image"] = sheetCopy.filename().string();
        {
            std::ofstream file(dir / "views.json");
            file << views.dump(1) << "\n";
        }
        // Each view enlarged three times with a ruled grid, labelled in the sheet's own pixels,
        // so an outline can be read straight off the picture.
        const ReviewImage image = loadReviewImage(sheetCopy.string());
        static const char* digits[10] = {"111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
                                         "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111"};
        J pictures = J::array();
        for (const auto& view : views["views"]) {
            const int x0 = view["crop_px"][0], y0 = view["crop_px"][1], x1 = view["crop_px"][2], y1 = view["crop_px"][3], zoom = 3;
            const int w = (x1 - x0) * zoom, h = (y1 - y0) * zoom;
            std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    for (int c = 0; c < 3; ++c) rgb[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(c)] = image.rgba[(size_t(y0 + y / zoom) * size_t(image.width) + size_t(x0 + x / zoom)) * 4 + size_t(c)];
            auto dot = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
                if (x < 0 || y < 0 || x >= w || y >= h) return;
                uint8_t* p = &rgb[(size_t(y) * size_t(w) + size_t(x)) * 3];
                p[0] = r, p[1] = g, p[2] = b;
            };
            auto number = [&](int value, int x, int y, uint8_t r, uint8_t g, uint8_t b) {
                const std::string text = std::to_string(value);
                for (int back = -1; back <= int(text.size()) * 8; ++back)
                    for (int row = -1; row <= 10; ++row) dot(x + back, y + row, 0, 0, 0);
                for (size_t i = 0; i < text.size(); ++i)
                    for (int k = 0; k < 15; ++k)
                        if (digits[text[i] - '0'][k] == '1')
                            for (int sy = 0; sy < 2; ++sy)
                                for (int sx = 0; sx < 2; ++sx) dot(x + int(i) * 8 + (k % 3) * 2 + sx, y + (k / 3) * 2 + sy, r, g, b);
            };
            for (int gx = (x0 / 20 + 1) * 20; gx < x1; gx += 20) {
                for (int y = 0; y < h; ++y) dot((gx - x0) * zoom, y, 255, 235, 0);
                if (gx % 40 == 0) number(gx, (gx - x0) * zoom + 3, 3, 255, 235, 0);
            }
            for (int gy = (y0 / 20 + 1) * 20; gy < y1; gy += 20) {
                for (int x = 0; x < w; ++x) dot(x, (gy - y0) * zoom, 0, 235, 255);
                if (gy % 40 == 0) number(gy, 3, (gy - y0) * zoom + 3, 0, 235, 255);
            }
            const std::string file = "look/" + view["name"].get<std::string>() + ".png";
            writeReviewPNG((dir / file).string(), w, h, 3, rgb);
            pictures.push_back(file);
        }
        const J plan = {
            {"schema", "forge.character-plan/1"},
            {"looked_at_every_view", false},
            {"how_to_fill",
             {"Open every picture under look/. Yellow numbers are x and blue numbers are y, in the sheet's pixels; lines are 20 pixels apart.",
              "Go through the character from head to foot, and for every separate thing answer: is it body, cloth lying on the body, cloth hanging free, a hard plate, or an object carried?",
              "List each thing that is not plain body under parts, with an outline in every view that shows it clearly. A rough outline of ten or twenty points is enough.",
              "Give each part a material where you can tell: metal, wood, leather, cloth, skin or bone. It sets how rough and how shiny the part is painted.",
              "Under kept_clear, list things that touch or overlap in a drawing but are separate: a hand resting beside a pouch, an arm against the torso, a sword lying over a shell. "
              "Where two parts of the body itself lie against each other (an upper arm against the chest, thighs together), give the entry a view and a line traced along where they meet, "
              "as {\"between\": [\"left arm\", \"torso\"], \"view\": \"front\", \"line\": [[x,y], ...]}: the body is parted along it. Without that, the limb is fused to the body and webs when it lifts.",
              "Under one_side_only, list anything on one side of the body only, so the builder does not mirror it.",
              "Under unseen, say what no drawing shows and what you expect is there.",
              "Set looked_at_every_view to true only when all of that is done. character-from-sheet --plan refuses a plan that says false."}},
            {"kinds",
             {{"prop", "a hard object of its own: weapon, tool, pouch, buckle. Built as a separate part that never bends and follows one bone."},
              {"plate", "a hard area of the body's own surface: a shell, a breastplate. It stays part of the body, does not bend, and a wide one across the back keeps the spine under it still. One outline, in the view that sees it best."},
              {"raised", "something that stands proud of the body but is not worth a part of its own: a pouch, a chest plate, a belt, a strap. Give height_mm; the surface inside the outline is pushed out by that much. List the lowest first: later ones stack on earlier ones."},
              {"hanging_cloth", "cloth that hangs free of the body: a skirt panel, a strap end, a cape. Cut out as its own part and allowed to swing."},
              {"resting_cloth", "cloth that lies on the body: a mantle on the shoulders, wraps, a hood. Stays part of the body surface. Never set to swing."}}},
            {"parts", J::array({{{"example", true}, {"name", "sword"}, {"kind", "prop"}, {"where", "on the back, right of the spine"},
                                 {"outlines", J::array({{{"view", "rear"}, {"outline", J::array({{100, 150}, {120, 150}, {120, 450}, {100, 450}})}},
                                                        {{"view", "profile"}, {"outline", J::array({{60, 110}, {80, 110}, {85, 400}, {65, 400}})}}})}}})},
            {"toolbox",
             {{"propose-plan / compile-plan", "coordinate-free AI Set-of-Mark region overlays, stereo depth, T-junction overlap graph, hull-tangent weapon solver, and Dijkstra arm-parting seams -> compiled plan.json"},
              {"character-from-sheet --plan", "runs the standard build in order: carve, emboss, cut hanging cloth, game-weight, paint, surface-check, rig, first critique"},
              {"reference-hull", "the carved body and every prop and plate the plan traces"},
              {"reference-material-regions", "assign measured material properties to visible named areas within one painted mesh using source-view polygons"},
              {"part-visibility", "verify what is actually visible across calibrated and oblique views (by part and axial segment such as grip, guard and sheath), name occluders, and check mount contact gaps"},
              {"overlap-check", "verify physical depth order where belts, straps, plates and pouches cross (e.g. breastplate < horizontal belt < diagonal strap < pouches)"},
              {"light-check / review-picture --direct-pbr --key", "diagnose metallic glare on skin/cloth by inspecting glTF PBR + KHR_materials_specular, and reverse --key left vs right to verify physical depth on rims and folds"},
              {"reference-emboss", "seams, wraps, straps and folds that are only paint become shape; --region limits it"},
              {"sculpt --from-sheet / sculpt --op", "sheet-driven drawn-line sculpting (works on rigged or unrigged GLBs, pushing sculpted_score above 0.65) plus 10 declarative sculpt goal ops"},
              {"uv-seams / unwrap --method slim / uv-pack", "hidden-camera seam routing, flip-free SLIM/LSCM parameterization, per-part texel density multipliers, and UDIM packing"},
              {"bake", "selected-to-active smooth-cage BVH ray-cast baker across 8 maps (MikkTSpace normal with NO 60-degree cap, ao, curvature, thickness, position, height, material_id, color)"},
              {"normals / data-transfer / dirt", "area-angle weighted split normals, cross-mesh weights/UV/color/normal transfer, and pointiness + ray-traced AO cavity/wear pass"},
              {"line-art", "renders 3D silhouette, crease, part-border and intersection strokes and grades exact EDT Chamfer distance + localized 8x8 fault tiles against views.json"},
              {"reference-panel", "one piece of hanging cloth cut from a drawing by its outline"},
              {"cloth-cut / cloth-fray", "torn hems and loose threads on a cloth part that already exists"},
              {"reference-relief", "plates, scutes and masonry-like cells with a set profile on a named part"},
              {"reference-garment", "a skirt or tunic built as proper panels over legs it does not fuse to"},
              {"reference-critique", "after every build: the tiles where the drawing shows more than the shape has, and the findings file"},
              {"reference-agreement / reference-coverage", "grades: drawn detail that is real shape, and surface no drawing shows"},
              {"shadow-lift / paint-gaps / reference-paint", "colour: remove painted shadow, fill blank patches, paint colour, roughness and metal maps from the drawings, and bake full detail into a normal map"},
              {"game-weight", "the lighter copy for a game"},
              {"surface-check / surface-audit", "holes, blank paint, texture stretch: run after every step that changes shape or paint"},
              {"layer-rig", "skeleton; --rigid for hard parts, --cloth only for cloth that hangs"},
              {"rig-template", "modular metarigs: human (with Jaw, SpineTwist/NeckTwist/ForeArmTwist helper bones & oblique Thumb1..3 CMC roll), quadruped (4-beat lateral walk), and bird (3-segment folding wings)"},
              {"weights --heat / weights --op", "cotangent-Laplacian bone-heat solver with BVH line-of-sight occlusion & parting-seam guard, plus normalize/limit/clean/smooth/mirror/proximity/gradient skin-weight edits"},
              {"constraints", "8 declarative constraint families (copy_rotation, copy_location, limit_rotation, damped_track, stretch_to, DLS ik, spline_ik, child_of, transform_remap) exported to GLB & Unity CharacterPackage"},
              {"corrective-shapes", "Pose-Space Deformation (PSD) Dual-Quaternion + Delta-Mush joint blendshapes and pose-angle-driven morph weight tracks"},
              {"skeleton", "armature edits: roll (+Y along bone, consistent hinge axis), subdivide (splitting bones + partitioning weights), symmetrize, align, rename_sides"},
              {"curves / clip-filter", "cubic Hermite/Bezier f-curve fitting + hold/scale_time edits, Euler/hemisphere flip & spike fix, and zero-phase Butterworth SO(3) low-pass by joint group"},
              {"layers / mirror-clip / pose-library", "upper-body NLA layering over walks (< 10 mm foot slip, dorsal shell locked), world-space X=0 clip reflection passing motion-check, and named pose catalog"},
              {"xpbd / hair / bake-sim", "Welsh-Powell graph-colored XPBD cloth on hanging panels only (0 body penetrations + MP4 walk video), Cosserat hair rod cards, and bone/VAT simulation baker"},
              {"scatter / sdf", "Poisson-disk surface/volume instancing (EXT_mesh_gpu_instancing with slope & proximity falloff) and C^2 smooth SDF booleans/fillet/offset/smooth via Dual Surface Nets"},
              {"export-mesh / import-svg / import-mesh", "clean-room Binary FBX 7500 (BindPose + Skin + AnimationStacks verified via ufbx for Unity & Unreal) and Pixar USDA export, Illustrator SVG Bezier/mask/stroke extrude profile importer, plus OBJ/PLY/STL import"},
              {"render --path-trace", "Apple Silicon Metal ray-traced multi-bounce path tracer with unbiased two-buffer noise convergence, Albedo+Normal AOV denoising, and 16/32-bit OpenEXR (.exr) output"},
              {"stand-in", "a rigid, low-detail copy of the rigged model on the same skeleton, for blocking motion fast"},
              {"rig-ready", "the checklist before any rigging: real size, no transform left on a part, on the floor, centred, facing front, every part named once; --fix puts right what needs no judgement"},
              {"layer-motion / retarget / motion_match", "real motion from the clip library"},
              {"facial_morphs / grip / secondary_motion", "expressions, a hand closing on a prop, extra swinging chains, when the character needs them"},
              {"select / mesh-ops / mesh-clean / mesh-analyze", "polygonal radial-edge editing: named selection regions, extrude/inset/loop_cut/bridge/fill_hole/dissolve/tris_to_quads/knife/bisect/symmetrize, weld/repair, and BVH wall-thickness & self-intersection audit"},
              {"remesh / subdivide / bevel", "clean Surface-Nets voxel remesh, joint-aligned 4-RoSy quad retopology, Catmull-Clark & Loop smooth subdivision with creases/multires, and superellipse per-edge bevel"},
              {"solidify / shrinkwrap / weld / smooth / corrective-smooth / deform / skin-mesh", "dihedral-miter shell thickness, BVH shrinkwrap, Taubin volume-preserving smooth, Direct Delta Mush joint-pinch relief, FFD/surface/MVC/Laplacian cages, and all-quad skeleton-graph / loft skinning"}}},
            {"instructions_to_self", J::array({"Write here, before building, the order you will work in and what each step must achieve for THIS character. One line per step.",
                                               "Name the things most likely to go wrong for this character (limbs pinned to the body, props fused in, cloth that should hang) and how you will check each.",
                                               "A drawing with the arms held out from the body rigs far better than one with arms down. If you can get or make an arms-out sheet, use it; if not, trace a parting line down every arm in kept_clear, from the armpit to the fingertips."})},
            {"pose", "arms_down or arms_out: how the character stands in the drawings"},
            {"shape_guidance", J::array({
                "When a limb, shoulder covering, or shell hides a different part in profile, trace independent front and side cross-sections under body_sections. Record which depth intervals are inferred. Check the bare hull from oblique angles.",
                "For a shallow carried item, trace its fore/aft envelope in a perpendicular view with mount_profile bands, or author inclined multi-station weapons/staves and retainers under carried_assemblies. Verify grip, guard and sheath visibility from rear, side and oblique views with visibility_checks (part-visibility) and check that every retainer mount touches.",
                "Build physical depth overlaps in order: scute_relief, layered_straps + buckles, pouch_flaps, conforming_folds, limb_wraps, hood_openings, carrier_faces, and plate_facets (with foreground occluder guards so cloth folds and plate rims never bulge through belts or pouches). Verify crossing depth order with overlap_checks (overlap-check).",
                "Diagnose colour and shadow under matched lights: calibrate dielectric specular and roughness via surface_calibration and material_depth, check non-metal parts for false metallic stipple, and reverse --key left vs right (light-check / review-picture --direct-pbr --key) to confirm rims and folds have real physical depth.",
                "Compare unlit base colour against uniform neutral-gray renders (seam-check) to separate baked projection seams on an unseen side from joint-sealing closure defects and intentional dark markings. When one profile is unseen, transfer bounded donor skin via projection_seam_repairs while protecting scars and eye masks; let joint_closure_repairs derive upper-arm skin volume restoration and equipment-plane pins from tracked forge_joint_closures, and check posed cloth clipping frequency and depth.",
                "Decide which side of a garment a camera sees and name its support under placement. Use hugs, offset_mm and thickness_mm for cloth that follows a body surface. Validate the boundary in a raising-arm pose."
            })},
            {"kept_clear", J::array()},
            {"one_side_only", J::array()},
            {"unseen", J::array()}};
        {
            std::ofstream file(dir / "plan.json");
            file << plan.dump(1) << "\n";
        }
        J outSummary = {{"ok", true}, {"out", dir.string()}, {"views", "views.json"}, {"look", pictures}, {"plan_to_fill", "plan.json"}, {"found_on_sheet", views["found"]},
                        {"next", "Look at every picture, fill in plan.json (or use propose-plan + compile-plan), then run: character-from-sheet SHEET.png --roles ... --plan plan.json --out DIR"}};
        if (alsoPropose) {
            const J propSummary = proposeCharacterPlan(sheetCopy.string(), sheet, dir.string());
            outSummary["proposal"] = "proposal.json";
            outSummary["labels_template"] = "labels-template.json";
            outSummary["parting_pose"] = propSummary.contains("parting") ? propSummary["parting"].value("pose", std::string()) : std::string();
        }
        std::cout << outSummary.dump(2) << std::endl;
        return 0;
    }
    if (command == "character-from-sheet" || command == "model-from-sheet") {
        // The standard first pass, start to finish, for any character drawn as a turnaround sheet.
        const std::string usage = "Usage: character-from-sheet SHEET.png --roles front,profile,rear,three-quarter --out DIR [--height M] [--splits X,X,X] "
                                  "[--plan PLAN.json | --auto-plan] [--skip-closeup-gate] [--kind character|object] [--props PROPS.json] [--triangles N] [--voxel-mm N] [--paint-size PX] [--no-levels] [--sculpt-levels N] [--sheet-normals DIR]";
        if (argc < 3) throw std::invalid_argument(usage);
        SheetViewsOptions sheet;
        HullOptions hull;
        GameWeightOptions weight;
        std::string out, propsPath, planPath;
        bool autoPlan = false;
        bool skipCloseUpGate = false;
        std::string sheetNormalsDir;
        int sculptLevels = 3;
        bool useLevels = true; // ZBrush way: clean quad base + subdivision levels, sculpted at the top level
        bool isCharacter = true; // an object (a prop, a building) keeps its square corners and gets no skeleton
        PaintOptions paint;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--auto-plan") {
                autoPlan = true;
                continue;
            }
            if (flag == "--skip-closeup-gate") {
                skipCloseUpGate = true;
                continue;
            }
            if (flag == "--sculpt-levels" && i + 1 < argc) { // subdivision levels above the clean base (default 3)
                sculptLevels = std::max(1, std::min(5, std::stoi(argv[++i])));
                continue;
            }
            if (flag == "--sheet-normals" && i + 1 < argc) { // DIR from tools/sheet_normals/make_sheet_normals.sh
                sheetNormalsDir = argv[++i];
                continue;
            }
            if (flag == "--no-levels") { // sculpt on the hull directly, as before 30 Nov 2026
                useLevels = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--roles") sheet.roles = list(value);
            else if (flag == "--out") out = value;
            else if (flag == "--height") sheet.heightM = std::stod(value);
            else if (flag == "--splits")
                for (const std::string& item : list(value)) sheet.splits.push_back(std::stoi(item));
            else if (flag == "--triangles") weight.triangles = size_t(std::stoull(value));
            else if (flag == "--paint-size") paint.size = std::stoi(value);
            else if (flag == "--props") propsPath = value;
            else if (flag == "--plan") planPath = value;
            else if (flag == "--kind") {
                if (value != "character" && value != "object") throw std::invalid_argument("--kind is character or object");
                isCharacter = value == "character";
            }
            else if (flag == "--voxel-mm") hull.voxelMm = std::stod(value);
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (out.empty()) throw std::invalid_argument(usage);
        namespace fs = std::filesystem;
        const fs::path dir = fs::absolute(out);
        fs::create_directories(dir);
        const fs::path sheetCopy = dir / ("reference" + fs::path(argv[2]).extension().string());
        if (!fs::exists(sheetCopy) || !fs::equivalent(sheetCopy, argv[2])) fs::copy_file(argv[2], sheetCopy, fs::copy_options::overwrite_existing);
        if (autoPlan && planPath.empty()) {
            const fs::path autoDir = dir / "auto-plan";
            planPath = (autoDir / "plan.json").string();
            (void)autoPlanCharacterFromSheet(sheetCopy.string(), sheet, autoDir.string(), planPath);
        }
        J views = viewsFromSheet(sheetCopy.string(), sheet);
        views["image"] = sheetCopy.filename().string();
        if (!propsPath.empty()) {
            const J props = readJSON(propsPath);
            views["props"] = props.is_array() ? props : props.at("props");
        }
        // The plan: what the agent decided, from looking, is a separate thing and of what kind.
        std::vector<PanelOptions> hanging;
        struct Raised {
            std::string name, view;
            std::vector<std::array<double, 2>> outline;
            double heightMm, shoulderMm;
        };
        std::vector<Raised> raised;
        struct Plate {
            std::string name, view;
            J outline;
        };
        std::vector<Plate> plates;
        std::map<std::string, std::string> madeOf, rigidJoints;
        J planNotes, planDoc = J::object();
        if (!planPath.empty()) {
            const J plan = readJSON(planPath);
            planDoc = plan;
            if (!plan.value("looked_at_every_view", false))
                throw std::invalid_argument("The plan says looked_at_every_view is false. Open every picture under look/, fill in the plan, and set it to true.");
            if (!views.contains("props")) views["props"] = J::array();
            views["plates"] = J::array();
            if (plan.contains("attachment_bands")) {
                views["attachment_bands"] = plan.at("attachment_bands");
                for (const auto& band : plan.at("attachment_bands")) {
                    const std::string name = band.at("name").get<std::string>();
                    if (band.contains("rigid_joint")) rigidJoints[name] = band.at("rigid_joint").get<std::string>();
                    if (band.contains("material")) madeOf[name] = band.at("material").get<std::string>();
                }
            }
            if (plan.contains("layered_straps") && plan.at("layered_straps").is_object()) {
                for (const auto& st : plan["layered_straps"].value("straps", J::array()))
                    if (st.contains("rigid_joint")) rigidJoints[st.at("name").get<std::string>()] = st.at("rigid_joint").get<std::string>();
                for (const auto& bk : plan["layered_straps"].value("buckles", J::array()))
                    if (bk.contains("rigid_joint")) rigidJoints[bk.at("name").get<std::string>()] = bk.at("rigid_joint").get<std::string>();
            }
            if (plan.contains("pouch_flaps")) {
                const J& flList = plan["pouch_flaps"].is_array() ? plan["pouch_flaps"] : plan["pouch_flaps"].value("parts", J::array());
                for (const auto& fl : flList)
                    if (fl.contains("joint")) rigidJoints[fl.at("name").get<std::string>()] = fl.at("joint").get<std::string>();
            }
            if (plan.contains("body_sections")) views["body_sections"] = plan.at("body_sections");
            if (plan.contains("material_regions")) views["material_regions"] = plan.at("material_regions");
            for (const auto& part : plan.value("parts", J::array())) {
                if (part.value("example", false)) continue;
                const std::string kind = part.at("kind").get<std::string>(), name = part.at("name").get<std::string>();
                if (part.contains("material")) madeOf[name] = part["material"].get<std::string>();
                if (kind == "raised") {
                    Raised form{name, part.at("outlines").at(0).at("view").get<std::string>(), {}, part.value("height_mm", 12.0),
                                part.value("shoulder_mm", RaiseOptions{}.shoulderMm)};
                    for (const auto& point : part["outlines"][0].at("outline")) form.outline.push_back({point.at(0).get<double>(), point.at(1).get<double>()});
                    raised.push_back(std::move(form));
                    continue;
                }
                if (kind == "plate") {
                    plates.push_back({name, part.at("outlines").at(0).at("view").get<std::string>(), part["outlines"][0].at("outline")});
                    J plate{{"name", name}, {"view", part["outlines"][0]["view"]}, {"outline", part["outlines"][0]["outline"]}};
                    if (part.contains("dome_mm")) plate["dome_mm"] = part["dome_mm"];
                    views["plates"].push_back(plate);
                } else if (kind == "prop") {
                    if (part.contains("rigid_joint")) rigidJoints[name] = part.at("rigid_joint").get<std::string>();
                    for (const auto& traced : part.at("outlines")) {
                        J prop = {{"name", name}, {"view", traced.at("view")}, {"outline", traced.at("outline")}};
                        if (part.contains("mount_profile")) prop["mount_profile"] = part.at("mount_profile");
                        if (part.contains("depth_mm")) prop["depth_mm"] = part.at("depth_mm");
                        views["props"].push_back(std::move(prop));
                    }
                } else if (kind == "hanging_cloth") {
                    PanelOptions cloth;
                    cloth.name = name;
                    cloth.view = part.at("outlines").at(0).at("view").get<std::string>();
                    cloth.hangs = !part.value("hugs", false);
                    cloth.offsetMm = part.value("offset_mm", cloth.offsetMm);
                    cloth.thicknessMm = part.value("thickness_mm", cloth.thicknessMm);
                    if (part.contains("placement")) views["panel_placements"][name] = part.at("placement");
                    for (const auto& point : part["outlines"][0].at("outline")) cloth.outline.push_back({point.at(0).get<double>(), point.at(1).get<double>()});
                    hanging.push_back(std::move(cloth));
                } else if (kind != "resting_cloth")
                    throw std::invalid_argument("Plan part " + name + " has unknown kind " + kind + ": use prop, plate, raised, hanging_cloth or resting_cloth");
            }
            // A kept_clear entry with a traced line parts the body along it.
            for (const auto& clear : plan.value("kept_clear", J::array()))
                if (clear.is_object() && clear.contains("line")) {
                    if (!views.contains("clear_lines")) views["clear_lines"] = J::array();
                    views["clear_lines"].push_back({{"view", clear.at("view")}, {"line", clear["line"]}, {"width_mm", clear.value("width_mm", 14.0)}});
                }
            planNotes = {{"kept_clear", plan.value("kept_clear", J::array())}, {"one_side_only", plan.value("one_side_only", J::array())}, {"unseen", plan.value("unseen", J::array())}};
        }
        {
            std::ofstream file(dir / "views.json");
            file << views.dump(1) << "\n";
        }
        auto save = [&](const char* name, const J& report) {
            std::ofstream file(dir / name);
            file << report.dump(2) << "\n";
        };
        const std::string base = dir.string();
        J steps = J::array();
        hull.roundLimbs = isCharacter;
        if (!isCharacter) hull.name = "object";
        const J carved = buildHullFromReference(views, base, (dir / "1-hull.glb").string(), hull);
        save("1-hull.json", carved);
        J stage1ClayPictures = J::array();
        if (isCharacter) {
            const ReviewScene hullScene = loadReviewScene((dir / "1-hull.glb").string(), false);
            for (const auto& [file, yaw, pitch] : std::vector<std::tuple<const char*, double, double>>{
                     {"1-hull-clay-oblique-left.png", -38.0, 16.0},
                     {"1-hull-clay-oblique-right.png", 38.0, 16.0},
                     {"1-hull-clay-profile.png", 90.0, 8.0}}) {
                ReviewPictureOptions cOpt;
                cOpt.width = 576;
                cOpt.height = 870;
                cOpt.yawDeg = yaw;
                cOpt.pitchDeg = pitch;
                cOpt.clay = true;
                cOpt.directPBR = false;
                cOpt.normalMaps = false;
                writeReviewPNG((dir / file).string(), cOpt.width, cOpt.height, 3, renderReviewPicture(hullScene, cOpt));
                stage1ClayPictures.push_back(file);
            }
        }
        steps.push_back({{"step", "1-hull.glb"}, {"what", "carved from every outline, rounded, coloured at its points"}, {"outline", carved["outline"]}, {"triangles", carved["triangles"]}, {"clay_previews", stage1ClayPictures}});
        EmbossOptions emboss;
        emboss.detailMm = std::max(emboss.detailMm, hull.voxelMm * 1.5); // the carve is already fine enough to take the detail
        // ZBrush way (default): the main part becomes a clean quad base with subdivision levels; its top level, finer
        // than the emboss detail, takes the hull's shape and colour, and emboss/raise sculpt that level.
        // hanging cloth is cut later; the body must not take the cloth's form from the drawing where it hangs
        J hangingOutlines = J::array();
        for (const auto& part : planDoc.value("parts", J::array()))
            if (part.value("kind", std::string()) == "hanging_cloth")
                for (const auto& ol : part.value("outlines", J::array()))
                    if (ol.contains("view") && ol.contains("outline")) hangingOutlines.push_back({{"view", ol["view"]}, {"outline", ol["outline"]}});
        std::string sculptFrom = (dir / "1-hull.glb").string();
        bool levelsBuilt = false;
        if (useLevels) {
            if (auto hook = getSculptLevelsHook()) {
                const J lv = hook("build", sculptFrom, (dir / "1b-levels.glb").string(), hull.name,
                                  {{"top_edge_mm", std::min(3.0, emboss.detailMm * 0.5) * std::pow(0.5, sculptLevels - 3)}, {"levels", sculptLevels},
                                   {"normals_dir", sheetNormalsDir}, {"views", views}, {"ignore_outlines", hangingOutlines}});
                save("1b-levels.json", lv);
                if (lv.value("ok", false)) {
                    sculptFrom = (dir / "1b-levels.glb").string();
                    levelsBuilt = true;
                    steps.push_back({{"step", "1b-levels.glb"}, {"what", "clean quad base with " + std::to_string(sculptLevels) + " subdivision levels; the top level carries the hull"},
                                     {"base_quads", lv["base"].value("quads", 0)}, {"levels", lv["levels"]["per_level"]}});
                }
            }
        }
        const J embossed = embossFromReference(sculptFrom, views, base, (dir / "2-embossed.glb").string(), emboss);
        save("2-emboss.json", embossed);
        const J full = reviewReferenceAgreement((dir / "2-embossed.glb").string(), views, base, (dir / "agreement-full").string());
        steps.push_back({{"step", "2-embossed.glb"}, {"what", "drawn seams, straps and folds pushed into the surface"}, {"sculpted_score", full["overall"]["sculpted_score"]}});
        std::string detailed = (dir / "2-embossed.glb").string();
        // Forms that stand proud (pouches, plates, belts): pushed out as solid shapes, in the order the plan lists them.
        if (!raised.empty()) {
            std::string from = detailed;
            for (size_t r = 0; r < raised.size(); ++r) {
                RaiseOptions raise;
                raise.view = raised[r].view, raise.outline = raised[r].outline, raise.heightMm = raised[r].heightMm;
                raise.shoulderMm = raised[r].shoulderMm;
                raise.detailMm = emboss.detailMm;
                raise.meshes = {hull.name};
                const std::string next = (dir / (r + 1 == raised.size() ? "2-raised.glb" : "2-raised-working-" + std::to_string(r % 2) + ".glb")).string();
                raiseFromReference(from, views, base, next, raise);
                from = next;
            }
            for (int k = 0; k < 2; ++k) fs::remove(dir / ("2-raised-working-" + std::to_string(k) + ".glb"));
            detailed = from;
            const J graded = reviewReferenceAgreement(detailed, views, base, (dir / "agreement-raised").string());
            J relief = J::array();
            for (const auto& view : graded["views"]) relief.push_back(view.value("surface_relief_mm", 0.0));
            steps.push_back({{"step", "2-raised.glb"}, {"what", std::to_string(raised.size()) + " forms pushed out as solid shapes"}, {"sculpted_score", graded["overall"]["sculpted_score"]},
                             {"surface_relief_mm_by_view", relief}});
        }
        if (levelsBuilt) { // keep the sculpt in the levels too: broad forms on low levels, detail on high ones
            if (auto hook = getSculptLevelsHook()) {
                const J stored = hook("store", (dir / "1b-levels.glb").string(), (dir / "2-levels.glb").string(), hull.name, {{"detailed", detailed}});
                save("2-levels.json", stored);
                if (stored.value("ok", false))
                    steps.push_back({{"step", "2-levels.glb"}, {"what", "the sculpt stored in the subdivision levels (levels --go K to work at any level; bake-levels for maps)"}});
            }
        }
        for (size_t c = 0; c < hanging.size(); ++c) {
            const PanelOptions& panel = hanging[c];
            const std::string next = (dir / ("2-cloth-" + std::to_string(c + 1) + ".glb")).string();
            const J cut = buildPanelFromReference(detailed, views, base, next, panel);
            steps.push_back({{"step", fs::path(next).filename().string()}, {"what", "hanging cloth cut from the drawing: " + hanging[c].name}, {"holes_kept", cut["holes_kept"]}});
            detailed = next;
        }
        const J lighter = makeGameWeight(detailed, (dir / "3-game-weight.glb").string(), weight);
        save("3-game-weight.json", lighter);
        steps.push_back({{"step", "3-game-weight.glb"}, {"what", "reduced for a game"}, {"triangles", lighter["triangles"]["after"]}});
        std::string gameWeightForPaint = (dir / "3-game-weight.glb").string();
        if (!hanging.empty()) {
            const std::string fittedCloth = (dir / "3b-cloth-fitted.glb").string();
            const J fitRep = fitAndCleanClothPanels(gameWeightForPaint, fittedCloth);
            save("3b-cloth-fitted.json", fitRep);
            gameWeightForPaint = fittedCloth;
            steps.push_back({{"step", "3b-cloth-fitted.glb"}, {"what", "remove zero-volume decimation hem pairs and fit cloth rest standoff"}});
        }
        paint.detailFrom = detailed; // the full-detail model is baked into a normal map on the lighter one
        paint.material = madeOf;
        const J painted = paintFromReference(gameWeightForPaint, views, base, (dir / "4-painted.glb").string(), paint);
        save("4-paint.json", painted);
        steps.push_back({{"step", "4-painted.glb"}, {"what", "colour, roughness and metal maps painted from the drawings; normal map baked from the full-detail model"}, {"parts", painted["parts"]}});
        std::string surfaceForRig = (dir / "4-painted.glb").string();
        J surface = checkSurface(surfaceForRig);
        save("4-surface-before-fill.json", surface);
        if (surface.at("likely_holes").get<int>() == 0 && surface.at("largest_share_of_a_part_without_paint").get<double>() > 0.0) {
            const auto filled = (dir / "4-filled.glb").string();
            save("4-paint-gaps.json", paintGaps(surfaceForRig, filled));
            surfaceForRig = filled;
            surface = checkSurface(surfaceForRig);
            if (surface.at("likely_holes").get<int>() == 0 && surface.at("largest_share_of_a_part_without_paint").get<double>() > 0.0) {
                const auto filled2 = (dir / "4-filled-pass2.glb").string();
                paintGaps(surfaceForRig, filled2);
                forge::renameReplacing(filled2, filled);
                surface = checkSurface(surfaceForRig);
            }
            steps.push_back({{"step", "4-filled.glb"}, {"what", "fill missing paint on the surface and recheck before rigging"}});
        }
        save("4-surface-check.json", surface);
        if (!surface.at("ok").get<bool>() || surface.at("largest_share_of_a_part_without_paint").get<double>() > 0) {
            throw std::runtime_error("First-pass surface check failed. Inspect 4-surface-check.json before rigging.");
        }
        if (!views.value("material_regions", J::array()).empty()) {
            const auto materialModel = (dir / "4-materials.glb").string();
            const J assigned = applyReferenceMaterialRegions(surfaceForRig, views, base, materialModel);
            save("4-material-regions.json", assigned);
            surfaceForRig = materialModel;
            surface = checkSurface(surfaceForRig);
            save("4-material-surface-check.json", surface);
            if (!surface.at("ok").get<bool>() || surface.at("largest_share_of_a_part_without_paint").get<double>() > 0)
                throw std::runtime_error("Material region output failed the surface check.");
            steps.push_back({{"step", "4-materials.glb"}, {"what", "apply reviewed material properties to the visible surface"}});
        }
        // Optional pre-rig structural & surface calibration stages authored in plan.json:
        if (planDoc.contains("scute_relief") && !planDoc["scute_relief"].empty()) {
            const auto next = (dir / "4b-scutes.glb").string();
            save("4b-scutes.json", applyScuteRelief(surfaceForRig, views, base, planDoc["scute_relief"], next));
            surfaceForRig = next;
            steps.push_back({{"step", "4b-scutes.glb"}, {"what", "subdivide and sculpt plate/scute channels and crowns"}});
        }
        if (planDoc.contains("layered_straps") && !planDoc["layered_straps"].empty()) {
            const auto next = (dir / "4c-straps.glb").string();
            save("4c-straps.json", applyLayeredStraps(surfaceForRig, views, base, planDoc["layered_straps"], next));
            surfaceForRig = next;
            steps.push_back({{"step", "4c-straps.glb"}, {"what", "build closed layered leather straps and open-centered hardware buckles"}});
        }
        if (planDoc.contains("surface_calibration") && !planDoc["surface_calibration"].empty()) {
            const auto next = (dir / "4d-calibrated.glb").string();
            save("4d-calibrated.json", applySurfaceCalibration(surfaceForRig, views, base, planDoc["surface_calibration"], next));
            surfaceForRig = next;
            steps.push_back({{"step", "4d-calibrated.glb"}, {"what", "calibrate regional PBR roughness, zero false metal, and set dielectric specular"}});
        }
        if (planDoc.contains("pouch_flaps") && !planDoc["pouch_flaps"].empty()) {
            const auto next = (dir / "4e-flaps.glb").string();
            save("4e-flaps.json", applyPouchFlaps(surfaceForRig, views, base, planDoc["pouch_flaps"], next));
            surfaceForRig = next;
            steps.push_back({{"step", "4e-flaps.glb"}, {"what", "build closed 2-sided rolled leather pouch closures"}});
        }
        if (planDoc.contains("post_flap_calibration") && !planDoc["post_flap_calibration"].empty()) {
            const auto next = (dir / "4f-tone.glb").string();
            save("4f-tone.json", applySurfaceCalibration(surfaceForRig, views, base, planDoc["post_flap_calibration"], next));
            surfaceForRig = next;
            steps.push_back({{"step", "4f-tone.glb"}, {"what", "calibrate exposed torso pigment and independent strap reflectance"}});
        }
        if (surfaceForRig != (dir / "4-painted.glb").string() && surfaceForRig != (dir / "4-filled.glb").string() &&
            surfaceForRig != (dir / "4-materials.glb").string()) {
            surface = checkSurface(surfaceForRig);
            if (surface.at("likely_holes").get<int>() == 0 && surface.at("largest_share_of_a_part_without_paint").get<double>() > 0.0) {
                const auto preRigFilled = (dir / "4g-prerig-filled.glb").string();
                paintGaps(surfaceForRig, preRigFilled);
                surfaceForRig = preRigFilled;
                surface = checkSurface(surfaceForRig);
            }
            save("4-prerig-surface-check.json", surface);
            if (!surface.at("ok").get<bool>() || surface.at("largest_share_of_a_part_without_paint").get<double>() > 0)
                throw std::runtime_error("Pre-rig finishing stages failed the surface check. Inspect 4-prerig-surface-check.json.");
        }
        J rigged = {{"joint_count", 0}, {"open_edges_added", 0}};
        if (isCharacter) {
            LayerRigOptions rig;
            rig.rigidJoint = rigidJoints;
            rig.picturesDirectory = (dir / "rig-pictures").string();
            for (const PanelOptions& cloth : hanging) rig.cloth.push_back(cloth.name);
            for (const auto& clear : views.value("clear_lines", J::array()))
                for (const ReviewView& view : loadReviewViews(views, base, false)) {
                    if (view.camera.name != clear.at("view").get<std::string>()) continue;
                    LayerRigOptions::Parting parting{view.camera, {}};
                    for (const auto& point : clear.at("line")) parting.line.push_back({point.at(0).get<double>() - view.cropX, point.at(1).get<double>() - view.cropY});
                    rig.partings.push_back(std::move(parting));
                }
            if (!plates.empty()) {
                const std::vector<ReviewView> loaded = loadReviewViews(views, base, false);
                for (const Plate& plate : plates)
                    for (const ReviewView& view : loaded) {
                        if (view.camera.name != plate.view) continue;
                        LayerRigOptions::HardRegion region{plate.name, view.camera, {}};
                        for (const auto& point : plate.outline) region.outline.push_back({point.at(0).get<double>() - view.cropX, point.at(1).get<double>() - view.cropY});
                        rig.hardRegions.push_back(std::move(region));
                    }
            }
            rigged = rigLayeredModel(surfaceForRig, (dir / "5-rigged.glb").string(), rig);
            save("5-layer-rig.json", rigged);
            steps.push_back({{"step", "5-rigged.glb"}, {"what", "skeleton and two trial motions"}, {"joints", rigged["joint_count"]}, {"open_edges_added", rigged["open_edges_added"]}});
        }
        std::string deliveredModel = isCharacter ? (dir / "5-rigged.glb").string() : surfaceForRig;
        bool ranPostRig = false;
        auto stepPostRig = [&](const char* key, const char* file, const char* desc, auto&& fn) {
            if (!planDoc.contains(key) || planDoc[key].empty()) return;
            const std::string next = (dir / file).string();
            const std::string reportName = fs::path(file).stem().string() + ".json";
            save(reportName.c_str(), fn(deliveredModel, views, base, planDoc[key], next));
            deliveredModel = next;
            ranPostRig = true;
            steps.push_back({{"step", file}, {"what", desc}});
        };
        stepPostRig("hood_openings", "6a-hood.glb", "sculpt hood/rim welt and local underside recess", applyHoodOpenings);
        stepPostRig("limb_wraps", "6b-wraps.glb", "sculpt circumferential limb wrap gathers", applyLimbWraps);
        stepPostRig("conforming_folds", "6c-folds.glb", "sculpt multi-view conforming cloth/scarf folds", applyConformingFolds);
        stepPostRig("carried_assemblies", "6d-carry.glb", "fit inclined multi-view carried gear and retainer loops", applyCarriedAssemblies);
        stepPostRig("material_depth", "6e-material-depth.glb", "apply palette material separation and shadow/highlight finish", applyMaterialDepth);
        stepPostRig("carrier_faces", "6f-carrier-face.glb", "build overlapping horizontal carrier belt face and seat crossing strap", applyCarrierFaces);
        stepPostRig("plate_facets", "6g-plates.glb", "sculpt crowned plate facets and inter-plate channels behind occluders", applyPlateFacets);
        stepPostRig("post_surface_calibration", "6h-upper-pigment.glb", "calibrate post-relief visible plate pigment", applySurfaceCalibration);

        // Update attachment_bands in views BEFORE joint-closure repair so automatic equipment-plane pinning sees every retainer/carrier!
        if (planDoc.contains("carried_assemblies") && planDoc["carried_assemblies"].contains("bands")) {
            if (!views.contains("attachment_bands")) views["attachment_bands"] = J::array();
            for (const auto& nb : planDoc["carried_assemblies"]["bands"]) {
                const std::string bname = nb.at("name").get<std::string>();
                bool updated = false;
                for (auto& eb : views["attachment_bands"]) {
                    if (eb.value("name", std::string()) == bname) {
                        for (auto it = nb.begin(); it != nb.end(); ++it) eb[it.key()] = it.value();
                        updated = true;
                    }
                }
                if (!updated) {
                    J entry = nb;
                    entry["kind"] = "retainer";
                    entry["support"] = planDoc["carried_assemblies"].value("body", std::string("body"));
                    if (!entry.contains("carries")) {
                        J carries = J::array();
                        if (planDoc["carried_assemblies"].contains("scabbard")) carries.push_back(planDoc["carried_assemblies"]["scabbard"]);
                        if (planDoc["carried_assemblies"].contains("staff")) carries.push_back(planDoc["carried_assemblies"]["staff"]);
                        for (const auto& it : planDoc["carried_assemblies"].value("items", J::array())) carries.push_back(it.at("name"));
                        entry["carries"] = carries;
                    }
                    views["attachment_bands"].push_back(std::move(entry));
                }
            }
            std::ofstream vf(dir / "views.json");
            vf << views.dump(1) << "\n";
        }

        // Normal first-run unseen-side projection-seam repair & geometry-derived joint-closure repair:
        std::string preClosureModel = deliveredModel;
        if (isCharacter) {
            {
                const std::string next = (dir / "6i-cheek.glb").string();
                const J seamRep = applyProjectionSeamRepair(deliveredModel, views, base, planDoc.value("projection_seam_repairs", J::object()), next);
                save("6i-cheek.json", seamRep);
                if (!seamRep.contains("skipped")) {
                    deliveredModel = next;
                    ranPostRig = true;
                    steps.push_back({{"step", "6i-cheek.glb"}, {"what", "repair unseen-side projection seam from observed skin while protecting intentional markings"}});
                } else {
                    fs::remove(next);
                }
            }
            preClosureModel = deliveredModel;
            {
                const std::string next = (dir / "6j-closures.glb").string();
                const J closRep = applyJointClosureRepair(deliveredModel, views, base, planDoc.value("joint_closure_repairs", J::object()), next);
                save("6j-closures.json", closRep);
                if (!closRep.contains("skipped") &&
                    (closRep.value("moved_vertex_records", size_t(0)) > 0 || closRep.value("separate_shading_corners", size_t(0)) > 0)) {
                    deliveredModel = next;
                    ranPostRig = true;
                    steps.push_back({{"step", "6j-closures.glb"}, {"what", "restore underarm skin clearance over joint closures and repair opposing closure shading frames"}});
                } else {
                    fs::remove(next);
                }
            }
            if (!hanging.empty() || planDoc.contains("cloth_pinhole_masks")) {
                const std::string next = (dir / "6k-pinholes.glb").string();
                const J pinRep = applyClothPinholeMasks(deliveredModel, views, base, planDoc.value("cloth_pinhole_masks", J::object()), next);
                save("6k-pinholes.json", pinRep);
                if (pinRep.value("cutout_pixels_total", size_t(0)) > 0) {
                    deliveredModel = next;
                    ranPostRig = true;
                    steps.push_back({{"step", "6k-pinholes.glb"}, {"what", "apply enclosed worn-rim MASK alpha pinholes on detached cloth panels"}});
                } else {
                    fs::remove(next);
                }
            }
            if (!hanging.empty()) {
                const std::string next = (dir / "6l-cloth-posed.glb").string();
                const J poseOpt = optimizePosedClothBindings(deliveredModel, next, planDoc.value("cloth_pose_optimization", J::object()));
                save("6l-cloth-posed.json", poseOpt);
                deliveredModel = next;
                ranPostRig = true;
                steps.push_back({{"step", "6l-cloth-posed.glb"}, {"what", "sweep all authored rig key times and optimize cloth support weights under hard stretch guard"}});
            }
        }

        if (ranPostRig || (isCharacter && !skipCloseUpGate)) {
            const std::string finalOut = (dir / "6-finished.glb").string();
            if (deliveredModel != finalOut) {
                fs::copy_file(deliveredModel, finalOut, fs::copy_options::overwrite_existing);
                deliveredModel = finalOut;
            }
        }

        // Reopen-and-inspect close-up delivery gate: slices round handles at 11 heights, sweeps studio key lights
        // in neutral gray & PBR across handles, flaps, hood, and wraps, repairs failed parts, re-exports, and re-verifies!
        J closeUpGate = {{"ok", true}, {"delivery_stage", "finished"}, {"repair_passes_run", 0}, {"initial_failed_count", 0}, {"final_failed_count", 0}};
        if (isCharacter && !skipCloseUpGate && !planPath.empty()) {
            closeUpGate = enforceCloseUpDeliveryGate(deliveredModel, views, base, planDoc, deliveredModel, (dir / "closeup-gate").string(), 2);
            save("closeup-delivery-gate.json", closeUpGate);
            steps.push_back({{"step", "6-finished.glb"},
                             {"what", "reopened close-up inspection and targeted part rebuild gate (" + closeUpGate.value("delivery_stage", std::string("draft")) + ")"},
                             {"repair_passes_run", closeUpGate["repair_passes_run"]}});
        } else if (ranPostRig) {
            steps.push_back({{"step", "6-finished.glb"}, {"what", "delivered finished model with verified overlaps, carried gear, calibrated materials, and repaired seams/closures"}});
        }
        if (fs::exists(dir / "6-finished.glb") && deliveredModel == (dir / "6-finished.glb").string()) {
            const J rew = rewindGlbConsistently(deliveredModel, deliveredModel); // one outward winding on every mesh
            save("6-winding.json", rew);
        }

        const J finalSurface = (isCharacter || ranPostRig) ? checkSurface(deliveredModel) : surface;
        save("final-surface-check.json", finalSurface);
        if (!finalSurface.at("ok").get<bool>() || finalSurface.at("largest_share_of_a_part_without_paint").get<double>() > 0)
            throw std::runtime_error("Delivered model failed its surface check. Inspect final-surface-check.json.");

        // Automatic visibility, mount contact, overlap-order, matched/reversed key-light, pose stretch, hull shelf, and 3-pass seam/closure/cloth diagnostics:
        const J visAudit = auditPartVisibility(deliveredModel, views, base, planDoc.value("visibility_checks", J::object()), (dir / "visibility").string());
        save("visibility-check.json", visAudit);
        J overlapAudit = J::object();
        if (planDoc.contains("overlap_checks") && !planDoc["overlap_checks"].empty()) {
            overlapAudit = auditLayerOverlaps(deliveredModel, views, base, planDoc["overlap_checks"]);
            save("overlap-check.json", overlapAudit);
        }
        const J lightAudit = diagnoseMaterialAndReliefLight(deliveredModel, views, base, (dir / "light-check").string(), planDoc.value("light_checks", J::object()));
        save("light-check.json", lightAudit);
        const J seamClosureAudit = diagnoseSeamsClosuresAndCloth(deliveredModel, views, base, (dir / "seam-check").string(), planDoc,
                                                                 preClosureModel != deliveredModel ? preClosureModel : std::string());
        save("seam-and-closure-check.json", seamClosureAudit);

        const J stage1Shelf = carved.value("shelf_diagnostic", J::object());
        const J deliveredShelf = isCharacter ? computeTorsoShelfDiagnostic(deliveredModel, hull.name) : J::object();
        save("delivered-shelf-check.json", deliveredShelf);

        J poseAudit = {{"ok", true}, {"rig_data_valid", true}, {"total_distinct_key_times", 0}};
        if (isCharacter) {
            poseAudit = evaluateRigPoseAndStretch(deliveredModel);
            save("pose-stretch-check.json", poseAudit);
        }

        const J finalAgreement = reviewReferenceAgreement(deliveredModel, views, base, (dir / "agreement-final").string());
        save("agreement-final.json", agreementSummary(finalAgreement));

        CritiqueOptions critique;
        critique.tiles = 12;
        J noted = critiqueAgainstReference(ranPostRig ? deliveredModel : detailed, views, base, (dir / "critique" / "round-1").string(), critique);
        J worst = J::array();
        for (const auto& tile : noted["worst_tiles"]) worst.push_back({{"tile", tile["tile"]}, {"picture", "critique/round-1/" + tile["picture"].get<std::string>()}, {"not_real_shape", tile["not_real_shape"]}});

        const double stage1ShelfCm2 = stage1Shelf.value("eight_largest_shelf_bands_area_cm2", 0.0);
        const double deliveredShelfCm2 = deliveredShelf.value("eight_largest_shelf_bands_area_cm2", 0.0);
        const bool shelfOk = planPath.empty() || !isCharacter || (deliveredShelfCm2 <= 50.0);
        const bool overlapsOk = overlapAudit.empty() || overlapAudit.value("ok", false);
        const bool closeUpOk = closeUpGate.value("ok", true);
        const bool mandatoryChecksOk = finalSurface.at("ok").get<bool>() &&
                                       (finalSurface.at("largest_share_of_a_part_without_paint").get<double>() == 0.0) &&
                                       poseAudit.value("rig_data_valid", true) &&
                                       visAudit.at("ok").get<bool>() &&
                                       overlapsOk &&
                                       shelfOk &&
                                       closeUpOk;
        const std::string deliveryStage = (mandatoryChecksOk && !planPath.empty()) ? "finished" : "draft";

        J rankedGaps = J::array();
        if (!shelfOk) rankedGaps.push_back({{"category", "torso_shelf"}, {"torso_shelf_area_cm2", deliveredShelfCm2}});
        if (!visAudit.at("ok").get<bool>())
            rankedGaps.push_back({{"category", "visibility_or_mount"}, {"buried_parts", visAudit["buried_parts"]}, {"largest_mount_gap_mm", visAudit["largest_mount_gap_mm"]}});
        if (!overlapsOk) rankedGaps.push_back({{"category", "overlap_order"}, {"report", "overlap-check.json"}});
        if (!closeUpOk) rankedGaps.push_back({{"category", "close_up_inspection"}, {"failed_features", closeUpGate["final_inspection"]["failed_features"]}});
        if (!seamClosureAudit.value("ok", true))
            rankedGaps.push_back({{"category", "seam_and_closure_triage"}, {"projection_seam_px", seamClosureAudit["total_projection_seam_edge_pixels"]}, {"inverted_closure_px", seamClosureAudit["total_exposed_inverted_closure_pixels"]}});

        J answer = {{"schema", "forge.character-from-sheet/1"},
                    {"pipeline_completed", true},
                    {"delivery_stage", deliveryStage},
                    {"ok", mandatoryChecksOk},
                    {"out", dir.string()},
                    {"views", "views.json"},
                    {"found_on_sheet", views["found"]},
                    {"steps", steps},
                    {"stage_one_hull", {{"torso_shelf_area_cm2", stage1ShelfCm2},
                                        {"almost_horizontal_percent", stage1Shelf.value("almost_horizontal_percent", 0.0)},
                                        {"clay_previews", stage1ClayPictures}}},
                    {"delivered_hull_continuity", {{"torso_shelf_area_cm2", deliveredShelfCm2},
                                                   {"almost_horizontal_percent", deliveredShelf.value("almost_horizontal_percent", 0.0)},
                                                   {"ok", shelfOk}}},
                    {"surface", {{"ok", finalSurface["ok"]}, {"likely_holes", finalSurface["likely_holes"]}, {"largest_share_of_a_part_without_paint", finalSurface["largest_share_of_a_part_without_paint"]}}},
                    {"visibility", {{"ok", visAudit["ok"]},
                                    {"missing_parts", visAudit["missing_parts"]},
                                    {"buried_parts", visAudit["buried_parts"]},
                                    {"buried_segments", visAudit["buried_segments"]},
                                    {"required_view_checks_passed", visAudit.value("required_view_checks_passed", 0)},
                                    {"required_view_checks_total", visAudit.value("required_view_checks_total", 0)},
                                    {"mount_samples", visAudit["mount_samples"]},
                                    {"expected_mount_samples", visAudit.value("expected_mount_samples", 0)},
                                    {"largest_mount_gap_mm", visAudit["largest_mount_gap_mm"]},
                                    {"report", "visibility-check.json"}}},
                    {"close_up_inspection", {{"ok", closeUpOk},
                                             {"delivery_stage", closeUpGate.value("delivery_stage", deliveryStage)},
                                             {"repair_passes_run", closeUpGate.value("repair_passes_run", 0)},
                                             {"initial_failed_count", closeUpGate.value("initial_failed_count", 0)},
                                             {"final_failed_count", closeUpGate.value("final_failed_count", 0)},
                                             {"report", "closeup-delivery-gate.json"}}},
                    {"pose_integrity", {{"rig_data_valid", poseAudit.value("rig_data_valid", true)},
                                        {"total_distinct_key_times", poseAudit.value("total_distinct_key_times", 0)},
                                        {"peak_edge_growth_mm_by_clip", poseAudit.value("peak_edge_growth_mm_by_clip", J::object())},
                                        {"report", "pose-stretch-check.json"}}},
                    {"visual_and_edge_quality", agreementSummary(finalAgreement)},
                    {"lighting_diagnostics", {{"ok", lightAudit["ok"]}, {"false_metallic_warning", lightAudit["false_metallic_warning"]}, {"report", "light-check.json"}}},
                    {"seam_and_closure_diagnostics", {{"ok", seamClosureAudit["ok"]}, {"projection_seams_ok", seamClosureAudit["projection_seams_ok"]}, {"joint_closures_ok", seamClosureAudit["joint_closures_ok"]}, {"total_projection_seam_edge_pixels", seamClosureAudit["total_projection_seam_edge_pixels"]}, {"total_exposed_inverted_closure_pixels", seamClosureAudit["total_exposed_inverted_closure_pixels"]}, {"cloth_clipping", seamClosureAudit["cloth_clipping"]}, {"report", "seam-and-closure-check.json"}}},
                    {"ranked_remaining_gaps", rankedGaps},
                    {"delivered_model", fs::path(deliveredModel).filename().string()},
                    {"look_at_next", worst}};
        if (!overlapAudit.empty()) {
            answer["overlaps"] = {{"ok", overlapAudit["ok"]}, {"report", "overlap-check.json"}};
        }
        if (planPath.empty()) {
            answer["warning"] = "No plan was given, so this is a blind pass: weapons, plates and hanging cloth are fused into the body. Run character-plan first, "
                                "look at the sheet, fill in plan.json and pass it with --plan.";
            answer["what_this_is"] = "One fused, rigged, coloured body that matches the drawn outlines. Nothing swings and hard things bend with the body.";
        } else {
            answer["plan"] = planNotes;
            answer["what_this_is"] = (deliveryStage == "finished")
                                         ? "A finished, close-up-verified rigged character with shaped handles, overlaps, carried gear, and clean motion."
                                         : "A draft rigged character: one or more mandatory or close-up checks still require repair (inspect ranked_remaining_gaps).";
        }
        answer["do_next"] = {
            "Open every picture under look_at_next and write findings.json: what the drawing shows that the shape lacks (see CHARACTER_FROM_SHEET.md).",
            "Author what is missing: reference-panel for cloth that hangs, reference-emboss --region for surface detail, then reference-critique --previous --findings.",
            "Re-run game-weight, reference-paint, surface-check and layer-rig (with --cloth for hanging pieces and --rigid for hard ones) on the improved model.",
            "Add real motion with layer-motion and watch the videos before calling it done.",
            "For fast blocking, make a rigid low-detail copy with stand-in; motion blocked on it plays on the full model."};
        save("first-pass.json", answer);
        std::cout << answer.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-views") {
        const std::string usage = "Usage: reference-views SHEET.png --roles front,profile,rear,three-quarter --out VIEWS.json [--height M] [--splits X,X,X]";
        if (argc < 3) throw std::invalid_argument(usage);
        SheetViewsOptions options;
        std::string out;
        auto list = [](std::string text) {
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream in(text);
            std::vector<std::string> items;
            std::string item;
            while (in >> item) items.push_back(item);
            return items;
        };
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--roles") options.roles = list(value);
            else if (flag == "--out") out = value;
            else if (flag == "--height") options.heightM = std::stod(value);
            else if (flag == "--splits")
                for (const std::string& item : list(value)) options.splits.push_back(std::stoi(item));
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (out.empty()) throw std::invalid_argument(usage);
        J views = viewsFromSheet(argv[2], options);
        // The views file names its sheet relative to itself.
        views["image"] = std::filesystem::relative(std::filesystem::absolute(argv[2]), std::filesystem::absolute(out).parent_path()).string();
        std::ofstream file(out);
        file << views.dump(1) << "\n";
        std::cout << J{{"ok", true}, {"out", out}, {"found", views["found"]}, {"views", views["views"]}}.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-paint") {
        const std::string usage = "Usage: reference-paint MODEL.glb PAINTED.glb --views VIEWS.json [--size PX] [--detail-from FULL.glb] [--material-from GUIDE.glb] [--sharpen 8] [--bump 0] [--bump-radius 4] [--material PART=KIND]... [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        PaintOptions options;
        std::string viewsPath, reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--size") options.size = std::stoi(value);
            else if (flag == "--detail-from") options.detailFrom = value;
            else if (flag == "--material-from") options.materialFrom = value;
            else if (flag == "--sharpen") options.sharpen = std::stod(value);
            else if (flag == "--bump") options.shadingBump = std::stod(value);
            else if (flag == "--bump-radius") options.bumpRadiusPx = std::stod(value);
            else if (flag == "--material") {
                const size_t equals = value.rfind('=');
                if (equals == std::string::npos) throw std::invalid_argument("--material takes PART=metal|wood|leather|cloth|skin|bone");
                options.material[value.substr(0, equals)] = value.substr(equals + 1);
            } else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty()) throw std::invalid_argument(usage);
        const J report = paintFromReference(argv[2], readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-loft") {
        const std::string usage = "Usage: reference-loft SPEC.json MODEL_OUT.glb [--views VIEWS.json] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        LoftOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") options.viewsPath = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = loftFromReference(readJSON(argv[2]), argv[3], options);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "creature-rig") {
        const std::string usage = "Usage: creature-rig MODEL.glb RIGGED.glb [--archetype auto|quadruped|winged|arachnid] "
                                  "[--spec LOFT.json] [--rigid PART]... [--pictures DIR] [--no-trial-motions] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        CreatureRigOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-trial-motions") {
                options.trialClips = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--archetype") options.archetype = value;
            else if (flag == "--spec") options.specPath = value;
            else if (flag == "--rigid") options.rigid.push_back(value);
            else if (flag == "--pictures") options.picturesDirectory = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = rigCreatureModel(argv[2], argv[3], options);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        J brief = report;
        brief.erase("joints");
        std::cout << brief.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-hull") {
        const std::string usage = "Usage: reference-hull MODEL_OUT.glb --views VIEWS.json [--voxel-mm N] [--name PART] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        HullOptions options;
        std::string viewsPath, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--voxel-mm") options.voxelMm = std::stod(value);
            else if (flag == "--name") options.name = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty()) throw std::invalid_argument(usage);
        const J report = buildHullFromReference(readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), argv[2], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-panel") {
        const std::string usage = "Usage: reference-panel MODEL.glb WITH_PANEL.glb --views VIEWS.json --view NAME (--outline \"X,Y X,Y ...\" | --seed X,Y... --within X0,Y0,X1,Y1) "
                                  "[--snap-px N] [--name PART] [--tolerance N] [--offset-mm N] [--thickness-mm N] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        PanelOptions options;
        std::string viewsPath, reportPath;
        bool boxed = false;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--view") options.view = value;
            else if (flag == "--name") options.name = value;
            else if (flag == "--tolerance") options.tolerance = std::stod(value);
            else if (flag == "--offset-mm") options.offsetMm = std::stod(value);
            else if (flag == "--thickness-mm") options.thicknessMm = std::stod(value);
            else if (flag == "--report") reportPath = value;
            else if (flag == "--seed") {
                std::array<double, 2> seed{};
                if (std::sscanf(value.c_str(), "%lf,%lf", &seed[0], &seed[1]) != 2) throw std::invalid_argument("--seed takes X,Y in the sheet's pixels");
                options.seeds.push_back(seed);
            } else if (flag == "--outline") {
                // X,Y pairs separated by spaces or semicolons: "227,423 305,423 305,557 ..."
                std::string text = value;
                std::replace(text.begin(), text.end(), ';', ' ');
                std::istringstream points(text);
                std::string point;
                while (points >> point) {
                    std::array<double, 2> at{};
                    if (std::sscanf(point.c_str(), "%lf,%lf", &at[0], &at[1]) != 2) throw std::invalid_argument("--outline takes X,Y points in the sheet's pixels");
                    options.outline.push_back(at);
                }
                boxed = true;
            } else if (flag == "--snap-px") {
                options.snapPx = std::stod(value);
            } else if (flag == "--hugs") {
                options.hangs = false;
                --i; // takes no value
            } else if (flag == "--within") {
                if (std::sscanf(value.c_str(), "%lf,%lf,%lf,%lf", &options.within[0], &options.within[1], &options.within[2], &options.within[3]) != 4)
                    throw std::invalid_argument("--within takes X0,Y0,X1,Y1 in the sheet's pixels");
                boxed = true;
            } else
                throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty() || options.view.empty() || !boxed) throw std::invalid_argument(usage);
        const J report = buildPanelFromReference(argv[2], readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-critique") {
        const std::string usage = "Usage: reference-critique MODEL.glb --views VIEWS.json --out DIR [--tiles N] [--tile-m M] "
                                  "[--previous OLD/critique.json] [--findings FINDINGS.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        CritiqueOptions options;
        std::string viewsPath, out;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--out") out = value;
            else if (flag == "--tiles") options.tiles = std::stoi(value);
            else if (flag == "--tile-m") options.tileMeters = std::stod(value);
            else if (flag == "--previous") options.previousPath = value;
            else if (flag == "--findings") options.findingsPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty() || out.empty()) throw std::invalid_argument(usage);
        J report = critiqueAgainstReference(argv[2], readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), out, options);
        report.erase("all_tiles");
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "surface-check" || command == "paint-gaps") {
        const bool check = command == "surface-check";
        const std::string usage = check ? "Usage: surface-check MODEL.glb [--report REPORT.json]" : "Usage: paint-gaps MODEL.glb PAINTED.glb [--report REPORT.json]";
        const int first = check ? 3 : 4;
        if (argc < first) throw std::invalid_argument(usage);
        std::string reportPath;
        for (int i = first; i < argc; ++i) {
            if (std::string(argv[i]) != "--report" || i + 1 >= argc) throw std::invalid_argument(usage);
            reportPath = argv[++i];
        }
        const J report = check ? checkSurface(argv[2]) : paintGaps(argv[2], argv[3]);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return check && !report["ok"].get<bool>() ? 2 : 0;
    }
    if (command == "layer-motion") {
        const std::string usage = "Usage: layer-motion RIGGED.glb WITH_MOTION.glb --clip FILE.fbx|FILE.glb[=NAME]... [--pictures DIR] "
                                  "[--free-feet] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        LayerMotionOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--free-feet") {
                options.lockFeet = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--clip") {
                const size_t equals = value.rfind('=');
                const bool named = equals != std::string::npos && value.find('/', equals) == std::string::npos;
                options.sources.push_back(named ? value.substr(0, equals) : value);
                options.names.push_back(named ? value.substr(equals + 1) : std::string());
            } else if (flag == "--pictures") options.picturesDirectory = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = addMotionToLayerRig(argv[2], argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "layer-rig") {
        const std::string usage = "Usage: layer-rig MODEL.glb RIGGED.glb [--body NAME] [--rigid NAME[=JOINT]]... [--cloth NAME]... [--views VIEWS.json --hard-region NAME:VIEW:\"X,Y X,Y ...\"]... [--pictures DIR] [--no-fingers-and-toes] "
                                  "[--no-helper-bones] [--no-trial-motions] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        LayerRigOptions options;
        std::string reportPath, rigViews, archetype = "humanoid", loftSpec;
        std::vector<std::string> hardSpecs; // NAME:VIEW:x,y x,y ...
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-trial-motions") {
                options.trialClips = false;
                continue;
            }
            if (flag == "--no-fingers-and-toes") {
                options.digits = false;
                continue;
            }
            if (flag == "--no-helper-bones") {
                options.helperBones = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--body") options.body = value;
            else if (flag == "--archetype") archetype = value;
            else if (flag == "--spec") loftSpec = value;
            else if (flag == "--rigid") {
                const size_t equals = value.rfind('=');
                options.rigid.push_back(value.substr(0, equals));
                if (equals != std::string::npos) options.rigidJoint[value.substr(0, equals)] = value.substr(equals + 1);
            }
            else if (flag == "--pictures") options.picturesDirectory = value;
            else if (flag == "--cloth") options.cloth.push_back(value);
            else if (flag == "--views") rigViews = value;
            else if (flag == "--hard-region") hardSpecs.push_back(value);
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (archetype != "humanoid") {
            CreatureRigOptions cOpts;
            cOpts.archetype = archetype;
            cOpts.specPath = loftSpec;
            cOpts.rigid = options.rigid;
            cOpts.trialClips = options.trialClips;
            cOpts.picturesDirectory = options.picturesDirectory;
            const J report = rigCreatureModel(argv[2], argv[3], cOpts);
            if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
            J brief = report;
            brief.erase("joints");
            std::cout << brief.dump(2) << std::endl;
            return 0;
        }
        if (!rigViews.empty()) {
            // The views file's parting lines and hard plates (written there by model-from-sheet from the plan) are used as they stand.
            const J document = readJSON(rigViews);
            const std::vector<ReviewView> loaded = loadReviewViews(document, std::filesystem::absolute(rigViews).parent_path().string(), false);
            for (const auto& clear : document.value("clear_lines", J::array()))
                for (const ReviewView& view : loaded) {
                    if (view.camera.name != clear.at("view").get<std::string>()) continue;
                    LayerRigOptions::Parting parting{view.camera, {}};
                    for (const auto& point : clear.at("line")) parting.line.push_back({point.at(0).get<double>() - view.cropX, point.at(1).get<double>() - view.cropY});
                    options.partings.push_back(std::move(parting));
                }
            for (const auto& plate : document.value("plates", J::array()))
                for (const ReviewView& view : loaded) {
                    if (!plate.contains("view") || !plate.contains("outline") || view.camera.name != plate.at("view").get<std::string>()) continue;
                    LayerRigOptions::HardRegion region{plate.value("name", "plate"), view.camera, {}};
                    for (const auto& point : plate.at("outline")) region.outline.push_back({point.at(0).get<double>() - view.cropX, point.at(1).get<double>() - view.cropY});
                    options.hardRegions.push_back(std::move(region));
                }
        }
        if (!hardSpecs.empty()) {
            if (rigViews.empty()) throw std::invalid_argument("--hard-region needs --views VIEWS.json");
            const std::vector<ReviewView> loaded = loadReviewViews(readJSON(rigViews), std::filesystem::absolute(rigViews).parent_path().string(), false);
            for (const std::string& spec : hardSpecs) {
                const size_t a = spec.find(':'), b = spec.find(':', a + 1);
                if (a == std::string::npos || b == std::string::npos) throw std::invalid_argument("--hard-region takes NAME:VIEW:\"X,Y X,Y ...\"");
                bool placed = false;
                for (const ReviewView& view : loaded) {
                    if (view.camera.name != spec.substr(a + 1, b - a - 1)) continue;
                    LayerRigOptions::HardRegion region{spec.substr(0, a), view.camera, {}};
                    std::istringstream points(spec.substr(b + 1));
                    std::string point;
                    while (points >> point) {
                        double x, y;
                        if (std::sscanf(point.c_str(), "%lf,%lf", &x, &y) != 2) throw std::invalid_argument("--hard-region outline takes X,Y points");
                        region.outline.push_back({x - view.cropX, y - view.cropY});
                    }
                    options.hardRegions.push_back(std::move(region));
                    placed = true;
                }
                if (!placed) throw std::invalid_argument("--hard-region names a view that is not in the views file");
            }
        }
        const J report = rigLayeredModel(argv[2], argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        J brief = report;
        brief.erase("joints");
        std::cout << brief.dump(2) << std::endl;
        return 0;
    }
    if (command == "stand-in") {
        const std::string usage = "Usage: stand-in RIGGED.glb STAND_IN.glb [--triangles N] [--smallest-piece SHARE_OF_HEIGHT] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        StandInOptions options;
        std::string reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--triangles") options.triangles = size_t(std::stoul(value));
            else if (flag == "--smallest-piece") options.smallestPiece = std::stod(value);
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = makeStandIn(argv[2], argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "rig-ready") {
        const std::string usage = "Usage: rig-ready MODEL.glb [--fix FIXED.glb] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string fixed, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--fix") fixed = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J report = checkRigReady(argv[2], fixed);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << std::endl;
        std::cout << report.dump(2) << std::endl;
        return report["ok"].get<bool>() ? 0 : 2;
    }
    if (command == "review-picture") {
        const std::string usage = "Usage: review-picture MODEL.glb PICTURE.png [--yaw DEG] [--pitch DEG] [--centre X,Y,Z] [--width-m M] "
                                  "[--size WxH] [--colour] [--normal-maps] [--direct-pbr] [--key X,Y,Z] [--clip NAME --at 0..1]";
        if (argc < 4) throw std::invalid_argument(usage);
        ReviewPictureOptions options;
        std::string clipName;
        double clipAt = 0; // 0..1 through the clip
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--colour" || flag == "--color") {
                options.clay = false;
                continue;
            }
            if (flag == "--direct-pbr") {
                options.directPBR = true;
                options.clay = false;
                options.normalMaps = true;
                continue;
            }
            if (flag == "--normal-maps") {
                options.normalMaps = true;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--key") {
                Vec3 q{};
                if (std::sscanf(value.c_str(), "%lf,%lf,%lf", &q.x, &q.y, &q.z) != 3 || !std::isfinite(q.x + q.y + q.z) ||
                    q.x * q.x + q.y * q.y + q.z * q.z < 1e-12)
                    throw std::invalid_argument("--key needs a finite nonzero camera-space direction");
                options.keyCamera = q;
            } else if (flag == "--yaw") options.yawDeg = std::stod(value);
            else if (flag == "--clip") clipName = value;
            else if (flag == "--at") clipAt = std::stod(value);
            else if (flag == "--pitch") options.pitchDeg = std::stod(value);
            else if (flag == "--width-m") options.widthM = std::stod(value);
            else if (flag == "--centre" || flag == "--center") {
                Vec3 c{};
                if (std::sscanf(value.c_str(), "%lf,%lf,%lf", &c.x, &c.y, &c.z) != 3) throw std::invalid_argument("--centre takes X,Y,Z in metres");
                options.centre = c;
            } else if (flag == "--size") {
                if (std::sscanf(value.c_str(), "%dx%d", &options.width, &options.height) != 2 || options.width < 8 || options.height < 8)
                    throw std::invalid_argument("--size takes WIDTHxHEIGHT in pixels");
            } else
                throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (!clipName.empty()) {
            // One moment of one of the model's own motions, from any side, as close as you like.
            const ReviewPoses rest = loadReviewPoses(argv[2], -1, {0});
            const auto found = std::find(rest.animations.begin(), rest.animations.end(), clipName);
            if (found == rest.animations.end()) throw std::invalid_argument("review-picture: the model has no motion called " + clipName);
            const int index = int(found - rest.animations.begin());
            const double duration = loadReviewPoses(argv[2], index, {0}).durationSeconds;
            ReviewPoses posed = loadReviewPoses(argv[2], index, {std::clamp(clipAt, 0.0, 1.0) * duration}, options.directPBR);
            // The camera is set on the resting model so the same numbers frame every moment alike.
            if (!options.centre) {
                Vec3 low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};
                for (const Vec3& q : rest.scene.positions) low = {std::min(low.x, q.x), std::min(low.y, q.y), std::min(low.z, q.z)}, high = {std::max(high.x, q.x), std::max(high.y, q.y), std::max(high.z, q.z)};
                options.centre = Vec3{(low.x + high.x) / 2, (low.y + high.y) / 2, (low.z + high.z) / 2};
            }
            posed.scene.positions = posed.positions.at(0), posed.scene.normals = posed.normals.at(0);
            writeReviewPNG(argv[3], options.width, options.height, 3, renderReviewPicture(posed.scene, options));
            std::cout << J{{"ok", true}, {"picture", argv[3]}, {"clip", clipName}, {"seconds", std::clamp(clipAt, 0.0, 1.0) * duration}}.dump(2) << std::endl;
            return 0;
        }
        writeReviewPNG(argv[3], options.width, options.height, 3, renderReviewPicture(loadReviewScene(argv[2], options.directPBR), options));
        std::cout << J{{"ok", true}, {"picture", argv[3]}}.dump(2) << std::endl;
        return 0;
    }
    if (command == "part-visibility") {
        const std::string usage = "Usage: part-visibility MODEL.glb [--views VIEWS.json] [--spec SPEC.json] [--out DIR] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, outDir, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--out") outDir = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = auditPartVisibility(argv[2], viewsDoc, base, specDoc, outDir);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return report["ok"].get<bool>() ? 0 : 2;
    }
    if (command == "overlap-check") {
        const std::string usage = "Usage: overlap-check MODEL.glb --views VIEWS.json --spec SPEC.json [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty() || specPath.empty()) throw std::invalid_argument(usage);
        const J viewsDoc = readJSON(viewsPath);
        const std::string base = std::filesystem::absolute(viewsPath).parent_path().string();
        const J report = auditLayerOverlaps(argv[2], viewsDoc, base, readJSON(specPath));
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return report["ok"].get<bool>() ? 0 : 2;
    }
    if (command == "light-check") {
        const std::string usage = "Usage: light-check MODEL.glb [--views VIEWS.json] [--spec SPEC.json] [--out DIR] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, outDir, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--out") outDir = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = diagnoseMaterialAndReliefLight(argv[2], viewsDoc, base, outDir, specDoc);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return report["ok"].get<bool>() ? 0 : 2;
    }
    if (command == "seam-check") {
        const std::string usage = "Usage: seam-check MODEL.glb [--views VIEWS.json] [--spec SPEC.json] [--baseline BEFORE.glb] [--out DIR] [--report REPORT.json]";
        if (argc < 3) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, baselinePath, outDir, reportPath;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--baseline") baselinePath = value;
            else if (flag == "--out") outDir = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = diagnoseSeamsClosuresAndCloth(argv[2], viewsDoc, base, outDir, specDoc, baselinePath);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return report["ok"].get<bool>() ? 0 : 2;
    }
    if (command == "cheek-repair" || command == "projection-seam-repair") {
        const std::string usage = "Usage: cheek-repair INPUT.glb OUTPUT.glb [--views VIEWS.json] [--spec SPEC.json] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = applyProjectionSeamRepair(argv[2], viewsDoc, base, specDoc, argv[3]);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "cloth-pose-optimize") { // the 6l step alone: IN.glb OUT.glb [--plan PLAN.json]
        if (argc < 4) throw std::invalid_argument("Usage: cloth-pose-optimize IN.glb OUT.glb [--plan PLAN.json]");
        J spec = J::object();
        for (int i = 4; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--plan") {
                std::ifstream f(argv[i + 1]);
                spec = J::parse(f).value("cloth_pose_optimization", J::object());
            }
        std::cout << optimizePosedClothBindings(argv[2], argv[3], spec).dump(2) << "\n";
        return 0;
    }
    if (command == "closure-repair" || command == "underarm-repair") {
        const std::string usage = "Usage: closure-repair INPUT.glb OUTPUT.glb [--views VIEWS.json] [--spec SPEC.json] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        std::string viewsPath, specPath, reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--spec") specPath = value;
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        const J viewsDoc = viewsPath.empty() ? J::object() : readJSON(viewsPath);
        const std::string base = viewsPath.empty() ? "." : std::filesystem::absolute(viewsPath).parent_path().string();
        const J specDoc = specPath.empty() ? J::object() : readJSON(specPath);
        const J report = applyJointClosureRepair(argv[2], viewsDoc, base, specDoc, argv[3]);
        if (!reportPath.empty()) std::ofstream(reportPath) << report.dump(2) << "\n";
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-material-regions") {
        const std::string usage = "Usage: reference-material-regions MODEL.glb OUTPUT.glb --views VIEWS.json";
        if (argc != 6 || std::string(argv[4]) != "--views") throw std::invalid_argument(usage);
        const auto path = std::filesystem::absolute(argv[5]);
        const J report = applyReferenceMaterialRegions(argv[2], readJSON(path.string()), path.parent_path().string(), argv[3]);
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-raise") {
        const std::string usage = "Usage: reference-raise MODEL.glb RAISED.glb --views VIEWS.json --view NAME --outline \"X,Y X,Y ...\" [--height-mm N] "
                                  "[--shoulder-mm N] [--detail-mm N] [--mesh NAME]... [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        RaiseOptions options;
        std::string viewsPath, reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--view") options.view = value;
            else if (flag == "--height-mm") options.heightMm = std::stod(value);
            else if (flag == "--shoulder-mm") options.shoulderMm = std::stod(value);
            else if (flag == "--detail-mm") options.detailMm = std::stod(value);
            else if (flag == "--mesh") options.meshes.push_back(value);
            else if (flag == "--report") reportPath = value;
            else if (flag == "--outline") {
                std::string text = value;
                std::replace(text.begin(), text.end(), ';', ' ');
                std::istringstream points(text);
                std::string point;
                while (points >> point) {
                    std::array<double, 2> at{};
                    if (std::sscanf(point.c_str(), "%lf,%lf", &at[0], &at[1]) != 2) throw std::invalid_argument("--outline takes X,Y points in the sheet's pixels");
                    options.outline.push_back(at);
                }
            } else
                throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty() || options.view.empty()) throw std::invalid_argument(usage);
        const J report = raiseFromReference(argv[2], readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command == "reference-emboss") {
        const std::string usage = "Usage: reference-emboss MODEL.glb EMBOSSED.glb --views VIEWS.json [--mesh NAME]... [--region NAME]... "
                                  "[--depth-mm N] [--detail-mm N] [--fine-px N] [--broad-px N] [--contrast X] [--ignore-below X] [--no-mirror] [--report REPORT.json]";
        if (argc < 4) throw std::invalid_argument(usage);
        EmbossOptions options;
        std::string viewsPath, reportPath;
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-mirror") {
                options.mirrorUnseen = false;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            const std::string value = argv[++i];
            if (flag == "--views") viewsPath = value;
            else if (flag == "--mesh") options.meshes.push_back(value);
            else if (flag == "--region") options.regions.push_back(value);
            else if (flag == "--depth-mm") options.depthMm = std::stod(value);
            else if (flag == "--detail-mm") options.detailMm = std::stod(value);
            else if (flag == "--fine-px") options.fineSigmaPx = std::stod(value);
            else if (flag == "--broad-px") options.coarseSigmaPx = std::stod(value);
            else if (flag == "--contrast") options.contrast = std::stod(value);
            else if (flag == "--ignore-below") options.ignoreBelow = std::stod(value);
            else if (flag == "--report") reportPath = value;
            else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
        }
        if (viewsPath.empty()) throw std::invalid_argument(usage);
        const J report = embossFromReference(argv[2], readJSON(viewsPath), std::filesystem::absolute(viewsPath).parent_path().string(), argv[3], options);
        if (!reportPath.empty()) {
            std::ofstream file(reportPath);
            file << report.dump(2) << "\n";
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }
    if (command != "reference-agreement" && command != "reference-coverage") return std::nullopt;
    const bool agreement = command == "reference-agreement";
    const std::string usage = agreement
                                  ? "Usage: reference-agreement MODEL.glb --views VIEWS.json --out DIR [--against OLDER.glb] "
                                    "[--tolerance-px N] [--edge-threshold X]"
                                  : "Usage: reference-coverage MODEL.glb --views VIEWS.json --out DIR [--max-requests N]";
    if (argc < 3) throw std::invalid_argument(usage);
    const std::string model = argv[2];
    std::string viewsPath, out, against;
    AgreementOptions agreementOptions;
    CoverageOptions coverageOptions;
    for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value. " + usage);
            return argv[++i];
        };
        if (flag == "--views") viewsPath = value();
        else if (flag == "--out") out = value();
        else if (agreement && flag == "--against") against = value();
        else if (agreement && flag == "--tolerance-px") agreementOptions.tolerancePx = std::stod(value());
        else if (agreement && flag == "--edge-threshold") agreementOptions.edgeThreshold = std::stod(value());
        else if (!agreement && flag == "--max-requests") coverageOptions.maxRequests = std::stoi(value());
        else throw std::invalid_argument("Unknown option " + flag + ". " + usage);
    }
    if (viewsPath.empty() || out.empty()) throw std::invalid_argument(usage);
    const J views = readJSON(viewsPath);
    const std::string base = std::filesystem::absolute(viewsPath).parent_path().string();
    J answer;
    if (!agreement) {
        J report = reviewReferenceCoverage(model, views, base, out, coverageOptions);
        report.erase("reading");
        answer = report;
    } else if (against.empty()) {
        answer = agreementSummary(reviewReferenceAgreement(model, views, base, out, agreementOptions));
    } else {
        const J now = reviewReferenceAgreement(model, views, base, (std::filesystem::path(out) / "new").string(), agreementOptions);
        const J before = reviewReferenceAgreement(against, views, base, (std::filesystem::path(out) / "old").string(), agreementOptions);
        J changes = J::array();
        auto change = [&](const std::string& name, const J& a, const J& b) {
            changes.push_back({{"name", name},
                               {"sculpted_score", {{"old", a["sculpted_score"]}, {"new", b["sculpted_score"]},
                                                   {"change", std::round((b["sculpted_score"].get<double>() - a["sculpted_score"].get<double>()) * 1000) / 1000}}},
                               {"missing", {{"old", a["missing"]}, {"new", b["missing"]}}},
                               {"painted_only", {{"old", a["painted_only"]}, {"new", b["painted_only"]}}}});
        };
        change("overall", before["overall"], now["overall"]);
        for (const auto& region : now["regions"])
            for (const auto& old : before["regions"])
                if (old["name"] == region["name"]) change(region["name"].get<std::string>(), old, region);
        answer = {{"new", agreementSummary(now)}, {"old", agreementSummary(before)}, {"changes", changes}};
        std::ofstream file(std::filesystem::path(out) / "comparison.json");
        file << answer.dump(2) << "\n";
    }
    answer["ok"] = true;
    answer["out"] = out;
    std::cout << answer.dump(2) << std::endl;
    return 0;
}
} // namespace forge
