#include "forge/ReferenceCritique.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>

namespace forge {
namespace {
using J = nlohmann::json;
double round3(double v) { return std::round(v * 1000) / 1000; }
J readJSON(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("Cannot open " + path);
    return J::parse(in);
}
} // namespace

nlohmann::json critiqueAgainstReference(const std::string& glbPath, const nlohmann::json& document, const std::string& base,
                                        const std::string& outDirectory, const CritiqueOptions& options) {
    if (!document.is_object()) throw std::invalid_argument("reference-critique needs a views file with a \"views\" list");
    const std::vector<ReviewView> views = loadReviewViews(document, base, true);
    std::filesystem::create_directories(outDirectory);

    // Every drawing cut into tiles; each tile is graded on its own.
    struct Tile {
        std::string id;
        size_t view;
        int x0, y0, x1, y1; // inside the view's own picture
    };
    std::vector<Tile> tiles;
    J graded = document;
    graded["regions"] = J::array();
    for (size_t v = 0; v < views.size(); ++v) {
        const ReviewCamera& camera = views[v].camera;
        const int size = std::max(24, int(std::lround(options.tileMeters * camera.pixelsPerMeter)));
        for (int row = 0; row * size < camera.height; ++row)
            for (int column = 0; column * size < camera.width; ++column) {
                Tile tile{camera.name + " row " + std::to_string(row + 1) + " column " + std::to_string(column + 1), v, column * size, row * size,
                          std::min(camera.width, (column + 1) * size), std::min(camera.height, (row + 1) * size)};
                graded["regions"].push_back({{"name", tile.id}, {"view", camera.name},
                                             {"rect_px", {tile.x0 + views[v].cropX, tile.y0 + views[v].cropY, tile.x1 + views[v].cropX, tile.y1 + views[v].cropY}}});
                tiles.push_back(tile);
            }
    }
    const J agreement = reviewReferenceAgreement(glbPath, graded, base, (std::filesystem::path(outDirectory) / "agreement").string());
    std::map<std::string, J> gradeOf;
    for (const auto& region : agreement["regions"]) gradeOf[region["name"].get<std::string>()] = region;

    struct Ranked {
        const Tile* tile;
        double drawn, lacking; // drawn edge pixels, and how many of them are not real shape
        J grade;
    };
    std::vector<Ranked> ranked;
    J all = J::object();
    for (const Tile& tile : tiles) {
        const auto found = gradeOf.find(tile.id);
        if (found == gradeOf.end()) continue;
        const double drawn = found->second.value("drawn_edge_px", 0.0);
        const double share = found->second.value("painted_only", 0.0) + found->second.value("missing", 0.0);
        all[tile.id] = {{"drawn_edges", drawn}, {"not_real_shape", round3(share)}};
        if (drawn < 120) continue; // too little drawn here to judge
        ranked.push_back({&tile, drawn, drawn * share, found->second});
    }
    std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) { return a.lacking > b.lacking; });
    // Take the worst from each drawing in turn, so one busy view does not crowd out the others.
    {
        std::vector<Ranked> picked;
        std::vector<uint8_t> used(ranked.size(), 0);
        while (int(picked.size()) < std::max(1, options.tiles) && picked.size() < ranked.size())
            for (size_t v = 0; v < views.size() && int(picked.size()) < std::max(1, options.tiles); ++v)
                for (size_t i = 0; i < ranked.size(); ++i)
                    if (!used[i] && ranked[i].tile->view == v) {
                        used[i] = 1;
                        picked.push_back(ranked[i]);
                        break;
                    }
        ranked = std::move(picked);
    }

    const J previous = options.previousPath.empty() ? J() : readJSON(options.previousPath);
    const ReviewScene scene = loadReviewScene(glbPath);
    J worst = J::array();
    int number = 0;
    for (const Ranked& entry : ranked) {
        const Tile& tile = *entry.tile;
        const ReviewView& view = views[tile.view];
        const int zoom = 4, w = (tile.x1 - tile.x0) * zoom, h = (tile.y1 - tile.y0) * zoom;
        ReviewCamera camera = view.camera;
        camera.pixelsPerMeter *= zoom;
        camera.originX = (view.camera.originX - tile.x0) * zoom;
        camera.originY = (view.camera.originY - tile.y0) * zoom;
        camera.width = w, camera.height = h;
        const ReviewRaster raster = rasterizeReview(scene, camera);
        const auto colour = shadeReviewColor(scene, raster);
        const auto clay = shadeReviewClay(scene, camera, raster, {-.45, .55, .7});
        std::vector<uint8_t> sheet(size_t(w) * 3 * size_t(h) * 3, 255);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                // The drawing, enlarged smoothly.
                const double sx = std::clamp(tile.x0 + (x + .5) / zoom - .5, 0.0, double(view.camera.width - 1)), sy = std::clamp(tile.y0 + (y + .5) / zoom - .5, 0.0, double(view.camera.height - 1));
                const int x0 = std::min(int(sx), view.camera.width - 2), y0 = std::min(int(sy), view.camera.height - 2);
                const double tx = sx - x0, ty = sy - y0;
                uint8_t* out = &sheet[(size_t(y) * size_t(w) * 3 + size_t(x)) * 3];
                for (int c = 0; c < 3; ++c) {
                    auto at = [&](int px, int py) { return double(view.rgba[(size_t(py) * size_t(view.camera.width) + size_t(px)) * 4 + size_t(c)]); };
                    out[c] = uint8_t(std::lround((at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty));
                    out[size_t(w) * 3 + size_t(c)] = colour[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(c)];
                    out[size_t(w) * 6 + size_t(c)] = clay[size_t(y) * size_t(w) + size_t(x)];
                }
            }
        const std::string file = "tile-" + std::to_string(++number) + ".png";
        writeReviewPNG((std::filesystem::path(outDirectory) / file).string(), w * 3, h, 3, sheet);
        const double share = entry.lacking / entry.drawn;
        J item = {{"tile", tile.id}, {"view", view.camera.name}, {"picture", file},
                  {"rect_px", {tile.x0 + view.cropX, tile.y0 + view.cropY, tile.x1 + view.cropX, tile.y1 + view.cropY}},
                  {"height_above_origin_m", {round3((view.camera.originY - tile.y1) / view.camera.pixelsPerMeter), round3((view.camera.originY - tile.y0) / view.camera.pixelsPerMeter)}},
                  {"drawn_edges", entry.drawn}, {"real_shape", entry.grade.value("sculpted", 0.0)}, {"paint_only", entry.grade.value("painted_only", 0.0)},
                  {"absent", entry.grade.value("missing", 0.0)}, {"not_real_shape", round3(share)}};
        if (previous.is_object() && previous.contains("all_tiles") && previous["all_tiles"].contains(tile.id))
            item["not_real_shape_before"] = previous["all_tiles"][tile.id]["not_real_shape"];
        worst.push_back(item);
    }

    // What the agent has already said it can see in the drawing, checked against this build.
    J findings = J::array();
    size_t open = 0;
    if (!options.findingsPath.empty() && std::filesystem::exists(options.findingsPath)) {
        const J noted = readJSON(options.findingsPath);
        for (const auto& finding : noted.is_array() ? noted : noted.value("findings", J::array())) {
            J item = finding;
            const std::string tile = finding.value("tile", std::string());
            if (!all.contains(tile)) {
                item["status"] = "unknown tile";
                ++open;
            } else {
                const double now = all[tile]["not_real_shape"];
                item["not_real_shape_now"] = now;
                const double first = finding.value("not_real_shape_when_noted", now);
                item["not_real_shape_when_noted"] = first;
                if (now <= .25) item["status"] = "the measure says it is there now: look at the tile again and close it only if you agree";
                else if (now < first * .7) item["status"] = "improved, not finished";
                else {
                    item["status"] = "still open";
                    ++open;
                }
                if (now > .25 && now < first * .7) ++open;
            }
            findings.push_back(item);
        }
    }

    J report = {{"schema", "forge.reference-critique/1"}, {"ok", true}, {"model", glbPath}, {"out", outDirectory},
                {"overall", agreement["overall"]}, {"worst_tiles", worst}, {"all_tiles", all}, {"findings", findings}, {"findings_open", open}};
    report["how_to_use"] = {
        "Open each worst tile's picture. Left is the drawing, middle the model's colour, right the model's shape alone.",
        "For each, say in plain words what the drawing shows that the shape does not have: for example 'the skirt hem is torn into separate strips with gaps; the model has one smooth hem'. You are stating what is in the drawing. It does not matter that no tracer found it.",
        "Write each one to a findings file as {\"tile\": \"<tile>\", \"shows\": \"<what the drawing shows>\", \"plan\": \"<what you will change>\", \"not_real_shape_when_noted\": <the tile's not_real_shape>}.",
        "Change the build: author the missing thing directly (cut the hem, add the strap, emboss the seams with reference-emboss --region), not by re-running the same tracer.",
        "Run reference-critique again with --previous on this critique.json and --findings on your file. A finding stays open until its tile's measure drops and you have looked at the new picture.",
        "The measure only knows where edges are. Whether the thing now looks like the drawing is your call from the picture."};
    std::ofstream file(std::filesystem::path(outDirectory) / "critique.json");
    file << report.dump(2) << "\n";
    return report;
}
} // namespace forge
