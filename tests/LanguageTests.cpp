#include "forge/Portable.hpp"
#include "forge/GLB.hpp"
#include "forge/DirectoryLock.hpp"
#include "forge/Language.hpp"
#include "forge/Provider.hpp"
#include "forge/Recipe.hpp"
#include "forge/StdLib.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <tuple>
using namespace forge;
using J = nlohmann::json;
namespace fs = std::filesystem;
static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
static void write(const fs::path& p, const std::string& s) {
    std::ofstream f(p);
    f << s;
    if (!f)
        throw std::runtime_error("test fixture write failed");
}
static bool rejects(const std::string& source,
                    const std::map<std::string, std::string>& overrides = {}) {
    try {
        compileForge(source, "bad.forge", overrides);
        return false;
    } catch (const LanguageError& e) {
        return e.line > 0 && e.column > 0;
    }
}
static void glbFixture(const fs::path& path) {
    std::vector<uint8_t> bin;
    auto append = [&](const auto& values) {
        size_t offset = bin.size();
        auto* data = reinterpret_cast<const uint8_t*>(values.data());
        bin.insert(bin.end(), data, data + values.size() * sizeof(values[0]));
        return offset;
    };
    std::array<float, 9> positions{0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::array<uint16_t, 12> joints{};
    std::array<float, 12> weights{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::array<float, 16> bind{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::array<float, 2> times{0, 1};
    std::array<float, 6> translate{0, 0, 0, 0, 1, 0};
    auto p = append(positions), j = append(joints), w = append(weights), b = append(bind),
         t = append(times), a = append(translate);
    J root = J::object();
    root["asset"] = {{"version", "2.0"}};
    root["scene"] = 0;
    root["scenes"] = J::array({J{{"nodes", {0}}}});
    root["nodes"] =
        J::array({J{{"children", {1, 2}}}, J{{"name", "joint"}}, J{{"mesh", 0}, {"skin", 0}}});
    root["skins"] = J::array({J{{"joints", {1}}, {"inverseBindMatrices", 3}}});
    J primitive = {{"attributes", {{"POSITION", 0}, {"JOINTS_0", 1}, {"WEIGHTS_0", 2}}}};
    root["meshes"] = J::array({J{{"primitives", J::array({primitive})}}});
    root["buffers"] = J::array({J{{"byteLength", bin.size()}}});
    root["bufferViews"] = J::array();
    root["accessors"] = J::array();
    J clip = {{"name", "raise"}};
    clip["samplers"] = J::array({J{{"input", 4}, {"output", 5}, {"interpolation", "LINEAR"}}});
    clip["channels"] =
        J::array({J{{"sampler", 0}, {"target", {{"node", 1}, {"path", "translation"}}}}});
    root["animations"] = J::array({clip});
    for (auto [offset, length] : std::vector<std::pair<size_t, size_t>>{{p, sizeof(positions)},
                                                                        {j, sizeof(joints)},
                                                                        {w, sizeof(weights)},
                                                                        {b, sizeof(bind)},
                                                                        {t, sizeof(times)},
                                                                        {a, sizeof(translate)}})
        root["bufferViews"].push_back(
            {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", length}});
    for (auto [view, type, count, component] :
         std::vector<std::tuple<int, std::string, int, int>>{{0, "VEC3", 3, 5126},
                                                             {1, "VEC4", 3, 5123},
                                                             {2, "VEC4", 3, 5126},
                                                             {3, "MAT4", 1, 5126},
                                                             {4, "SCALAR", 2, 5126},
                                                             {5, "VEC3", 2, 5126}})
        root["accessors"].push_back(
            {{"bufferView", view}, {"componentType", component}, {"count", count}, {"type", type}});
    std::string json = root.dump();
    while (json.size() % 4)
        json += ' ';
    while (bin.size() % 4)
        bin.push_back(0);
    uint32_t header[5] = {0x46546c67, 2, uint32_t(28 + json.size() + bin.size()),
                          uint32_t(json.size()), 0x4e4f534a},
             chunk[2] = {uint32_t(bin.size()), 0x004e4942};
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char*>(header), 20);
    out.write(json.data(), json.size());
    out.write(reinterpret_cast<char*>(chunk), 8);
    out.write(reinterpret_cast<char*>(bin.data()), bin.size());
}
int main() {
    auto parsed =
        compileForge("asset test {\n a = box([24cm, 1m, 240mm])\n show a\n}", "valid.forge");
    check(std::abs(parsed["nodes"][0]["dimensions"][0].get<double>() - .24) < 1e-12,
          "centimetre conversion");

    // Golden, Silver & Japanese Yamato ratio constants, dimensional '*'/'/', profiles & phyllotaxis!
    auto ratioRecipe = compileForge(R"(asset gate_proportions {
        param bay_w = 2.0m * PHI
        param eave_proj = joinery.shoji_width * YAMATO
        param transom_h = (2.4m / SILVER)
        param tatami_aspect = joinery.tatami_length / joinery.tatami_width
        beam = extrude(profile: profiles.yamato_beam * 0.5, height: bay_w)
        slat = extrude(profile: profiles.silver_rect, height: transom_h)
        mullion = box([10cm, 10cm * ratio.golden, 10cm / ratio.yamato])
        petal = box([4cm, 2cm, 8cm])
        finial = golden_spiral(petal, count: 8, spread: 5cm, divergence: GOLDEN_ANGLE, rise: 6mm, taper: 0.3)
        out = union(beam, slat, mullion, finial)
        show out
    })", "ratios.forge");
    check(std::abs(ratioRecipe["params"][0]["value"].get<double>() - 2.0 * proportions::kPhi) < 1e-12,
          "PHI length scaling mismatch");
    check(std::abs(ratioRecipe["params"][1]["value"].get<double>() - 0.91 * proportions::kYamato) < 1e-12,
          "YAMATO shoji scaling mismatch");
    check(std::abs(ratioRecipe["params"][2]["value"].get<double>() - (2.4 / proportions::kSilver)) < 1e-12,
          "SILVER division mismatch");
    check(std::abs(ratioRecipe["params"][3]["value"].get<double>() - 2.0) < 1e-12 &&
              ratioRecipe["params"][3]["dimension"] == "",
          "length / length should cancel to a dimensionless ratio");
    check(rejects("asset bad_mul { a = box([1m * 2m, 1m, 1m]); show a }"),
          "length * length falsely accepted as length");
    check(rejects("asset bad_div { a = box([1m / 0, 1m, 1m]); show a }"),
          "division by zero accepted");
    check(rejects("asset bad_angle { a = box([GOLDEN_ANGLE, 1m, 1m]); show a }"),
          "angle constant accepted where length was required");
    check(rejects("asset a { b = box([1s, 2s, 3s]); show b }"), "wrong dimensions accepted");
    check(rejects("asset a { b = imaginary(); show b }"), "unknown operation accepted");
    check(rejects("asset a { b = box([1,2,3]); b = box([1,2,3]); show b }"),
          "duplicate binding accepted");
    check(rejects("asset a { b = box([1,2,3]); mount b.top -> b.bottom flush; show b }"),
          "implicit mutation accepted");
    check(rejects("asset a { b = box([1,2,3]); show b"), "unterminated asset accepted");
    check(rejects("asset a { b = box(); show b }"), "missing required argument accepted");
    const std::string parametric =
        "asset sized { param width = 1m; b = box([width, 1m, 1m]); show b }";
    check(rejects(parametric, {{"widht", "3cm"}}), "misspelled override ignored");
    check(rejects(parametric, {{"width", "3cm surplus"}}), "trailing override input ignored");
    check(rejects(parametric, {{"width", "true"}}), "override changed a parameter's type");
    check(rejects(parametric, {{"width", "4s"}}), "override changed a parameter's dimension");
    check(compileForge(parametric, "sized.forge", {{"width", "3cm"}})
                  .at("nodes").at(0).at("dimensions").at(0) == 0.03,
          "unit-bearing override lost its dimension");
    check(
        rejects("asset a { b = box([1,2,3]); c = cut(b, normal:[0,1,0], side:backward); show c }"),
        "unknown cut side accepted");
    auto source = anchored(box({.2, 1, .2})), target = grounded(anchored(box({1, .2, 1})));
    auto mounted = attach(source, "bottom", target, "top");
    check(socketGap(mounted, "bottom", target, "top") < 1e-12, "socket contact gap");
    check(overlapVolume(mounted, target) < 1e-10, "flush contact interpenetrates");
    target.sockets["side_mount"] = {{1, .2, 0}, {1, 0, 0}, {0, 0, 1}};
    auto horizontal = attach(source, "bottom", target, "side_mount");
    auto h = inspect(horizontal.mesh);
    check(h.maximum.x - h.minimum.x > .99 && h.maximum.y - h.minimum.y < .21,
          "socket orientation not applied");
    auto oak = painted(box({1, 2, 1}), "dark_oak");
    auto carved = subtractBox(oak, {.5, .3, 1.2}, {.4, 0, 0});
    auto cuts = split(carved, {0, 1, 0}, .2);
    auto again = subtractBox(cuts.first, {.2, .2, .2}, {0, .5, .45});
    bool original = false, fresh = false;
    for (auto& material : again.faceMaterials) {
        original |= material == "dark_oak";
        fresh |= material == "fresh_cut";
    }
    check(original && fresh, "material provenance lost across cuts/carves");
    check(again.faceIDs.size() == again.triangles.size() / 3, "face provenance missing");
    auto dir = fs::temp_directory_path() /
               ("forge-language-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(forge::processId()));
    fs::create_directories(dir);
    write(dir / "finial.forge", R"(asset finial {
        petal = box([4cm, 2cm * INV_PHI, 8cm])
        beam = extrude(profile: profiles.yamato_beam * 0.5, height: 1m * PHI)
        crown = phyllotaxis_array(petal, count: 12, spread: 4cm, divergence: GOLDEN_ANGLE, rise: 5mm, taper: 0.25)
        show crown, beam
    })");
    auto finialBuilt = buildRecipe((dir / "finial.forge").string(), (dir / "cache").string());
    check(finialBuilt.report.at("spatial_pass").get<bool>() &&
              inspect(finialBuilt.assets.at("crown").mesh).watertight &&
              inspect(finialBuilt.assets.at("beam").mesh).watertight,
          "phyllotaxis_array and yamato_beam must produce watertight geometry");
    auto clothDir = dir / "layers";
    fs::create_directory(clothDir);
    auto garment = dir / "garment.forge";
    write(garment, R"(asset garment { c = include("layers/cuff.forge"); show c })");
    const std::string clothSource = R"(asset cuff {
 strip = cloth_layer("rails.json", material: "cuff_weave")
 material cuff_weave { substrate "cloth"; roughness 0.73 }
 show strip
})";
    write(clothDir / "cuff.forge", clothSource);
    J guide = {{"version", 1}, {"thickness_m", .01},
               {"rows", {{{0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {1, 1, 0}}}}};
    write(clothDir / "rails.json", guide.dump());
    auto garmentBuild = buildRecipe(garment.string());
    const auto& strip = garmentBuild.assets.at("c").mesh;
    check(inspect(strip).watertight && strip.faceMaterials.front() == "cuff_weave" &&
              garmentBuild.recipe.at("materials").at("cuff_weave").at("roughness") == .73,
          "included cloth layer lost thickness or material");
    auto firstKey = garmentBuild.report["nodes"][0]["key"];
    guide["thickness_m"] = .02;
    write(clothDir / "rails.json", guide.dump());
    auto garmentEdit = buildRecipe(garment.string());
    check(garmentEdit.report["nodes"][0]["key"] != firstKey &&
              inspect(garmentEdit.assets.at("c").mesh).volume > 1.9 * inspect(strip).volume,
          "guide edit failed to invalidate the cached parent asset");
    auto darkerCloth = clothSource;
    darkerCloth.replace(darkerCloth.find("0.73"), 4, "0.41");
    write(clothDir / "other.forge", darkerCloth);
    write(garment, R"(asset garment { a = include("layers/cuff.forge"); b = include("layers/other.forge"); show a,b })");
    auto twoMaterials = buildRecipe(garment.string());
    for (auto [asset, roughness] : {std::pair{"a", .73}, std::pair{"b", .41}}) {
        const auto& material = twoMaterials.assets.at(asset).mesh.faceMaterials.front();
        check(twoMaterials.recipe.at("materials").at(material).at("roughness") == roughness,
              "sibling material definitions collided during include");
    }
    write(garment, R"(asset garment { material cuff_weave { roughness 0.59 }; a=include("layers/cuff.forge"); show a })");
    auto overrideMaterial = buildRecipe(garment.string());
    check(overrideMaterial.recipe.at("materials").at("cuff_weave").at("roughness") == .59 &&
              overrideMaterial.assets.at("a").mesh.faceMaterials.front() == "cuff_weave",
          "child material unexpectedly overrode explicit parent material");
    write(clothDir / "rails.json", "{}");
    bool guideLocated = false;
    try {
        buildRecipe(garment.string());
    } catch (const LanguageError& e) {
        guideLocated = e.line == 2 && std::string(e.what()).find("rails.json") != std::string::npos;
    }
    check(guideLocated, "invalid cloth guide missing source location");
    check(rejects("asset a { c = cloth_layer(guides: 3); show c }"),
          "non-path cloth guide accepted");
    auto trimRecipe = dir / "trim.forge";
    write(trimRecipe, R"(asset hem { fabric = box([20cm,20cm,1cm],bevel:0m)
 torn = cloth_cut(fabric, guides:"trace.json")
 show torn })");
    J trimGuide = {{"version", 1},
                   {"node", "fabric"},
                   {"views",
                    {{"front",
                      {{"right", {1, 0, 0}},
                       {"down", {0, -1, 0}},
                       {"origin_px", {0, 0}},
                       {"pixels_per_m", 100}}}}},
                   {"operations", J::array({{{"type", "cut"},
                                             {"view", "front"},
                                             {"polygon_px", {{-4, 12}, {0, 2}, {4, 12}}},
                                             {"depth_m", {-.02, .02}}}})},
                   {"checks", J::array({{{"name", "preserved hem"},
                                         {"view", "front"},
                                         {"edge_px", {{-9, 10}, {-6, 10}}},
                                         {"region_y_px", {-12, 12}},
                                         {"max_mean_error_px", .5}}})}};
    write(dir / "trace.json", trimGuide.dump());
    auto trimmed = buildRecipe(trimRecipe.string());
    auto cachedTrim = buildRecipe(trimRecipe.string());
    check(trimmed.report.at("spatial_pass") && cachedTrim.report.at("spatial_pass") &&
              cachedTrim.report.at("nodes").back().at("reference_checks")[0].at("ok") &&
              inspect(trimmed.assets.at("torn").mesh).volume <
                  inspect(trimmed.assets.at("fabric").mesh).volume,
          "cloth cut or its cached reference check lost the contour");
    trimGuide["checks"][0]["edge_px"] = {{-9, 2}, {-6, 2}};
    write(dir / "trace.json", trimGuide.dump());
    check(!buildRecipe(trimRecipe.string()).report.at("spatial_pass"),
          "edited cloth reference must invalidate cache and fail its mismatched edge check");
    auto fitRecipe = dir / "fit.forge";
    write(fitRecipe, R"(asset fit {
        cloth = box([20cm, 20cm, 1cm], bevel:0m)
        body = transform(box([40cm, 40cm, 2cm], bevel:0m), translation:[0m,0m,-10cm])
        closer = cloth_cut(cloth, collider:body, guides:"fit.json")
        show closer
    })");
    write(dir / "fit.json", R"({"version":1,"node":"cloth","operations":[
        {"type":"body_clearance","body":"body","clearance_m":0.05,"max_move_m":0.08,
         "anchors":[{"anchor_m":[-0.1,-0.1,-0.005],"radius_m":0.03}]}
    ]})");
    auto fittedRecipe = buildRecipe(fitRecipe.string());
    check(meshBounds(fittedRecipe.assets.at("closer").mesh).minimum.z < -.039,
          "cloth_cut must fit the garment to its named recipe collider");
    auto frayRecipe = dir / "loose.forge";
    write(frayRecipe, R"(asset fabric { cloth = box([20cm, 20cm, 1cm], bevel:0m)
         yarn = cloth_fray(cloth, guides:"fray.json")
         show cloth,yarn })");
    J roots = {{"name", "loose hem"},        {"path_m", {{-.07, -.1, .005}, {.07, -.1, .005}}},
               {"direction", {0., -1., .1}}, {"spacing_m", .008},
               {"length_m", {.01, .025}},    {"radius_m", {.0008, .002}},
               {"max_snap_m", .002}};
    J fray = {{"version", 1}, {"seed", 27}, {"groups", {roots}}};
    write(dir / "fray.json", fray.dump());
    auto frayed = buildRecipe(frayRecipe.string()), cachedFray = buildRecipe(frayRecipe.string());
    const auto& yarn = frayed.assets.at("yarn").mesh;
    check(yarn.triangles.size() > frayed.assets.at("cloth").mesh.triangles.size() &&
              yarn.vertexColors == cachedFray.assets.at("yarn").mesh.vertexColors,
          "fray recipe must emit separate yarn geometry and retain its shade on cache hits");
    fray["groups"][0]["spacing_m"] = .025;
    write(dir / "fray.json", fray.dump());
    check(buildRecipe(frayRecipe.string()).assets.at("yarn").mesh.triangles.size() <
              yarn.triangles.size(),
          "changes to strand spacing must invalidate the cached fray geometry");
    auto sculptFile = dir / "stone.forge";
    write(sculptFile, "asset granite {\n rock = ground(stone([60cm, 40cm, 50cm], seed: 27, detail: "
                      "25mm, weathering: .8))\n show rock\n}");
    auto sculpt = buildRecipe(sculptFile.string());
    auto measured = inspect(sculpt.assets.at(sculpt.outputs.front()).mesh);
    check(measured.watertight && std::abs(measured.minimum.y) < 1e-6 && measured.triangles > 500,
          "stone language node lost solid/grounding semantics");
    check(rejects("asset a { b=stone([1m,1m,1m],detail:1s); show b }"),
          "stone detail accepted a time unit");
    auto file = dir / "test.forge";
    std::string recipe =
        "asset cached {\n post = ground(raw)\n raw = box([.2m, 1m, .2m])\n beam = box([1m, .2m, "
        ".2m])\n mount beam.bottom -> post.top flush as placed\n require contact(placed.bottom, "
        "post.top) <= .1mm\n show post, placed\n}\n";
    write(file, recipe);
    auto first = buildRecipe(file.string());
    auto warm = buildRecipe(file.string());
    for (auto& node : warm.report["nodes"])
        check(node["cache"] == "hit", "warm build not cached");
    auto cacheKey = warm.report.at("nodes").back().at("key").get<std::string>();
    auto cacheFile = dir / ".forge-cache" / (cacheKey + ".json");
    const auto validRecord = J::parse(std::ifstream(cacheFile));
    for (bool corruptShard : {false, true}) {
        auto record = validRecord;
        auto& asset = record.at("asset");
        auto broken = asset;
        broken.at("triangles").at(0) = asset.at("positions").size();
        if (corruptShard)
            asset["shards"] = J::array({broken});
        else
            asset = std::move(broken);
        write(cacheFile, record.dump());
        bool rejected = false;
        try {
            buildRecipe(file.string());
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()) == "triangle index outside mesh";
        }
        check(rejected, "invalid cached geometry accepted");
    }
    write(cacheFile, validRecord.dump());
    recipe.replace(recipe.find(".2m, 1m"), 7, ".2m, 2m");
    write(file, recipe);
    auto changed = buildRecipe(file.string());
    bool beamHit = false, placedRebuilt = false;
    for (auto& node : changed.report["nodes"]) {
        if (node["id"] == "beam")
            beamHit = node["cache"] == "hit";
        if (node["id"] == "placed")
            placedRebuilt = node["cache"] == "rebuilt";
    }
    check(beamHit && placedRebuilt, "dependency invalidation incorrect");
    write(file, "asset cycle { a = union(b); b = union(a); show a }");
    bool cycle = false;
    try {
        buildRecipe(file.string());
    } catch (const std::exception& e) {
        cycle = std::string(e.what()).find("cycle") != std::string::npos;
    }
    check(cycle, "DAG cycle not detected");
    glbFixture(dir / "animated.glb");
    auto rest = importGLB((dir / "animated.glb").string());
    auto middle = importGLB((dir / "animated.glb").string(), "raise", .5);
    check(std::abs(middle.mesh.positions[0].y - rest.mesh.positions[0].y - .5) < 1e-6,
          "native skin animation sampling failed");
    check(std::abs(middle.sockets.at("node.joint").position.y - .5) < 1e-6,
          "animated socket mismatch");
    prepareGLB((dir / "animated.glb").string(), (dir / "normalized.glb").string(), 2);
    auto normalized = importGLB((dir / "normalized.glb").string(), "raise", .5);
    check(std::abs(normalized.mesh.positions[0].y - 1) < 1e-6,
          "normalization broke skin/animation");
    write(dir / "asset.json",
          J({{"id", "test"}, {"reference", "unused.png"}, {"stages", J::object()}}).dump());
    auto plan =
        tripoStage({{"manifest", (dir / "asset.json").string()}, {"stage", "model"}}, "unused");
    check(plan["execute"] == false && plan["new_paid_calls"] == 1 && plan["paid_calls_executed"] == 0,
          "provider planning submitted a task");
    bool blocked = false;
    try {
        tripoStage(
            {{"manifest", (dir / "asset.json").string()}, {"stage", "model"}, {"execute", true}},
            "unused");
    } catch (...) {
        blocked = true;
    }
    check(blocked, "new paid task submitted without explicit budget");
    check(!fs::exists(dir / "model/dispatch.json"), "dry run created dispatch");

    // Emulate another process between claiming the asset and publishing its dispatch.
    // The second caller has no paid budget, even if it accidentally skips the lock.
    std::future<std::string> follower;
    {
        DirectoryLock writer(dir);
        std::promise<void> entered;
        auto started = entered.get_future();
        follower = std::async(std::launch::async, [&] {
            entered.set_value();
            try {
                tripoStage({{"manifest", (dir / "asset.json").string()},
                            {"stage", "model"}, {"execute", true}}, "unused");
            } catch (const std::exception& error) {
                return std::string(error.what());
            }
            return std::string();
        });
        started.wait();
        check(follower.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout,
              "concurrent provider caller read an uncommitted dispatch");
        fs::create_directories(dir / "model");
        write(dir / "model/dispatch.json", R"({"status":"submission_started"})");
    }
    check(follower.get().find("ambiguous prior submission") != std::string::npos,
          "concurrent provider caller failed to respect the prior submission");
    fs::remove_all(dir);
    std::cout << "PASS: language diagnostics/units, sockets, spatial checks, material provenance, "
                 "DAG caching/invalidation/cycles, native GLB skin animation/normalization, "
                 "provider dry run/budget\n";
}
