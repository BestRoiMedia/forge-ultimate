#include "forge/ClothLayer.hpp"
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using Json = nlohmann::json;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void rejects(const Json& guide, const std::string& hint) {
    try {
        forge::makeClothLayer(guide);
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()).find(hint) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error("accepted invalid guide: " + hint);
}
void check() {
    Json patch = {{"version", 1},
                  {"thickness_m", .008},
                  {"along_steps", 2},
                  {"across_steps", 3},
                  {"rows", {{{0, 0, 0}, {1, 0, 0}}, {{0, 2, 0}, {1, 2, 0}}}}};
    auto mesh = forge::makeClothLayer(patch);
    auto flat = forge::inspect(mesh);
    require(flat.watertight && flat.components == 1, "open sheet must have four closed hems");
    require(flat.vertices == 24 && flat.triangles == 44, "open patch sampling contract");
    require(std::abs(flat.volume - .016) < 1e-7, "uniform sheet thickness, winding and area");
    require(std::abs(mesh.positions[0].z + .004) < 1e-9,
            "positive face follows along cross across");
    require(std::abs(mesh.positions[11].x - 1) < 1e-9 && std::abs(mesh.positions[11].y - 2) < 1e-9,
            "positive layer is row-major and interpolates endpoints");

    Json folded = patch;
    folded["rows"] = {{{0, 0, 0}, {.04, 0, .025}, {.06, 0, .002}, {.14, 0, 0}},
                      {{0, .16, 0}, {.06, .16, .04}, {.077, .16, .004}, {.14, .16, 0}},
                      {{0, .23, 0}, {.04, .23, .025}, {.06, .23, .002}, {.14, .23, 0}}};
    folded["thickness_m"] = .001;
    auto cloth = forge::makeClothLayer(folded);
    auto metrics = forge::inspect(cloth);
    require(metrics.watertight && metrics.components == 1, "curved fold should remain solid");
    const size_t width = 10, half = cloth.positions.size() / 2;
    for (size_t i = 0; i < half; ++i) {
        auto a = cloth.positions[i], b = cloth.positions[half + i];
        require(std::abs(std::hypot(a.x - b.x, a.y - b.y, a.z - b.z) - .001) < 1e-12,
                "offset must preserve thickness through crests and valleys");
    }
    size_t crest = 2 * width + 3;
    auto crestHeight = (cloth.positions[crest].z + cloth.positions[half + crest].z) * .5;
    require(std::abs(crestHeight - .04) < 1e-12, "surface must pass through authored fold crests");

    Json sleeve = patch;
    sleeve["closed_across"] = true;
    sleeve["rows"] = {{{1, 0, 0}, {0, 0, 1}, {-1, 0, 0}, {0, 0, -1}},
                      {{1, 1, 0}, {0, 1, 1}, {-1, 1, 0}, {0, 1, -1}}};
    auto tube = forge::makeClothLayer(sleeve);
    auto wrapped = forge::inspect(tube);
    require(wrapped.watertight && wrapped.components == 1 && wrapped.volume > 0,
            "closed sheet and cuffs");
    require(wrapped.vertices == 72 && wrapped.triangles == 144,
            "closed seam has one index per side");
    // A hollow sleeve intersects a horizontal plane in an inner and an outer loop.
    auto rotated = forge::transformed(tube, {}, {90, 0, 0});
    require(forge::slice(rotated, .5).size() == 2, "sleeve lumen must remain open");

    Json span = {
        {"from_col", 0}, {"to_col", 2}, {"low_at", .25}, {"top_sag_m", 0.}, {"hem_sag_m", .12}};
    Json hanging = patch;
    hanging["rows"] = {{{0, .3, 0}, {.25, .3, 0}, {1, .3, 0}}, {{0, 0, 0}, {.25, 0, 0}, {1, 0, 0}}};
    hanging["across_steps"] = 4;
    hanging["drape_spans"] = nlohmann::json::array({span});
    auto draped = forge::makeClothLayer(hanging);
    auto midY = [](const forge::Mesh& m, size_t i) {
        return .5 * (m.positions[i].y + m.positions[m.positions.size() / 2 + i].y);
    };
    require(std::abs(midY(draped, 4) - .3) < 1e-12,
            "upper rail stays free of sag when top_sag_m is zero");
    require(std::abs(midY(draped, 18)) < 1e-12 && std::abs(midY(draped, 26)) < 1e-12,
            "support columns retain their authored heights");
    require(std::abs(midY(draped, 22) + .12) < 1e-12,
            "low point follows physical arc length with nonuniform guide spacing");
    require(std::abs(midY(draped, 13) - .09) < 1e-12,
            "drop varies across the sheet from top to hem");

    // Periodic supports span either side of the seam, leaving the far side alone.
    auto ringGuide = sleeve;
    ringGuide["drape_spans"] = {
        {{"from_col", 3}, {"to_col", 1}, {"top_sag_m", .1}, {"hem_sag_m", .12}}};
    auto ring = forge::makeClothLayer(ringGuide);
    require(std::abs(midY(ring, 0) - midY(tube, 0) + .1) < 1e-12, "span crosses periodic seam");
    for (size_t k : {3u, 6u, 9u})
        require(std::abs(midY(ring, k) - midY(tube, k)) < 1e-12,
                "closed span support and rear side stay fixed");

    auto badSpan = hanging;
    badSpan["drape_spans"][0]["from_col"] = 2;
    rejects(badSpan, "distinct support");
    badSpan = hanging;
    badSpan["drape_spans"][0]["low_at"] = 1.;
    rejects(badSpan, "strictly between");
    badSpan = hanging;
    badSpan["drape_spans"][0]["hem_sag_m"] = -1.;
    rejects(badSpan, "nonnegative");

    auto invalid = patch;
    invalid["rows"][0][0] = {1, 2};
    rejects(invalid, "rows[0][0]");
    invalid = sleeve;
    invalid["rows"][0][3] = invalid["rows"][0][0];
    rejects(invalid, "duplicate");
    invalid = patch;
    invalid["rows"][1] = invalid["rows"][0];
    rejects(invalid, "collapsed");
    invalid = patch;
    invalid["along_steps"] = 1.2;
    rejects(invalid, "along_steps");
    invalid = sleeve;
    invalid["thickness_m"] = 3;
    rejects(invalid, "inverted");
}
} // namespace
int main() {
    try {
        check();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
