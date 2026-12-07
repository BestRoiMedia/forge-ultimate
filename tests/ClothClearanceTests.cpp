#include "forge/ClothClearance.hpp"
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
using J = nlohmann::json;

namespace {
void expect(bool v, const char* why) {
    if (!v)
        throw std::runtime_error(why);
}
void near(double a, double b, double e, const char* why) { expect(std::abs(a - b) < e, why); }
void test() {
    // The anchor projects into the interior of a large triangle. Nearest-vertex
    // approximations would misreport its distance by over a metre.
    forge::Mesh body;
    body.positions = {{-2, -1, 0}, {2, -1, 0}, {0, 2, 0}};
    body.triangles = {0, 1, 2};
    forge::Mesh cloth;
    cloth.positions = {{0, 0, .10}, {.01, 0, .10}, {0, .01, .10}, {.5, .5, .10}};
    cloth.triangles = {0, 1, 2, 1, 3, 2};
    cloth.faceMaterials = {"fabric", "fabric"};
    J guide = {{"type", "body_clearance"},
               {"body", "body"},
               {"clearance_m", .01},
               {"max_move_m", .12},
               {"anchors", {{{"anchor_m", {0, 0, .10}}, {"radius_m", .2}}}}};
    J report;
    auto out = forge::fitClothClearance(cloth, body, guide, &report);
    near(out.positions[0].z, .01, 1e-8, "anchor at requested true surface distance");
    near(out.positions[3].z, .10, 1e-8, "position outside the brush must remain fixed");
    expect(out.triangles == cloth.triangles && out.faceMaterials == cloth.faceMaterials,
           "metadata preserved");
    near(report["controls"][0]["before_m"], .10, 1e-8, "initial clearance in metres");
    near(report["controls"][0]["after_m"], .01, 1e-8, "measured final clearance");
    guide["max_move_m"] = .025;
    auto limited = forge::fitClothClearance(cloth, body, guide);
    near(limited.positions[0].z, .075, 1e-8, "travel cap respected");
    guide["max_move_m"] = .2;
    guide["direction"] = {.6, 0, -.8};
    auto directed = forge::fitClothClearance(cloth, body, guide);
    near(directed.positions[0].z, .01, 1e-6,
         "directional proximity solved against true triangle distance");
    expect(directed.positions[0].x > 0.06, "control follows requested direction");
    guide["anchors"][0]["clearance_m"] = .032;
    auto graded = forge::fitClothClearance(cloth, body, guide);
    near(graded.positions[0].z, .032, 1e-6, "per-anchor clearance preserves curl at free tips");
    guide["direction"] = {0, 0, 1};
    bool bad = false;
    try {
        forge::fitClothClearance(cloth, body, guide);
    } catch (const std::invalid_argument&) {
        bad = true;
    }
    expect(bad, "direction away from body should be rejected");
}
} // namespace
int main() {
    try {
        test();
        std::cout << "cloth clearance tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
