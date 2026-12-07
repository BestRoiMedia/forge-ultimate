#include "forge/ClothFray.hpp"
#include <cmath>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>

namespace {
using J = nlohmann::json;
void check(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}

double gap(forge::Vec3 a, forge::Vec3 b) { return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z); }

void closed(const forge::Mesh& mesh) {
    std::map<std::pair<uint32_t, uint32_t>, int> winding, count;
    for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
        for (size_t c = 0; c < 3; ++c) {
            uint32_t a = mesh.triangles[i + c], b = mesh.triangles[i + (c + 1) % 3];
            auto edge = std::minmax(a, b);
            winding[edge] += a < b ? 1 : -1;
            ++count[edge];
        }
    }
    for (auto [edge, uses] : count)
        check(uses == 2 && winding[edge] == 0, "strand wall or cap is open or reversed");
}

void run() {
    forge::Mesh garment;
    garment.positions = {{0, 0, 0}, {.10, 0, 0}, {.10, .10, 0}, {0, .10, 0}};
    garment.triangles = {0, 1, 2, 0, 2, 3};
    J group = {{"name", "left"},
               {"path_m", {{.003, .001, .0006}, {.097, .001, .0006}}},
               {"direction", {0, -1, 0}},
               {"spacing_m", .006},
               {"max_snap_m", .001},
               {"length_m", {.004, .013}},
               {"radius_m", {.00025, .00075}}};
    J guide = {{"version", 1}, {"seed", 17}, {"report_roots", true}, {"groups", {group}}};
    J report;
    auto first = forge::makeClothFray(garment, guide, &report);
    std::vector<forge::ClothFrayRoot> contacts;
    auto second = forge::makeClothFray(garment, guide, nullptr, &contacts);
    closed(first);
    check(first.triangles == second.triangles && first.vertexColors == second.vertexColors,
          "same seed changed mesh data");
    for (size_t i = 0; i < first.positions.size(); ++i)
        check(gap(first.positions[i], second.positions[i]) == 0, "position is nondeterministic");
    const size_t count = report.at("strand_count");
    check(count == 16 && first.vertexColors.size() == first.positions.size(),
          "unexpected count or missing colors");
    check(std::abs(report.at("max_root_snap_m").get<double>() - .0006) < 1e-10,
          "wrong registration residual");
    const auto& roots = report.at("groups").at(0).at("roots");
    check(roots.size() == count && contacts.size() == count, "missing attachment records");
    for (size_t i = 0; i < count; ++i) {
        const auto& r = roots[i];
        const auto face = r.at("triangle").get<size_t>();
        const auto& contact = contacts[i];
        check(contact.face == face && contact.firstVertex == i * contact.vertexCount &&
                  contact.firstIndex == i * contact.indexCount &&
                  contact.bary == r["barycentric"].get<std::array<double, 3>>(),
              "typed registration lost original topology or strand ranges");
        forge::Vec3 expected{};
        for (size_t k = 0; k < 3; ++k) {
            auto p = garment.positions[garment.triangles[3 * face + k]];
            auto weight = r.at("barycentric")[k].get<double>();
            expected.x += p.x * weight;
            expected.y += p.y * weight;
            expected.z += p.z * weight;
        }
        check(gap(expected, {r["root_m"][0], r["root_m"][1], r["root_m"][2]}) < 1e-12,
              "root is not registered on its reported triangle");
        size_t start = i * first.positions.size() / count;
        check(first.positions[start].z < 0 &&
                  std::abs(first.positions[start].z + r["inset_m"].get<double>()) < 1e-12,
              "root cap must extend inside the source sheet");
    }
    guide["seed"] = 19;
    auto other = forge::makeClothFray(garment, guide);
    check(gap(first.positions[0], other.positions[0]) > 1e-8, "seed did not affect distribution");
    auto rejected = [&](J invalid) {
        try {
            forge::makeClothFray(garment, invalid);
        } catch (const std::exception&) {
            return;
        }
        throw std::runtime_error("invalid fray guide was accepted");
    };
    auto bad = guide;
    bad["groups"][0]["max_snap_m"] = .0001;
    rejected(bad);
    bad = guide;
    bad["color_linear"] = {1.2, 0, 0};
    rejected(bad);
    bad = guide;
    bad["groups"][0]["ribbon_ratio"] = 0;
    rejected(bad);
    bad = guide;
    bad["groups"].push_back(group);
    rejected(bad);
    bad = guide;
    bad["roughness"] = -.1;
    rejected(bad);
    // Two valid path endpoints on separated surfaces do not authorize a bridge
    // of detached fibers through the gap.
    forge::Mesh islands = garment;
    for (auto p : garment.positions)
        islands.positions.push_back({p.x + .4, p.y, p.z});
    for (auto k : garment.triangles)
        islands.triangles.push_back(k + 4);
    bad = guide;
    bad["groups"][0]["path_m"] = {{.05, .01, 0}, {.45, .01, 0}};
    bool bridge = false;
    try {
        forge::makeClothFray(islands, bad);
    } catch (const std::exception&) {
        bridge = true;
    }
    check(bridge, "detached fibers between islands must be rejected");
}
} // namespace
int main() {
    try {
        run();
        std::cout << "Cloth fray geometry passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
