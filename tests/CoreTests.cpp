#include "forge/Core.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
int main() {
    auto beam = forge::box({.24, 3.8, .24});
    auto before = forge::inspect(beam);
    check(before.watertight, "beam is not watertight");
    check(std::abs(before.volume - .24 * 3.8 * .24) < 1e-7, "beam dimensions wrong");
    auto [a, b] = forge::split(beam, {0, 1, 0}, .3);
    auto x = forge::inspect(a), y = forge::inspect(b);
    check(x.watertight && y.watertight, "cut leaked");
    check(std::abs(x.volume + y.volume - before.volume) < 1e-6, "cut changed solid volume");
    check(a.cutFaces.size() && b.cutFaces.size(), "cut cap metadata absent");
    auto mortise =
        forge::subtractBox(forge::box({.24, 3.8, .24}, .006), {.0912, .418, .288}, {0, 1.216, 0});
    check(forge::inspect(mortise).volume < before.volume, "joinery has no physical cavity");
    auto notch = forge::subtractBox(beam, {.2, .05, .2}, {.1, 0, .1});
    check(forge::inspect(notch).volume < before.volume, "notch didn't remove material");
    auto square = forge::extrude({{-.1, -.1}, {.1, -.1}, {.1, .1}, {-.1, .1}}, 1.5, 8, 15, 1);
    check(std::abs(forge::inspect(square).volume - .06) < .001, "extrusion volume");
    auto sleeve = forge::revolve({{.2, 0}, {.3, 0}, {.3, 1}, {.2, 1}}, 64, 360);
    check(std::abs(forge::inspect(sleeve).volume - 3.141592653589793 * .05) < .002,
          "hollow revolution volume");
    auto cube = forge::box({1, 1, 1});
    auto bark = forge::painted(cube, "bark");
    auto tangent = forge::split(bark, {0, 1, 0}, .5);
    check(tangent.first.triangles.empty() && tangent.second.faceMaterials == bark.faceMaterials &&
              tangent.second.cutFaces == bark.cutFaces,
          "exterior-only contact marked a false cut");
    auto foil = forge::painted(forge::box({.1, .000008, .1}), "foil");
    auto throughFoil = forge::split(foil, {0, 1, 0}, 0);
    for (const auto* part : {&throughFoil.first, &throughFoil.second}) {
        bool sawCut = false;
        for (size_t t = 0; t < part->cutFaces.size(); ++t) {
            if (!part->cutFaces[t])
                continue;
            sawCut = true;
            for (int k = 0; k < 3; ++k)
                check(std::abs(part->positions[part->triangles[3 * t + k]].y) < 1e-9,
                      "exterior within 10 microns of plane was relabeled as a cut");
        }
        check(sawCut, "split failed to tag its interior");
    }
    auto moved = forge::transformed(cube, {.5, 0, 0});
    check(std::abs(forge::inspect(forge::booleanOp(cube, moved, "union")).volume - 1.5) < 1e-6,
          "union volume");
    check(std::abs(forge::inspect(forge::booleanOp(cube, moved, "intersect")).volume - .5) < 1e-6,
          "intersection volume");
    auto reflected = forge::mirrored(forge::transformed(cube, {2, 0, 0}), {1, 0, 0});
    check(forge::inspect(reflected).maximum.x < -1.49, "mirror orientation");
    bool rejected = false;
    try {
        forge::split(beam, {0, 0, 0}, 0);
    } catch (...) {
        rejected = true;
    }
    check(rejected, "invalid plane accepted");
    auto rock = forge::sculptStone({.8, .6, .7}, 37, .035, .8);
    auto rockStats = forge::inspect(rock);
    check(rockStats.watertight && rockStats.volume > .05 && rockStats.triangles > 500,
          "stone field is not a detailed closed solid");
    auto again = forge::sculptStone({.8, .6, .7}, 37, .035, .8);
    check(rock.triangles == again.triangles && rock.positions.size() == again.positions.size(),
          "stone seed is not deterministic");
    for (size_t i = 0; i < rock.positions.size(); i++)
        check(rock.positions[i].x == again.positions[i].x &&
                  rock.positions[i].y == again.positions[i].y &&
                  rock.positions[i].z == again.positions[i].z,
              "stone positions changed for identical seed");
    auto rockCut = forge::split(rock, {0, 1, 0}, .02);
    auto r1 = forge::inspect(rockCut.first), r2 = forge::inspect(rockCut.second);
    check(r1.watertight && r2.watertight &&
              std::abs(r1.volume + r2.volume - rockStats.volume) < 1e-5,
          "sculpted stone cut leaked or changed volume");
    rejected = false;
    try {
        forge::sculptStone({1, 1, 1}, 1, .000001, .5);
    } catch (...) {
        rejected = true;
    }
    check(rejected, "unbounded stone voxel allocation accepted");
    std::cout << "PASS: solid construction, mortise, notch, watertight cut, volume conservation, "
                 "invalid input\n";
}
