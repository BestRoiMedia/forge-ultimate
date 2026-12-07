#include "GlbEdit.hpp"
#include "PngWrite.hpp"
#include "forge/ReferenceCompleteness.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using J = nlohmann::json;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Build a watertight closed capsule/sphere mesh with deliberate flat-fill UV region, missing AO, and spiky clay vertices.
void writeFlawedTestGLB(const std::string& path) {
    constexpr int nU = 36, nV = 24;
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> pos, nrm, uv;
    std::vector<uint32_t> idx;

    // Grid of (nV + 1) x (nU + 1) with seam-welded polar caps and realistic concave waist crease (for real AO variance!)
    for (int iv = 0; iv <= nV; ++iv) {
        const double tv = double(iv) / double(nV);
        const double theta = tv * kPi;
        const double st = std::sin(theta), ct = std::cos(theta);
        // Pinched hourglass + flange ridge produces true concave BVH AO pockets
        const double rBase = 0.24 + 0.10 * std::cos(4.0 * theta);
        for (int iu = 0; iu <= nU; ++iu) {
            const double tu = double(iu) / double(nU);
            const double phi = tu * 2.0 * kPi;
            double r = rBase;
            // Deliberate jagged needle clay spikes on one flank (iu = 10..14, iv = 11..13)
            if ((iv == 11 || iv == 13) && (iu == 10 || iu == 12 || iu == 14)) r += 0.16;
            if (iv == 12 && (iu == 11 || iu == 13)) r -= 0.13;
            const double x = r * st * std::cos(phi);
            const double y = 0.90 + 0.85 * (-ct);
            const double z = r * st * std::sin(phi);
            pos.insert(pos.end(), {float(x), float(y), float(z)});
            const double nx = st * std::cos(phi), ny = -ct, nz = st * std::sin(phi);
            nrm.insert(nrm.end(), {float(nx), float(ny), float(nz)});
            uv.insert(uv.end(), {float(tu), float(tv)});
        }
    }
    const int stride = nU + 1;
    for (int iv = 0; iv < nV; ++iv) {
        for (int iu = 0; iu < nU; ++iu) {
            const uint32_t a = uint32_t(iv * stride + iu);
            const uint32_t b = uint32_t(iv * stride + iu + 1);
            const uint32_t c = uint32_t((iv + 1) * stride + iu);
            const uint32_t d = uint32_t((iv + 1) * stride + iu + 1);
            if (iv > 0) idx.insert(idx.end(), {a, b, d});
            if (iv + 1 < nV) idx.insert(idx.end(), {a, d, c});
        }
    }

    // 256x256 texture: upper half (v < 0.5) has strong crisp organic grain; lower half (v >= 0.5) is dead-flat color mush!
    constexpr int T = 256;
    std::vector<uint8_t> rgba(size_t(T) * size_t(T) * 4, 255);
    for (int y = 0; y < T; ++y) {
        for (int x = 0; x < T; ++x) {
            const size_t o = (size_t(y) * size_t(T) + size_t(x)) * 4;
            if (y < T / 2) {
                uint32_t h = uint32_t(x) * 374761393u ^ uint32_t(y) * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                const int n = int(h & 63u) - 32;
                const int wave = int(std::lround(18.0 * std::sin(0.45 * x) * std::cos(0.35 * y)));
                rgba[o + 0] = uint8_t(std::clamp(112 + n + wave, 18, 235));
                rgba[o + 1] = uint8_t(std::clamp(102 + n + wave, 18, 235));
                rgba[o + 2] = uint8_t(std::clamp(88 + n + wave, 18, 235));
            } else {
                // Deliberate completely flat color-filled region!
                rgba[o + 0] = 108;
                rgba[o + 1] = 100;
                rgba[o + 2] = 92;
            }
            rgba[o + 3] = 255;
        }
    }

    forge::glbedit::Editor ed;
    ed.json["images"] = J::array({{{"name", "albedo"}, {"mimeType", "image/png"}}});
    ed.replaceImage(0, forge::detail::png(T, T, 4, 8, rgba), "image/png");
    ed.json["textures"] = J::array({{{"source", 0}}});
    // Deliberately omit occlusionTexture & normalTexture so complete-audit detects missing AO!
    ed.json["materials"] = J::array({{
        {"name", "test_mat"},
        {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", 0}}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.78}}},
    }});
    J prim = {
        {"attributes",
         {{"POSITION", ed.addFloats(pos, "VEC3", 34962, true)},
          {"NORMAL", ed.addFloats(nrm, "VEC3", 34962)},
          {"TEXCOORD_0", ed.addFloats(uv, "VEC2", 34962)}}},
        {"indices", ed.addIndices(idx, pos.size() / 3)},
        {"material", 0},
    };
    ed.json["meshes"] = J::array({{{"name", "shape"}, {"primitives", J::array({prim})}}});
    ed.json["nodes"] = J::array({{{"name", "shape"}, {"mesh", 0}}});
    ed.json["scenes"][0]["nodes"] = J::array({0});
    ed.write(path);
}

} // namespace

int main(int argc, char** argv) {
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge_completeness_audit_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);

    const std::string flawedGlb = (work / "flawed.glb").string();
    const std::string fixedGlb = (work / "fixed.glb").string();
    writeFlawedTestGLB(flawedGlb);

    // 1. Single-pass audit must catch flat fill, missing AO, write all 4 contact sheets, and flag ready_for_user == false.
    forge::CompletenessOptions auditOpt;
    auditOpt.passes = 1;
    auditOpt.tileSizePx = 128;
    auditOpt.outDir = (work / "audit1").string();
    const J rep1 = forge::auditAndCompleteModel(flawedGlb, auditOpt);
    check(rep1.value("ok", false), "pass-1 ok");
    check(rep1.value("schema", "") == "forge.complete-audit/1", "schema");
    check(rep1.at("corners").size() == 24, "24 corners evaluated");
    check(!rep1.value("ready_for_user", true), "flawed model must NOT be ready_for_user");
    const double flat1 = rep1["gates"]["flat_fill_fraction"]["value"].get<double>();
    check(flat1 > 0.10, "detected flat color-filled area (got " + std::to_string(flat1) + ")");
    check(!rep1["material_maps"]["has_occlusion_texture"].get<bool>(), "detected missing occlusionTexture");
    check(rep1.contains("agent_walkthrough") && rep1["agent_walkthrough"]["contact_sheets"].size() == 4, "agent_walkthrough lists 4 sheets");
    for (const char* nm : {"sheet_A_top_head.png", "sheet_B_extremities.png", "sheet_C_core_pockets.png", "sheet_D_rear_base.png", "completeness-report.json"}) {
        check(fs::exists(fs::path(auditOpt.outDir) / nm), std::string("expected artifact ") + nm);
    }

    // 2. Multi-pass audit + targeted auto-repair must bake real BVH AO, repaint flat texels, polish spikes, and keep mesh clean!
    forge::CompletenessOptions repairOpt;
    repairOpt.passes = 2;
    repairOpt.tileSizePx = 128;
    repairOpt.outDir = (work / "audit2").string();
    repairOpt.fixOutPath = fixedGlb;
    const J rep2 = forge::auditAndCompleteModel(flawedGlb, repairOpt);
    check(rep2.value("ok", false), "pass-2 ok");
    check(rep2.value("passes_run", 0) == 2, "ran 2 passes");
    check(fs::exists(fixedGlb), "wrote repaired GLB");
    const J& fixInfo = rep2["pass_history"][0]["repair"];
    check(fixInfo.value("ao_baked", false), "baked real BVH AO");
    check(fixInfo.value("flat_texels_repainted", size_t(0)) > 100, "repainted flat texels from harvested swatch");
    check(fixInfo.value("clay_vertices_polished", size_t(0)) > 0, "polished spiky clay vertices");

    const double flat2 = rep2["gates"]["flat_fill_fraction"]["value"].get<double>();
    check(flat2 < flat1 * 0.5, "flat_fill_fraction dropped dramatically (" + std::to_string(flat1) + " -> " + std::to_string(flat2) + ")");
    check(rep2["material_maps"]["has_occlusion_texture"].get<bool>(), "repaired model has occlusionTexture");
    check(rep2["material_maps"]["ao_std"].get<double>() > 0.015, "repaired model has non-constant 3D BVH AO");
    check(rep2["mesh"]["clean"].get<bool>(), "repaired mesh stayed watertight with 0 holes/open/non-manifold/flipped/zero-area");

    std::cout << "completeness_audit_contract OK (flat_fill " << flat1 << " -> " << flat2
              << ", ao_std " << rep2["material_maps"]["ao_std"] << ")\n";
    return 0;
}
