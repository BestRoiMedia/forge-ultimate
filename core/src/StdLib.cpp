#include "forge/StdLib.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

static std::string stripStdPrefix(const std::string& s) {
    if (s.rfind("std.", 0) == 0) {
        return s.substr(4);
    }
    if (s.rfind("std::", 0) == 0) {
        return s.substr(5);
    }
    return s;
}

bool lookupStdConstant(const std::string& qualified, double& outValue, std::string& outDimension) {
    static const std::map<std::string, std::pair<double, std::string>> kConstants = {
        {"human.height", {1.75, "length"}},
        {"human.eye_height", {1.63, "length"}},
        {"human.shoulder_width", {0.46, "length"}},
        {"human.hip_width", {0.36, "length"}},
        {"human.arm_reach", {0.72, "length"}},
        {"human.door_min", {2.03, "length"}},
        {"human.door_width", {0.90, "length"}},
        {"human.corridor_min", {1.20, "length"}},
        {"human.stair_riser", {0.18, "length"}},
        {"human.stair_tread", {0.28, "length"}},
        {"human.seat_height", {0.45, "length"}},
        {"human.table_height", {0.75, "length"}},
        {"human.counter_height", {0.90, "length"}},
        {"human.railing_height", {1.05, "length"}},
        {"human.grip", {0.034, "length"}},
        {"human.grip_diameter", {0.034, "length"}},
        {"human.grip_radius", {0.017, "length"}},
        {"human.capsule_radius", {0.30, "length"}},
        {"human.step_max", {0.22, "length"}},
        {"joinery.clearance", {0.0002, "length"}},
        {"joinery.bevel_fine", {0.002, "length"}},
        {"joinery.bevel_timber", {0.004, "length"}},
        {"joinery.bevel_stone", {0.008, "length"}},
        {"joinery.tatami_length", {1.91, "length"}},
        {"joinery.tatami_width", {0.955, "length"}},
        {"joinery.tatami_thickness", {0.055, "length"}},
        {"joinery.shoji_height", {1.82, "length"}},
        {"joinery.shoji_width", {0.91, "length"}},
        {"joinery.yamato", {proportions::kYamato, ""}},
        {"ratio.phi", {proportions::kPhi, ""}},
        {"ratio.golden", {proportions::kPhi, ""}},
        {"ratio.inv_phi", {proportions::kInvPhi, ""}},
        {"ratio.phi_conjugate", {proportions::kInvPhi, ""}},
        {"ratio.silver", {proportions::kSilver, ""}},
        {"ratio.inv_silver", {proportions::kInvSilver, ""}},
        {"ratio.yamato", {proportions::kYamato, ""}},
        {"ratio.golden_angle", {proportions::kGoldenAngleDeg, "angle"}},
        {"ratio.silver_angle", {proportions::kSilverAngleDeg, "angle"}},
        {"ratio.pi", {proportions::kPi, ""}},
        {"PHI", {proportions::kPhi, ""}},
        {"INV_PHI", {proportions::kInvPhi, ""}},
        {"SILVER", {proportions::kSilver, ""}},
        {"INV_SILVER", {proportions::kInvSilver, ""}},
        {"YAMATO", {proportions::kYamato, ""}},
        {"GOLDEN_ANGLE", {proportions::kGoldenAngleDeg, "angle"}},
        {"SILVER_ANGLE", {proportions::kSilverAngleDeg, "angle"}},
        {"PI", {proportions::kPi, ""}},
    };
    auto key = stripStdPrefix(qualified);
    auto it = kConstants.find(key);
    if (it == kConstants.end()) {
        return false;
    }
    outValue = it->second.first;
    outDimension = it->second.second;
    return true;
}

static std::vector<std::vector<double>> regularPolygon(int sides, double radius) {
    std::vector<std::vector<double>> pts;
    const double twoPi = 6.283185307179586;
    for (int i = 0; i < sides; i++) {
        double a = twoPi * double(i) / double(sides);
        pts.push_back({radius * std::cos(a), radius * std::sin(a)});
    }
    return pts;
}

bool lookupStdProfile(const std::string& qualified, std::vector<std::vector<double>>& outProfile) {
    auto key = stripStdPrefix(qualified);
    if (key == "profiles.blade") {
        // Shinogi-zukuri katana cross-section (32mm blade width, 7mm spine thickness)
        outProfile = {{0.0, -0.016},    {0.0022, -0.006}, {0.0035, 0.008},  {0.0028, 0.016},
                      {-0.0028, 0.016}, {-0.0035, 0.008}, {-0.0022, -0.006}};
        return true;
    }
    if (key == "profiles.ibeam") {
        // 20cm x 20cm structural I-beam with 2.4cm flanges and 2cm web
        outProfile = {{-0.10, -0.10}, {0.10, -0.10},  {0.10, -0.076},  {0.01, -0.076},
                      {0.01, 0.076},  {0.10, 0.076},  {0.10, 0.10},    {-0.10, 0.10},
                      {-0.10, 0.076}, {-0.01, 0.076}, {-0.01, -0.076}, {-0.10, -0.076}};
        return true;
    }
    if (key == "profiles.molding") {
        // Architectural cornice / trim molding profile (8cm projection x 12cm height)
        outProfile = {{0.0, 0.0},     {0.08, 0.0},   {0.08, 0.025}, {0.055, 0.045},
                      {0.055, 0.075}, {0.03, 0.095}, {0.03, 0.12},  {0.0, 0.12}};
        return true;
    }
    if (key == "profiles.roof_tile") {
        // Curved kawara roof tile arch (28cm span, 5.5cm rise, 1.8cm shell thickness)
        std::vector<std::vector<double>> outerArc, innerArc;
        const int steps = 10;
        for (int i = 0; i <= steps; i++) {
            double t = double(i) / double(steps);
            double x = -0.14 + 0.28 * t;
            double y = 0.055 * std::sin(3.141592653589793 * t);
            outerArc.push_back({x, y + 0.018});
            innerArc.push_back({x, y});
        }
        outProfile.clear();
        for (const auto& p : innerArc) {
            outProfile.push_back(p);
        }
        for (int i = steps; i >= 0; i--) {
            outProfile.push_back(outerArc[size_t(i)]);
        }
        return true;
    }
    if (key == "profiles.octagon" || key == "profiles.grip") {
        outProfile = regularPolygon(8, 0.017);
        return true;
    }
    if (key == "profiles.hexagon") {
        outProfile = regularPolygon(6, 0.020);
        return true;
    }
    if (key == "profiles.lap_step") {
        outProfile = {{-0.06, -0.06}, {0.06, -0.06}, {0.06, 0.0},
                      {0.0, 0.0},     {0.0, 0.06},   {-0.06, 0.06}};
        return true;
    }
    if (key == "profiles.yamato_beam") {
        // Traditional Japanese kiwari tie-beam (18cm x 18cm*sqrt(2) — maximum bending stiffness cut
        // from a circular cedar log!)
        const double hx = 0.09;
        const double hy = hx * proportions::kYamato;
        outProfile = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
        return true;
    }
    if (key == "profiles.golden_rect") {
        const double hx = 0.10;
        const double hy = hx * proportions::kInvPhi;
        outProfile = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
        return true;
    }
    if (key == "profiles.silver_rect") {
        const double hx = 0.10;
        const double hy = hx * proportions::kInvSilver;
        outProfile = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
        return true;
    }
    return false;
}

bool isDerivedWeatheringMaterial(const std::string& m) {
    return m == "fresh_cut" || m == "splinter_grain" || m == "weathered_edge" ||
           m == "crevice_dirt" || m == "top_moss" || m == "top_dust";
}

MaterialSpec lookupMaterial(const std::string& name) {
    if (name == "fresh_cut" || name == "splinter_grain") {
        return {name,
                480.0,
                0.62,
                0.18,
                0.78f,
                0.0f,
                {0.64f, 0.39f, 0.18f},
                0.18,
                "wood",
                "impact_wood_splinter",
                "impact_wood_hollow",
                "footstep_wood"};
    }
    if (name == "weathered_edge") {
        return {name,
                520.0,
                0.50,
                0.22,
                0.58f,
                0.05f,
                {0.56f, 0.48f, 0.38f},
                0.14,
                "weathered",
                "impact_wood_solid",
                "impact_wood_hollow",
                "footstep_wood"};
    }
    if (name == "crevice_dirt") {
        return {name,
                900.0,
                0.78,
                0.08,
                0.94f,
                0.0f,
                {0.09f, 0.08f, 0.07f},
                0.35,
                "dirt",
                "impact_dirt",
                "impact_wood_hollow",
                "footstep_gravel"};
    }
    if (name == "top_moss") {
        return {name,
                450.0,
                0.80,
                0.05,
                0.92f,
                0.0f,
                {0.16f, 0.29f, 0.12f},
                0.55,
                "foliage",
                "impact_soft_moss",
                "impact_wood_hollow",
                "footstep_grass"};
    }
    if (name == "top_dust") {
        return {name,
                500.0,
                0.68,
                0.10,
                0.90f,
                0.0f,
                {0.46f, 0.43f, 0.38f},
                0.28,
                "dust",
                "impact_wood_solid",
                "impact_wood_hollow",
                "footstep_wood"};
    }
    if (name.find("cedar") != std::string::npos || name.find("pine") != std::string::npos) {
        return {name,
                380.0,
                0.58,
                0.20,
                0.74f,
                0.0f,
                {0.22f, 0.115f, 0.055f},
                0.16,
                "wood",
                "impact_wood_solid",
                "impact_wood_hollow",
                "footstep_wood_plank"};
    }
    if (name.find("oak") != std::string::npos || name.find("wood") != std::string::npos ||
        name.find("timber") != std::string::npos) {
        return {name,
                720.0,
                0.60,
                0.22,
                0.68f,
                0.0f,
                {0.18f, 0.095f, 0.045f},
                0.12,
                "wood",
                "impact_hardwood_solid",
                "impact_wood_drum",
                "footstep_wood_heavy"};
    }
    if (name.find("steel") != std::string::npos || name.find("blade") != std::string::npos) {
        return {name,
                7850.0,
                0.32,
                0.35,
                0.24f,
                0.95f,
                {0.68f, 0.71f, 0.75f},
                0.02,
                "metal",
                "impact_steel_ring",
                "impact_metal_hollow",
                "footstep_metal"};
    }
    if (name.find("iron") != std::string::npos) {
        return {name,
                7200.0,
                0.42,
                0.28,
                0.48f,
                0.88f,
                {0.24f, 0.25f, 0.27f},
                0.03,
                "metal",
                "impact_iron_clank",
                "impact_iron_bell",
                "footstep_metal"};
    }
    if (name.find("bronze") != std::string::npos || name.find("brass") != std::string::npos ||
        name.find("gold") != std::string::npos) {
        return {name,
                8500.0,
                0.36,
                0.32,
                0.32f,
                0.92f,
                {0.66f, 0.48f, 0.20f},
                0.03,
                "metal",
                "impact_bronze_chime",
                "impact_bronze_bell",
                "footstep_metal"};
    }
    if (name.find("stone") != std::string::npos || name.find("granite") != std::string::npos ||
        name.find("slate") != std::string::npos) {
        return {name,
                2600.0,
                0.72,
                0.14,
                0.82f,
                0.0f,
                {0.34f, 0.35f, 0.37f},
                0.05,
                "stone",
                "impact_stone_heavy",
                "impact_stone_vault",
                "footstep_stone"};
    }
    if (name.find("tatami") != std::string::npos || name.find("straw") != std::string::npos) {
        return {name,
                290.0,
                0.74,
                0.08,
                0.88f,
                0.0f,
                {0.52f, 0.50f, 0.31f},
                0.42,
                "woven",
                "impact_tatami_thud",
                "impact_tatami_hollow",
                "footstep_tatami"};
    }
    if (name.find("paper") != std::string::npos || name.find("shoji") != std::string::npos) {
        return {name,
                120.0,
                0.50,
                0.05,
                0.86f,
                0.0f,
                {0.86f, 0.84f, 0.78f},
                0.30,
                "paper",
                "impact_paper_snap",
                "impact_shoji_drum",
                "footstep_soft"};
    }
    if (name == "bio_skin" || name.find("skin") != std::string::npos ||
        name.find("flesh") != std::string::npos) {
        return {name,
                1060.0,
                0.62,
                0.08,
                0.44f,
                0.0f,
                {0.44f, 0.28f, 0.21f},
                0.35,
                "skin",
                "impact_flesh",
                "impact_flesh",
                "footstep_barefoot"};
    }
    if (name == "eye_sclera") {
        return {name,
                1050.0,
                0.15,
                0.10,
                0.05f,
                0.0f,
                {0.82f, 0.80f, 0.78f},
                0.10,
                "cornea",
                "impact_soft",
                "impact_soft",
                "footstep_soft"};
    }
    if (name == "eye_iris") {
        return {name,
                1050.0,
                0.15,
                0.10,
                0.04f,
                0.0f,
                {0.09f, 0.055f, 0.035f},
                0.10,
                "cornea",
                "impact_soft",
                "impact_soft",
                "footstep_soft"};
    }
    if (name == "hair_melanin" || name.find("hair") != std::string::npos) {
        return {name,
                1300.0,
                0.45,
                0.05,
                0.36f,
                0.0f,
                {0.055f, 0.040f, 0.032f},
                0.70,
                "hair",
                "impact_cloth_rustle",
                "impact_cloth_rustle",
                "footstep_soft"};
    }
    if (name.find("indigo") != std::string::npos || name.find("linen") != std::string::npos) {
        return {name,
                380.0,
                0.66,
                0.05,
                0.78f,
                0.0f,
                {0.09f, 0.14f, 0.25f},
                0.62,
                "woven",
                "impact_cloth_rustle",
                "impact_cloth_rustle",
                "footstep_soft"};
    }
    if (name.find("cloth") != std::string::npos || name.find("silk") != std::string::npos ||
        name.find("leather") != std::string::npos) {
        return {name,
                350.0,
                0.68,
                0.06,
                0.78f,
                0.0f,
                {0.28f, 0.16f, 0.14f},
                0.60,
                "fabric",
                "impact_cloth_rustle",
                "impact_leather_drum",
                "footstep_cloth"};
    }
    if (name.find("plaster") != std::string::npos || name.find("ceramic") != std::string::npos) {
        return {name,
                1800.0,
                0.62,
                0.16,
                0.65f,
                0.0f,
                {0.78f, 0.76f, 0.72f},
                0.08,
                "mineral",
                "impact_ceramic_clink",
                "impact_ceramic_pot",
                "footstep_tile"};
    }
    return {name,
            600.0,
            0.55,
            0.20,
            0.70f,
            0.0f,
            {0.47f, 0.49f, 0.52f},
            0.15,
            "generic",
            "impact_generic_solid",
            "impact_generic_hollow",
            "footstep_generic"};
}

static std::map<std::string, size_t> defaultBudgets() {
    return {{"prop_small", 3000},    {"prop", 6000},       {"hero_weapon", 10000},
            {"architecture", 24000}, {"character", 25000}, {"scene", 120000}};
}

StyleSpec loadStyleSpec(const std::string& nameOrPath, const std::string& baseDir) {
    if (nameOrPath == "dojo_timber") {
        return {"dojo_timber",
                {"aged_cedar", "cedar", "dark_oak", "oak", "pine", "tatami", "shoji_paper", "paper",
                 "plaster", "forged_steel", "steel", "iron", "bronze", "stone", "slate", "cloth",
                 "leather"},
                0.001,
                0.015,
                512.0,
                defaultBudgets()};
    }
    if (nameOrPath == "iron_armory") {
        return {"iron_armory",
                {"forged_steel", "steel", "iron", "bronze", "brass", "dark_oak", "oak", "leather",
                 "cloth", "stone"},
                0.0005,
                0.010,
                1024.0,
                defaultBudgets()};
    }
    if (nameOrPath == "stone_courtyard") {
        return {"stone_courtyard",
                {"stone", "granite", "slate", "aged_cedar", "dark_oak", "bronze", "iron", "ceramic",
                 "plaster"},
                0.002,
                0.025,
                512.0,
                defaultBudgets()};
    }
    fs::path p = nameOrPath;
    if (p.is_relative() && !baseDir.empty()) {
        p = fs::path(baseDir) / p;
    }
    if (!fs::is_regular_file(p)) {
        throw std::invalid_argument("unknown built-in style or missing style file: " + nameOrPath);
    }
    std::ifstream in(p);
    if (!in) {
        throw std::runtime_error("cannot open style file: " + p.string());
    }
    J root = J::parse(in);
    StyleSpec s;
    s.name = root.value("name", p.stem().string());
    for (auto& m : root.value("palette", J::array())) {
        s.palette.insert(m.get<std::string>());
    }
    if (root.contains("bevel_range_m")) {
        s.bevelMinM = root["bevel_range_m"].at(0).get<double>();
        s.bevelMaxM = root["bevel_range_m"].at(1).get<double>();
    }
    s.texelDensityPxPerM = root.value("texel_density_px_per_m", 512.0);
    s.roleTriangleBudgets = defaultBudgets();
    if (root.contains("budgets")) {
        for (auto& [role, limit] : root["budgets"].items()) {
            s.roleTriangleBudgets[role] = limit.get<size_t>();
        }
    }
    return s;
}
} // namespace forge
