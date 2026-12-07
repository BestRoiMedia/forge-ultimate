#include "forge/Materials.hpp"
#include <algorithm>
#include <cmath>
#include <set>

namespace forge {
using J = nlohmann::json;

MaterialSpec
resolveEffectiveMaterial(const std::string& materialName,
                         const std::map<std::string, LayeredMaterialDef>& customMaterials) {
    auto it = customMaterials.find(materialName);
    if (it == customMaterials.end()) {
        return lookupMaterial(materialName);
    }
    const auto& def = it->second;
    MaterialSpec spec = lookupMaterial(def.substrate);
    spec.name = def.name;
    if (def.hasCustomAlbedo) {
        spec.albedo = def.albedo;
    }
    if (def.roughness >= 0.0f) {
        spec.roughness = def.roughness;
    }
    if (def.metallic >= 0.0f) {
        spec.metallic = def.metallic;
    }
    return spec;
}

int patternKindCode(const std::string& pattern, const std::string& surfaceCategory) {
    if (pattern == "wood") {
        return 1;
    }
    if (pattern == "metal") {
        return 2;
    }
    if (pattern == "stone") {
        return 3;
    }
    if (pattern == "woven" || pattern == "silk") {
        return 4;
    }
    if (pattern == "paper") {
        return 5;
    }
    if (pattern == "moss" || pattern == "dirt") {
        return 6;
    }
    if (pattern == "damascus") {
        return 7;
    }
    if (pattern == "scales") {
        return 8;
    }
    if (pattern == "hammered") {
        return 9;
    }
    if (pattern == "ashlar") {
        return 10;
    }
    if (pattern == "lacquer") {
        return 11;
    }
    if (pattern == "skin" || surfaceCategory == "skin") {
        return 12;
    }
    if (pattern == "cornea" || surfaceCategory == "cornea") {
        return 13;
    }
    if (pattern == "hair" || surfaceCategory == "hair") {
        return 14;
    }
    if (pattern == "voronoi") {
        return 15;
    }
    if (pattern == "wave") {
        return 16;
    }
    if (pattern == "brick") {
        return 17;
    }
    if (pattern == "fbm") {
        return 18;
    }
    if (pattern == "ridged") {
        return 19;
    }
    if (pattern == "gradient") {
        return 20;
    }
    if (pattern == "ao") {
        return 21;
    }
    if (pattern == "pointiness") {
        return 22;
    }
    // Auto fallback from substrate category
    if (surfaceCategory == "wood") {
        return 1;
    }
    if (surfaceCategory == "metal") {
        return 2;
    }
    if (surfaceCategory == "stone") {
        return 3;
    }
    if (surfaceCategory == "woven" || surfaceCategory == "cloth") {
        return 4;
    }
    if (surfaceCategory == "paper") {
        return 5;
    }
    return 0;
}

double computeMeshSurfaceArea(const Mesh& mesh) {
    double area = 0.0;
    size_t nf = mesh.triangles.size() / 3;
    for (size_t f = 0; f < nf; f++) {
        const Vec3& a = mesh.positions[mesh.triangles[f * 3]];
        const Vec3& b = mesh.positions[mesh.triangles[f * 3 + 1]];
        const Vec3& c = mesh.positions[mesh.triangles[f * 3 + 2]];
        Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z};
        Vec3 ac{c.x - a.x, c.y - a.y, c.z - a.z};
        Vec3 cr{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
        double triArea = 0.5 * std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
        if (std::isfinite(triArea)) {
            area += triArea;
        }
    }
    return area;
}

uint32_t computeAutoBakeResolution(const Mesh& mesh, double texelDensityPxPerM, uint32_t minRes,
                                   uint32_t maxRes) {
    double area = std::max(0.01, computeMeshSurfaceArea(mesh));
    double packingEfficiency = 0.62;
    double rawSide = std::sqrt(area / packingEfficiency) * std::max(64.0, texelDensityPxPerM);
    uint32_t pow2 = minRes;
    while (pow2 < maxRes && double(pow2) * 1.35 < rawSide) {
        pow2 *= 2;
    }
    return std::clamp(pow2, minRes, maxRes);
}

PBRValidationReport
validatePBRMaterials(const Mesh& mesh,
                     const std::map<std::string, LayeredMaterialDef>& customMaterials,
                     double texelDensityPxPerM) {
    PBRValidationReport rep;
    rep.surfaceAreaM2 = computeMeshSurfaceArea(mesh);
    rep.recommendedAtlasResolution = computeAutoBakeResolution(mesh, texelDensityPxPerM);

    std::set<std::string> usedMats(mesh.faceMaterials.begin(), mesh.faceMaterials.end());
    if (usedMats.empty()) {
        usedMats.insert("stone");
    }
    for (const auto& [name, _] : customMaterials) {
        usedMats.insert(name);
    }

    std::string firstIssue;
    for (const auto& mName : usedMats) {
        rep.materialsChecked++;
        MaterialSpec spec = resolveEffectiveMaterial(mName, customMaterials);
        bool hasPatinaOrWear = false;
        if (auto it = customMaterials.find(mName); it != customMaterials.end()) {
            hasPatinaOrWear = (it->second.cavityPatina > 0.05f || it->second.seamWear > 0.05f);
            for (float e : it->second.emissive) {
                if (!std::isfinite(e) || e < 0.0f) {
                    rep.violationCount++;
                    if (firstIssue.empty()) {
                        firstIssue = "material '" + mName + "' has negative/non-finite emissive";
                    }
                }
            }
        }

        double lum = 0.2126 * double(spec.albedo[0]) + 0.7152 * double(spec.albedo[1]) +
                     0.0722 * double(spec.albedo[2]);
        if (!std::isfinite(lum) || spec.albedo[0] < 0.0f || spec.albedo[1] < 0.0f ||
            spec.albedo[2] < 0.0f || lum < 0.02) {
            rep.darkAlbedoViolations++;
            if (firstIssue.empty()) {
                firstIssue = "material '" + mName +
                             "' albedo luminance < 0.02 (physically implausible black hole; keep "
                             "linear albedo >= 0.03)";
            }
        }
        if (spec.metallic < 0.2f && lum > 0.90) {
            rep.brightDielectricViolations++;
            if (firstIssue.empty()) {
                firstIssue =
                    "dielectric material '" + mName +
                    "' albedo luminance > 0.90 violates energy conservation (keep <= 0.85)";
            }
        }
        if (!hasPatinaOrWear && spec.metallic > 0.25f && spec.metallic < 0.75f) {
            rep.muddyMetallicViolations++;
            if (firstIssue.empty()) {
                firstIssue = "material '" + mName + "' has uncalibrated mid-metallic (" +
                             std::to_string(spec.metallic) +
                             "); use <= 0.15 for dielectrics or >= 0.80 for conductors";
            }
        }
        if (!std::isfinite(spec.roughness) || spec.roughness < 0.03f || spec.roughness > 1.0f) {
            rep.outOfRangeRoughness++;
            if (firstIssue.empty()) {
                firstIssue = "material '" + mName +
                             "' roughness must be in [0.03, 1.0] to prevent specular NaNs";
            }
        }
    }

    rep.violationCount += rep.darkAlbedoViolations + rep.brightDielectricViolations +
                          rep.muddyMetallicViolations + rep.outOfRangeRoughness;
    rep.valid = (rep.violationCount == 0);
    rep.hint =
        rep.valid ? "all materials pass physical PBR energy & roughness calibration" : firstIssue;
    return rep;
}

J layeredMaterialToJSON(const LayeredMaterialDef& d) {
    return {{"name", d.name},
            {"substrate", d.substrate},
            {"pattern", d.pattern},
            {"scale", d.scale},
            {"bump", d.bump},
            {"seam_wear", d.seamWear},
            {"cavity_patina", d.cavityPatina},
            {"roughness", d.roughness},
            {"metallic", d.metallic},
            {"has_custom_albedo", d.hasCustomAlbedo},
            {"albedo", d.albedo},
            {"patina_color", d.patinaColor},
            {"emissive", d.emissive}};
}

LayeredMaterialDef layeredMaterialFromJSON(const J& j) {
    LayeredMaterialDef d;
    d.name = j.at("name").get<std::string>();
    d.substrate = j.value("substrate", "stone");
    d.pattern = j.value("pattern", "auto");
    d.scale = j.value("scale", 6.0f);
    d.bump = j.value("bump", 0.018f);
    d.seamWear = j.value("seam_wear", 0.15f);
    d.cavityPatina = j.value("cavity_patina", 0.25f);
    d.roughness = j.value("roughness", -1.0f);
    d.metallic = j.value("metallic", -1.0f);
    d.hasCustomAlbedo = j.value("has_custom_albedo", false);
    if (j.contains("albedo") && j["albedo"].is_array() && j["albedo"].size() == 3) {
        d.albedo = {j["albedo"][0].get<float>(), j["albedo"][1].get<float>(),
                    j["albedo"][2].get<float>()};
        if (!j.contains("has_custom_albedo")) {
            d.hasCustomAlbedo = true;
        }
    }
    if (j.contains("patina_color") && j["patina_color"].is_array() &&
        j["patina_color"].size() == 3) {
        d.patinaColor = {j["patina_color"][0].get<float>(), j["patina_color"][1].get<float>(),
                         j["patina_color"][2].get<float>()};
    }
    if (j.contains("emissive") && j["emissive"].is_array() && j["emissive"].size() == 3) {
        d.emissive = {j["emissive"][0].get<float>(), j["emissive"][1].get<float>(),
                      j["emissive"][2].get<float>()};
    }
    return d;
}

} // namespace forge
