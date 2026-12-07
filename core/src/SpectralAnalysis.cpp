#include "forge/SpectralAnalysis.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace forge {
using J = nlohmann::json;

namespace {
static double len3(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-11 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}
static double linearLum(const std::array<float, 3>& c) {
    return 0.2126 * double(c[0]) + 0.7152 * double(c[1]) + 0.0722 * double(c[2]);
}
} // namespace

std::array<float, 3> kelvinToLinearRGB(double kelvin) {
    double t = std::clamp(kelvin, 1000.0, 40000.0) / 100.0;
    double r = 1.0, g = 1.0, b = 1.0;
    if (t <= 66.0) {
        r = 1.0;
        g = std::clamp((99.4708025861 * std::log(std::max(1.0, t)) - 161.1195681661) / 255.0, 0.0,
                       1.0);
        if (t <= 19.0) {
            b = 0.0;
        } else {
            b = std::clamp((138.5177312231 * std::log(t - 10.0) - 305.0447927307) / 255.0, 0.0,
                           1.0);
        }
    } else {
        r = std::clamp(329.698727446 * std::pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
        g = std::clamp(288.1221695283 * std::pow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0);
        b = 1.0;
    }
    // Convert sRGB blackbody chromaticity to linear energy-normalized RGB
    std::array<float, 3> lin = {float(std::pow(r, 2.2)), float(std::pow(g, 2.2)),
                                float(std::pow(b, 2.2))};
    double lum = std::max(0.05, linearLum(lin));
    return {float(lin[0] / lum), float(lin[1] / lum), float(lin[2] / lum)};
}

AtmosphereSpec applyAtmospherePreset(const AtmosphereSpec& raw) {
    AtmosphereSpec s = raw;
    if (s.preset == "chiaroscuro") {
        if (s.sunKelvin == 5200.0f) {
            s.sunKelvin = 4400.0f;
        }
        if (s.targetContrast == 3.8f) {
            s.targetContrast = 4.6f;
        }
        if (s.minRimSeparation == 0.22f) {
            s.minRimSeparation = 0.28f;
        }
        s.fogColor = {0.58f, 0.66f, 0.80f};
    } else if (s.preset == "golden_hour") {
        s.sunKelvin = 3300.0f;
        s.targetContrast = 4.0f;
        s.anisotropy = 0.80f;
        s.fogColor = {0.86f, 0.68f, 0.52f};
    } else if (s.preset == "moonlit_fog") {
        s.sunKelvin = 8600.0f;
        s.sunIntensity = 2.1f;
        s.density = std::max(s.density, 0.075f);
        s.targetContrast = 3.2f;
        s.fogColor = {0.38f, 0.50f, 0.72f};
    } else if (s.preset == "overcast") {
        s.sunKelvin = 6400.0f;
        s.targetContrast = 2.0f;
        s.anisotropy = 0.45f;
        s.fogColor = {0.74f, 0.77f, 0.82f};
    } else if (s.preset == "shrine_incense") {
        s.sunKelvin = 3900.0f;
        s.density = std::max(s.density, 0.085f);
        s.anisotropy = 0.78f;
        s.plumeAmplitude = std::max(s.plumeAmplitude, 0.55f);
        s.targetContrast = 4.2f;
        s.fogColor = {0.78f, 0.72f, 0.64f};
    }
    return s;
}

J atmosphereToJSON(const AtmosphereSpec& s) {
    return {{"preset", s.preset},
            {"solve_lighting", s.solveLighting},
            {"density", s.density},
            {"height_falloff", s.heightFalloff},
            {"anisotropy", s.anisotropy},
            {"color", s.fogColor},
            {"plume_amplitude", s.plumeAmplitude},
            {"plume_scale", s.plumeScale},
            {"gi_bounces", s.giBounces},
            {"has_explicit_sun_dir", s.hasExplicitSunDir},
            {"sun_direction", {s.sunDirection.x, s.sunDirection.y, s.sunDirection.z}},
            {"sun_kelvin", s.sunKelvin},
            {"sun_intensity", s.sunIntensity},
            {"contrast", s.targetContrast},
            {"rim_separation", s.minRimSeparation},
            {"bloom", s.bloom}};
}

AtmosphereSpec atmosphereFromJSON(const J& j) {
    AtmosphereSpec s;
    s.preset = j.value("preset", "none");
    s = applyAtmospherePreset(s);
    s.solveLighting = j.value("solve_lighting", true);
    if (j.contains("density")) {
        s.density = j["density"].get<float>();
    }
    if (j.contains("height_falloff")) {
        s.heightFalloff = j["height_falloff"].get<float>();
    }
    if (j.contains("anisotropy")) {
        s.anisotropy = j["anisotropy"].get<float>();
    }
    if (j.contains("color") && j["color"].is_array() && j["color"].size() == 3) {
        s.fogColor = {j["color"][0].get<float>(), j["color"][1].get<float>(),
                      j["color"][2].get<float>()};
    }
    if (j.contains("plume") && j["plume"].is_array() && j["plume"].size() >= 2) {
        s.plumeAmplitude = j["plume"][0].get<float>();
        s.plumeScale = j["plume"][1].get<float>();
    } else {
        s.plumeAmplitude = j.value("plume_amplitude", s.plumeAmplitude);
        s.plumeScale = j.value("plume_scale", s.plumeScale);
    }
    if (j.contains("gi_bounces")) {
        s.giBounces = j["gi_bounces"].get<int>();
    }
    if (j.contains("sun_direction") && j["sun_direction"].is_array() &&
        j["sun_direction"].size() == 3) {
        s.hasExplicitSunDir = true;
        s.sunDirection = {j["sun_direction"][0].get<double>(), j["sun_direction"][1].get<double>(),
                          j["sun_direction"][2].get<double>()};
    } else if (j.value("has_explicit_sun_dir", false) && j.contains("sun_direction")) {
        s.hasExplicitSunDir = true;
        s.sunDirection = {j["sun_direction"][0].get<double>(), j["sun_direction"][1].get<double>(),
                          j["sun_direction"][2].get<double>()};
    }
    if (j.contains("sun_kelvin")) {
        s.sunKelvin = j["sun_kelvin"].get<float>();
    }
    if (j.contains("sun_intensity")) {
        s.sunIntensity = j["sun_intensity"].get<float>();
    }
    if (j.contains("contrast")) {
        s.targetContrast = j["contrast"].get<float>();
    }
    if (j.contains("rim_separation")) {
        s.minRimSeparation = j["rim_separation"].get<float>();
    }
    if (j.contains("bloom")) {
        s.bloom = j["bloom"].get<float>();
    }
    return s;
}

SolvedLightRig solveInverseLightingRig(const Mesh& sceneMesh, const AtmosphereSpec& rawSpec,
                                       const std::map<std::string, LayeredMaterialDef>& customMats,
                                       Vec3 cameraForward) {
    AtmosphereSpec spec = applyAtmospherePreset(rawSpec);
    SolvedLightRig out;

    if (sceneMesh.positions.empty() || sceneMesh.triangles.empty()) {
        out.violationCount = 1;
        out.valid = false;
        out.hint = "cannot solve lighting on empty scene";
        return out;
    }

    // Physical sanity checks on input atmosphere parameters
    if (!std::isfinite(spec.density) || spec.density < 0.0f || spec.density > 2.5f) {
        out.violationCount++;
        out.hint = "atmosphere density out of physical bounds [0.0, 2.5] m^-1 (whiteout occlusion)";
    }
    if (!std::isfinite(spec.sunIntensity) || spec.sunIntensity <= 0.05f) {
        out.violationCount++;
        out.hint = "sun_intensity <= 0.05 produces underexposed Zone 0 blackout";
    }
    if (!std::isfinite(spec.anisotropy) || std::abs(spec.anisotropy) >= 0.96f) {
        out.violationCount++;
        out.hint = "Henyey-Greenstein anisotropy g must lie in (-0.96, 0.96)";
    }

    Metrics bounds = inspect(sceneMesh);
    double diag = std::max(0.25, len3(sub3(bounds.maximum, bounds.minimum)));
    Vec3 viewDir = norm3({-cameraForward.x, -cameraForward.y, -cameraForward.z}); // toward camera

    // Sample up to 256 surface patches (position, normal, linear albedo luminance)
    struct Patch {
        Vec3 normal;
        double albedoLum;
        bool isRim;
    };
    std::vector<Patch> patches;
    size_t nf = sceneMesh.triangles.size() / 3;
    size_t stride = std::max<size_t>(1, nf / 256);
    double meanAlbedoLum = 0.0;
    for (size_t f = 0; f < nf; f += stride) {
        Vec3 a = sceneMesh.positions[sceneMesh.triangles[f * 3]];
        Vec3 b = sceneMesh.positions[sceneMesh.triangles[f * 3 + 1]];
        Vec3 c = sceneMesh.positions[sceneMesh.triangles[f * 3 + 2]];
        Vec3 cr = cross3(sub3(b, a), sub3(c, a));
        if (len3(cr) < 1e-9) {
            continue;
        }
        Vec3 n = norm3(cr);
        std::string mName =
            f < sceneMesh.faceMaterials.size() ? sceneMesh.faceMaterials[f] : "stone";
        MaterialSpec ms = resolveEffectiveMaterial(mName, customMats);
        double lum = std::clamp(linearLum(ms.albedo), 0.04, 0.92);
        double ndv = std::abs(dot3(n, viewDir));
        patches.push_back({n, lum, ndv < 0.42});
        meanAlbedoLum += lum;
    }
    if (patches.empty()) {
        patches.push_back({{0, 1, 0}, 0.35, false});
        meanAlbedoLum = 0.35;
    } else {
        meanAlbedoLum /= double(patches.size());
    }

    // Search hemisphere for optimal 3/4 key direction if solveLighting is enabled
    Vec3 bestKey = norm3(spec.sunDirection);
    if (spec.solveLighting && !spec.hasExplicitSunDir) {
        double bestScore = -1e9;
        for (int el = 0; el < 4; el++) {
            double elevRad = (24.0 + 16.0 * el) * 3.14159265 / 180.0;
            for (int az = 0; az < 12; az++) {
                double azRad = (double(az) * 30.0) * 3.14159265 / 180.0;
                Vec3 cand{std::cos(elevRad) * std::sin(azRad), std::sin(elevRad),
                          -std::cos(elevRad) * std::cos(azRad)};
                // Favor classical 35-65 deg Rembrandt angle relative to viewDir with balanced
                // lit/shadow split
                double viewCos = dot3(cand, viewDir);
                if (viewCos < -0.25 || viewCos > 0.88) {
                    continue;
                }
                size_t lit = 0, shad = 0;
                double variance = 0.0;
                for (const auto& p : patches) {
                    double ndl = std::max(0.0, dot3(p.normal, cand));
                    if (ndl > 0.25) {
                        lit++;
                    } else {
                        shad++;
                    }
                    variance += (ndl - 0.45) * (ndl - 0.45);
                }
                double balance = 1.0 - std::abs(double(lit) / double(patches.size()) - 0.56);
                double score = balance * 2.0 + variance / double(patches.size());
                if (score > bestScore) {
                    bestScore = score;
                    bestKey = cand;
                }
            }
        }
    }
    out.keyDir = bestKey;
    // Counter-posed cool kicker/rim light behind subject relative to key & camera
    out.rimDir = norm3({-bestKey.x * 0.85 - viewDir.x * 0.45,
                        std::clamp(0.48 - bestKey.y * 0.15, 0.22, 0.72),
                        -bestKey.z * 0.85 - viewDir.z * 0.45});

    auto sunChroma = kelvinToLinearRGB(spec.sunKelvin);
    auto rimChroma = kelvinToLinearRGB(std::clamp(spec.sunKelvin + 2200.0, 4500.0, 9500.0));

    // Analytically calibrate key/sky/rim radiances to hit targetContrast and minRimSeparation!
    double targetC = std::clamp(double(spec.targetContrast), 1.3, 12.0);
    double baseKeyMag = spec.solveLighting ? 3.8 : double(spec.sunIntensity);
    double skyFillMag = baseKeyMag / std::max(1.8, targetC * 1.65);
    skyFillMag = std::clamp(skyFillMag, 0.08, 0.95);

    // Background fog optical depth & luminance over typical background distance (2.2 * diag)
    double bgOpticalDepth = std::clamp(double(spec.density) * diag * 2.2, 0.0, 6.0);
    double bgTransmittance = std::exp(-bgOpticalDepth);
    double fogAlbedoLum = linearLum(spec.fogColor);
    double bgFogLum =
        (1.0 - bgTransmittance) * fogAlbedoLum * (0.06 * baseKeyMag + skyFillMag * 0.35);
    out.backgroundFogLuminance = bgFogLum;

    // Choose rim magnitude to guarantee silhouette Weber contrast >= minRimSeparation against
    // bgFogLum
    double desiredRimSurfLum =
        std::max(bgFogLum * (1.0 + double(spec.minRimSeparation) * 2.2) + 0.09, 0.20);
    double rimMag =
        spec.solveLighting
            ? std::clamp(desiredRimSurfLum / std::max(0.12, meanAlbedoLum * 0.50), 0.65, 3.6)
            : 0.35 * baseKeyMag;

    out.keyRadiance = {float(sunChroma[0] * baseKeyMag), float(sunChroma[1] * baseKeyMag),
                       float(sunChroma[2] * baseKeyMag)};
    out.rimRadiance = {float(rimChroma[0] * rimMag), float(rimChroma[1] * rimMag),
                       float(rimChroma[2] * rimMag)};
    out.skyZenith = {float(spec.fogColor[0] * skyFillMag * 0.55),
                     float(spec.fogColor[1] * skyFillMag * 0.62),
                     float(spec.fogColor[2] * skyFillMag * 0.78)};
    out.groundBounce = {float(meanAlbedoLum * skyFillMag * 0.32),
                        float(meanAlbedoLum * skyFillMag * 0.28),
                        float(meanAlbedoLum * skyFillMag * 0.24)};

    // Auto-exposure normalization targeting Zone V-VI (0.24 linear) on lit hero surfaces
    double estPeakLit = meanAlbedoLum * (baseKeyMag * 0.65 / 3.14159 + skyFillMag * 0.25);
    out.exposureScale = spec.solveLighting
                            ? float(std::clamp(0.24 / std::max(0.05, estPeakLit), 0.45, 1.45))
                            : 1.0f;

    // Verify achieved radiometric metrics across sampled patches
    double sumLit = 0.0, sumShad = 0.0, sumRim = 0.0;
    size_t nLit = 0, nShad = 0, nRim = 0, nCrushed = 0, nClipped = 0;
    for (const auto& p : patches) {
        double ndl = std::max(0.0, dot3(p.normal, out.keyDir));
        double ndr = std::max(0.0, dot3(p.normal, out.rimDir));
        double amb = skyFillMag * (0.55 + 0.45 * (p.normal.y * 0.5 + 0.5));
        double L = p.albedoLum * (baseKeyMag * ndl / 3.14159 + rimMag * ndr * 0.45 + amb * 0.38) *
                   double(out.exposureScale);
        if (L < 0.008) {
            nCrushed++;
        }
        if (L > 4.5) {
            nClipped++;
        }
        if (ndl > 0.30) {
            sumLit += L;
            nLit++;
        } else {
            sumShad += L;
            nShad++;
        }
        if (p.isRim) {
            sumRim += L + rimMag * 0.14 * double(out.exposureScale);
            nRim++;
        }
    }
    double meanLitL = nLit > 0 ? sumLit / double(nLit) : 0.35;
    double meanShadL = nShad > 0 ? sumShad / double(nShad) : 0.10;
    double meanRimL = nRim > 0 ? sumRim / double(nRim) : meanLitL;
    double scaledBgFog = bgFogLum * double(out.exposureScale);

    out.achievedContrastRatio = meanLitL / std::max(1e-4, meanShadL);
    out.achievedRimSeparation =
        std::abs(meanRimL - scaledBgFog) / std::max({1e-4, meanRimL, scaledBgFog});
    out.crushedShadowFraction = double(nCrushed) / double(patches.size());
    out.clippedHighlightFraction = double(nClipped) / double(patches.size());

    if (out.crushedShadowFraction > 0.25) {
        out.violationCount++;
        if (out.hint.empty()) {
            out.hint = "over 25% of surfaces are crushed into Zone 0 black; increase fill or "
                       "enable solve_lighting";
        }
    }
    if (bgTransmittance < 0.025) {
        out.violationCount++;
        if (out.hint.empty()) {
            out.hint =
                "volumetric extinction obscures >97.5% of subject silhouette; lower fog density";
        }
    }
    if (out.achievedRimSeparation < double(spec.minRimSeparation) * 0.55) {
        out.violationCount++;
        if (out.hint.empty()) {
            out.hint = "insufficient silhouette rim separation against background fog";
        }
    }

    out.valid = (out.violationCount == 0);
    if (out.valid) {
        out.hint = "inverse radiometric rig converged (contrast=" +
                   std::to_string(out.achievedContrastRatio).substr(0, 4) +
                   ":1, rim_weber=" + std::to_string(out.achievedRimSeparation).substr(0, 4) + ")";
    }
    return out;
}

DetailSpectrumReport
analyzeDetailSpectrum(const Mesh& sceneMesh,
                      const std::map<std::string, LayeredMaterialDef>& customMats) {
    DetailSpectrumReport rep;
    if (sceneMesh.positions.empty() || sceneMesh.triangles.empty()) {
        rep.violationCount = 1;
        rep.valid = false;
        rep.hint = "cannot analyze spatial frequency spectrum of empty mesh";
        return rep;
    }

    Metrics bounds = inspect(sceneMesh);
    double dx = std::max(1e-4, bounds.maximum.x - bounds.minimum.x);
    double dy = std::max(1e-4, bounds.maximum.y - bounds.minimum.y);
    double dz = std::max(1e-4, bounds.maximum.z - bounds.minimum.z);
    double totalArea = std::max(1e-5, bounds.surfaceArea);

    // 1. Macro Octave Energy: primary silhouette aspect diversity & volume structure
    double maxDim = std::max({dx, dy, dz});
    double minDim = std::min({dx, dy, dz});
    double aspectStructure = std::clamp(1.0 - 0.25 * (minDim / maxDim), 0.35, 1.0);
    rep.macroEnergy = totalArea * aspectStructure;

    // 2. Meso Octave Energy: dihedral edge spectrum (bevels, chamfers, carvings, folds, displaced
    // ridges) Raw un-beveled primitive boxes have ONLY 0-deg planar diagonals and 90-deg razor
    // edges!
    size_t nf = sceneMesh.triangles.size() / 3;
    const double quant = 1e4;
    using VKey = std::tuple<int64_t, int64_t, int64_t>;
    auto keyOf = [&](Vec3 p) -> VKey {
        return {int64_t(std::llround(p.x * quant)), int64_t(std::llround(p.y * quant)),
                int64_t(std::llround(p.z * quant))};
    };

    struct FaceInfo {
        Vec3 normal;
        double area;
    };
    std::vector<FaceInfo> faces(nf);
    std::map<std::pair<VKey, VKey>, std::vector<size_t>> edgeFaces;

    for (size_t f = 0; f < nf; f++) {
        Vec3 a = sceneMesh.positions[sceneMesh.triangles[f * 3]];
        Vec3 b = sceneMesh.positions[sceneMesh.triangles[f * 3 + 1]];
        Vec3 c = sceneMesh.positions[sceneMesh.triangles[f * 3 + 2]];
        Vec3 cr = cross3(sub3(b, a), sub3(c, a));
        double area = 0.5 * len3(cr);
        faces[f] = {norm3(cr), area};
        VKey ka = keyOf(a), kb = keyOf(b), kc = keyOf(c);
        edgeFaces[std::minmax(ka, kb)].push_back(f);
        edgeFaces[std::minmax(kb, kc)].push_back(f);
        edgeFaces[std::minmax(kc, ka)].push_back(f);
    }

    double mesoWeightedCurvature = 0.0;
    double flatArea = 0.0;
    std::vector<double> faceMaxDihedralDeg(nf, 0.0);

    for (const auto& [ekey, inc] : edgeFaces) {
        if (inc.size() < 2) {
            continue;
        }
        Vec3 n0 = faces[inc[0]].normal, n1 = faces[inc[1]].normal;
        double d = std::clamp(dot3(n0, n1), -1.0, 1.0);
        double deg = std::acos(d) * 180.0 / 3.141592653589793;
        faceMaxDihedralDeg[inc[0]] = std::max(faceMaxDihedralDeg[inc[0]], deg);
        faceMaxDihedralDeg[inc[1]] = std::max(faceMaxDihedralDeg[inc[1]], deg);

        if (deg >= 87.5 && deg <= 92.5) {
            rep.sharp90CornerEdges++;
        } else if (deg >= 3.5 && deg < 87.5) {
            rep.sculptedMesoEdges++;
            mesoWeightedCurvature += (faces[inc[0]].area + faces[inc[1]].area) * (deg / 45.0);
        }
    }

    for (size_t f = 0; f < nf; f++) {
        if (faceMaxDihedralDeg[f] < 12.0) {
            flatArea += faces[f].area;
        }
    }
    rep.restAreaFraction = std::clamp(flatArea / totalArea, 0.0, 1.0);
    rep.mesoEnergy = mesoWeightedCurvature * 0.35;

    // 3. Micro Octave Energy: high-frequency PBR normal/grain bump + fine geometric facets
    double microSurfaceSum = 0.0;
    for (size_t f = 0; f < nf; f++) {
        std::string mName =
            f < sceneMesh.faceMaterials.size() ? sceneMesh.faceMaterials[f] : "unassigned";
        double bumpWeight = 0.0;
        if (auto it = customMats.find(mName); it != customMats.end()) {
            bumpWeight = std::clamp(double(it->second.bump) * 8.0, 0.02, 0.45);
        } else if (mName != "unassigned" && mName != "plastic_flat") {
            MaterialSpec ms = lookupMaterial(mName);
            bumpWeight = (ms.surfaceCategory == "generic") ? 0.04 : 0.14;
        }
        microSurfaceSum += faces[f].area * bumpWeight;
    }
    if (nf > 400) {
        microSurfaceSum += totalArea * std::min(0.12, double(nf) / 25000.0);
    }
    rep.microEnergy = microSurfaceSum;

    // Fit 1/f^beta log-octave decay from Macro (f=1) -> Meso (f=4) -> Micro (f=16)
    if (rep.sculptedMesoEdges == 0 || rep.mesoEnergy < totalArea * 1e-3) {
        rep.violationCount++;
        rep.hint =
            "zero meso-scale bevel/joinery/fold/displacement energy detected (raw 90-deg "
            "primitive box silhouette; add bevel:, mortise/tenon, drape, weather or displace)";
        rep.spectralSlopeBeta = 6.0;
    } else {
        double pMacro = std::max(1e-6, rep.macroEnergy);
        double pMicro = std::max(1e-6, rep.microEnergy);
        // log2(16 / 1) = 4 octaves across Macro -> Micro
        rep.spectralSlopeBeta = std::log2(pMacro / pMicro) / 2.0;
        if (rep.microEnergy < totalArea * 0.01) {
            rep.violationCount++;
            rep.hint = "insufficient micro-scale surface detail; assign physical/layered material "
                       "instead of unassigned flat shading";
        } else if (rep.restAreaFraction < 0.02 && rep.mesoEnergy > rep.macroEnergy * 3.5) {
            rep.violationCount++;
            rep.hint = "over-noisy geometry lacks visual rest areas (1/f spectrum inverted; lower "
                       "displacement amplitude or frequency)";
        }
    }

    rep.valid = (rep.violationCount == 0);
    if (rep.valid) {
        rep.hint = "balanced 1/f^" + std::to_string(rep.spectralSlopeBeta).substr(0, 4) +
                   " macro/meso/micro detail hierarchy";
    }
    return rep;
}

} // namespace forge
