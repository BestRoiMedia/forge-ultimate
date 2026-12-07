#pragma once
#include "forge/Core.hpp"
#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>
namespace forge {
struct MaterialSpec {
    std::string name;
    double densityKgM3{600.0};
    double friction{0.55};
    double restitution{0.20};
    float roughness{0.70f};
    float metallic{0.0f};
    std::array<float, 3> albedo{0.47f, 0.49f, 0.52f};
    double acousticAbsorption{0.15};
    std::string surfaceCategory{"generic"};
    std::string solidFoley{"impact_generic_solid"};
    std::string hollowFoley{"impact_generic_hollow"};
    std::string footstepTag{"footstep_generic"};
};

struct StyleSpec {
    std::string name;
    std::set<std::string> palette;
    double bevelMinM{0.0005};
    double bevelMaxM{0.025};
    double texelDensityPxPerM{512.0};
    std::map<std::string, size_t> roleTriangleBudgets;
};

namespace proportions {
inline constexpr double kPhi = 1.6180339887498948482;         // (1 + sqrt(5)) / 2
inline constexpr double kInvPhi = 0.6180339887498948482;      // phi - 1 = 1 / phi
inline constexpr double kSilver = 2.4142135623730950488;      // 1 + sqrt(2)
inline constexpr double kInvSilver = 0.4142135623730950488;   // sqrt(2) - 1 = 1 / silver
inline constexpr double kYamato = 1.4142135623730950488;      // sqrt(2) (Japanese Yamato-hi / sashigane ura-me)
inline constexpr double kGoldenAngleDeg = 137.5077640500378546; // 360 / phi^2
inline constexpr double kSilverAngleDeg = 149.1168824543142703; // 360 / (1 + sqrt(2))
inline constexpr double kPi = 3.14159265358979323846;
} // namespace proportions

bool lookupStdConstant(const std::string& qualified, double& outValue, std::string& outDimension);
bool lookupStdProfile(const std::string& qualified, std::vector<std::vector<double>>& outProfile);
MaterialSpec lookupMaterial(const std::string& materialName);
StyleSpec loadStyleSpec(const std::string& nameOrPath, const std::string& baseDir = "");
bool isDerivedWeatheringMaterial(const std::string& materialName);
} // namespace forge
