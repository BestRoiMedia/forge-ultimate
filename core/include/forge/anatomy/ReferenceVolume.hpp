#pragma once
#include "forge/anatomy/AnatomyCharts.hpp"
#include <memory>
namespace forge::anatomy {
// Sampled continuous trilinear level set; geometry only, no image/color projection.
struct ReferenceVolume {
    int nx{},ny{},nz{};
    Vec3d lo{},hi{};
    SE3Transform worldFromGrid;
    std::vector<float> values;
    int detailW{},detailH{};
    std::array<double,4> detailMap{};
    std::vector<float> detail; // signed geometric relief in meters, never reference color
    double lipschitz{1};
    std::vector<std::string> sources;
    FieldSample sample(Vec3d world) const;
    void validateAndBound();
    void recondition();
    void save(const std::string& file) const;
    static std::shared_ptr<ReferenceVolume> load(const std::string& file);
};
}
