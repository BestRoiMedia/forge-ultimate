#pragma once
#include "forge/Core.hpp"
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace forge {
// A trained pose completion network: a few known joint positions in, the whole body out.
// Positions are in the character's own frame (+X to its left, +Y up, facing -Z, origin on
// the floor under the pelvis) and measured in leg lengths (hip to knee plus knee to ankle).
struct PoseModel {
    struct Layer {
        size_t inputs{}, outputs{};
        std::vector<float> weights, bias; // weights[output * inputs + input]
    };
    std::vector<std::string> joints;
    std::vector<Layer> layers;
    std::vector<float> mean, deviation; // per joint coordinate
    nlohmann::json report;
};
PoseModel loadPoseModel(const std::string& path);
// `positions` holds a value for every joint; only those flagged in `known` are read.
std::vector<Vec3> completePose(const PoseModel& model, const std::vector<Vec3>& positions,
                               const std::vector<uint8_t>& known);
} // namespace forge
