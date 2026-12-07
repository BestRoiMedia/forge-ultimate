#pragma once
#include "HumanoidBones.hpp"
#include "forge/Core.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::detail {
struct MotionJoint {
    int index, parent;
    std::string name;
};

// Resolve within each skin so characters in the same file cannot share a chain.
class WristAudit {
    struct Chain {
        int elbow, wrist, knuckle;
        std::string name;
    };
    std::vector<Chain> chains;
    double limit, maximum{-1};
    size_t degenerateSamples{};
    nlohmann::json peak, firstDegenerate;

  public:
    explicit WristAudit(double maxDegrees) : limit(maxDegrees) {
        if (!std::isfinite(limit) || limit <= 0 || limit > 180)
            throw std::invalid_argument(
                "max wrist bend must be greater than 0 and at most 180 degrees");
    }
    template <class Position>
    void addSkin(const std::vector<MotionJoint>& joints, Position position) {
        struct JointInfo {
            const MotionJoint* joint;
            std::optional<HumanoidBone> bone;
        };
        std::map<int, JointInfo> info;
        for (const auto& joint : joints)
            info.emplace(joint.index, JointInfo{&joint, classifyHumanoidBone(joint.name)});
        auto ancestor = [&](int index, HumanoidBone bone) -> const MotionJoint* {
            for (size_t hops = 0; info.contains(index) && hops < joints.size(); ++hops) {
                const auto& entry = info.at(index);
                if (entry.bone == bone)
                    return entry.joint;
                index = entry.joint->parent;
            }
            return nullptr;
        };
        for (const auto& joint : joints) {
            const auto name = canonicalizeBoneToken(joint.name);
            const bool left =
                name == "lefthandmiddle1" || name == "leftmiddle1" || name == "middle01l";
            const bool right =
                name == "righthandmiddle1" || name == "rightmiddle1" || name == "middle01r";
            if (!left && !right)
                continue;
            const auto* wrist =
                ancestor(joint.parent, left ? HumanoidBone::LeftHand : HumanoidBone::RightHand);
            if (!wrist)
                continue;
            const auto* elbow = ancestor(wrist->parent, left ? HumanoidBone::LeftLowerArm
                                                             : HumanoidBone::RightLowerArm);
            if (!elbow || !std::isfinite(bend(position(elbow->index), position(wrist->index),
                                              position(joint.index))))
                continue;
            // A skeleton can be shared by several mesh skins (e.g. body and garments).
            if (std::none_of(chains.begin(), chains.end(),
                             [&](const auto& chain) { return chain.wrist == wrist->index; }))
                chains.push_back({elbow->index, wrist->index, joint.index, wrist->name});
        }
    }
    template <class Position> void observe(Position position, size_t key, double time, bool atKey) {
        for (const auto& chain : chains) {
            const double angle =
                bend(position(chain.elbow), position(chain.wrist), position(chain.knuckle));
            if (!std::isfinite(angle)) {
                if (degenerateSamples == 0)
                    firstDegenerate = {
                        {"joint", chain.name}, {"frame", key}, {"time_s", time}, {"at_key", atKey}};
                ++degenerateSamples;
                continue;
            }
            if (angle > maximum) {
                maximum = angle;
                peak = {{"joint", chain.name},
                        {"frame", key},
                        {"time_s", time},
                        {"at_key", atKey},
                        {"angle_deg", angle}};
            }
        }
    }
    bool valid() const { return degenerateSamples == 0 && maximum <= limit; }
    bool available() const { return !chains.empty(); }
    nlohmann::json report(const std::string& clip) const {
        std::vector<std::string> hands;
        for (const auto& chain : chains)
            hands.push_back(chain.name);
        return {{"status", !available() ? "unavailable"
                           : valid()    ? "pass"
                                        : "fail"},
                {"hands_measured", chains.size()},
                {"joints_measured", hands},
                {"clip", clip},
                {"limit_deg", limit},
                {"worst", peak},
                {"degenerate_samples", degenerateSamples},
                {"first_degenerate", firstDegenerate}};
    }

  private:
    static double bend(Vec3 elbow, Vec3 wrist, Vec3 knuckle) {
        Vec3 a{wrist.x - elbow.x, wrist.y - elbow.y, wrist.z - elbow.z};
        Vec3 b{knuckle.x - wrist.x, knuckle.y - wrist.y, knuckle.z - wrist.z};
        double la = std::hypot(a.x, a.y, a.z), lb = std::hypot(b.x, b.y, b.z);
        if (!(la > 1e-10 && lb > 1e-10))
            return std::numeric_limits<double>::quiet_NaN();
        return std::acos(std::clamp((a.x * b.x + a.y * b.y + a.z * b.z) / (la * lb), -1., 1.)) *
               180.0 / std::acos(-1.);
    }
};
} // namespace forge::detail
