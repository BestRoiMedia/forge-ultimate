#pragma once
#include <cctype>
#include <optional>
#include <string>

namespace forge::detail {
enum class HumanoidBone {
    Hips = 0,
    Spine,
    Chest,
    Neck,
    Head,
    LeftShoulder,
    LeftUpperArm,
    LeftLowerArm,
    LeftHand,
    RightShoulder,
    RightUpperArm,
    RightLowerArm,
    RightHand,
    LeftUpperLeg,
    LeftLowerLeg,
    LeftFoot,
    LeftToes,
    RightUpperLeg,
    RightLowerLeg,
    RightFoot,
    RightToes,
    Count
};

inline std::string canonicalizeBoneToken(const std::string& raw) {
    std::string s = raw;
    auto colon = s.rfind(':');
    if (colon != std::string::npos) {
        s = s.substr(colon + 1);
    }
    std::string out;
    for (unsigned char ch : s) {
        if (std::isalnum(ch)) {
            out += char(std::tolower(ch));
        }
    }
    return out;
}

inline std::optional<HumanoidBone> classifyHumanoidBone(const std::string& name) {
    std::string t = canonicalizeBoneToken(name);
    if (t == "hips" || t == "pelvis" || t == "hip" || t == "bip01pelvis" || t == "rootjoint") {
        return HumanoidBone::Hips;
    }
    if (t == "spine" || t == "spine01" || t == "waist" || t == "abdomen") {
        return HumanoidBone::Spine;
    }
    if (t == "spine1" || t == "spine2" || t == "spine02" || t == "chest" || t == "upperchest" ||
        t == "thorax") {
        return HumanoidBone::Chest;
    }
    if (t == "neck" || t == "neck01") {
        return HumanoidBone::Neck;
    }
    if (t == "head") {
        return HumanoidBone::Head;
    }
    if (t == "leftshoulder" || t == "shoulderl" || t == "claviclel" || t == "lclavicle") {
        return HumanoidBone::LeftShoulder;
    }
    if (t == "leftarm" || t == "leftupperarm" || t == "upperarml" || t == "arml" || t == "larm") {
        return HumanoidBone::LeftUpperArm;
    }
    if (t == "leftforearm" || t == "leftlowerarm" || t == "lowerarml" || t == "forearml" ||
        t == "lforearm") {
        return HumanoidBone::LeftLowerArm;
    }
    if (t == "lefthand" || t == "handl" || t == "lhand" || t == "wristl") {
        return HumanoidBone::LeftHand;
    }
    if (t == "rightshoulder" || t == "shoulderr" || t == "clavicler" || t == "rclavicle") {
        return HumanoidBone::RightShoulder;
    }
    if (t == "rightarm" || t == "rightupperarm" || t == "upperarmr" || t == "armr" || t == "rarm") {
        return HumanoidBone::RightUpperArm;
    }
    if (t == "rightforearm" || t == "rightlowerarm" || t == "lowerarmr" || t == "forearmr" ||
        t == "rforearm") {
        return HumanoidBone::RightLowerArm;
    }
    if (t == "righthand" || t == "handr" || t == "rhand" || t == "wristr") {
        return HumanoidBone::RightHand;
    }
    if (t == "leftupleg" || t == "leftupperleg" || t == "thighl" || t == "uplegl" ||
        t == "upperlegl" || t == "lthigh") {
        return HumanoidBone::LeftUpperLeg;
    }
    if (t == "leftleg" || t == "leftlowerleg" || t == "calfl" || t == "shinl" || t == "lowerlegl" ||
        t == "lcalf") {
        return HumanoidBone::LeftLowerLeg;
    }
    if (t == "leftfoot" || t == "footl" || t == "anklel" || t == "lfoot") {
        return HumanoidBone::LeftFoot;
    }
    if (t == "lefttoebase" || t == "lefttoes" || t == "toel" || t == "balll") {
        return HumanoidBone::LeftToes;
    }
    if (t == "rightupleg" || t == "rightupperleg" || t == "thighr" || t == "uplegr" ||
        t == "upperlegr" || t == "rthigh") {
        return HumanoidBone::RightUpperLeg;
    }
    if (t == "rightleg" || t == "rightlowerleg" || t == "calfr" || t == "shinr" ||
        t == "lowerlegr" || t == "rcalf") {
        return HumanoidBone::RightLowerLeg;
    }
    if (t == "rightfoot" || t == "footr" || t == "ankler" || t == "rfoot") {
        return HumanoidBone::RightFoot;
    }
    if (t == "righttoebase" || t == "righttoes" || t == "toer" || t == "ballr") {
        return HumanoidBone::RightToes;
    }
    return std::nullopt;
}

} // namespace forge::detail
