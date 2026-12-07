#pragma once
#include "forge/Core.hpp"
#include <array>
#include <map>
#include <memory>
namespace forge {
namespace blender {
class ForgeMesh;
}
struct RiggedModel;
struct RetargetResult;
struct RigAnimationClip;
struct GripQualityReport;
struct GaitQualityReport;
struct MorphTarget;
struct MorphIntegrityReport;
struct DrapeReport;
struct SecondaryMotionReport;
struct MotionPhysicsReport;
struct AnimationReport;
struct SourceTexturedMesh;
struct CrowdBake;
struct CharacterPackage;
struct BioPlausibilityReport;
struct SheetFidelityReport;

struct Socket {
    Vec3 position;
    Vec3 normal{0, 1, 0};
    Vec3 tangent{1, 0, 0};
};
struct Asset {
    Mesh mesh;
    std::map<std::string, Socket> sockets;
    std::vector<Mesh> shards;
    std::shared_ptr<RiggedModel> rig{};
    std::shared_ptr<RetargetResult> retargeted{};
    std::shared_ptr<RigAnimationClip> activeClip{};
    std::shared_ptr<GripQualityReport> gripQuality{};
    std::shared_ptr<GaitQualityReport> gaitQuality{};
    std::shared_ptr<std::vector<MorphTarget>> morphTargets{};
    std::shared_ptr<MorphIntegrityReport> morphIntegrity{};
    std::shared_ptr<DrapeReport> drapeReport{};
    std::shared_ptr<SecondaryMotionReport> secondaryReport{};
    std::shared_ptr<MotionPhysicsReport> motionPhysics{};
    std::shared_ptr<AnimationReport> animationReport{};
    std::shared_ptr<CrowdBake> crowd{};
    std::shared_ptr<CharacterPackage> package{};
    std::shared_ptr<SourceTexturedMesh> reprojectSource{};
    std::shared_ptr<BioPlausibilityReport> bioReport{};
    std::string bioGenomeJSON{};
    std::shared_ptr<SheetFidelityReport> sheetReport{};
    std::string sheetTurnaroundPath{};
    std::string sheetDetailPath{};
    std::shared_ptr<blender::ForgeMesh> editableMesh{};
    std::string blenderReportJSON{};
};
std::array<Vec3, 3> socketAxes(const Socket& s);
Asset anchored(Mesh mesh);
Asset attach(const Asset& source, const std::string& sourceSocket, const Asset& target,
             const std::string& targetSocket, double gap = 0);
Asset grounded(const Asset& input, double floor = 0);
Asset cutMortise(const Asset& input, const std::string& socketName, Vec3 dimensions,
                 Vec3 offset = {});
Asset addTenon(const Asset& input, const std::string& socketName, Vec3 dimensions,
               Vec3 offset = {});
double socketGap(const Asset& a, const std::string& sa, const Asset& b, const std::string& sb);
double overlapVolume(const Asset& a, const Asset& b);
} // namespace forge
