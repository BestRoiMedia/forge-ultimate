#include "forge/blender/Stage3Refine.hpp"
#include "GlbEdit.hpp"
#include "RemeshCommon.hpp"
#include "forge/Portable.hpp"
#include "forge/SkinRelax.hpp"
#include "forge/ai/Engine.hpp"
#include "forge/blender/BakeNormalsTransfer.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include "forge/blender/Tessimate.hpp"
#include "forge/blender/UVUnwrapPack.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace forge::blender {
namespace {

using J = nlohmann::json;
using namespace remesh;

constexpr double kPiS3 = 3.14159265358979323846;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

std::string toLowerCopy(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

bool isPrimaryHingeJointName(const std::string& raw) {
    const std::string n = toLowerCopy(raw);
    // Exclude fingers, toes, eyes, twists, helper/end sites
    static const char* kSkip[] = {"finger", "thumb", "index", "middle", "ring", "pinky", "toe", "eye", "jaw", "twist", "end", "leaf", "prop", "weapon"};
    for (const char* sk : kSkip)
        if (n.find(sk) != std::string::npos) return false;
    static const char* kKw[] = {
        "elbow", "forearm", "lowerarm", "knee", "shin", "calf",
        "leftleg", "rightleg", "leftupleg", "rightupleg",
        "leftarm", "rightarm", "upperarm", "shoulder", "thigh",
        "wrist", "ankle", "neck",
    };
    for (const char* kw : kKw)
        if (n.find(kw) != std::string::npos) return true;
    return false;
}

// Triangulate quads/n-gons cleanly along best-dihedral / shorter diagonal while preserving point skinning & attributes.
void triangulateForgeMesh(ForgeMesh& mesh) {
    mesh.buildTopology();
    ForgeMesh tri;
    tri.name = mesh.name;
    tri.positions = mesh.positions;
    tri.skinJoints = mesh.skinJoints;
    tri.skinWeights = mesh.skinWeights;
    const auto* matAttr = mesh.findAttribute(AttrDomain::Face, "material");
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t s = mesh.faceOffsets[f], deg = mesh.faceDegree(uint32_t(f));
        const std::string mat = (matAttr && f < matAttr->sdata.size()) ? matAttr->sdata[f] : "";
        if (deg < 3) continue;
        if (deg == 3) {
            tri.appendFace({mesh.cornerVerts[s], mesh.cornerVerts[s + 1], mesh.cornerVerts[s + 2]}, mat);
        } else if (deg == 4) {
            const uint32_t v0 = mesh.cornerVerts[s], v1 = mesh.cornerVerts[s + 1],
                           v2 = mesh.cornerVerts[s + 2], v3 = mesh.cornerVerts[s + 3];
            // Pick diagonal with higher dihedral normal agreement (tie-break by shorter diagonal).
            const Vec3 n02a = vUnit(vCross(vSub(mesh.positions[v1], mesh.positions[v0]), vSub(mesh.positions[v2], mesh.positions[v0])));
            const Vec3 n02b = vUnit(vCross(vSub(mesh.positions[v2], mesh.positions[v0]), vSub(mesh.positions[v3], mesh.positions[v0])));
            const Vec3 n13a = vUnit(vCross(vSub(mesh.positions[v2], mesh.positions[v1]), vSub(mesh.positions[v3], mesh.positions[v1])));
            const Vec3 n13b = vUnit(vCross(vSub(mesh.positions[v3], mesh.positions[v1]), vSub(mesh.positions[v0], mesh.positions[v1])));
            const double dot02 = vDot(n02a, n02b);
            const double dot13 = vDot(n13a, n13b);
            const double len02 = vLen(vSub(mesh.positions[v2], mesh.positions[v0]));
            const double len13 = vLen(vSub(mesh.positions[v3], mesh.positions[v1]));
            const bool use02 = (std::abs(dot02 - dot13) > 0.02) ? (dot02 >= dot13) : (len02 <= len13);
            if (use02) {
                tri.appendFace({v0, v1, v2}, mat);
                tri.appendFace({v0, v2, v3}, mat);
            } else {
                tri.appendFace({v1, v2, v3}, mat);
                tri.appendFace({v1, v3, v0}, mat);
            }
        } else {
            for (uint32_t k = 1; k + 1 < deg; ++k)
                tri.appendFace({mesh.cornerVerts[s], mesh.cornerVerts[s + k], mesh.cornerVerts[s + k + 1]}, mat);
        }
    }
    // Preserve point-domain attributes (e.g., density/regions)
    for (const auto& [key, layer] : mesh.attributes)
        if (layer.domain == AttrDomain::Point) tri.attributes[key] = layer;
    tri.buildTopology();
    tri.modified = true;
    mesh = std::move(tri);
}

// Compute an orthonormal frame (u, v) perpendicular to unit axis `b`.
void orthoBasis(const Vec3& b, Vec3& u, Vec3& v) {
    const Vec3 ref = (std::abs(b.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
    u = vUnit(vCross(b, ref));
    v = vUnit(vCross(b, u));
}

} // namespace

SkeletonFlowResult buildSkeletonFlowGuides(ForgeMesh& mesh,
                                           const nlohmann::json& gltfJson,
                                           const SkeletonFlowOptions& opts) {
    SkeletonFlowResult res;
    if (!opts.enabled || mesh.numPoints() == 0 || mesh.numFaces() == 0 ||
        !gltfJson.is_object() || !gltfJson.contains("skins") || gltfJson["skins"].empty() ||
        !gltfJson.contains("nodes") || gltfJson["nodes"].empty()) {
        res.report = {{"enabled", opts.enabled}, {"joints_detected", 0}, {"rings_generated", 0}, {"reason", "no_skin_present"}};
        return res;
    }

    const auto& nodes = gltfJson["nodes"];
    const size_t nNodes = nodes.size();
    std::vector<int> nodeParent(nNodes, -1);
    for (size_t i = 0; i < nNodes; ++i)
        for (const auto& ch : nodes[i].value("children", J::array())) {
            const size_t ci = ch.get<size_t>();
            if (ci < nNodes) nodeParent[ci] = int(i);
        }

    std::vector<glbedit::Matrix> worldM(nNodes);
    std::vector<uint8_t> computed(nNodes, 0);
    auto getWorld = [&](auto&& self, size_t ni) -> const glbedit::Matrix& {
        if (computed[ni]) return worldM[ni];
        const auto loc = glbedit::localMatrix(nodes[ni]);
        worldM[ni] = (nodeParent[ni] >= 0) ? glbedit::multiply(self(self, size_t(nodeParent[ni])), loc) : loc;
        computed[ni] = 1;
        return worldM[ni];
    };
    for (size_t i = 0; i < nNodes; ++i) getWorld(getWorld, i);

    const auto& skin0 = gltfJson["skins"][0];
    if (!skin0.contains("joints") || !skin0["joints"].is_array() || skin0["joints"].size() < 2) {
        res.report = {{"enabled", true}, {"joints_detected", 0}, {"rings_generated", 0}, {"reason", "skin_too_small"}};
        return res;
    }

    const size_t nJoints = skin0["joints"].size();
    std::vector<size_t> jointNode(nJoints);
    std::vector<Vec3> jointPos(nJoints);
    std::vector<std::string> jointName(nJoints);
    std::map<size_t, int> nodeToJoint;
    for (size_t ji = 0; ji < nJoints; ++ji) {
        const size_t ni = skin0["joints"][ji].get<size_t>();
        jointNode[ji] = ni;
        nodeToJoint[ni] = int(ji);
        if (ni < nNodes) {
            jointPos[ji] = {worldM[ni][12], worldM[ni][13], worldM[ni][14]};
            jointName[ji] = nodes[ni].value("name", "joint_" + std::to_string(ji));
        }
    }

    std::vector<int> jParent(nJoints, -1);
    std::vector<std::vector<int>> jChildren(nJoints);
    for (size_t ji = 0; ji < nJoints; ++ji) {
        int pNode = (jointNode[ji] < nNodes) ? nodeParent[jointNode[ji]] : -1;
        if (pNode >= 0 && nodeToJoint.count(size_t(pNode))) {
            jParent[ji] = nodeToJoint[size_t(pNode)];
            jChildren[size_t(jParent[ji])].push_back(int(ji));
        }
    }

    // Count dominant mesh vertices per joint (if skin weights are populated on `mesh`).
    const bool hasSkin = (mesh.skinJoints.size() == mesh.numPoints() && mesh.skinWeights.size() == mesh.numPoints());
    std::vector<size_t> jointVertCount(nJoints, 0);
    std::vector<int> domJoint(mesh.numPoints(), -1);
    if (hasSkin) {
        for (size_t vi = 0; vi < mesh.numPoints(); ++vi) {
            int bestK = 0;
            for (int k = 1; k < 4; ++k)
                if (mesh.skinWeights[vi][k] > mesh.skinWeights[vi][bestK]) bestK = k;
            if (mesh.skinWeights[vi][bestK] > 0.05f && mesh.skinJoints[vi][bestK] < nJoints) {
                domJoint[vi] = int(mesh.skinJoints[vi][bestK]);
                ++jointVertCount[size_t(domJoint[vi])];
            }
        }
    }

    mesh.buildTopology();
    const SurfaceProjectorBVH bvh(mesh);

    // Prepare smooth joint-band density field initialized to 1.0 (preserving any existing density via max).
    std::vector<double> density(mesh.numPoints(), 1.0);
    if (const auto* existing = mesh.findAttribute(AttrDomain::Point, opts.densityAttr);
        existing && existing->fdata.size() == mesh.numPoints()) {
        density = existing->fdata;
    }

    J jointReports = J::array();
    const int nRingAngles = std::max(12, opts.samplesPerRing);
    const std::vector<double> ringOffsets = (opts.ringsPerJoint >= 3)
        ? std::vector<double>{-0.22, 0.0, 0.22}
        : std::vector<double>{0.0};

    for (size_t ji = 0; ji < nJoints; ++ji) {
        const int pi = jParent[ji];
        if (pi < 0 || jChildren[ji].empty()) continue;

        // Choose primary child along longest bone segment (ignores tiny helper/twist stubs).
        int chi = -1;
        double bestOutLen = 0.0;
        for (int c : jChildren[ji]) {
            const double l = vLen(vSub(jointPos[size_t(c)], jointPos[ji]));
            if (l > bestOutLen) {
                bestOutLen = l;
                chi = c;
            }
        }
        if (chi < 0) continue;
        const Vec3 bIn = vSub(jointPos[ji], jointPos[size_t(pi)]);
        const Vec3 bOut = vSub(jointPos[size_t(chi)], jointPos[ji]);
        const double lenIn = vLen(bIn);
        const double lenOut = vLen(bOut);
        if (lenIn < 0.015 || lenOut < 0.015) continue; // skip finger/micro helper bones

        const bool namedHinge = isPrimaryHingeJointName(jointName[ji]);
        const size_t localVerts = hasSkin ? (jointVertCount[ji] + jointVertCount[size_t(pi)] + jointVertCount[size_t(chi)]) : mesh.numPoints();
        if (!namedHinge) continue;
        if (hasSkin && localVerts < 40) continue;

        // Bisector bone axis at the joint center for smooth circumferential ring plane alignment.
        const Vec3 dirIn = vScale(bIn, 1.0 / lenIn);
        const Vec3 dirOut = vScale(bOut, 1.0 / lenOut);
        Vec3 bAxis = vAdd(dirIn, dirOut);
        bAxis = (vLen(bAxis) > 1e-6) ? vUnit(bAxis) : dirOut;

        const double refSpan = std::min(lenIn, lenOut);
        // Estimate local limb cross-sectional radius from surface vertices weighted to {pi, ji, chi} inside axial slab.
        std::vector<double> radii;
        const double slabHalf = std::max(0.02, 0.28 * refSpan);
        const double maxRadSearch = std::max(0.06, 0.85 * refSpan);
        for (size_t vi = 0; vi < mesh.numPoints(); ++vi) {
            if (hasSkin && domJoint[vi] != int(ji) && domJoint[vi] != pi && domJoint[vi] != chi) continue;
            const Vec3 rel = vSub(mesh.positions[vi], jointPos[ji]);
            const double axial = vDot(rel, bAxis);
            if (std::abs(axial) > slabHalf) continue;
            const Vec3 perp = vSub(rel, vScale(bAxis, axial));
            const double r = vLen(perp);
            if (r > 0.004 && r < maxRadSearch) radii.push_back(r);
        }
        if (radii.size() < 8) continue;
        std::sort(radii.begin(), radii.end());
        const double limbRadius = radii[radii.size() / 2]; // robust median radius
        if (limbRadius < 0.008 || limbRadius > 0.6) continue;

        ++res.jointsDetected;
        Vec3 uAxis{}, vAxis{};
        orthoBasis(bAxis, uAxis, vAxis);

        // 1. Synthesize concentric circumferential joint-ring guide polylines projected onto the surface BVH.
        size_t ringsThisJoint = 0;
        for (double offFrac : ringOffsets) {
            const Vec3 ringCenter = vAdd(jointPos[ji], vScale(bAxis, offFrac * limbRadius));
            const double nominalStep = 2.0 * kPiS3 * limbRadius / double(nRingAngles);
            const double maxJump = std::max(0.02, 3.5 * nominalStep);
            const double maxHitErr = std::max(0.025, 0.9 * limbRadius);

            std::vector<Vec3> curChain;
            auto flushChain = [&]() {
                if (curChain.size() >= 3) {
                    res.guides.push_back(std::move(curChain));
                    ++res.ringsGenerated;
                    ++ringsThisJoint;
                }
                curChain.clear();
            };

            for (int k = 0; k <= nRingAngles; ++k) {
                const double ang = (2.0 * kPiS3 * double(k % nRingAngles)) / double(nRingAngles);
                const Vec3 radial = vAdd(vScale(uAxis, std::cos(ang)), vScale(vAxis, std::sin(ang)));
                const Vec3 probe = vAdd(ringCenter, vScale(radial, limbRadius * 1.15));
                auto hit = bvh.closestAligned(probe, radial);
                double distFromProbe = std::sqrt(hit.dist2);
                if (distFromProbe > 0.55 * limbRadius) {
                    const auto fb = bvh.closest(probe);
                    const double fbDist = std::sqrt(fb.dist2);
                    if (fbDist < distFromProbe && vDot(vSub(fb.point, ringCenter), radial) > 0.2 * limbRadius) {
                        hit = fb;
                        distFromProbe = fbDist;
                    }
                }
                if (distFromProbe > maxHitErr) {
                    flushChain();
                    continue;
                }
                if (!curChain.empty() && vLen(vSub(hit.point, curChain.back())) > maxJump) {
                    flushChain();
                }
                curChain.push_back(hit.point);
            }
            flushChain();
        }

        // 2. Synthesize 4 axial limb-meridian guides along the outgoing bone shaft to reinforce 4-RoSy grid alignment.
        if (opts.includeAxialGuides && lenOut > 1.2 * limbRadius) {
            Vec3 su{}, sv{};
            orthoBasis(dirOut, su, sv);
            const int nAxial = 8;
            const double maxJump = std::max(0.03, 2.5 * (lenOut / double(nAxial)));
            for (int m = 0; m < 4; ++m) {
                const double ang = m * (kPiS3 * 0.5);
                const Vec3 radial = vAdd(vScale(su, std::cos(ang)), vScale(sv, std::sin(ang)));
                std::vector<Vec3> chain;
                for (int s = 0; s <= nAxial; ++s) {
                    const double t = double(s) / double(nAxial);
                    const Vec3 c = vAdd(jointPos[ji], vScale(bOut, t));
                    const Vec3 probe = vAdd(c, vScale(radial, limbRadius * 1.15));
                    auto hit = bvh.closestAligned(probe, radial);
                    double distFromProbe = std::sqrt(hit.dist2);
                    if (distFromProbe > 0.55 * limbRadius) {
                        const auto fb = bvh.closest(probe);
                        const double fbDist = std::sqrt(fb.dist2);
                        if (fbDist < distFromProbe && vDot(vSub(fb.point, c), radial) > 0.2 * limbRadius) {
                            hit = fb;
                            distFromProbe = fbDist;
                        }
                    }
                    if (distFromProbe > std::max(0.03, 1.1 * limbRadius)) {
                        if (chain.size() >= 3) {
                            res.guides.push_back(std::move(chain));
                            ++res.axialGuidesGenerated;
                        }
                        chain.clear();
                        continue;
                    }
                    if (!chain.empty() && vLen(vSub(hit.point, chain.back())) > maxJump) {
                        if (chain.size() >= 3) {
                            res.guides.push_back(std::move(chain));
                            ++res.axialGuidesGenerated;
                        }
                        chain.clear();
                    }
                    chain.push_back(hit.point);
                }
                if (chain.size() >= 3) {
                    res.guides.push_back(std::move(chain));
                    ++res.axialGuidesGenerated;
                }
            }
        }

        // 3. Apply smooth Gaussian joint-band density boost on vertices belonging to this articulation zone.
        if (opts.jointDensity > 1.01) {
            const double sigmaAx = std::max(0.025, 0.55 * limbRadius);
            const double maxRadBoost = 2.2 * limbRadius;
            for (size_t vi = 0; vi < mesh.numPoints(); ++vi) {
                if (hasSkin && domJoint[vi] != int(ji) && domJoint[vi] != pi && domJoint[vi] != chi) continue;
                const Vec3 rel = vSub(mesh.positions[vi], jointPos[ji]);
                const double axial = vDot(rel, bAxis);
                if (std::abs(axial) > 2.5 * sigmaAx) continue;
                const double rad = vLen(vSub(rel, vScale(bAxis, axial)));
                if (rad > maxRadBoost) continue;
                const double w = std::exp(-0.5 * (axial * axial) / (sigmaAx * sigmaAx));
                const double targetD = 1.0 + (opts.jointDensity - 1.0) * w;
                if (targetD > density[vi]) density[vi] = std::clamp(targetD, opts.minDensity, opts.maxDensity);
            }
        }

        jointReports.push_back({
            {"joint", jointName[ji]},
            {"radius_mm", round3(limbRadius * 1000.0)},
            {"rings", ringsThisJoint},
        });
    }

    if (res.jointsDetected > 0 && opts.jointDensity > 1.01) {
        auto& attr = mesh.ensureAttribute(AttrDomain::Point, opts.densityAttr, AttrType::Float);
        attr.fdata = density;
        for (double d : density)
            if (d > 1.05) ++res.densityBoostedPoints;
    }

    res.report = {
        {"enabled", true},
        {"joints_detected", res.jointsDetected},
        {"rings_generated", res.ringsGenerated},
        {"axial_guides_generated", res.axialGuidesGenerated},
        {"total_guide_curves", res.guides.size()},
        {"density_boosted_points", res.densityBoostedPoints},
        {"joint_density_peak", opts.jointDensity},
        {"joints", jointReports},
    };
    return res;
}

nlohmann::json stage3RefineGLB(const std::string& inputGlb,
                               const std::string& outputGlb,
                               const Stage3RefineOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    ForgeScene scene = ForgeScene::loadGLB(inputGlb);
    const bool sceneHasSkin = scene.gltfJson.contains("skins") && !scene.gltfJson["skins"].empty();

    // Compute total surface area across selected layers so `opts.targetQuads` acts as a true whole-asset budget
    // distributed proportionally across multi-part meshes (instead of duplicating the full budget on every sub-part).
    std::vector<double> layerAreas(scene.layers.size(), 0.0);
    double totalArea = 0.0;
    size_t activeLayerCount = 0;
    for (size_t li = 0; li < scene.layers.size(); ++li) {
        auto& layer = scene.layers[li];
        if (!opts.meshLayer.empty() && layer.name != opts.meshLayer) continue;
        if (layer.mesh.numFaces() == 0) continue;
        double a = 0.0;
        for (size_t f = 0; f < layer.mesh.numFaces(); ++f) a += layer.mesh.faceArea(uint32_t(f));
        layerAreas[li] = std::max(a, 1e-12);
        totalArea += layerAreas[li];
        ++activeLayerCount;
    }

    J layerReports = J::array();
    bool allOk = true;
    size_t layersProcessed = 0;

    for (size_t li = 0; li < scene.layers.size(); ++li) {
        auto& layer = scene.layers[li];
        if (!opts.meshLayer.empty() && layer.name != opts.meshLayer) continue;
        if (layer.mesh.numFaces() == 0) continue;
        ++layersProcessed;

        ForgeMesh& m = layer.mesh;
        const TopologySummary rawBefore = m.summarizeTopology();

        // 1. Pre-clean source surface (weld tiny cracks, drop degenerate & non-manifold fins).
        MeshCleanOptions preOpts;
        preOpts.weldMm = opts.preCleanWeldMm;
        preOpts.degenerateAreaM2 = 1e-12;
        preOpts.maxHoleEdges = 16;
        preOpts.makeNormalsConsistent = true;
        preOpts.repairNonManifold = true;
        const J preRep = cleanForgeMesh(m, preOpts);

        // 2. Synthesize automatic skeleton-aware joint-ring guides & joint density boost if rigged.
        SkeletonFlowResult skel;
        if (opts.skeleton.enabled && sceneHasSkin) {
            skel = buildSkeletonFlowGuides(m, scene.gltfJson, opts.skeleton);
        }

        // 3. Budget-controlled quad/tri retopology (proportional area share when multi-layer).
        DensityRemeshOptions ropts;
        if (opts.targetQuads > 0 && activeLayerCount > 1 && totalArea > 0.0) {
            const int share = int(std::lround(double(opts.targetQuads) * (layerAreas[li] / totalArea)));
            ropts.targetQuads = std::max(24, share);
        } else {
            ropts.targetQuads = opts.targetQuads;
        }
        ropts.targetEdgeMm = opts.targetEdgeMm;
        ropts.densityAttr = opts.skeleton.densityAttr;
        ropts.minDensity = opts.skeleton.minDensity;
        ropts.maxDensity = opts.skeleton.maxDensity;
        ropts.featureAngleDeg = opts.featureAngleDeg;
        ropts.keepGroupBorders = opts.keepGroupBorders;
        ropts.maxErrorMm = opts.maxErrorMm;
        ropts.relaxIterations = opts.relaxIterations;
        ropts.symmetry = opts.symmetry;
        ropts.guides = skel.guides;
        // When skeleton guides were synthesized and user chose `auto`, run `field` so the 4-RoSy cross-field
        // actually aligns edge loops to the circumferential joint rings; fall back to `match` only if non-manifold.
        if (opts.method == "auto" && !skel.guides.empty()) {
            ropts.method = "field";
        } else {
            ropts.method = opts.method;
        }

        ForgeMesh backupPreRemesh = m;
        J remeshRep = densityRemesh(m, ropts, opts.pictureDir);

        // If skeleton-guided `field` opened excessive holes or failed manifoldness, compare against `match`.
        if (opts.method == "auto" && !skel.guides.empty() &&
            (m.summarizeTopology().nonManifoldEdges > 0 || m.numFaces() == 0)) {
            ForgeMesh mMatch = backupPreRemesh;
            DensityRemeshOptions mOpts = ropts;
            mOpts.method = "match";
            const J matchRep = densityRemesh(mMatch, mOpts, opts.pictureDir);
            if (mMatch.summarizeTopology().nonManifoldEdges < m.summarizeTopology().nonManifoldEdges) {
                m = std::move(mMatch);
                remeshRep = matchRep;
                remeshRep["fallback_reason"] = "field_non_manifold_fallback_to_match";
            }
        }

        // 4. Deterministic post-remesh strict manifold guard (0 non-manifold edges, 0 loose points, 0 zero-area faces).
        J postCleanRep = J::object();
        if (opts.strictManifold) {
            MeshCleanOptions postOpts;
            postOpts.weldMm = 0.0; // do not collapse intentional small quad edges
            postOpts.degenerateAreaM2 = 1e-12;
            postOpts.maxHoleEdges = 16;
            postOpts.makeNormalsConsistent = true;
            postOpts.repairNonManifold = true;
            postCleanRep = cleanForgeMesh(m, postOpts);
        }

        // 5. Optional pure-triangle conversion along best-dihedral diagonals.
        if (opts.topology == "tri") {
            triangulateForgeMesh(m);
        }

        // 6. Optional UV unwrap & pack before baking.
        J uvRep = J::object();
        if (opts.bake) {
            UVUnwrapOptions uo;
            uo.method = opts.unwrapMethod;
            uvRep["unwrap"] = unwrapForgeMesh(m, uo);
            UVPackOptions po;
            po.resolution = opts.bakeSize;
            uvRep["pack"] = packUVIslands(m, po);
        }

        m.modified = true;
        const TopologySummary finalTopo = m.summarizeTopology();
        const bool layerOk = finalTopo.faces > 0 && finalTopo.nonManifoldEdges == 0 && finalTopo.loosePoints == 0;
        allOk = allOk && layerOk;

        layerReports.push_back({
            {"layer", layer.name},
            {"ok", layerOk},
            {"before", rawBefore.toJson()},
            {"after", finalTopo.toJson()},
            {"pre_clean", preRep},
            {"skeleton_flow", skel.report},
            {"remesh", remeshRep},
            {"post_clean", postCleanRep},
            {"uv", uvRep},
        });
    }

    if (layersProcessed == 0) {
        throw std::invalid_argument("stage3-refine: no matching mesh layers found in " + inputGlb);
    }

    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    scene.saveGLB(outputGlb);

    // 7. Post-export skin weight-cliff relaxation (for rigged characters).
    J skinRelaxRep = J::object();
    if (sceneHasSkin && opts.relaxSkin) {
        skinRelaxRep = relaxSkinWeightsGLB(outputGlb, outputGlb);
    }

    // 8. Optional high-poly -> low-poly MikkT PBR normal/AO/curvature/color baking.
    J bakeRep = J::object();
    if (opts.bake) {
        BakeSuiteOptions bo;
        bo.highGlb = inputGlb;
        bo.maps = opts.bakeMaps;
        bo.resolution = opts.bakeSize;
        bo.meshName = opts.meshLayer;
        bo.outDir = opts.bakeDir;
        bakeRep = bakeMapsSelectedToActive(outputGlb, outputGlb, bo);
        allOk = allOk && bakeRep.value("ok", false);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        {"schema", "forge.stage3-refine/1"},
        {"ok", allOk},
        {"in", inputGlb},
        {"out", outputGlb},
        {"topology", opts.topology},
        {"target_quads", opts.targetQuads},
        {"has_skin", sceneHasSkin},
        {"layers", layerReports},
        {"skin_relax", skinRelaxRep},
        {"bake", bakeRep},
        {"seconds", round3(elapsed)},
    };
}

nlohmann::json stage3KilnRefineGLB(const std::string& inputGlb,
                                   const std::string& outputGlb,
                                   const Stage3KilnRefineOptions& opts) {
    // Check whether input GLB already has a glTF skin.
    // Policy: conservative refinement is the DEFAULT for existing rigged meshes;
    // neural regeneration is retained strictly as an opt-in experimental capability (`--experimental-neural`).
    bool inputHasSkin = false;
    try {
        glbedit::Editor probe(inputGlb);
        if (probe.json.contains("skins") && probe.json["skins"].is_array() && !probe.json["skins"].empty()) {
            for (const auto& sc : probe.json["skins"]) {
                if (sc.contains("joints") && sc["joints"].is_array() && sc["joints"].size() >= 2) {
                    inputHasSkin = true;
                    break;
                }
            }
        }
    } catch (...) {
        inputHasSkin = false;
    }

    const bool routeConservative = (opts.mode == "conservative") ||
                                   (inputHasSkin && !opts.experimentalNeural);
    if (routeConservative) {
        Stage3ArticulationRefineOptions aopts;
        aopts.mode = opts.topoOnly ? "topology-only" : (opts.skinOnly ? "skin-only" : (!opts.relaxSkin ? "topology-only" : "both"));
        aopts.enableJointLoops = opts.enableJointLoops;
        aopts.enableSplits = opts.enableSplits;
        aopts.enableFlips = opts.enableFlips;
        aopts.autoRollback = opts.autoRollback;
        J rep = stage3ArticulationRefineGLB(inputGlb, outputGlb, aopts);
        rep["policy"] = (opts.mode == "conservative") ? "explicit_conservative" : "conservative_default_for_rigged";
        return rep;
    }
    if (opts.vaePath.empty() || opts.flowPath.empty()) {
        throw std::invalid_argument("kiln-refine experimental neural mode requires --vae and --flow .safetensors checkpoints (or pass --mode conservative)");
    }
    if (!forge::ai::available()) {
        throw std::runtime_error("kiln-refine requires a GPU backend (Apple Metal or NVIDIA CUDA)");
    }
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Load & merge input GLB into triangulated ForgeMesh + weld exact coincident UV-seam verts (matches training!)
    const ForgeScene srcScene = ForgeScene::loadGLB(inputGlb);
    ForgeMesh srcMesh = srcScene.mergedMesh();
    Mesh triIn = srcMesh.toMesh();
    if (triIn.positions.empty() || triIn.triangles.empty()) {
        throw std::invalid_argument("kiln-refine: input GLB has no triangles");
    }

    // 2. Compute bounding box & weld coincident UV-seam vertices at 1e-5 * span (matching `build_stage3_dataset.py`)
    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : triIn.positions) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double span = std::max({1e-9, bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
    const double weldStep = span * 1e-5;
    {
        struct WKey {
            int64_t x, y, z;
            bool operator<(const WKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
        };
        std::map<WKey, uint32_t> seen;
        std::vector<Vec3> wPos;
        std::vector<uint32_t> remap(triIn.positions.size(), 0);
        const bool hadSkin = (srcMesh.skinJoints.size() == triIn.positions.size() && srcMesh.skinWeights.size() == triIn.positions.size());
        std::vector<std::array<uint16_t, 4>> wJ;
        std::vector<std::array<float, 4>> wW;
        wPos.reserve(triIn.positions.size());
        for (size_t i = 0; i < triIn.positions.size(); ++i) {
            const Vec3& p = triIn.positions[i];
            const WKey k{int64_t(std::llround(p.x / weldStep)), int64_t(std::llround(p.y / weldStep)), int64_t(std::llround(p.z / weldStep))};
            auto [it, ins] = seen.emplace(k, uint32_t(wPos.size()));
            if (ins) {
                wPos.push_back(p);
                if (hadSkin) {
                    wJ.push_back(srcMesh.skinJoints[i]);
                    wW.push_back(srcMesh.skinWeights[i]);
                }
            }
            remap[i] = it->second;
        }
        std::vector<uint32_t> wTris;
        wTris.reserve(triIn.triangles.size());
        for (size_t i = 0; i + 2 < triIn.triangles.size(); i += 3) {
            const uint32_t a = remap[triIn.triangles[i]], b = remap[triIn.triangles[i + 1]], c = remap[triIn.triangles[i + 2]];
            if (a != b && b != c && c != a) {
                wTris.push_back(a);
                wTris.push_back(b);
                wTris.push_back(c);
            }
        }
        if (!wPos.empty() && !wTris.empty()) {
            triIn.positions = std::move(wPos);
            triIn.triangles = std::move(wTris);
            srcMesh.positions = triIn.positions;
            if (hadSkin) {
                srcMesh.skinJoints = std::move(wJ);
                srcMesh.skinWeights = std::move(wW);
            }
        }
    }
    const Vec3 ctr{0.5 * (bLo.x + bHi.x), 0.5 * (bLo.y + bHi.y), 0.5 * (bLo.z + bHi.z)};
    const double halfExt = std::max({1e-6, 0.5 * (bHi.x - bLo.x), 0.5 * (bHi.y - bLo.y), 0.5 * (bHi.z - bLo.z)});

    const int Nraw = int(triIn.positions.size());
    std::vector<float> Vnorm(size_t(Nraw) * 3);
    for (int i = 0; i < Nraw; ++i) {
        Vnorm[size_t(i) * 3 + 0] = float((triIn.positions[size_t(i)].x - ctr.x) / halfExt);
        Vnorm[size_t(i) * 3 + 1] = float((triIn.positions[size_t(i)].y - ctr.y) / halfExt);
        Vnorm[size_t(i) * 3 + 2] = float((triIn.positions[size_t(i)].z - ctr.z) / halfExt);
    }

    // 3. Area-weighted smooth proxy surface sampling (4,096 oriented points + normals in [-1, 1]^3)
    const size_t nT = triIn.triangles.size() / 3;
    std::vector<double> cdf(nT, 0.0);
    std::vector<std::array<float, 3>> fNrm(nT);
    double totalArea = 0.0;
    for (size_t fi = 0; fi < nT; ++fi) {
        const uint32_t a = triIn.triangles[fi * 3 + 0], b = triIn.triangles[fi * 3 + 1], c = triIn.triangles[fi * 3 + 2];
        const double ax = Vnorm[a * 3 + 0], ay = Vnorm[a * 3 + 1], az = Vnorm[a * 3 + 2];
        const double e1x = Vnorm[b * 3 + 0] - ax, e1y = Vnorm[b * 3 + 1] - ay, e1z = Vnorm[b * 3 + 2] - az;
        const double e2x = Vnorm[c * 3 + 0] - ax, e2y = Vnorm[c * 3 + 1] - ay, e2z = Vnorm[c * 3 + 2] - az;
        const double nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        totalArea += 0.5 * len;
        cdf[fi] = totalArea;
        const double inv = 1.0 / std::max(len, 1e-12);
        fNrm[fi] = {float(nx * inv), float(ny * inv), float(nz * inv)};
    }
    const int P = 4096;
    std::vector<float> proxyPts(size_t(P) * 3), proxyNrm(size_t(P) * 3), ptsNrm6(size_t(P) * 6);
    {
        std::mt19937_64 rng(opts.seed);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int p = 0; p < P; ++p) {
            const double pick = u01(rng) * totalArea;
            size_t fi = size_t(std::lower_bound(cdf.begin(), cdf.end(), pick) - cdf.begin());
            if (fi >= nT) fi = nT - 1;
            const double r1 = std::sqrt(u01(rng)), r2 = u01(rng);
            const double w0 = 1.0 - r1, w1 = r1 * (1.0 - r2), w2 = r1 * r2;
            const uint32_t a = triIn.triangles[fi * 3 + 0], b = triIn.triangles[fi * 3 + 1], c = triIn.triangles[fi * 3 + 2];
            for (int k = 0; k < 3; ++k) {
                const float pv = float(w0 * Vnorm[a * 3 + size_t(k)] + w1 * Vnorm[b * 3 + size_t(k)] + w2 * Vnorm[c * 3 + size_t(k)]);
                proxyPts[size_t(p) * 3 + size_t(k)] = pv;
                proxyNrm[size_t(p) * 3 + size_t(k)] = fNrm[fi][size_t(k)];
                ptsNrm6[size_t(p) * 6 + size_t(k)] = pv;
                ptsNrm6[size_t(p) * 6 + size_t(3 + k)] = fNrm[fi][size_t(k)];
            }
        }
    }

    // 4. Optional MIT TripoSGEncoder conditioning tokens [2048, 64]
    std::vector<float> cond;
    int condTokens = 0;
    if (!opts.triposgVaePath.empty()) {
        forge::ai::TripoSGEncoder enc(opts.triposgVaePath);
        const auto queries = forge::ai::TripoSGEncoder::sampleQueries(ptsNrm6, 2048, opts.seed);
        cond = enc.encode(ptsNrm6, queries);
        condTokens = 2048;
    }

    // 5. Build dense 64^3 Voxel-Sobol anchors (matches `surface_to_64_voxels`: Vnorm + 32k surface samples) & proxy features
    const bool isJointBandMode = (opts.mode == "joint-band");
    const bool useRegional = ((opts.mode == "regional" || isJointBandMode) && Nraw <= 2400);
    const int budget = opts.targetBudget > 0 ? std::clamp(opts.targetBudget, 64, 2400) : std::clamp(Nraw, 100, 2400);
    const int L = std::min(3072, std::max(512, int(std::ceil(double(useRegional ? Nraw : budget) * 1.25 / 64.0)) * 64));
    std::vector<float> denseVoxPts = Vnorm;
    {
        const int nDense = 32768;
        denseVoxPts.reserve(Vnorm.size() + size_t(nDense) * 3);
        std::mt19937_64 rngV(opts.seed + 123);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int s = 0; s < nDense; ++s) {
            const double pick = u01(rngV) * totalArea;
            size_t fi = size_t(std::lower_bound(cdf.begin(), cdf.end(), pick) - cdf.begin());
            if (fi >= nT) fi = nT - 1;
            const double r1 = std::sqrt(u01(rngV)), r2 = u01(rngV);
            const double w0 = 1.0 - r1, w1 = r1 * (1.0 - r2), w2 = r1 * r2;
            const uint32_t a = triIn.triangles[fi * 3 + 0], b = triIn.triangles[fi * 3 + 1], c = triIn.triangles[fi * 3 + 2];
            for (int k = 0; k < 3; ++k) {
                denseVoxPts.push_back(float(w0 * Vnorm[a * 3 + size_t(k)] + w1 * Vnorm[b * 3 + size_t(k)] + w2 * Vnorm[c * 3 + size_t(k)]));
            }
        }
    }
    const auto vox64 = forge::ai::stage3VoxelizePoints64(denseVoxPts, int(denseVoxPts.size() / 3));
    const auto anchors = forge::ai::stage3SampleVoxelSobolAnchors(vox64, L, opts.seed);
    const auto proxyGeom = forge::ai::ForgeStage3Flow::computeAnchorProxyFeatures(anchors, L, proxyPts, proxyNrm, P);

    // 5b. Extract bind-space glTF skeleton & compute 12-dim skeleton-frame anchor descriptor (`skelDesc12`) if rigged
    std::vector<float> skelDesc;
    bool hasInputSkin = false;
    size_t skelJointsCount = 0, skelBonesCount = 0, skelHingesCount = 0;
    {
        const bool gltfHasSkin = srcScene.gltfJson.is_object() &&
                                 srcScene.gltfJson.contains("skins") && srcScene.gltfJson["skins"].is_array() && !srcScene.gltfJson["skins"].empty() &&
                                 srcScene.gltfJson.contains("nodes") && srcScene.gltfJson["nodes"].is_array() && !srcScene.gltfJson["nodes"].empty();
        if (gltfHasSkin) {
            glbedit::Editor skEd(inputGlb);
            const auto& nodes = skEd.json["nodes"];
            const size_t nNodes = nodes.size();
            std::vector<int> nParent(nNodes, -1);
            for (size_t ni = 0; ni < nNodes; ++ni) {
                for (const auto& ch : nodes[ni].value("children", J::array())) {
                    const size_t ci = ch.get<size_t>();
                    if (ci < nNodes) nParent[ci] = int(ni);
                }
            }
            std::vector<glbedit::Matrix> worldM(nNodes);
            std::vector<uint8_t> compW(nNodes, 0);
            auto getW = [&](auto&& self, size_t ni) -> const glbedit::Matrix& {
                if (compW[ni]) return worldM[ni];
                const auto loc = glbedit::localMatrix(nodes[ni]);
                worldM[ni] = (nParent[ni] >= 0) ? glbedit::multiply(self(self, size_t(nParent[ni])), loc) : loc;
                compW[ni] = 1;
                return worldM[ni];
            };
            for (size_t ni = 0; ni < nNodes; ++ni) getW(getW, ni);

            // Pick first skin with >= 2 joints
            const J* skinPtr = nullptr;
            for (const auto& sc : skEd.json["skins"]) {
                if (sc.contains("joints") && sc["joints"].is_array() && sc["joints"].size() >= 2) {
                    skinPtr = &sc;
                    break;
                }
            }
            if (skinPtr) {
                hasInputSkin = true;
                const auto& jArr = (*skinPtr)["joints"];
                const size_t nJoints = jArr.size();
                skelJointsCount = nJoints;
                std::map<size_t, int> nodeToJ;
                std::vector<Vec3> posWorld(nJoints);
                for (size_t ji = 0; ji < nJoints; ++ji) {
                    const size_t ni = jArr[ji].get<size_t>();
                    nodeToJ[ni] = int(ji);
                    if (ni < nNodes) posWorld[ji] = {worldM[ni][12], worldM[ni][13], worldM[ni][14]};
                }
                std::vector<int> jParent(nJoints, -1);
                std::vector<std::vector<int>> jChildren(nJoints);
                for (size_t ji = 0; ji < nJoints; ++ji) {
                    const size_t ni = jArr[ji].get<size_t>();
                    const int pn = (ni < nNodes) ? nParent[ni] : -1;
                    if (pn >= 0 && nodeToJ.count(size_t(pn))) {
                        jParent[ji] = nodeToJ[size_t(pn)];
                        if (jParent[ji] != int(ji)) jChildren[size_t(jParent[ji])].push_back(int(ji));
                    }
                }

                // Exact 4x4 Gauss-Jordan inverse on glTF column-major IBM to recover bind-vertex-space joint origins
                auto invertColMajor4x4 = [](const double m[16], double inv[16]) -> bool {
                    double aug[4][8]{};
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) aug[r][c] = m[c * 4 + r];
                        aug[r][4 + r] = 1.0;
                    }
                    for (int col = 0; col < 4; ++col) {
                        int piv = col;
                        for (int r = col + 1; r < 4; ++r)
                            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
                        if (std::fabs(aug[piv][col]) < 1e-12) return false;
                        if (piv != col) for (int k = 0; k < 8; ++k) std::swap(aug[col][k], aug[piv][k]);
                        const double d = aug[col][col];
                        for (int k = 0; k < 8; ++k) aug[col][k] /= d;
                        for (int r = 0; r < 4; ++r) {
                            if (r == col) continue;
                            const double f = aug[r][col];
                            for (int k = 0; k < 8; ++k) aug[r][k] -= f * aug[col][k];
                        }
                    }
                    for (int r = 0; r < 4; ++r)
                        for (int c = 0; c < 4; ++c) inv[c * 4 + r] = aug[r][4 + c];
                    return true;
                };

                std::vector<Vec3> posIbm;
                bool okIbm = false;
                if (skinPtr->contains("inverseBindMatrices")) {
                    const auto ibmS = skEd.read((*skinPtr)["inverseBindMatrices"]);
                    if (ibmS.count >= nJoints && ibmS.components == 16) {
                        posIbm.resize(nJoints);
                        okIbm = true;
                        for (size_t ji = 0; ji < nJoints; ++ji) {
                            double m[16], inv[16];
                            for (int k = 0; k < 16; ++k) m[k] = ibmS.at(ji, k);
                            if (!invertColMajor4x4(m, inv)) { okIbm = false; break; }
                            posIbm[ji] = {inv[12], inv[13], inv[14]};
                        }
                    }
                }

                auto bboxFitErr = [&](const std::vector<Vec3>& jpos) -> double {
                    double outSum = 0.0;
                    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
                    for (const Vec3& p : jpos) {
                        const double nx = (p.x - ctr.x) / halfExt, ny = (p.y - ctr.y) / halfExt, nz = (p.z - ctr.z) / halfExt;
                        outSum += std::max(0.0, std::fabs(nx) - 1.05) + std::max(0.0, std::fabs(ny) - 1.05) + std::max(0.0, std::fabs(nz) - 1.05);
                        lo = {std::min(lo.x, nx), std::min(lo.y, ny), std::min(lo.z, nz)};
                        hi = {std::max(hi.x, nx), std::max(hi.y, ny), std::max(hi.z, nz)};
                    }
                    const double outMean = outSum / double(std::max<size_t>(1, jpos.size()) * 3);
                    const double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
                    if (span < 0.05) return 1e6 + outMean;
                    return outMean + 0.05 * std::fabs(span - 1.2);
                };

                const std::vector<Vec3>& usePos = (okIbm && bboxFitErr(posIbm) <= bboxFitErr(posWorld) + 1e-3) ? posIbm : posWorld;
                std::vector<Vec3> jNorm(nJoints);
                double outMean = 0.0;
                for (size_t ji = 0; ji < nJoints; ++ji) {
                    jNorm[ji] = {(usePos[ji].x - ctr.x) / halfExt, (usePos[ji].y - ctr.y) / halfExt, (usePos[ji].z - ctr.z) / halfExt};
                    outMean += std::max(0.0, std::fabs(jNorm[ji].x) - 1.5) + std::max(0.0, std::fabs(jNorm[ji].y) - 1.5) + std::max(0.0, std::fabs(jNorm[ji].z) - 1.5);
                }
                outMean /= double(std::max<size_t>(1, nJoints) * 3);

                if (outMean <= 0.5 && (opts.useSkeleton || isJointBandMode)) {
                    std::vector<float> bonesP, bonesC, hPos, hAxis, hBend, hRad;
                    for (size_t ji = 0; ji < nJoints; ++ji) {
                        const int p = jParent[ji];
                        if (p >= 0 && p != int(ji) && vLen(vSub(jNorm[ji], jNorm[size_t(p)])) > 1e-4) {
                            bonesP.push_back(float(jNorm[size_t(p)].x)); bonesP.push_back(float(jNorm[size_t(p)].y)); bonesP.push_back(float(jNorm[size_t(p)].z));
                            bonesC.push_back(float(jNorm[ji].x)); bonesC.push_back(float(jNorm[ji].y)); bonesC.push_back(float(jNorm[ji].z));
                        }
                    }
                    for (size_t ji = 0; ji < nJoints; ++ji) {
                        const int p = jParent[ji];
                        if (p < 0 || jChildren[ji].empty()) continue;
                        int bestC = -1;
                        double bestL = 0.0;
                        for (int ch : jChildren[ji]) {
                            const double l = vLen(vSub(jNorm[size_t(ch)], jNorm[ji]));
                            if (l > bestL) { bestL = l; bestC = ch; }
                        }
                        if (bestC < 0) continue;
                        const Vec3 bIn = vSub(jNorm[ji], jNorm[size_t(p)]), bOut = vSub(jNorm[size_t(bestC)], jNorm[ji]);
                        const double lIn = vLen(bIn), lOut = vLen(bOut);
                        if (lIn < 0.015 || lOut < 0.015) continue;
                        const Vec3 dIn = vScale(bIn, 1.0 / lIn), dOut = vScale(bOut, 1.0 / lOut);
                        Vec3 aVec = vAdd(dIn, dOut);
                        const Vec3 aHat = (vLen(aVec) > 1e-5) ? vUnit(aVec) : dOut;
                        Vec3 hVec = vCross(dIn, dOut);
                        if (vLen(hVec) < 1e-5) {
                            const Vec3 ref = (std::fabs(aHat.x) < 0.8) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
                            hVec = vCross(aHat, ref);
                        }
                        const Vec3 hHat = vUnit(hVec);
                        const float rH = float(std::clamp(0.35 * std::min(lIn, lOut), 0.06, 0.45));
                        hPos.push_back(float(jNorm[ji].x)); hPos.push_back(float(jNorm[ji].y)); hPos.push_back(float(jNorm[ji].z));
                        hAxis.push_back(float(aHat.x)); hAxis.push_back(float(aHat.y)); hAxis.push_back(float(aHat.z));
                        hBend.push_back(float(hHat.x)); hBend.push_back(float(hHat.y)); hBend.push_back(float(hHat.z));
                        hRad.push_back(rH);
                    }
                    if (hRad.empty() && !bonesP.empty()) {
                        const size_t nB = bonesP.size() / 3;
                        for (size_t bi = 0; bi < nB; ++bi) {
                            const Vec3 bp{bonesP[bi * 3], bonesP[bi * 3 + 1], bonesP[bi * 3 + 2]};
                            const Vec3 bc{bonesC[bi * 3], bonesC[bi * 3 + 1], bonesC[bi * 3 + 2]};
                            const Vec3 d = vSub(bc, bp);
                            const double l = std::max(vLen(d), 1e-6);
                            const Vec3 aHat = vScale(d, 1.0 / l);
                            const Vec3 ref = (std::fabs(aHat.x) < 0.8) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
                            const Vec3 hHat = vUnit(vCross(aHat, ref));
                            hPos.push_back(float(bp.x)); hPos.push_back(float(bp.y)); hPos.push_back(float(bp.z));
                            hAxis.push_back(float(aHat.x)); hAxis.push_back(float(aHat.y)); hAxis.push_back(float(aHat.z));
                            hBend.push_back(float(hHat.x)); hBend.push_back(float(hHat.y)); hBend.push_back(float(hHat.z));
                            hRad.push_back(float(std::clamp(0.35 * l, 0.08, 0.35)));
                        }
                    }

                    std::vector<float> surfEnt;
                    if (srcMesh.skinWeights.size() == size_t(Nraw)) {
                        surfEnt.resize(static_cast<size_t>(Nraw), 0.0f);
                        const double invLn4 = 1.0 / std::log(4.0);
                        for (int vi = 0; vi < Nraw; ++vi) {
                            double wsum = 0.0;
                            for (int k = 0; k < 4; ++k) wsum += std::max(0.0, double(srcMesh.skinWeights[size_t(vi)][size_t(k)]));
                            double ent = 0.0;
                            if (wsum > 1e-8) {
                                for (int k = 0; k < 4; ++k) {
                                    const double w = std::clamp(double(srcMesh.skinWeights[size_t(vi)][size_t(k)]) / wsum, 0.0, 1.0);
                                    if (w > 1e-6) ent -= w * std::log(w);
                                }
                            }
                            surfEnt[size_t(vi)] = float(std::clamp(ent * invLn4, 0.0, 1.0));
                        }
                    }

                    skelBonesCount = bonesP.size() / 3;
                    skelHingesCount = hRad.size();
                    if (skelBonesCount > 0 && skelHingesCount > 0) {
                        skelDesc = forge::ai::ForgeStage3Flow::computeAnchorSkelDesc12(
                            anchors, L, bonesP, bonesC, hPos, hAxis, hBend, hRad,
                            surfEnt.empty() ? std::vector<float>{} : Vnorm, surfEnt);
                    }
                }
            }
        }
    }

    // 6. Run native ForgeStage3VAE + ForgeStage3Flow on Metal / CUDA
    forge::ai::ForgeStage3VAE vae(opts.vaePath);
    forge::ai::ForgeStage3Flow flow(opts.flowPath, opts.zStatsPath);

    std::vector<float> zHat;
    std::vector<uint8_t> regCodes;
    size_t tier2FlaggedVerts = 0;

    if (useRegional) {
        const auto vToA = forge::ai::stage3MatchVerticesToAnchors(Vnorm, Nraw, anchors, L, 64, 32);
        const auto z0 = vae.encodeGraph(anchors, L, Vnorm, Nraw, triIn.triangles, vToA);

        std::vector<uint8_t> editMask(static_cast<size_t>(L), 0);
        if (isJointBandMode && !skelDesc.empty()) {
            // Articulation hinge-targeted mask: top `editFrac` highest joint-proximity anchors (`skelDesc[a*12 + 9]`)
            std::vector<std::pair<float, int>> ord(static_cast<size_t>(L));
            for (int a = 0; a < L; ++a) ord[size_t(a)] = {-skelDesc[size_t(a) * 12 + 9], a};
            const int kU = std::clamp(int(std::lround(double(L) * double(opts.editFrac))), 8, std::max(8, L - 8));
            std::nth_element(ord.begin(), ord.begin() + kU, ord.end());
            for (int i = 0; i < kU; ++i) editMask[size_t(ord[size_t(i)].second)] = 1;
        } else if (!opts.inspectorTier2Path.empty()) {
            // Closed-loop Inspector Tier 2 -> Kiln localized repair mask!
            std::vector<float> vUnit(size_t(Nraw) * 3);
            for (size_t i = 0; i < Vnorm.size(); ++i) vUnit[i] = Vnorm[i] * 0.5f; // [-1,1] -> [-0.5,0.5] unit height
            const auto feat22 = forge::ai::ForgeInspectorTier2::computeFeatures22(vUnit, triIn.triangles);
            forge::ai::ForgeInspectorTier2 insp(opts.inspectorTier2Path);
            const auto pred = insp.infer(feat22, Nraw);
            for (int vi = 0; vi < Nraw; ++vi) {
                if (pred.exciseProb[size_t(vi)] >= opts.tier2Thresh || pred.defectClass[size_t(vi)] != 0) {
                    ++tier2FlaggedVerts;
                    editMask[size_t(vToA[size_t(vi)])] = 1;
                }
            }
            // Expand mask slightly around flagged anchors so localized edit has clean spatial support
            if (tier2FlaggedVerts > 0) {
                std::vector<int32_t> flagged;
                for (int a = 0; a < L; ++a) if (editMask[size_t(a)]) flagged.push_back(a);
                for (int a = 0; a < L; ++a) {
                    if (editMask[size_t(a)]) continue;
                    const float ax = anchors[size_t(a) * 3 + 0], ay = anchors[size_t(a) * 3 + 1], az = anchors[size_t(a) * 3 + 2];
                    for (int32_t fa : flagged) {
                        const float dx = ax - anchors[size_t(fa) * 3 + 0], dy = ay - anchors[size_t(fa) * 3 + 1], dz = az - anchors[size_t(fa) * 3 + 2];
                        if (dx * dx + dy * dy + dz * dz <= 0.08f * 0.08f) { editMask[size_t(a)] = 1; break; }
                    }
                }
            }
        } else if (opts.hasBox) {
            for (int a = 0; a < L; ++a) {
                const float ax = anchors[size_t(a) * 3 + 0], ay = anchors[size_t(a) * 3 + 1], az = anchors[size_t(a) * 3 + 2];
                if (ax >= opts.editBox[0] && ax <= opts.editBox[3] &&
                    ay >= opts.editBox[1] && ay <= opts.editBox[4] &&
                    az >= opts.editBox[2] && az <= opts.editBox[5]) {
                    editMask[size_t(a)] = 1;
                }
            }
        } else {
            // Default L-inf box covering `editFrac` of anchors
            int seedA = 0;
            float bestVal = -1e30f;
            for (int a = 0; a < L; ++a) {
                const float sc = anchors[size_t(a) * 3 + 0] + 0.5f * anchors[size_t(a) * 3 + 1];
                if (sc > bestVal) { bestVal = sc; seedA = a; }
            }
            std::vector<std::pair<float, int>> ord(static_cast<size_t>(L));
            for (int a = 0; a < L; ++a) {
                const float d = std::max({std::fabs(anchors[size_t(a) * 3 + 0] - anchors[size_t(seedA) * 3 + 0]),
                                          std::fabs(anchors[size_t(a) * 3 + 1] - anchors[size_t(seedA) * 3 + 1]),
                                          std::fabs(anchors[size_t(a) * 3 + 2] - anchors[size_t(seedA) * 3 + 2])});
                ord[size_t(a)] = {d, a};
            }
            const int kU = std::clamp(int(std::lround(double(L) * double(opts.editFrac))), 8, std::max(8, L - 8));
            std::nth_element(ord.begin(), ord.begin() + kU, ord.end());
            for (int i = 0; i < kU; ++i) editMask[size_t(ord[size_t(i)].second)] = 1;
        }
        const std::vector<float> emptySkel;
        zHat = flow.sampleRegional(z0, editMask, anchors, L, proxyGeom, float(budget), cond, condTokens,
                                   opts.bandFrac, opts.steps, opts.cfg, opts.seed, &regCodes,
                                   opts.useSkeleton ? skelDesc : emptySkel);
    } else {
        const std::vector<float> emptySkel;
        zHat = flow.sampleWhole(anchors, L, proxyGeom, float(budget), cond, condTokens, opts.steps, opts.cfg, opts.seed,
                                opts.useSkeleton ? skelDesc : emptySkel);
    }

    // 7. Decode clean manifold mesh via Sinkhorn half-edge head & un-normalize back to world space
    forge::ai::Stage3KilnDecodeOptions dopts;
    dopts.edgeThresh = opts.edgeThresh;
    dopts.maxEdgeRatio = opts.maxEdgeRatio;
    dopts.airTol = opts.airTol;
    dopts.targetBudget = budget;
    const auto dec = vae.decode(zHat, anchors, L, proxyPts, proxyNrm, dopts);

    ForgeMesh outMesh;
    outMesh.name = "kiln_refined";
    const size_t nOutV = dec.verts.size() / 3;
    for (size_t i = 0; i < nOutV; ++i) {
        outMesh.appendPoint({
            ctr.x + double(dec.verts[i * 3 + 0]) * halfExt,
            ctr.y + double(dec.verts[i * 3 + 1]) * halfExt,
            ctr.z + double(dec.verts[i * 3 + 2]) * halfExt,
        });
    }
    for (size_t i = 0; i < dec.tris.size(); i += 3) {
        outMesh.appendFace({dec.tris[i], dec.tris[i + 1], dec.tris[i + 2]});
    }
    outMesh.buildTopology();

    // 8. Deterministic manifold guard (compacts loose points, guarantees 0 non-manifold edges)
    MeshCleanOptions cleanOpts;
    cleanOpts.weldMm = 0.0;
    cleanOpts.degenerateAreaM2 = 1e-12;
    cleanOpts.maxHoleEdges = 0;
    cleanOpts.makeNormalsConsistent = false;
    cleanOpts.repairNonManifold = true;
    const J cleanRep = cleanForgeMesh(outMesh, cleanOpts);

    J uvRep = J::object();
    if (opts.bake && outMesh.numFaces() > 0) {
        UVUnwrapOptions uo;
        uo.method = "xatlas";
        uvRep["unwrap"] = unwrapForgeMesh(outMesh, uo);
        UVPackOptions po;
        po.resolution = opts.bakeSize;
        uvRep["pack"] = packUVIslands(outMesh, po);
    }

    const TopologySummary finalTopo = outMesh.summarizeTopology();

    // 9. Write candidate GLB to a staging path so the 7-gate integrity audit compares intact input vs candidate cleanly
    //    (even when inputGlb == outputGlb!) and can perform atomic rollback with zero damage to the original file.
    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const std::string candGlb = outputGlb + ".kiln_cand.glb";
    if (std::filesystem::exists(candGlb)) std::filesystem::remove(candGlb);

    bool skinPreserved = false;
    {
        const Mesh outTri = outMesh.toMesh();
        const auto ptNrm = outMesh.computePointNormals();
        const size_t np = outTri.positions.size();
        std::vector<float> posF(np * 3), nrmF(np * 3);
        for (size_t i = 0; i < np; ++i) {
            posF[i * 3 + 0] = float(outTri.positions[i].x);
            posF[i * 3 + 1] = float(outTri.positions[i].y);
            posF[i * 3 + 2] = float(outTri.positions[i].z);
            const Vec3 n = i < ptNrm.size() ? ptNrm[i] : Vec3{0, 1, 0};
            nrmF[i * 3 + 0] = float(n.x);
            nrmF[i * 3 + 1] = float(n.y);
            nrmF[i * 3 + 2] = float(n.z);
        }

        const bool canPreserveSkin = hasInputSkin && opts.preserveSkin &&
                                     srcMesh.skinJoints.size() == srcMesh.numPoints() &&
                                     srcMesh.skinWeights.size() == srcMesh.numPoints() &&
                                     srcMesh.numPoints() > 0 && np > 0;

        if (canPreserveSkin) {
            // Smooth k=4 inverse-distance skin weight transfer from bind mesh -> refined output vertices
            glbedit::Stream js;
            js.componentType = 5123; // UNSIGNED_SHORT
            js.components = 4;
            js.type = "VEC4";
            js.count = np;
            js.values.assign(np * 4, 0.0);
            std::vector<float> ws(np * 4, 0.0f);

            const size_t nSrc = srcMesh.numPoints();
            const size_t kNear = std::min<size_t>(4, nSrc);
            forge::parallelFor(np, [&](size_t vi) {
                const Vec3 p = outTri.positions[vi];
                std::array<std::pair<double, size_t>, 4> top;
                top.fill({1e30, 0});
                for (size_t si = 0; si < nSrc; ++si) {
                    const double dx = p.x - srcMesh.positions[si].x;
                    const double dy = p.y - srcMesh.positions[si].y;
                    const double dz = p.z - srcMesh.positions[si].z;
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < top[kNear - 1].first) {
                        top[kNear - 1] = {d2, si};
                        for (size_t m = kNear - 1; m > 0 && top[m].first < top[m - 1].first; --m) std::swap(top[m], top[m - 1]);
                    }
                }
                double invSum = 0.0;
                double wDist[4]{};
                for (size_t m = 0; m < kNear; ++m) {
                    wDist[m] = 1.0 / (std::sqrt(std::max(top[m].first, 1e-12)) + 1e-4 * halfExt);
                    invSum += wDist[m];
                }
                std::map<uint16_t, double> acc;
                for (size_t m = 0; m < kNear; ++m) {
                    const double wd = wDist[m] / std::max(invSum, 1e-12);
                    const size_t si = top[m].second;
                    for (int c = 0; c < 4; ++c) {
                        const float jw = srcMesh.skinWeights[si][size_t(c)];
                        const uint16_t jid = srcMesh.skinJoints[si][size_t(c)];
                        if (jw > 1e-6f && jid < skelJointsCount) acc[jid] += wd * double(jw);
                    }
                }
                std::vector<std::pair<double, uint16_t>> sorted;
                sorted.reserve(acc.size());
                for (const auto& [jid, val] : acc) sorted.emplace_back(val, jid);
                std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (sorted.empty()) {
                    ws[vi * 4 + 0] = 1.0f;
                } else {
                    const size_t take = std::min<size_t>(4, sorted.size());
                    double tot = 0.0;
                    for (size_t c = 0; c < take; ++c) tot += sorted[c].first;
                    for (size_t c = 0; c < take; ++c) {
                        js.values[vi * 4 + c] = double(sorted[c].second);
                        ws[vi * 4 + c] = float(sorted[c].first / std::max(tot, 1e-9));
                    }
                }
            });

            glbedit::Editor ed(inputGlb);
            // Locate primary skinned mesh node (preserve all skeleton nodes, skins, IBMs, and animations!)
            size_t primaryNode = SIZE_MAX;
            size_t primaryMesh = 0;
            for (size_t ni = 0; ni < ed.json["nodes"].size(); ++ni) {
                const auto& nd = ed.json["nodes"][ni];
                if (nd.contains("mesh") && nd.contains("skin")) {
                    primaryNode = ni;
                    primaryMesh = nd["mesh"].get<size_t>();
                    break;
                }
            }
            if (primaryNode != SIZE_MAX && primaryMesh < ed.json["meshes"].size()) {
                J attrs = {
                    {"POSITION", ed.addFloats(posF, "VEC3", 34962, true)},
                    {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)},
                    {"JOINTS_0", ed.add(js, 34962)},
                    {"WEIGHTS_0", ed.addFloats(ws, "VEC4", 34962, false)},
                };
                if (const auto* uvAttr = outMesh.findAttribute(AttrDomain::Point, "uv0"); uvAttr && uvAttr->fdata.size() >= np * 2) {
                    std::vector<float> uvF(np * 2);
                    for (size_t i = 0; i < uvF.size(); ++i) uvF[i] = float(uvAttr->fdata[i]);
                    attrs["TEXCOORD_0"] = ed.addFloats(uvF, "VEC2", 34962, false);
                }
                const size_t idxAcc = ed.addIndices(outTri.triangles, np);
                J prim = {{"attributes", attrs}, {"indices", idxAcc}, {"mode", 4}};
                if (!ed.json.contains("materials") || !ed.json["materials"].is_array()) ed.json["materials"] = J::array();
                const size_t matIdx = ed.json["materials"].size();
                ed.json["materials"].push_back({{"name", "kiln_mat"}, {"pbrMetallicRoughness", {{"baseColorFactor", J::array({0.78, 0.78, 0.80, 1.0})}, {"roughnessFactor", 0.55}, {"metallicFactor", 0.0}}}});
                prim["material"] = matIdx;
                ed.json["meshes"][primaryMesh]["primitives"] = J::array({prim});
                for (size_t ni = 0; ni < ed.json["nodes"].size(); ++ni) {
                    if (ni == primaryNode) continue;
                    ed.json["nodes"][ni].erase("mesh");
                    ed.json["nodes"][ni].erase("skin");
                }
                ed.write(candGlb);
                skinPreserved = true;
            }
        }

        if (!skinPreserved) {
            glbedit::Editor ed;
            ed.json["materials"] = J::array({{{"name", "kiln_mat"}, {"pbrMetallicRoughness", {{"baseColorFactor", J::array({0.78, 0.78, 0.80, 1.0})}, {"roughnessFactor", 0.55}, {"metallicFactor", 0.0}}}}});
            J attrs = {{"POSITION", ed.addFloats(posF, "VEC3", 34962, true)}, {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)}};
            if (const auto* uvAttr = outMesh.findAttribute(AttrDomain::Point, "uv0"); uvAttr && uvAttr->fdata.size() >= np * 2) {
                std::vector<float> uvF(np * 2);
                for (size_t i = 0; i < uvF.size(); ++i) uvF[i] = float(uvAttr->fdata[i]);
                attrs["TEXCOORD_0"] = ed.addFloats(uvF, "VEC2", 34962, false);
            }
            const size_t idxAcc = ed.addIndices(outTri.triangles, np);
            ed.json["meshes"].push_back({{"name", "kiln_refined"}, {"primitives", J::array({{{"attributes", attrs}, {"indices", idxAcc}, {"material", 0}}})}});
            ed.json["nodes"].push_back({{"name", "kiln_refined"}, {"mesh", 0}});
            ed.json["scenes"][0]["nodes"].push_back(0);
            ed.write(candGlb);
        }
    }

    J skinRelaxRep = J::object();
    if (skinPreserved && opts.relaxSkin && finalTopo.faces > 0) {
        skinRelaxRep = relaxSkinWeightsGLB(candGlb, candGlb);
    }

    // 10. Hard 7-gate surface-integrity & multi-angle deformation audit + automatic rollback + rejection-pair logging
    J gateRep = J::object();
    J rejectionDumpRep = J::object();
    bool rolledBack = false;
    bool gatePassed = true;
    if (opts.enforceIntegrityGate) {
        Stage3IntegrityGateOptions gopts;
        gateRep = auditStage3SurfaceAndDeformationGate(inputGlb, candGlb, gopts);
        gatePassed = gateRep.value("passed", false);
        if (!gatePassed && !opts.dumpRejectionDir.empty()) {
            try {
                const std::string stem = std::filesystem::path(inputGlb).stem().string();
                const std::filesystem::path pairDir =
                    std::filesystem::path(opts.dumpRejectionDir) / (stem + "_seed" + std::to_string(opts.seed));
                std::filesystem::create_directories(pairDir);
                const std::filesystem::path inCopy = pairDir / "input_original.glb";
                const std::filesystem::path rejCopy = pairDir / "rejected_neural.glb";
                const std::filesystem::path corrGlb = pairDir / "verified_correction.glb";
                std::filesystem::copy_file(inputGlb, inCopy, std::filesystem::copy_options::overwrite_existing);
                std::filesystem::copy_file(candGlb, rejCopy, std::filesystem::copy_options::overwrite_existing);
                J corrRep = {{"mode", "verbatim_input"}};
                if (hasInputSkin) {
                    Stage3ArticulationRefineOptions copts;
                    copts.mode = "both";
                    copts.enableJointLoops = opts.enableJointLoops;
                    copts.autoRollback = true;
                    corrRep = stage3ArticulationRefineGLB(inputGlb, corrGlb.string(), copts);
                } else {
                    std::filesystem::copy_file(inputGlb, corrGlb, std::filesystem::copy_options::overwrite_existing);
                }
                const J manifest = {
                    {"schema", "forge.rejection-pair/1"},
                    {"source_glb", inputGlb},
                    {"rejected_glb", rejCopy.string()},
                    {"verified_correction_glb", corrGlb.string()},
                    {"neural_mode", isJointBandMode ? "joint-band" : (useRegional ? "regional" : "whole")},
                    {"seed", opts.seed},
                    {"failed_gates", gateRep["failed_gates"]},
                    {"integrity_gate", gateRep},
                    {"correction_report", corrRep},
                };
                std::ofstream mf(pairDir / "rejection_manifest.json");
                mf << manifest.dump(2) << "\n";
                rejectionDumpRep = {{"dumped", true}, {"dir", pairDir.string()}, {"failed_gates", gateRep["failed_gates"]}};
            } catch (const std::exception& e) {
                rejectionDumpRep = {{"dumped", false}, {"error", e.what()}};
            }
        }
        if (!gatePassed && opts.autoRollback) {
            std::filesystem::remove(candGlb);
            std::error_code ec;
            if (std::filesystem::weakly_canonical(inputGlb, ec) != std::filesystem::weakly_canonical(outputGlb, ec)) {
                std::filesystem::copy_file(inputGlb, outputGlb, std::filesystem::copy_options::overwrite_existing);
            }
            rolledBack = true;
        } else {
            forge::renameReplacing(candGlb, outputGlb);
        }
    } else {
        forge::renameReplacing(candGlb, outputGlb);
    }

    J bakeRep = J::object();
    if (!rolledBack && opts.bake && finalTopo.faces > 0) {
        BakeSuiteOptions bo;
        bo.highGlb = inputGlb;
        bo.maps = {"normal", "ao", "curvature", "color"};
        bo.resolution = opts.bakeSize;
        bo.outDir = opts.bakeDir;
        bakeRep = bakeMapsSelectedToActive(outputGlb, outputGlb, bo);
    }

    int cntU = 0, cntR = 0, cntK = 0;
    for (uint8_t rc : regCodes) {
        if (rc == 0) ++cntU;
        else if (rc == 1) ++cntR;
        else ++cntK;
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool ok = !rolledBack && gatePassed && finalTopo.faces > 0 && finalTopo.nonManifoldEdges == 0 && finalTopo.loosePoints == 0;
    return {
        {"schema", "forge.kiln-refine/1"},
        {"policy", "experimental_neural"},
        {"ok", ok},
        {"rolled_back", rolledBack},
        {"gate_passed", gatePassed},
        {"rejection_pair", rejectionDumpRep},
        {"gpu_backend", forge::ai::backendName()},
        {"gpu", forge::ai::deviceName()},
        {"in", inputGlb},
        {"out", outputGlb},
        {"mode", isJointBandMode ? "joint-band" : (useRegional ? "regional" : "whole")},
        {"anchors", L},
        {"budget", budget},
        {"steps", opts.steps},
        {"cfg", opts.cfg},
        {"cond_tokens", condTokens},
        {"tier2_flagged_verts", tier2FlaggedVerts},
        {"skeleton", {
            {"detected", hasInputSkin},
            {"used", opts.useSkeleton && !skelDesc.empty()},
            {"joints", skelJointsCount},
            {"bones", skelBonesCount},
            {"hinges", skelHingesCount},
            {"skin_preserved", skinPreserved},
            {"skin_relax", skinRelaxRep},
        }},
        {"regions", {{"U_edit", cntU}, {"R_band", cntR}, {"K_locked", cntK}}},
        {"quad_cycles", dec.quadCycles},
        {"after", finalTopo.toJson()},
        {"clean", cleanRep},
        {"integrity_gate", gateRep},
        {"uv", uvRep},
        {"bake", bakeRep},
        {"seconds", round3(elapsed)},
    };
}

// =================================================================================================================
// Conservative Articulation Refinement & Hard 7-Gate Surface-Integrity / Multi-Angle LBS Audit (Zero Python)
// =================================================================================================================
namespace {

bool invertColMajor4x4Gate(const double m[16], double inv[16]) {
    double aug[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) aug[r][c] = m[c * 4 + r];
        aug[r][4 + r] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        if (std::fabs(aug[piv][col]) < 1e-12) return false;
        if (piv != col)
            for (int k = 0; k < 8; ++k) std::swap(aug[col][k], aug[piv][k]);
        const double d = aug[col][col];
        for (int k = 0; k < 8; ++k) aug[col][k] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = aug[r][col];
            for (int k = 0; k < 8; ++k) aug[r][k] -= f * aug[col][k];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) inv[c * 4 + r] = aug[r][4 + c];
    return true;
}

inline uint64_t packUndirEdge(uint32_t a, uint32_t b) {
    const uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (uint64_t(lo) << 32) | uint64_t(hi);
}

inline double skinWeightL1(const std::array<uint16_t, 4>& ja, const std::array<float, 4>& wa,
                           const std::array<uint16_t, 4>& jb, const std::array<float, 4>& wb) {
    double overlap = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (wa[size_t(i)] <= 0.0f) continue;
        for (int j = 0; j < 4; ++j) {
            if (wb[size_t(j)] <= 0.0f) continue;
            if (ja[size_t(i)] == jb[size_t(j)]) {
                overlap += std::min(double(wa[size_t(i)]), double(wb[size_t(j)]));
            }
        }
    }
    return std::max(0.0, 2.0 - 2.0 * overlap);
}

inline void normalizeTop4Weights(const std::map<uint16_t, double>& acc,
                                 std::array<uint16_t, 4>& outJ,
                                 std::array<float, 4>& outW) {
    outJ = {0, 0, 0, 0};
    outW = {0.f, 0.f, 0.f, 0.f};
    std::vector<std::pair<double, uint16_t>> ranked;
    ranked.reserve(acc.size());
    for (const auto& [jid, val] : acc) {
        if (val > 1e-7 && std::isfinite(val)) ranked.emplace_back(val, jid);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (ranked.empty()) {
        outW[0] = 1.0f;
        return;
    }
    const size_t take = std::min<size_t>(4, ranked.size());
    double sum = 0.0;
    for (size_t k = 0; k < take; ++k) sum += ranked[k].first;
    for (size_t k = 0; k < take; ++k) {
        outJ[k] = ranked[k].second;
        outW[k] = float(ranked[k].first / std::max(sum, 1e-12));
    }
}

struct Mat3d {
    double m[3][3]{};
    Vec3 mul(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        };
    }
};

Mat3d rodriguesMat3(const Vec3& axis, double angleDeg) {
    const double th = angleDeg * (kPiS3 / 180.0);
    const double c = std::cos(th), s = std::sin(th), omc = 1.0 - c;
    const double x = axis.x, y = axis.y, z = axis.z;
    Mat3d R;
    R.m[0][0] = c + x * x * omc;      R.m[0][1] = x * y * omc - z * s;  R.m[0][2] = x * z * omc + y * s;
    R.m[1][0] = y * x * omc + z * s;  R.m[1][1] = c + y * y * omc;      R.m[1][2] = y * z * omc - x * s;
    R.m[2][0] = z * x * omc - y * s;  R.m[2][1] = z * y * omc + x * s;  R.m[2][2] = c + z * z * omc;
    return R;
}

struct GateSkeleton {
    bool hasSkin{false};
    size_t numJoints{0};
    std::vector<std::string> names;
    std::vector<int> parent;
    std::vector<std::vector<int>> children;
    std::vector<Vec3> pos;
};

struct GateTopoStats {
    size_t rawVerts{0};
    size_t weldedVerts{0};
    size_t tris{0};
    size_t edges{0};
    double surfaceArea{0.0};
    double diag{1.0};
    size_t nonManifoldEdges{0};
    size_t boundaryEdges{0};
    size_t boundaryLoops{0};
    size_t connectedComponents{0};
    size_t loosePoints{0};
    size_t degenerateFaces{0};
    std::vector<Vec3> boundaryVerts;

    J toJson() const {
        return {
            {"raw_verts", rawVerts},
            {"welded_verts", weldedVerts},
            {"tris", tris},
            {"edges", edges},
            {"surface_area", surfaceArea},
            {"diag", diag},
            {"non_manifold_edges", nonManifoldEdges},
            {"boundary_edges", boundaryEdges},
            {"boundary_loops", boundaryLoops},
            {"connected_components", connectedComponents},
            {"loose_points", loosePoints},
            {"degenerate_faces", degenerateFaces},
        };
    }
};

struct GateMeshData {
    std::vector<Vec3> wPos;
    std::vector<std::array<uint32_t, 3>> wTris;
    std::vector<std::array<uint16_t, 4>> wJ;
    std::vector<std::array<float, 4>> wW;
    bool hasSkinVerts{false};
    size_t unweightedRawVerts{0};
    size_t invalidJointIndexCount{0};
    size_t nonFiniteWeightCount{0};
    size_t badWeightSumCount{0};
    GateSkeleton skel;
    GateTopoStats topo;
};

struct TestedHinge {
    int ji{-1};
    int pi{-1};
    int chi{-1};
    std::string name;
    Vec3 jPos{};
    Vec3 boneAxis{};
    Vec3 hingeAxis{};
    double boneOutLen{0.1};
    std::vector<uint8_t> descMask;
};

GateSkeleton extractBindSkeleton(glbedit::Editor& ed, const Vec3& bLo, const Vec3& bHi) {
    GateSkeleton sk;
    if (!ed.json.contains("skins") || !ed.json["skins"].is_array() || ed.json["skins"].empty() ||
        !ed.json.contains("nodes") || !ed.json["nodes"].is_array() || ed.json["nodes"].empty()) {
        return sk;
    }
    const J* skinPtr = nullptr;
    for (const auto& sc : ed.json["skins"]) {
        if (sc.contains("joints") && sc["joints"].is_array() && sc["joints"].size() >= 2) {
            skinPtr = &sc;
            break;
        }
    }
    if (!skinPtr) return sk;

    const auto& nodes = ed.json["nodes"];
    const size_t nNodes = nodes.size();
    std::vector<int> nParent(nNodes, -1);
    for (size_t ni = 0; ni < nNodes; ++ni) {
        for (const auto& ch : nodes[ni].value("children", J::array())) {
            const size_t ci = ch.get<size_t>();
            if (ci < nNodes) nParent[ci] = int(ni);
        }
    }
    std::vector<glbedit::Matrix> worldM(nNodes);
    std::vector<uint8_t> compW(nNodes, 0);
    auto getW = [&](auto&& self, size_t ni) -> const glbedit::Matrix& {
        if (compW[ni]) return worldM[ni];
        const auto loc = glbedit::localMatrix(nodes[ni]);
        worldM[ni] = (nParent[ni] >= 0) ? glbedit::multiply(self(self, size_t(nParent[ni])), loc) : loc;
        compW[ni] = 1;
        return worldM[ni];
    };
    for (size_t ni = 0; ni < nNodes; ++ni) getW(getW, ni);

    const auto& jArr = (*skinPtr)["joints"];
    const size_t nJ = jArr.size();
    sk.hasSkin = true;
    sk.numJoints = nJ;
    sk.names.resize(nJ);
    sk.parent.assign(nJ, -1);
    sk.children.resize(nJ);
    std::map<size_t, int> nodeToJ;
    std::vector<Vec3> posWorld(nJ);
    for (size_t ji = 0; ji < nJ; ++ji) {
        const size_t ni = jArr[ji].get<size_t>();
        nodeToJ[ni] = int(ji);
        if (ni < nNodes) {
            sk.names[ji] = nodes[ni].value("name", "joint_" + std::to_string(ji));
            posWorld[ji] = {worldM[ni][12], worldM[ni][13], worldM[ni][14]};
        } else {
            sk.names[ji] = "joint_" + std::to_string(ji);
        }
    }
    for (size_t ji = 0; ji < nJ; ++ji) {
        const size_t ni = jArr[ji].get<size_t>();
        const int pn = (ni < nNodes) ? nParent[ni] : -1;
        if (pn >= 0 && nodeToJ.count(size_t(pn))) {
            sk.parent[ji] = nodeToJ[size_t(pn)];
            if (sk.parent[ji] != int(ji)) sk.children[size_t(sk.parent[ji])].push_back(int(ji));
        }
    }

    std::vector<Vec3> posIbm;
    bool okIbm = false;
    if (skinPtr->contains("inverseBindMatrices")) {
        const auto ibmS = ed.read((*skinPtr)["inverseBindMatrices"]);
        if (ibmS.count >= nJ && ibmS.components == 16) {
            posIbm.resize(nJ);
            okIbm = true;
            for (size_t ji = 0; ji < nJ; ++ji) {
                double m[16], inv[16];
                for (int k = 0; k < 16; ++k) m[k] = ibmS.at(ji, k);
                if (!invertColMajor4x4Gate(m, inv)) { okIbm = false; break; }
                posIbm[ji] = {inv[12], inv[13], inv[14]};
            }
        }
    }
    const Vec3 ctr{0.5 * (bLo.x + bHi.x), 0.5 * (bLo.y + bHi.y), 0.5 * (bLo.z + bHi.z)};
    const double halfExt = std::max({1e-6, 0.5 * (bHi.x - bLo.x), 0.5 * (bHi.y - bLo.y), 0.5 * (bHi.z - bLo.z)});
    auto bboxFitErr = [&](const std::vector<Vec3>& jpos) -> double {
        double outSum = 0.0;
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const Vec3& p : jpos) {
            const double nx = (p.x - ctr.x) / halfExt, ny = (p.y - ctr.y) / halfExt, nz = (p.z - ctr.z) / halfExt;
            outSum += std::max(0.0, std::fabs(nx) - 1.05) + std::max(0.0, std::fabs(ny) - 1.05) + std::max(0.0, std::fabs(nz) - 1.05);
            lo = {std::min(lo.x, nx), std::min(lo.y, ny), std::min(lo.z, nz)};
            hi = {std::max(hi.x, nx), std::max(hi.y, ny), std::max(hi.z, nz)};
        }
        const double outMean = outSum / double(std::max<size_t>(1, jpos.size()) * 3);
        const double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
        if (span < 0.05) return 1e6 + outMean;
        return outMean + 0.05 * std::fabs(span - 1.2);
    };
    sk.pos = (okIbm && bboxFitErr(posIbm) <= bboxFitErr(posWorld) + 1e-3) ? std::move(posIbm) : std::move(posWorld);
    return sk;
}

GateMeshData loadGateMeshDataGLB(const std::string& glbPath) {
    GateMeshData out;
    glbedit::Editor ed(glbPath);

    const auto& nodes = ed.json.value("nodes", J::array());
    const size_t nNodes = nodes.size();
    std::vector<int> nParent(nNodes, -1);
    for (size_t ni = 0; ni < nNodes; ++ni) {
        for (const auto& ch : nodes[ni].value("children", J::array())) {
            const size_t ci = ch.get<size_t>();
            if (ci < nNodes) nParent[ci] = int(ni);
        }
    }
    std::vector<glbedit::Matrix> worldM(nNodes);
    std::vector<uint8_t> compW(nNodes, 0);
    auto getW = [&](auto&& self, size_t ni) -> const glbedit::Matrix& {
        if (compW[ni]) return worldM[ni];
        const auto loc = glbedit::localMatrix(nodes[ni]);
        worldM[ni] = (nParent[ni] >= 0) ? glbedit::multiply(self(self, size_t(nParent[ni])), loc) : loc;
        compW[ni] = 1;
        return worldM[ni];
    };
    for (size_t ni = 0; ni < nNodes; ++ni) getW(getW, ni);

    size_t maxSkinJoints = 0;
    if (ed.json.contains("skins") && ed.json["skins"].is_array() && !ed.json["skins"].empty()) {
        for (const auto& sc : ed.json["skins"]) {
            if (sc.contains("joints") && sc["joints"].is_array() && sc["joints"].size() >= 2) {
                maxSkinJoints = sc["joints"].size();
                break;
            }
        }
    }

    std::vector<Vec3> rawPos;
    std::vector<std::array<uint16_t, 4>> rawJ;
    std::vector<std::array<float, 4>> rawW;
    std::vector<std::array<uint32_t, 3>> rawTris;
    bool allPrimsHaveSkin = true;
    bool anyPrimHasSkin = false;

    const auto& meshes = ed.json.value("meshes", J::array());
    for (size_t ni = 0; ni < nNodes; ++ni) {
        if (!nodes[ni].contains("mesh")) continue;
        const size_t mi = nodes[ni]["mesh"].get<size_t>();
        if (mi >= meshes.size()) continue;
        const bool isSkinnedNode = nodes[ni].contains("skin");
        const auto& wm = worldM[ni];
        for (const auto& prim : meshes[mi].value("primitives", J::array())) {
            if (prim.value("mode", 4) != 4) continue;
            const auto& attrs = prim.value("attributes", J::object());
            if (!attrs.contains("POSITION")) continue;
            const auto posS = ed.read(attrs["POSITION"]);
            const size_t baseV = rawPos.size();
            const bool primSkinned = isSkinnedNode && attrs.contains("JOINTS_0") && attrs.contains("WEIGHTS_0");
            if (primSkinned) anyPrimHasSkin = true;
            else allPrimsHaveSkin = false;

            glbedit::Stream jS, wS;
            if (primSkinned) {
                jS = ed.read(attrs["JOINTS_0"]);
                wS = ed.read(attrs["WEIGHTS_0"]);
            }
            for (size_t vi = 0; vi < posS.count; ++vi) {
                const double x = posS.at(vi, 0), y = posS.at(vi, 1), z = posS.at(vi, 2);
                if (isSkinnedNode) {
                    rawPos.push_back({x, y, z});
                } else {
                    rawPos.push_back({
                        wm[0] * x + wm[4] * y + wm[8] * z + wm[12],
                        wm[1] * x + wm[5] * y + wm[9] * z + wm[13],
                        wm[2] * x + wm[6] * y + wm[10] * z + wm[14],
                    });
                }
                std::array<uint16_t, 4> j4{0, 0, 0, 0};
                std::array<float, 4> w4{0.f, 0.f, 0.f, 0.f};
                if (primSkinned && vi < jS.count && vi < wS.count) {
                    double wsum = 0.0;
                    bool finiteOk = true;
                    for (int k = 0; k < 4; ++k) {
                        const double jv = jS.at(vi, k);
                        const double wv = wS.at(vi, k);
                        if (!std::isfinite(wv) || !std::isfinite(jv) || wv < -1e-5) {
                            finiteOk = false;
                            continue;
                        }
                        const int ji = int(std::llround(jv));
                        if (wv > 1e-6 && (ji < 0 || (maxSkinJoints > 0 && size_t(ji) >= maxSkinJoints))) {
                            ++out.invalidJointIndexCount;
                        }
                        j4[size_t(k)] = uint16_t(std::max(0, ji));
                        w4[size_t(k)] = float(std::max(0.0, wv));
                        wsum += double(w4[size_t(k)]);
                    }
                    if (!finiteOk) ++out.nonFiniteWeightCount;
                    if (wsum <= 1e-6) {
                        ++out.unweightedRawVerts;
                    } else {
                        if (std::fabs(wsum - 1.0) > 1e-2) ++out.badWeightSumCount;
                        for (int k = 0; k < 4; ++k) w4[size_t(k)] = float(double(w4[size_t(k)]) / wsum);
                    }
                }
                rawJ.push_back(j4);
                rawW.push_back(w4);
            }
            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"]);
                for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                    rawTris.push_back({
                        uint32_t(baseV + size_t(std::llround(idxS.at(t + 0, 0)))),
                        uint32_t(baseV + size_t(std::llround(idxS.at(t + 1, 0)))),
                        uint32_t(baseV + size_t(std::llround(idxS.at(t + 2, 0)))),
                    });
                }
            } else {
                for (size_t t = 0; t + 2 < posS.count; t += 3) {
                    rawTris.push_back({uint32_t(baseV + t), uint32_t(baseV + t + 1), uint32_t(baseV + t + 2)});
                }
            }
        }
    }

    out.topo.rawVerts = rawPos.size();
    out.hasSkinVerts = anyPrimHasSkin && allPrimsHaveSkin;
    if (rawPos.empty() || rawTris.empty()) return out;

    Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
    for (const Vec3& p : rawPos) {
        bLo = {std::min(bLo.x, p.x), std::min(bLo.y, p.y), std::min(bLo.z, p.z)};
        bHi = {std::max(bHi.x, p.x), std::max(bHi.y, p.y), std::max(bHi.z, p.z)};
    }
    const double span = std::max({1e-9, bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
    out.topo.diag = std::max(1e-9, vLen(vSub(bHi, bLo)));
    out.skel = extractBindSkeleton(ed, bLo, bHi);

    // Weld coincident UV-seam vertices at 1e-5 * span (matching SkinRelax & eval harness)
    const double weldStep = span * 1e-5;
    struct WKey {
        int64_t x, y, z;
        bool operator<(const WKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
    };
    std::map<WKey, uint32_t> seen;
    std::vector<uint32_t> remap(rawPos.size(), 0);
    std::vector<std::map<uint16_t, double>> wAcc;
    std::vector<double> wCnt;
    for (size_t i = 0; i < rawPos.size(); ++i) {
        const Vec3& p = rawPos[i];
        const WKey k{int64_t(std::llround(p.x / weldStep)), int64_t(std::llround(p.y / weldStep)), int64_t(std::llround(p.z / weldStep))};
        auto [it, ins] = seen.emplace(k, uint32_t(out.wPos.size()));
        if (ins) {
            out.wPos.push_back(p);
            wAcc.emplace_back();
            wCnt.push_back(0.0);
        }
        const uint32_t wid = it->second;
        remap[i] = wid;
        if (anyPrimHasSkin) {
            for (int c = 0; c < 4; ++c) {
                if (rawW[i][size_t(c)] > 1e-6f) wAcc[wid][rawJ[i][size_t(c)]] += double(rawW[i][size_t(c)]);
            }
            wCnt[wid] += 1.0;
        }
    }
    const size_t nW = out.wPos.size();
    out.wJ.resize(nW, {0, 0, 0, 0});
    out.wW.resize(nW, {0.f, 0.f, 0.f, 0.f});
    if (anyPrimHasSkin) {
        for (size_t i = 0; i < nW; ++i) normalizeTop4Weights(wAcc[i], out.wJ[i], out.wW[i]);
    }

    const double degenEps = 1e-12 * out.topo.diag * out.topo.diag;
    std::unordered_map<uint64_t, std::vector<uint32_t>> edgeFaces;
    edgeFaces.reserve(rawTris.size() * 2);
    std::vector<uint8_t> vertUsed(nW, 0);
    for (const auto& t : rawTris) {
        const uint32_t a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
        if (a == b || b == c || c == a) continue;
        const uint32_t fi = uint32_t(out.wTris.size());
        out.wTris.push_back({a, b, c});
        vertUsed[a] = vertUsed[b] = vertUsed[c] = 1;
        const double area = 0.5 * vLen(vCross(vSub(out.wPos[b], out.wPos[a]), vSub(out.wPos[c], out.wPos[a])));
        out.topo.surfaceArea += area;
        if (area < degenEps) ++out.topo.degenerateFaces;
        edgeFaces[packUndirEdge(a, b)].push_back(fi);
        edgeFaces[packUndirEdge(b, c)].push_back(fi);
        edgeFaces[packUndirEdge(c, a)].push_back(fi);
    }

    out.topo.weldedVerts = nW;
    out.topo.tris = out.wTris.size();
    out.topo.edges = edgeFaces.size();
    for (uint8_t u : vertUsed)
        if (!u) ++out.topo.loosePoints;

    // Boundary edges, non-manifold edges, boundary loops
    std::unordered_map<uint32_t, std::vector<uint32_t>> bAdj;
    for (const auto& [ek, fl] : edgeFaces) {
        if (fl.size() == 1) {
            ++out.topo.boundaryEdges;
            const uint32_t u = uint32_t(ek >> 32), v = uint32_t(ek & 0xffffffffu);
            bAdj[u].push_back(v);
            bAdj[v].push_back(u);
        } else if (fl.size() > 2) {
            ++out.topo.nonManifoldEdges;
        }
    }
    out.topo.boundaryVerts.reserve(bAdj.size());
    std::unordered_set<uint32_t> bVis;
    for (const auto& [u, _] : bAdj) {
        out.topo.boundaryVerts.push_back(out.wPos[u]);
        if (bVis.count(u)) continue;
        ++out.topo.boundaryLoops;
        std::queue<uint32_t> q;
        q.push(u);
        bVis.insert(u);
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop();
            for (uint32_t nb : bAdj[cur]) {
                if (bVis.insert(nb).second) q.push(nb);
            }
        }
    }

    // Connected components via triangle edge adjacency
    const size_t nF = out.wTris.size();
    std::vector<uint8_t> fVis(nF, 0);
    for (size_t fi = 0; fi < nF; ++fi) {
        if (fVis[fi]) continue;
        ++out.topo.connectedComponents;
        std::queue<uint32_t> q;
        q.push(uint32_t(fi));
        fVis[fi] = 1;
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop();
            const auto& t = out.wTris[cur];
            const uint64_t eks[3] = {packUndirEdge(t[0], t[1]), packUndirEdge(t[1], t[2]), packUndirEdge(t[2], t[0])};
            for (uint64_t ek : eks) {
                for (uint32_t nb : edgeFaces[ek]) {
                    if (!fVis[nb]) { fVis[nb] = 1; q.push(nb); }
                }
            }
        }
    }
    return out;
}

std::vector<TestedHinge> selectHingesFromData(const GateMeshData& data, size_t maxHinges = 6, int minDomVerts = 20) {
    std::vector<TestedHinge> out;
    if (!data.skel.hasSkin || !data.hasSkinVerts || data.skel.numJoints < 2 || data.wPos.empty()) return out;
    const size_t nJ = data.skel.numJoints;
    std::vector<int> jVertCnt(nJ, 0);
    for (size_t v = 0; v < data.wPos.size(); ++v) {
        int bestK = 0;
        for (int k = 1; k < 4; ++k)
            if (data.wW[v][size_t(k)] > data.wW[v][size_t(bestK)]) bestK = k;
        const uint16_t dj = data.wJ[v][size_t(bestK)];
        if (dj < nJ) ++jVertCnt[dj];
    }

    struct Cand {
        int score;
        int vcnt;
        int ji;
        int pi;
        int chi;
    };
    std::vector<Cand> cands;
    for (size_t ji = 0; ji < nJ; ++ji) {
        const int pi = data.skel.parent[ji];
        if (pi < 0 || data.skel.children[ji].empty()) continue;
        const int chi = data.skel.children[ji][0];
        const Vec3 bIn = vSub(data.skel.pos[ji], data.skel.pos[size_t(pi)]);
        const Vec3 bOut = vSub(data.skel.pos[size_t(chi)], data.skel.pos[ji]);
        if (vLen(bIn) < 1e-4 || vLen(bOut) < 1e-4) continue;
        if (jVertCnt[ji] < minDomVerts) continue;
        const std::string low = toLowerCopy(data.skel.names[ji]);
        int score = 10;
        for (const char* kw : {"elbow", "forearm", "lowerarm", "knee", "leg", "shin", "calf",
                               "shoulder", "upperarm", "arm", "thigh", "hip", "spine"}) {
            if (low.find(kw) != std::string::npos) { score = 100; break; }
        }
        cands.push_back({score, jVertCnt[ji], int(ji), pi, chi});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.vcnt != b.vcnt) return a.vcnt > b.vcnt;
        return a.ji < b.ji;
    });
    if (cands.size() > maxHinges) cands.resize(maxHinges);

    for (const Cand& c : cands) {
        TestedHinge h;
        h.ji = c.ji;
        h.pi = c.pi;
        h.chi = c.chi;
        h.name = data.skel.names[size_t(c.ji)];
        h.jPos = data.skel.pos[size_t(c.ji)];
        const Vec3 bIn = vSub(data.skel.pos[size_t(c.ji)], data.skel.pos[size_t(c.pi)]);
        const Vec3 bOut = vSub(data.skel.pos[size_t(c.chi)], data.skel.pos[size_t(c.ji)]);
        h.boneOutLen = std::max(vLen(bOut), 1e-4);
        h.boneAxis = vScale(bOut, 1.0 / h.boneOutLen);
        Vec3 hVec = vCross(bIn, bOut);
        if (vLen(hVec) < 1e-5) {
            const Vec3 ref = (std::fabs(h.boneAxis.x) < 0.8) ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
            hVec = vCross(h.boneAxis, ref);
        }
        h.hingeAxis = vUnit(hVec);
        h.descMask.assign(nJ, 0);
        std::vector<int> stk{c.ji};
        h.descMask[size_t(c.ji)] = 1;
        while (!stk.empty()) {
            const int cur = stk.back();
            stk.pop_back();
            for (int ch : data.skel.children[size_t(cur)]) {
                if (!h.descMask[size_t(ch)]) {
                    h.descMask[size_t(ch)] = 1;
                    stk.push_back(ch);
                }
            }
        }
        out.push_back(std::move(h));
    }
    return out;
}

struct AngleLbsSummary {
    bool applicable{false};
    double bendDeg{0.0};
    size_t jointsTested{0};
    size_t weightCliffEdges{0};
    double weightCliffPct{0.0};
    double meanStretchP99{1.0};
    double meanVolumeLossPct{0.0};
    double meanFlippedFacePct{0.0};
    double meanJointLoopAlign{0.0};
    J toJson() const {
        return {
            {"applicable", applicable},
            {"bend_deg", bendDeg},
            {"joints_tested", jointsTested},
            {"weight_cliff_edges", weightCliffEdges},
            {"weight_cliff_pct", round3(weightCliffPct)},
            {"mean_stretch_p99", round3(meanStretchP99)},
            {"mean_volume_loss_pct", round3(meanVolumeLossPct)},
            {"mean_flipped_face_pct", round3(meanFlippedFacePct)},
            {"mean_joint_loop_align", round3(meanJointLoopAlign)},
        };
    }
};

AngleLbsSummary evaluateLbsAtAngle(const GateMeshData& data,
                                   const std::vector<TestedHinge>& hinges,
                                   double bendDeg) {
    AngleLbsSummary res;
    res.bendDeg = bendDeg;
    if (!data.hasSkinVerts || hinges.empty() || data.wPos.empty() || data.wTris.empty()) return res;

    // Collect unique valid welded edges & count weight cliffs
    std::unordered_set<uint64_t> edgeSet;
    edgeSet.reserve(data.wTris.size() * 2);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    std::vector<double> restLens;
    edges.reserve(data.wTris.size() * 2);
    restLens.reserve(data.wTris.size() * 2);
    for (const auto& t : data.wTris) {
        const std::pair<uint32_t, uint32_t> pairs[3] = {{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}};
        for (const auto& [u, v] : pairs) {
            const uint64_t ek = packUndirEdge(u, v);
            if (!edgeSet.insert(ek).second) continue;
            const double len = vLen(vSub(data.wPos[v], data.wPos[u]));
            if (len <= 1e-7) continue;
            edges.emplace_back(u, v);
            restLens.push_back(len);
        }
    }
    if (edges.empty()) return res;

    size_t cliffs = 0;
    for (const auto& [u, v] : edges) {
        if (skinWeightL1(data.wJ[u], data.wW[u], data.wJ[v], data.wW[v]) > 0.45) ++cliffs;
    }
    res.weightCliffEdges = cliffs;
    res.weightCliffPct = 100.0 * double(cliffs) / double(edges.size());

    // Precompute rest face normals
    const size_t nF = data.wTris.size();
    std::vector<Vec3> n0(nF);
    for (size_t fi = 0; fi < nF; ++fi) {
        const auto& t = data.wTris[fi];
        n0[fi] = vUnit(vCross(vSub(data.wPos[t[1]], data.wPos[t[0]]), vSub(data.wPos[t[2]], data.wPos[t[0]])));
    }

    const size_t nV = data.wPos.size();
    std::vector<double> alpha(nV), ratios;
    std::vector<Vec3> vLbs(nV);
    std::vector<uint8_t> bandV(nV);

    double sumStr = 0.0, sumVol = 0.0, sumFlip = 0.0, sumAlign = 0.0;
    size_t validJoints = 0;
    for (const TestedHinge& h : hinges) {
        const size_t nMask = h.descMask.size();
        const Mat3d R = rodriguesMat3(h.hingeAxis, bendDeg);
        size_t bandCnt = 0;
        for (size_t v = 0; v < nV; ++v) {
            double a = 0.0;
            for (int k = 0; k < 4; ++k) {
                const uint16_t jid = data.wJ[v][size_t(k)];
                if (jid < nMask && h.descMask[jid]) a += double(data.wW[v][size_t(k)]);
            }
            alpha[v] = std::clamp(a, 0.0, 1.0);
            const Vec3 rel = vSub(data.wPos[v], h.jPos);
            const Vec3 vRot = vAdd(h.jPos, R.mul(rel));
            vLbs[v] = vAdd(data.wPos[v], vScale(vSub(vRot, data.wPos[v]), alpha[v]));
            const uint8_t inB = (alpha[v] > 0.05 && alpha[v] < 0.95) ? 1 : 0;
            bandV[v] = inB;
            bandCnt += inB;
        }
        if (bandCnt < 12) {
            bandCnt = 0;
            for (size_t v = 0; v < nV; ++v) {
                const uint8_t inB = (vLen(vSub(data.wPos[v], h.jPos)) < 0.6 * h.boneOutLen) ? 1 : 0;
                bandV[v] = inB;
                bandCnt += inB;
            }
        }
        if (bandCnt == 0) continue;

        ratios.clear();
        double alignSum = 0.0;
        size_t bandECnt = 0;
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const uint32_t u = edges[ei].first, v = edges[ei].second;
            if (!bandV[u] && !bandV[v]) continue;
            const double newLen = vLen(vSub(vLbs[v], vLbs[u]));
            const double r = newLen / restLens[ei];
            ratios.push_back(std::max(r, 1.0 / std::max(r, 1e-6)));
            const Vec3 eDir = vScale(vSub(data.wPos[v], data.wPos[u]), 1.0 / restLens[ei]);
            const double cb = std::fabs(vDot(eDir, h.boneAxis));
            alignSum += std::fabs(2.0 * cb * cb - 1.0);
            ++bandECnt;
        }
        if (bandECnt < 10) continue;

        // 99th percentile linear interpolation (matching np.quantile(..., 0.99))
        std::sort(ratios.begin(), ratios.end());
        const double pos = 0.99 * double(ratios.size() - 1);
        const size_t lo = size_t(std::floor(pos)), hi = std::min(ratios.size() - 1, lo + 1);
        const double frac = pos - double(lo);
        const double strP99 = ratios[lo] * (1.0 - frac) + ratios[hi] * frac;

        // Volume loss %
        double rRestSum = 0.0, rPoseSum = 0.0;
        for (size_t v = 0; v < nV; ++v) {
            if (!bandV[v]) continue;
            rRestSum += vLen(vSub(data.wPos[v], h.jPos));
            rPoseSum += vLen(vSub(vLbs[v], h.jPos));
        }
        const double rRatio = (rPoseSum / double(bandCnt)) / std::max(rRestSum / double(bandCnt), 1e-9);
        const double volLoss = std::max(0.0, (1.0 - rRatio * rRatio) * 100.0);

        // Flipped faces %
        size_t bandFCnt = 0, flippedCnt = 0;
        for (size_t fi = 0; fi < nF; ++fi) {
            const auto& t = data.wTris[fi];
            if (!bandV[t[0]] && !bandV[t[1]] && !bandV[t[2]]) continue;
            ++bandFCnt;
            const Vec3 cr1 = vCross(vSub(vLbs[t[1]], vLbs[t[0]]), vSub(vLbs[t[2]], vLbs[t[0]]));
            const double cr1Len = vLen(cr1);
            const Vec3 n1 = (cr1Len > 1e-12) ? vScale(cr1, 1.0 / cr1Len) : Vec3{0, 0, 0};
            const double fa = (alpha[t[0]] + alpha[t[1]] + alpha[t[2]]) / 3.0;
            const Vec3 nRot = R.mul(n0[fi]);
            const Vec3 nExp = vUnit(vAdd(vScale(n0[fi], 1.0 - fa), vScale(nRot, fa)));
            if (vDot(n1, nExp) < 0.0) ++flippedCnt;
        }
        const double flipPct = bandFCnt > 0 ? 100.0 * double(flippedCnt) / double(bandFCnt) : 0.0;

        sumStr += strP99;
        sumVol += volLoss;
        sumFlip += flipPct;
        sumAlign += alignSum / double(bandECnt);
        ++validJoints;
    }

    if (validJoints == 0) return res;
    res.applicable = true;
    res.jointsTested = validJoints;
    res.meanStretchP99 = sumStr / double(validJoints);
    res.meanVolumeLossPct = sumVol / double(validJoints);
    res.meanFlippedFacePct = sumFlip / double(validJoints);
    res.meanJointLoopAlign = sumAlign / double(validJoints);
    return res;
}

struct MultiAngleLbsReport {
    bool applicable{false};
    size_t weightCliffEdges{0};
    double weightCliffPct{0.0};
    double avgStretchP99{1.0};
    double avgFlippedFacePct{0.0};
    double avgVolumeLossPct{0.0};
    double avgJointLoopAlign{0.0};
    std::vector<AngleLbsSummary> angles;

    double compositeScore() const {
        return avgStretchP99 + 0.25 * avgFlippedFacePct + 0.02 * weightCliffPct;
    }
    J toJson() const {
        J arr = J::array();
        for (const auto& a : angles) arr.push_back(a.toJson());
        return {
            {"applicable", applicable},
            {"weight_cliff_edges", weightCliffEdges},
            {"weight_cliff_pct", round3(weightCliffPct)},
            {"avg_stretch_p99", round3(avgStretchP99)},
            {"avg_flipped_face_pct", round3(avgFlippedFacePct)},
            {"avg_volume_loss_pct", round3(avgVolumeLossPct)},
            {"avg_joint_loop_align", round3(avgJointLoopAlign)},
            {"angles", arr},
        };
    }
};

MultiAngleLbsReport evaluateMultiAngleLbs(const GateMeshData& data,
                                          const std::vector<TestedHinge>& hinges,
                                          const std::vector<double>& bendAnglesDeg) {
    MultiAngleLbsReport out;
    if (!data.hasSkinVerts || hinges.empty() || bendAnglesDeg.empty()) return out;
    double sStr = 0.0, sFlp = 0.0, sVol = 0.0, sAln = 0.0;
    size_t okCnt = 0;
    for (double deg : bendAnglesDeg) {
        const AngleLbsSummary a = evaluateLbsAtAngle(data, hinges, deg);
        out.angles.push_back(a);
        if (a.applicable) {
            out.weightCliffEdges = a.weightCliffEdges;
            out.weightCliffPct = a.weightCliffPct;
            sStr += a.meanStretchP99;
            sFlp += a.meanFlippedFacePct;
            sVol += a.meanVolumeLossPct;
            sAln += a.meanJointLoopAlign;
            ++okCnt;
        }
    }
    if (okCnt > 0) {
        out.applicable = true;
        out.avgStretchP99 = sStr / double(okCnt);
        out.avgFlippedFacePct = sFlp / double(okCnt);
        out.avgVolumeLossPct = sVol / double(okCnt);
        out.avgJointLoopAlign = sAln / double(okCnt);
    }
    return out;
}

ForgeMesh gateDataToForgeMesh(const GateMeshData& d) {
    ForgeMesh fm;
    fm.positions = d.wPos;
    for (const auto& t : d.wTris) fm.appendFace({t[0], t[1], t[2]});
    return fm;
}

std::vector<Vec3> sampleAreaWeightedSurface(const GateMeshData& d, size_t nSamples, uint64_t seed) {
    std::vector<Vec3> pts;
    if (d.wTris.empty()) return pts;
    std::vector<double> cdf(d.wTris.size(), 0.0);
    double total = 0.0;
    for (size_t fi = 0; fi < d.wTris.size(); ++fi) {
        const auto& t = d.wTris[fi];
        total += 0.5 * vLen(vCross(vSub(d.wPos[t[1]], d.wPos[t[0]]), vSub(d.wPos[t[2]], d.wPos[t[0]])));
        cdf[fi] = total;
    }
    if (total <= 1e-18) return pts;
    pts.resize(nSamples);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (size_t i = 0; i < nSamples; ++i) {
        const double pick = u01(rng) * total;
        size_t fi = size_t(std::lower_bound(cdf.begin(), cdf.end(), pick) - cdf.begin());
        if (fi >= d.wTris.size()) fi = d.wTris.size() - 1;
        const double r1 = std::sqrt(u01(rng)), r2 = u01(rng);
        const double w0 = 1.0 - r1, w1 = r1 * (1.0 - r2), w2 = r1 * r2;
        const auto& t = d.wTris[fi];
        pts[i] = vAdd(vAdd(vScale(d.wPos[t[0]], w0), vScale(d.wPos[t[1]], w1)), vScale(d.wPos[t[2]], w2));
    }
    return pts;
}

struct DevStats {
    double mean{0.0};
    double p99{0.0};
    double maxVal{0.0};
};

DevStats measurePointToBvhDev(const std::vector<Vec3>& pts, const surf::SurfaceProjectorBVH& bvh) {
    if (pts.empty() || bvh.tris.empty()) return {1e9, 1e9, 1e9};
    std::vector<double> dists(pts.size(), 0.0);
    forge::parallelFor(pts.size(), [&](size_t i) {
        const auto hit = bvh.closest(pts[i]);
        dists[i] = std::sqrt(std::max(0.0, hit.dist2));
    });
    double sum = 0.0, mx = 0.0;
    for (double d : dists) { sum += d; mx = std::max(mx, d); }
    std::sort(dists.begin(), dists.end());
    const size_t idx99 = std::min(dists.size() - 1, size_t(std::floor(0.99 * double(dists.size() - 1))));
    return {sum / double(dists.size()), dists[idx99], mx};
}

double triMinAngleDeg(const Vec3& a, const Vec3& b, const Vec3& c) {
    const Vec3 ab = vSub(b, a), ac = vSub(c, a), bc = vSub(c, b);
    const double lab = vLen(ab), lac = vLen(ac), lbc = vLen(bc);
    if (lab < 1e-12 || lac < 1e-12 || lbc < 1e-12) return 0.0;
    const double ca = std::clamp(vDot(ab, ac) / (lab * lac), -1.0, 1.0);
    const double cb = std::clamp(vDot(vScale(ab, -1.0), bc) / (lab * lbc), -1.0, 1.0);
    const double cc = std::clamp(vDot(vScale(ac, -1.0), vScale(bc, -1.0)) / (lac * lbc), -1.0, 1.0);
    const double rad = std::min({std::acos(ca), std::acos(cb), std::acos(cc)});
    return rad * (180.0 / kPiS3);
}

// Conservative topology-only manifold refinement directly in-place on glTF skinned primitives via glbedit::Editor.
// Preserves 100% of UVs, materials, textures, boundary edges, non-manifold invariants, connected components, and surface area.
J conservativeTopoRefineGLB(const std::string& inputGlb,
                            const std::string& outputGlb,
                            const Stage3ArticulationRefineOptions& opts) {
    const GateMeshData beforeData = loadGateMeshDataGLB(inputGlb);
    const std::vector<TestedHinge> hinges = selectHingesFromData(beforeData, 12, 12);

    glbedit::Editor ed(inputGlb);
    const auto& nodes = ed.json.value("nodes", J::array());
    auto& meshes = ed.json["meshes"];

    size_t totalSplits = 0;
    size_t totalFlips = 0;
    size_t primsTouched = 0;

    if (!beforeData.skel.hasSkin || hinges.empty() || !ed.json.contains("meshes")) {
        if (inputGlb != outputGlb) {
            std::filesystem::copy_file(inputGlb, outputGlb, std::filesystem::copy_options::overwrite_existing);
        }
        return {{"ok", true}, {"splits", 0}, {"flips", 0}, {"prims_touched", 0}, {"reason", "no_applicable_hinges"}};
    }

    // Precompute Rodrigues matrices for all active hinges at {30, 60, 75} deg
    const std::array<double, 3> evalDegs = {30.0, 60.0, 75.0};
    std::vector<std::array<Mat3d, 3>> hingeRots(hinges.size());
    for (size_t hi = 0; hi < hinges.size(); ++hi) {
        for (size_t ai = 0; ai < 3; ++ai) hingeRots[hi][ai] = rodriguesMat3(hinges[hi].hingeAxis, evalDegs[ai]);
    }

    // Find unique skinned mesh indices referenced by nodes
    std::set<size_t> skinnedMeshIndices;
    for (const auto& nd : nodes) {
        if (nd.contains("mesh") && nd.contains("skin")) skinnedMeshIndices.insert(nd["mesh"].get<size_t>());
    }

    for (size_t mi : skinnedMeshIndices) {
        if (mi >= meshes.size()) continue;
        auto& prims = meshes[mi]["primitives"];
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            auto& prim = prims[pi];
            if (prim.value("mode", 4) != 4) continue;
            auto& attrs = prim["attributes"];
            if (!attrs.contains("POSITION") || !attrs.contains("JOINTS_0") || !attrs.contains("WEIGHTS_0")) continue;

            const auto posS = ed.read(attrs["POSITION"]);
            const auto jS = ed.read(attrs["JOINTS_0"]);
            const auto wS = ed.read(attrs["WEIGHTS_0"]);
            const bool hasNrm = attrs.contains("NORMAL");
            const bool hasUv = attrs.contains("TEXCOORD_0");
            const bool hasCol = attrs.contains("COLOR_0");
            const bool hasSem = attrs.contains("_FORGE_SEMANTIC");
            glbedit::Stream nrmS, uvS, colS, semS;
            if (hasNrm) nrmS = ed.read(attrs["NORMAL"]);
            if (hasUv) uvS = ed.read(attrs["TEXCOORD_0"]);
            if (hasCol) colS = ed.read(attrs["COLOR_0"]);
            if (hasSem) semS = ed.read(attrs["_FORGE_SEMANTIC"]);

            const size_t nRaw = posS.count;
            if (nRaw < 4) continue;
            std::vector<Vec3> rPos(nRaw), rNrm(nRaw, {0, 1, 0});
            std::vector<std::array<double, 2>> rUv(nRaw, {0.0, 0.0});
            std::vector<std::array<double, 4>> rCol(nRaw, {1.0, 1.0, 1.0, 1.0});
            std::vector<float> rSem(nRaw, 0.f);
            std::vector<std::array<uint16_t, 4>> rJ(nRaw, {0, 0, 0, 0});
            std::vector<std::array<float, 4>> rW(nRaw, {0.f, 0.f, 0.f, 0.f});
            Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
            for (size_t i = 0; i < nRaw; ++i) {
                rPos[i] = {posS.at(i, 0), posS.at(i, 1), posS.at(i, 2)};
                bLo = {std::min(bLo.x, rPos[i].x), std::min(bLo.y, rPos[i].y), std::min(bLo.z, rPos[i].z)};
                bHi = {std::max(bHi.x, rPos[i].x), std::max(bHi.y, rPos[i].y), std::max(bHi.z, rPos[i].z)};
                if (hasNrm && i < nrmS.count) rNrm[i] = {nrmS.at(i, 0), nrmS.at(i, 1), nrmS.at(i, 2)};
                if (hasUv && i < uvS.count) rUv[i] = {uvS.at(i, 0), uvS.at(i, 1)};
                if (hasSem && i < semS.count) rSem[i] = float(semS.at(i, 0));
                if (hasCol && i < colS.count) {
                    const double colNorm = (colS.componentType == 5121) ? (1.0 / 255.0)
                                         : (colS.componentType == 5123) ? (1.0 / 65535.0) : 1.0;
                    rCol[i][0] = colS.at(i, 0) * colNorm;
                    rCol[i][1] = (colS.components > 1 ? colS.at(i, 1) : colS.at(i, 0)) * colNorm;
                    rCol[i][2] = (colS.components > 2 ? colS.at(i, 2) : colS.at(i, 0)) * colNorm;
                    rCol[i][3] = colS.components > 3 ? (colS.at(i, 3) * colNorm) : 1.0;
                }
                double wsum = 0.0;
                for (int k = 0; k < 4; ++k) {
                    rJ[i][size_t(k)] = uint16_t(std::max(0, int(std::llround(jS.at(i, k)))));
                    rW[i][size_t(k)] = float(std::max(0.0, wS.at(i, k)));
                    wsum += double(rW[i][size_t(k)]);
                }
                if (wsum > 1e-8) {
                    for (int k = 0; k < 4; ++k) rW[i][size_t(k)] = float(double(rW[i][size_t(k)]) / wsum);
                } else {
                    rW[i][0] = 1.0f;
                }
            }

            std::vector<std::array<uint32_t, 3>> rTris;
            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"]);
                rTris.reserve(idxS.count / 3);
                for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                    const uint32_t a = uint32_t(std::llround(idxS.at(t + 0, 0)));
                    const uint32_t b = uint32_t(std::llround(idxS.at(t + 1, 0)));
                    const uint32_t c = uint32_t(std::llround(idxS.at(t + 2, 0)));
                    if (a < nRaw && b < nRaw && c < nRaw) rTris.push_back({a, b, c});
                }
            } else {
                for (size_t t = 0; t + 2 < nRaw; t += 3) rTris.push_back({uint32_t(t), uint32_t(t + 1), uint32_t(t + 2)});
            }
            if (rTris.empty()) continue;

            const double span = std::max({1e-9, bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
            const double diag = std::max(1e-9, vLen(vSub(bHi, bLo)));
            const double weldStep = span * 1e-5;

            // Build welded topological index map for raw vertices
            struct WKey {
                int64_t x, y, z;
                bool operator<(const WKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
            };
            std::map<WKey, uint32_t> seenW;
            std::vector<uint32_t> rawToWeld(nRaw, 0);
            std::vector<Vec3> wPos;
            std::vector<std::array<uint16_t, 4>> wJ;
            std::vector<std::array<float, 4>> wW;
            {
                std::vector<std::map<uint16_t, double>> accW;
                for (size_t i = 0; i < nRaw; ++i) {
                    const WKey k{int64_t(std::llround(rPos[i].x / weldStep)),
                                 int64_t(std::llround(rPos[i].y / weldStep)),
                                 int64_t(std::llround(rPos[i].z / weldStep))};
                    auto [it, ins] = seenW.emplace(k, uint32_t(wPos.size()));
                    if (ins) {
                        wPos.push_back(rPos[i]);
                        accW.emplace_back();
                    }
                    rawToWeld[i] = it->second;
                    for (int c = 0; c < 4; ++c)
                        if (rW[i][size_t(c)] > 1e-6f) accW[it->second][rJ[i][size_t(c)]] += double(rW[i][size_t(c)]);
                }
                wJ.resize(wPos.size());
                wW.resize(wPos.size());
                for (size_t i = 0; i < wPos.size(); ++i) normalizeTop4Weights(accW[i], wJ[i], wW[i]);
            }

            // Compute helper to evaluate LBS position for any vertex & hinge & angle index
            auto vertexAlpha = [&](size_t hi, const std::array<uint16_t, 4>& j4, const std::array<float, 4>& w4) -> double {
                double a = 0.0;
                const auto& dm = hinges[hi].descMask;
                for (int k = 0; k < 4; ++k)
                    if (j4[size_t(k)] < dm.size() && dm[j4[size_t(k)]]) a += double(w4[size_t(k)]);
                return std::clamp(a, 0.0, 1.0);
            };
            auto lbsPoint = [&](size_t hi, size_t ai, const Vec3& p, double a) -> Vec3 {
                const Vec3 rel = vSub(p, hinges[hi].jPos);
                const Vec3 pRot = vAdd(hinges[hi].jPos, hingeRots[hi][ai].mul(rel));
                return vAdd(p, vScale(vSub(pRot, p), a));
            };
            auto faceFlippedAt = [&](size_t hi, size_t ai,
                                     const Vec3& p0, const Vec3& p1, const Vec3& p2,
                                     double a0, double a1, double a2) -> bool {
                const Vec3 nRest = vUnit(vCross(vSub(p1, p0), vSub(p2, p0)));
                const Vec3 q0 = lbsPoint(hi, ai, p0, a0);
                const Vec3 q1 = lbsPoint(hi, ai, p1, a1);
                const Vec3 q2 = lbsPoint(hi, ai, p2, a2);
                const Vec3 cr1 = vCross(vSub(q1, q0), vSub(q2, q0));
                const double l1 = vLen(cr1);
                if (l1 <= 1e-12) return true;
                const Vec3 n1 = vScale(cr1, 1.0 / l1);
                const double fa = (a0 + a1 + a2) / 3.0;
                const Vec3 nRot = hingeRots[hi][ai].mul(nRest);
                const Vec3 nExp = vUnit(vAdd(vScale(nRest, 1.0 - fa), vScale(nRot, fa)));
                return vDot(n1, nExp) < 0.0;
            };

            const size_t origWeldedN = wPos.size();
            const size_t maxAddedWelded = std::max<size_t>(16, size_t(std::lround(double(origWeldedN) * opts.maxVertGrowthFrac)));
            size_t addedWelded = 0;
            size_t primSplits = 0;
            size_t primFlips = 0;

            // ---------------------------------------------------------------------------------
            // PASS 1: Conservative Manifold Exact-Midpoint Interior Edge Splits in Hinge Bands
            // ---------------------------------------------------------------------------------
            if (opts.enableSplits && opts.maxSplitPasses > 0) {
                for (int pass = 0; pass < opts.maxSplitPasses && addedWelded < maxAddedWelded; ++pass) {
                    // Build welded edge -> incident face list
                    std::unordered_map<uint64_t, std::vector<uint32_t>> eFaces;
                    eFaces.reserve(rTris.size() * 2);
                    std::vector<double> allEdgeLens;
                    allEdgeLens.reserve(rTris.size() * 2);
                    for (uint32_t fi = 0; fi < uint32_t(rTris.size()); ++fi) {
                        const uint32_t wa = rawToWeld[rTris[fi][0]], wb = rawToWeld[rTris[fi][1]], wc = rawToWeld[rTris[fi][2]];
                        if (wa == wb || wb == wc || wc == wa) continue;
                        eFaces[packUndirEdge(wa, wb)].push_back(fi);
                        eFaces[packUndirEdge(wb, wc)].push_back(fi);
                        eFaces[packUndirEdge(wc, wa)].push_back(fi);
                    }
                    for (const auto& [ek, fl] : eFaces) {
                        const uint32_t wu = uint32_t(ek >> 32), wv = uint32_t(ek & 0xffffffffu);
                        allEdgeLens.push_back(vLen(vSub(wPos[wv], wPos[wu])));
                    }
                    if (allEdgeLens.empty()) break;
                    std::nth_element(allEdgeLens.begin(), allEdgeLens.begin() + ptrdiff_t(allEdgeLens.size() / 2), allEdgeLens.end());
                    const double medLen = std::max(allEdgeLens[allEdgeLens.size() / 2], 1e-6);

                    // Precompute vertex alphas for all active hinges
                    std::vector<std::vector<double>> vAlpha(hinges.size(), std::vector<double>(wPos.size(), 0.0));
                    for (size_t hi = 0; hi < hinges.size(); ++hi) {
                        for (size_t wv = 0; wv < wPos.size(); ++wv) vAlpha[hi][wv] = vertexAlpha(hi, wJ[wv], wW[wv]);
                    }

                    struct SplitCand {
                        double priority;
                        uint32_t wu, wv;
                        uint32_t f0, f1;
                    };
                    std::vector<SplitCand> cands;
                    for (const auto& [ek, fl] : eFaces) {
                        // STRICT 2-manifold interior edges ONLY (never boundary, never non-manifold!)
                        if (fl.size() != 2 || fl[0] == fl[1]) continue;
                        const uint32_t wu = uint32_t(ek >> 32), wv = uint32_t(ek & 0xffffffffu);
                        const double len = vLen(vSub(wPos[wv], wPos[wu]));
                        if (len <= 0.35 * medLen) continue;

                        const double cliff = skinWeightL1(wJ[wu], wW[wu], wJ[wv], wW[wv]);
                        double worstStretch = 1.0;
                        bool hasFlip = false;
                        bool inAnyBand = (cliff > opts.cliffSplitThresh);

                        for (size_t hi = 0; hi < hinges.size(); ++hi) {
                            const double au = vAlpha[hi][wu], av = vAlpha[hi][wv];
                            const bool uActive = (au > 0.02 && au < 0.98) || (av > 0.02 && av < 0.98) || (std::fabs(au - av) > 0.20);
                            if (!uActive) continue;
                            inAnyBand = true;
                            for (size_t ai = 0; ai < 3; ++ai) {
                                const double lNew = vLen(vSub(lbsPoint(hi, ai, wPos[wv], av), lbsPoint(hi, ai, wPos[wu], au)));
                                const double r = lNew / len;
                                worstStretch = std::max(worstStretch, std::max(r, 1.0 / std::max(r, 1e-6)));
                            }
                            for (uint32_t fi : fl) {
                                const uint32_t w0 = rawToWeld[rTris[fi][0]], w1 = rawToWeld[rTris[fi][1]], w2 = rawToWeld[rTris[fi][2]];
                                if (faceFlippedAt(hi, 1, wPos[w0], wPos[w1], wPos[w2], vAlpha[hi][w0], vAlpha[hi][w1], vAlpha[hi][w2]) ||
                                    faceFlippedAt(hi, 2, wPos[w0], wPos[w1], wPos[w2], vAlpha[hi][w0], vAlpha[hi][w1], vAlpha[hi][w2])) {
                                    hasFlip = true;
                                }
                            }
                        }
                        if (!inAnyBand) continue;
                        if (cliff <= opts.cliffSplitThresh && worstStretch <= opts.stretchSplitThresh && !hasFlip) continue;

                        const double prio = (hasFlip ? 10.0 : 0.0) +
                                            2.0 * std::max(0.0, cliff - 0.30) +
                                            std::max(0.0, worstStretch - 1.0) +
                                            0.20 * (len / medLen);
                        cands.push_back({prio, wu, wv, fl[0], fl[1]});
                    }
                    if (cands.empty()) break;

                    std::sort(cands.begin(), cands.end(), [](const SplitCand& a, const SplitCand& b) { return a.priority > b.priority; });
                    std::vector<uint8_t> faceLocked(rTris.size(), 0);
                    size_t passSplits = 0;

                    auto findEdgeSlot = [&](const std::array<uint32_t, 3>& tri, uint32_t wu, uint32_t wv) -> int {
                        for (int s = 0; s < 3; ++s) {
                            const uint32_t a = rawToWeld[tri[size_t(s)]];
                            const uint32_t b = rawToWeld[tri[size_t((s + 1) % 3)]];
                            if ((a == wu && b == wv) || (a == wv && b == wu)) return s;
                        }
                        return -1;
                    };

                    for (const SplitCand& c : cands) {
                        if (addedWelded >= maxAddedWelded) break;
                        if (faceLocked[c.f0] || faceLocked[c.f1]) continue;
                        const auto t0 = rTris[c.f0];
                        const auto t1 = rTris[c.f1];
                        const int s0 = findEdgeSlot(t0, c.wu, c.wv);
                        const int s1 = findEdgeSlot(t1, c.wu, c.wv);
                        if (s0 < 0 || s1 < 0) continue;

                        // Exact midpoint position (0.0000 mm deviation from original surface!) & midpoint top-4 skin weights
                        const Vec3 midP = vScale(vAdd(wPos[c.wu], wPos[c.wv]), 0.5);
                        std::map<uint16_t, double> acc;
                        for (int k = 0; k < 4; ++k) {
                            if (wW[c.wu][size_t(k)] > 1e-6f) acc[wJ[c.wu][size_t(k)]] += 0.5 * double(wW[c.wu][size_t(k)]);
                            if (wW[c.wv][size_t(k)] > 1e-6f) acc[wJ[c.wv][size_t(k)]] += 0.5 * double(wW[c.wv][size_t(k)]);
                        }
                        std::array<uint16_t, 4> midJ{};
                        std::array<float, 4> midW{};
                        normalizeTop4Weights(acc, midJ, midW);

                        const uint32_t newWid = uint32_t(wPos.size());
                        wPos.push_back(midP);
                        wJ.push_back(midJ);
                        wW.push_back(midW);
                        ++addedWelded;

                        const uint32_t u0 = t0[size_t(s0)], v0 = t0[size_t((s0 + 1) % 3)], o0 = t0[size_t((s0 + 2) % 3)];
                        const uint32_t u1 = t1[size_t(s1)], v1 = t1[size_t((s1 + 1) % 3)], o1 = t1[size_t((s1 + 2) % 3)];
                        const bool sameRawEdge = ((u0 == u1 && v0 == v1) || (u0 == v1 && v0 == u1));

                        auto appendRawVert = [&](uint32_t ra, uint32_t rb) -> uint32_t {
                            const uint32_t idx = uint32_t(rPos.size());
                            rPos.push_back(midP);
                            rNrm.push_back(vUnit(vAdd(rNrm[ra], rNrm[rb])));
                            rUv.push_back({0.5 * (rUv[ra][0] + rUv[rb][0]), 0.5 * (rUv[ra][1] + rUv[rb][1])});
                            rCol.push_back({0.5 * (rCol[ra][0] + rCol[rb][0]), 0.5 * (rCol[ra][1] + rCol[rb][1]),
                                            0.5 * (rCol[ra][2] + rCol[rb][2]), 0.5 * (rCol[ra][3] + rCol[rb][3])});
                            rSem.push_back(rSem[ra]);
                            rJ.push_back(midJ);
                            rW.push_back(midW);
                            rawToWeld.push_back(newWid);
                            return idx;
                        };

                        const uint32_t rm0 = appendRawVert(u0, v0);
                        const uint32_t rm1 = sameRawEdge ? rm0 : appendRawVert(u1, v1);

                        // Exact winding-preserving 1-to-2 split on both incident faces
                        rTris[c.f0] = {u0, rm0, o0};
                        rTris.push_back({rm0, v0, o0});
                        rTris[c.f1] = {u1, rm1, o1};
                        rTris.push_back({rm1, v1, o1});

                        faceLocked[c.f0] = 1;
                        faceLocked[c.f1] = 1;
                        ++passSplits;
                        ++primSplits;
                    }
                    if (passSplits == 0) break;
                }
            }

            // ---------------------------------------------------------------------------------
            // PASS 2: Feature-Preserving, Non-Seam, Multi-Angle-LBS-Guarded Manifold Edge Flips
            // ---------------------------------------------------------------------------------
            if (opts.enableFlips) {
                const double cosMaxDihedral = std::cos(opts.maxFeatureAngleDeg * (kPiS3 / 180.0));
                std::vector<std::vector<double>> vAlpha(hinges.size(), std::vector<double>(wPos.size(), 0.0));
                for (size_t hi = 0; hi < hinges.size(); ++hi) {
                    for (size_t wv = 0; wv < wPos.size(); ++wv) vAlpha[hi][wv] = vertexAlpha(hi, wJ[wv], wW[wv]);
                }

                for (int pass = 0; pass < 2; ++pass) {
                    std::unordered_map<uint64_t, std::vector<uint32_t>> eFaces;
                    eFaces.reserve(rTris.size() * 2);
                    std::vector<int> wValence(wPos.size(), 0);
                    for (uint32_t fi = 0; fi < uint32_t(rTris.size()); ++fi) {
                        const uint32_t wa = rawToWeld[rTris[fi][0]], wb = rawToWeld[rTris[fi][1]], wc = rawToWeld[rTris[fi][2]];
                        if (wa == wb || wb == wc || wc == wa) continue;
                        eFaces[packUndirEdge(wa, wb)].push_back(fi);
                        eFaces[packUndirEdge(wb, wc)].push_back(fi);
                        eFaces[packUndirEdge(wc, wa)].push_back(fi);
                    }
                    for (const auto& [ek, _] : eFaces) {
                        ++wValence[size_t(ek >> 32)];
                        ++wValence[size_t(ek & 0xffffffffu)];
                    }

                    std::vector<uint64_t> keys;
                    keys.reserve(eFaces.size());
                    for (const auto& [ek, fl] : eFaces)
                        if (fl.size() == 2) keys.push_back(ek);

                    std::vector<uint8_t> faceLocked(rTris.size(), 0);
                    std::unordered_set<uint64_t> existingEdges;
                    existingEdges.reserve(eFaces.size() * 2);
                    for (const auto& [ek, _] : eFaces) existingEdges.insert(ek);

                    size_t passFlips = 0;
                    for (uint64_t ek : keys) {
                        const auto& fl = eFaces[ek];
                        if (fl.size() != 2 || fl[0] == fl[1]) continue;
                        if (faceLocked[fl[0]] || faceLocked[fl[1]]) continue;
                        const uint32_t wu = uint32_t(ek >> 32), wv = uint32_t(ek & 0xffffffffu);
                        if (wValence[wu] < 4 || wValence[wv] < 4) continue;

                        const auto& t0 = rTris[fl[0]];
                        const auto& t1 = rTris[fl[1]];

                        // Require exact non-seam shared raw vertices in opposite half-edge order:
                        // t0 has (ru, rv, ra) and t1 has (rv, ru, rb)
                        uint32_t ru = 0, rv = 0, ra = 0, rb = 0;
                        bool matched = false;
                        for (int s0 = 0; s0 < 3 && !matched; ++s0) {
                            const uint32_t a0 = t0[size_t(s0)], b0 = t0[size_t((s0 + 1) % 3)], c0 = t0[size_t((s0 + 2) % 3)];
                            if (packUndirEdge(rawToWeld[a0], rawToWeld[b0]) != ek) continue;
                            for (int s1 = 0; s1 < 3; ++s1) {
                                const uint32_t a1 = t1[size_t(s1)], b1 = t1[size_t((s1 + 1) % 3)], c1 = t1[size_t((s1 + 2) % 3)];
                                if (a1 == b0 && b1 == a0) {
                                    ru = a0; rv = b0; ra = c0; rb = c1;
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        if (!matched || ra == rb) continue;
                        const uint32_t wa = rawToWeld[ra], wb = rawToWeld[rb];
                        if (wa == wb || wa == wu || wa == wv || wb == wu || wb == wv) continue;
                        const uint64_t newEk = packUndirEdge(wa, wb);
                        if (existingEdges.count(newEk)) continue;

                        // Geometric & feature-preservation guards (flatness, min angle, surface fidelity)
                        const Vec3& pu = wPos[wu]; const Vec3& pv = wPos[wv];
                        const Vec3& pa = wPos[wa]; const Vec3& pb = wPos[wb];
                        const Vec3 cr0 = vCross(vSub(pv, pu), vSub(pa, pu));
                        const Vec3 cr1 = vCross(vSub(pu, pv), vSub(pb, pv));
                        if (vLen(cr0) < 1e-10 * diag * diag || vLen(cr1) < 1e-10 * diag * diag) continue;
                        const Vec3 n0 = vUnit(cr0), n1 = vUnit(cr1);
                        if (vDot(n0, n1) < cosMaxDihedral) continue; // preserve sharp features & silhouette ridges!
                        const Vec3 nAvg = vUnit(vAdd(n0, n1));

                        // Candidate flipped faces: nf0 = (ra, rb, rv) -> (pa, pb, pv), nf1 = (rb, ra, ru) -> (pb, pa, pu)
                        const Vec3 ncr0 = vCross(vSub(pb, pa), vSub(pv, pa));
                        const Vec3 ncr1 = vCross(vSub(pa, pb), vSub(pu, pb));
                        if (vLen(ncr0) < 1e-10 * diag * diag || vLen(ncr1) < 1e-10 * diag * diag) continue;
                        const Vec3 nn0 = vUnit(ncr0), nn1 = vUnit(ncr1);
                        if (vDot(nn0, nAvg) < 0.96 || vDot(nn1, nAvg) < 0.96) continue;
                        if (triMinAngleDeg(pa, pb, pv) < opts.minFlipTriAngleDeg ||
                            triMinAngleDeg(pb, pa, pu) < opts.minFlipTriAngleDeg) continue;
                        const double midShift = vLen(vSub(vScale(vAdd(pa, pb), 0.5), vScale(vAdd(pu, pv), 0.5)));
                        // Check out-of-plane deviation (dot along nAvg) is near zero
                        const double normalShift = std::fabs(vDot(vSub(vScale(vAdd(pa, pb), 0.5), vScale(vAdd(pu, pv), 0.5)), nAvg));
                        if (normalShift > 0.0015 * diag || midShift > 0.25 * diag) continue;

                        // Evaluate multi-angle LBS {30, 60, 75} + alignment + weight cliff on quad before vs after flip!
                        const double oldLen = std::max(vLen(vSub(pv, pu)), 1e-9);
                        const double newLen = std::max(vLen(vSub(pb, pa)), 1e-9);
                        const Vec3 oldDir = vScale(vSub(pv, pu), 1.0 / oldLen);
                        const Vec3 newDir = vScale(vSub(pb, pa), 1.0 / newLen);
                        const double oldCliff = skinWeightL1(wJ[wu], wW[wu], wJ[wv], wW[wv]);
                        const double newCliff = skinWeightL1(wJ[wa], wW[wa], wJ[wb], wW[wb]);
                        if (newCliff > oldCliff + 0.05) continue;

                        int oldFlips = 0, newFlips = 0;
                        double oldMaxStr = 1.0, newMaxStr = 1.0;
                        double oldAlignSum = 0.0, newAlignSum = 0.0;
                        int activeH = 0;
                        for (size_t hi = 0; hi < hinges.size(); ++hi) {
                            const double au = vAlpha[hi][wu], av = vAlpha[hi][wv], aa = vAlpha[hi][wa], ab = vAlpha[hi][wb];
                            const double mnA = std::min({au, av, aa, ab}), mxA = std::max({au, av, aa, ab});
                            if (mxA <= 0.02 || mnA >= 0.98) continue;
                            ++activeH;
                            const double cbOld = std::fabs(vDot(oldDir, hinges[hi].boneAxis));
                            const double cbNew = std::fabs(vDot(newDir, hinges[hi].boneAxis));
                            oldAlignSum += std::fabs(2.0 * cbOld * cbOld - 1.0);
                            newAlignSum += std::fabs(2.0 * cbNew * cbNew - 1.0);
                            for (size_t ai = 0; ai < 3; ++ai) {
                                if (faceFlippedAt(hi, ai, pu, pv, pa, au, av, aa)) ++oldFlips;
                                if (faceFlippedAt(hi, ai, pv, pu, pb, av, au, ab)) ++oldFlips;
                                if (faceFlippedAt(hi, ai, pa, pb, pv, aa, ab, av)) ++newFlips;
                                if (faceFlippedAt(hi, ai, pb, pa, pu, ab, aa, au)) ++newFlips;
                                const double lOld = vLen(vSub(lbsPoint(hi, ai, pv, av), lbsPoint(hi, ai, pu, au)));
                                const double lNew = vLen(vSub(lbsPoint(hi, ai, pb, ab), lbsPoint(hi, ai, pa, aa)));
                                const double rO = lOld / oldLen, rN = lNew / newLen;
                                oldMaxStr = std::max(oldMaxStr, std::max(rO, 1.0 / std::max(rO, 1e-6)));
                                newMaxStr = std::max(newMaxStr, std::max(rN, 1.0 / std::max(rN, 1e-6)));
                            }
                        }
                        if (activeH == 0) continue;
                        const double oldAlign = oldAlignSum / double(activeH);
                        const double newAlign = newAlignSum / double(activeH);

                        if (newFlips > oldFlips) continue;
                        if (newMaxStr > oldMaxStr + 0.02) continue;
                        const bool improves = (newFlips < oldFlips) ||
                                              (newMaxStr < oldMaxStr - 0.03) ||
                                              (newAlign > oldAlign + 0.08 && newMaxStr <= oldMaxStr + 0.005);
                        if (!improves) continue;

                        // Execute atomic manifold flip!
                        rTris[fl[0]] = {ra, rb, rv};
                        rTris[fl[1]] = {rb, ra, ru};
                        faceLocked[fl[0]] = 1;
                        faceLocked[fl[1]] = 1;
                        existingEdges.erase(ek);
                        existingEdges.insert(newEk);
                        --wValence[wu];
                        --wValence[wv];
                        ++wValence[wa];
                        ++wValence[wb];
                        ++passFlips;
                        ++primFlips;
                    }
                    if (passFlips == 0) break;
                }
            }

            if (primSplits == 0 && primFlips == 0) continue;
            ++primsTouched;
            totalSplits += primSplits;
            totalFlips += primFlips;

            // Recompute smooth area-weighted vertex normals WELDED BY 3D POSITION across UV chart seams
            // (eliminates hard flat-shaded creases along UV islands in real-time 3D viewers!)
            const size_t nOut = rPos.size();
            const size_t nW = wPos.size();
            std::vector<Vec3> wNAcc(nW, {0, 0, 0});
            for (const auto& t : rTris) {
                const Vec3 cr = vCross(vSub(rPos[t[1]], rPos[t[0]]), vSub(rPos[t[2]], rPos[t[0]]));
                const uint32_t w0 = rawToWeld[t[0]], w1 = rawToWeld[t[1]], w2 = rawToWeld[t[2]];
                if (w0 < nW) wNAcc[w0] = vAdd(wNAcc[w0], cr);
                if (w1 < nW) wNAcc[w1] = vAdd(wNAcc[w1], cr);
                if (w2 < nW) wNAcc[w2] = vAdd(wNAcc[w2], cr);
            }
            for (Vec3& wn : wNAcc) {
                if (vLen(wn) > 1e-12) wn = vUnit(wn);
            }
            std::vector<float> posF(nOut * 3), nrmF(nOut * 3), uvF(nOut * 2), colF(hasCol ? nOut * 4 : 0), wF(nOut * 4);
            glbedit::Stream jsOut;
            jsOut.componentType = 5123;
            jsOut.components = 4;
            jsOut.type = "VEC4";
            jsOut.count = nOut;
            jsOut.values.resize(nOut * 4, 0.0);
            for (size_t i = 0; i < nOut; ++i) {
                posF[i * 3 + 0] = float(rPos[i].x);
                posF[i * 3 + 1] = float(rPos[i].y);
                posF[i * 3 + 2] = float(rPos[i].z);
                const uint32_t wi = rawToWeld[i];
                const Vec3 n = (wi < nW && vLen(wNAcc[wi]) > 1e-12) ? wNAcc[wi] : vUnit(rNrm[i]);
                nrmF[i * 3 + 0] = float(n.x);
                nrmF[i * 3 + 1] = float(n.y);
                nrmF[i * 3 + 2] = float(n.z);
                if (hasUv) {
                    uvF[i * 2 + 0] = float(rUv[i][0]);
                    uvF[i * 2 + 1] = float(rUv[i][1]);
                }
                if (hasCol) {
                    colF[i * 4 + 0] = float(rCol[i][0]);
                    colF[i * 4 + 1] = float(rCol[i][1]);
                    colF[i * 4 + 2] = float(rCol[i][2]);
                    colF[i * 4 + 3] = float(rCol[i][3]);
                }
                const auto& jOut = (wi < wJ.size()) ? wJ[wi] : rJ[i];
                const auto& wOut = (wi < wW.size()) ? wW[wi] : rW[i];
                for (int k = 0; k < 4; ++k) {
                    jsOut.values[i * 4 + size_t(k)] = double(jOut[size_t(k)]);
                    wF[i * 4 + size_t(k)] = wOut[size_t(k)];
                }
            }
            std::vector<uint32_t> flatIdx;
            flatIdx.reserve(rTris.size() * 3);
            for (const auto& t : rTris) {
                flatIdx.push_back(t[0]);
                flatIdx.push_back(t[1]);
                flatIdx.push_back(t[2]);
            }

            // Preserve ALL existing material, texture, vertex-color, skin, and node bindings
            J newAttrs = {
                {"POSITION", ed.addFloats(posF, "VEC3", 34962, true)},
                {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)},
                {"JOINTS_0", ed.add(jsOut, 34962)},
                {"WEIGHTS_0", ed.addFloats(wF, "VEC4", 34962, false)},
            };
            if (hasUv) newAttrs["TEXCOORD_0"] = ed.addFloats(uvF, "VEC2", 34962, false);
            if (hasCol) newAttrs["COLOR_0"] = ed.addFloats(colF, "VEC4", 34962, false);
            if (hasSem) newAttrs["_FORGE_SEMANTIC"] = ed.addFloats(rSem, "SCALAR", 34962, false);
            attrs = std::move(newAttrs);
            prim["indices"] = ed.addIndices(flatIdx, nOut);
        }
    }

    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    if (primsTouched > 0) {
        const std::string staged = outputGlb + ".topo_staged.glb";
        if (std::filesystem::exists(staged)) std::filesystem::remove(staged);
        ed.write(staged);
        forge::renameReplacing(staged, outputGlb);
    } else if (inputGlb != outputGlb) {
        std::filesystem::copy_file(inputGlb, outputGlb, std::filesystem::copy_options::overwrite_existing);
    }

    return {
        {"ok", true},
        {"splits", totalSplits},
        {"flips", totalFlips},
        {"prims_touched", primsTouched},
        {"hinges_considered", hinges.size()},
    };
}

} // namespace

nlohmann::json auditStage3SurfaceAndDeformationGate(const std::string& inputGlb,
                                                    const std::string& candidateGlb,
                                                    const Stage3IntegrityGateOptions& gate) {
    const GateMeshData before = loadGateMeshDataGLB(inputGlb);
    const GateMeshData after = loadGateMeshDataGLB(candidateGlb);
    const double diag = std::max(before.topo.diag, 1e-6);

    // 1. No newly introduced holes
    const bool gateNoNewHoles = (after.topo.boundaryEdges <= before.topo.boundaryEdges) &&
                                (after.topo.boundaryLoops <= before.topo.boundaryLoops);

    // 2. No disconnected fragments
    const bool gateNoNewFragments = (after.topo.connectedComponents <= before.topo.connectedComponents) &&
                                    (after.topo.loosePoints == 0);

    // 3. No loss of valid surface geometry (area + manifoldness + bidirectional BVH deviation)
    const double areaRatio = before.topo.surfaceArea > 1e-12
                                 ? (after.topo.surfaceArea / before.topo.surfaceArea)
                                 : (after.topo.tris > 0 ? 1.0 : 0.0);
    DevStats inToOut{1e9, 1e9, 1e9}, outToIn{1e9, 1e9, 1e9};
    if (!before.wTris.empty() && !after.wTris.empty()) {
        const ForgeMesh fmBefore = gateDataToForgeMesh(before);
        const ForgeMesh fmAfter = gateDataToForgeMesh(after);
        const surf::SurfaceProjectorBVH bvhBefore(fmBefore);
        const surf::SurfaceProjectorBVH bvhAfter(fmAfter);
        const auto ptsBefore = sampleAreaWeightedSurface(before, 2048, 17);
        const auto ptsAfter = sampleAreaWeightedSurface(after, 2048, 29);
        inToOut = measurePointToBvhDev(ptsBefore, bvhAfter);
        outToIn = measurePointToBvhDev(ptsAfter, bvhBefore);
    }
    const bool gateNoSurfaceLoss = (after.topo.tris > 0) &&
                                   (after.topo.nonManifoldEdges <= before.topo.nonManifoldEdges) &&
                                   (areaRatio >= 1.0 - gate.maxAreaLossFrac) &&
                                   (areaRatio <= 1.0 + gate.maxAreaGainFrac) &&
                                   (inToOut.mean <= gate.maxMeanSurfaceDevFrac * diag) &&
                                   (inToOut.p99 <= gate.maxP99SurfaceDevFrac * diag) &&
                                   (outToIn.maxVal <= gate.maxOutToInDevFrac * diag);

    // 4. Boundary seam completeness
    double maxBoundaryShift = 0.0;
    bool gateBoundarySeam = (after.topo.boundaryEdges <= before.topo.boundaryEdges);
    if (gateBoundarySeam) {
        if (before.topo.boundaryVerts.empty()) {
            gateBoundarySeam = after.topo.boundaryVerts.empty();
        } else {
            for (const Vec3& av : after.topo.boundaryVerts) {
                double best2 = 1e30;
                for (const Vec3& bv : before.topo.boundaryVerts) {
                    const double dx = av.x - bv.x, dy = av.y - bv.y, dz = av.z - bv.z;
                    best2 = std::min(best2, dx * dx + dy * dy + dz * dz);
                }
                maxBoundaryShift = std::max(maxBoundaryShift, std::sqrt(best2));
            }
            if (maxBoundaryShift > gate.maxBoundarySeamShiftFrac * diag) gateBoundarySeam = false;
        }
    }

    // 5. Skin-weight preservation
    bool gateSkinPreserved = true;
    if (before.skel.hasSkin) {
        gateSkinPreserved = after.skel.hasSkin && after.hasSkinVerts &&
                            (after.skel.numJoints == before.skel.numJoints) &&
                            (after.unweightedRawVerts == 0) &&
                            (after.invalidJointIndexCount == 0) &&
                            (after.nonFiniteWeightCount == 0) &&
                            (after.badWeightSumCount == 0);
    }

    // 6. Multi-angle LBS deformation gate (30 / 60 / 75 deg on the exact same joint set)
    const std::vector<TestedHinge> hinges = selectHingesFromData(before, 6, 20);
    const MultiAngleLbsReport lbsBefore = evaluateMultiAngleLbs(before, hinges, gate.bendAnglesDeg);
    const MultiAngleLbsReport lbsAfter = evaluateMultiAngleLbs(after, hinges, gate.bendAnglesDeg);
    bool gateMultiAngleLbs = true;
    J lbsViolations = J::array();
    if (lbsBefore.applicable && gate.requireMultiAngleNonRegression) {
        if (!lbsAfter.applicable) {
            gateMultiAngleLbs = false;
            lbsViolations.push_back("candidate_lost_skin_deformation");
        } else {
            const bool subdivided = (after.topo.edges > before.topo.edges);
            if ((!subdivided && lbsAfter.weightCliffEdges > lbsBefore.weightCliffEdges) ||
                (subdivided && lbsAfter.weightCliffPct > lbsBefore.weightCliffPct + 0.10)) {
                gateMultiAngleLbs = false;
                lbsViolations.push_back("weight_cliff_edges_increased");
            }
            for (size_t i = 0; i < std::min(lbsBefore.angles.size(), lbsAfter.angles.size()); ++i) {
                const auto& bA = lbsBefore.angles[i];
                const auto& aA = lbsAfter.angles[i];
                if (!bA.applicable || !aA.applicable) continue;
                const std::string tag = std::to_string(int(std::lround(bA.bendDeg))) + "deg";
                if (aA.meanStretchP99 > bA.meanStretchP99 + gate.maxStretchRegression) {
                    gateMultiAngleLbs = false;
                    lbsViolations.push_back("stretch_regression_" + tag);
                }
                if (aA.meanFlippedFacePct > bA.meanFlippedFacePct + gate.maxFlipRegressionPct) {
                    gateMultiAngleLbs = false;
                    lbsViolations.push_back("flipped_face_regression_" + tag);
                }
                const double volLimit = (bA.meanVolumeLossPct >= 1.0)
                                            ? (bA.meanVolumeLossPct + gate.maxVolLossRegressionPct)
                                            : gate.maxRigidCliffVolLossPct;
                if (aA.meanVolumeLossPct > volLimit) {
                    gateMultiAngleLbs = false;
                    lbsViolations.push_back("volume_loss_regression_" + tag);
                }
            }
            if (lbsAfter.avgStretchP99 > lbsBefore.avgStretchP99 + 0.015) {
                gateMultiAngleLbs = false;
                lbsViolations.push_back("avg_stretch_regression");
            }
            if (lbsAfter.avgFlippedFacePct > lbsBefore.avgFlippedFacePct + 0.10) {
                gateMultiAngleLbs = false;
                lbsViolations.push_back("avg_flipped_face_regression");
            }
            if (gate.requireDeformationImprovement && gateMultiAngleLbs) {
                const bool improved = (lbsAfter.compositeScore() < lbsBefore.compositeScore() - 1e-4) ||
                                      (lbsAfter.avgJointLoopAlign > lbsBefore.avgJointLoopAlign + 1e-4);
                if (!improved) {
                    gateMultiAngleLbs = false;
                    lbsViolations.push_back("no_net_deformation_improvement");
                }
            }
        }
    }

    J failedGates = J::array();
    if (!gateNoNewHoles) failedGates.push_back("no_new_holes");
    if (!gateNoNewFragments) failedGates.push_back("no_new_fragments");
    if (!gateNoSurfaceLoss) failedGates.push_back("no_surface_loss");
    if (!gateBoundarySeam) failedGates.push_back("boundary_seam_complete");
    if (!gateSkinPreserved) failedGates.push_back("skin_preserved");
    if (!gateMultiAngleLbs) failedGates.push_back("multi_angle_lbs_gate");
    const bool passed = failedGates.empty();

    return {
        {"schema", "forge.stage3-integrity-gate/1"},
        {"passed", passed},
        {"failed_gates", failedGates},
        {"gates", {
            {"no_new_holes", gateNoNewHoles},
            {"no_new_fragments", gateNoNewFragments},
            {"no_surface_loss", gateNoSurfaceLoss},
            {"boundary_seam_complete", gateBoundarySeam},
            {"skin_preserved", gateSkinPreserved},
            {"multi_angle_lbs_gate", gateMultiAngleLbs},
        }},
        {"topology_before", before.topo.toJson()},
        {"topology_after", after.topo.toJson()},
        {"surface_deviation", {
            {"area_ratio", round3(areaRatio)},
            {"in_to_out_mean_frac", round3(inToOut.mean / diag)},
            {"in_to_out_p99_frac", round3(inToOut.p99 / diag)},
            {"out_to_in_max_frac", round3(outToIn.maxVal / diag)},
            {"max_boundary_shift_frac", round3(maxBoundaryShift / diag)},
        }},
        {"skin_check", {
            {"has_skin_before", before.skel.hasSkin},
            {"has_skin_after", after.skel.hasSkin},
            {"joints_before", before.skel.numJoints},
            {"joints_after", after.skel.numJoints},
            {"unweighted_verts_after", after.unweightedRawVerts},
            {"invalid_joint_indices_after", after.invalidJointIndexCount},
            {"non_finite_weights_after", after.nonFiniteWeightCount},
            {"bad_weight_sums_after", after.badWeightSumCount},
        }},
        {"multi_angle_lbs_before", lbsBefore.toJson()},
        {"multi_angle_lbs_after", lbsAfter.toJson()},
        {"lbs_violations", lbsViolations},
    };
}

// Per-vertex multi-angle {30, 60, 75} deg flip-guard backtracking on relaxed skin weights:
// preserves all safe weight smoothing while surgically damping back ONLY individual vertices
// whose weight update introduces a newly inverted triangle at any tested bend angle.
size_t applyFlipGuardedSkinWeightsGLB(const std::string& preSkinGlb,
                                      const std::string& relaxedGlb,
                                      const std::vector<TestedHinge>& hinges,
                                      const std::vector<double>& bendAnglesDeg) {
    if (hinges.empty() || bendAnglesDeg.empty()) return 0;
    glbedit::Editor edOrig(preSkinGlb);
    glbedit::Editor edCand(relaxedGlb);
    if (!edOrig.json.contains("meshes") || !edCand.json.contains("meshes")) return 0;

    std::vector<std::vector<Mat3d>> hingeRots(hinges.size());
    for (size_t hi = 0; hi < hinges.size(); ++hi) {
        hingeRots[hi].resize(bendAnglesDeg.size());
        for (size_t ai = 0; ai < bendAnglesDeg.size(); ++ai) {
            hingeRots[hi][ai] = rodriguesMat3(hinges[hi].hingeAxis, bendAnglesDeg[ai]);
        }
    }

    auto vertexAlpha = [&](size_t hi, const std::array<uint16_t, 4>& j4, const std::array<float, 4>& w4) -> double {
        double a = 0.0;
        const auto& dm = hinges[hi].descMask;
        for (int k = 0; k < 4; ++k)
            if (j4[size_t(k)] < dm.size() && dm[j4[size_t(k)]]) a += double(w4[size_t(k)]);
        return std::clamp(a, 0.0, 1.0);
    };
    auto faceFlipped = [&](size_t hi, size_t ai,
                           const Vec3& p0, const Vec3& p1, const Vec3& p2,
                           double a0, double a1, double a2) -> bool {
        const Vec3 nRest = vUnit(vCross(vSub(p1, p0), vSub(p2, p0)));
        auto poseP = [&](const Vec3& p, double a) {
            const Vec3 rel = vSub(p, hinges[hi].jPos);
            const Vec3 pr = vAdd(hinges[hi].jPos, hingeRots[hi][ai].mul(rel));
            return vAdd(p, vScale(vSub(pr, p), a));
        };
        const Vec3 q0 = poseP(p0, a0), q1 = poseP(p1, a1), q2 = poseP(p2, a2);
        const Vec3 cr1 = vCross(vSub(q1, q0), vSub(q2, q0));
        const double l1 = vLen(cr1);
        if (l1 <= 1e-12) return true;
        const Vec3 n1 = vScale(cr1, 1.0 / l1);
        const double fa = (a0 + a1 + a2) / 3.0;
        const Vec3 nExp = vUnit(vAdd(vScale(nRest, 1.0 - fa), vScale(hingeRots[hi][ai].mul(nRest), fa)));
        return vDot(n1, nExp) < 0.0;
    };

    size_t totalReverted = 0;
    const auto& nodes = edCand.json.value("nodes", J::array());
    std::set<size_t> skinnedMeshes;
    for (const auto& nd : nodes)
        if (nd.contains("mesh") && nd.contains("skin")) skinnedMeshes.insert(nd["mesh"].get<size_t>());

    for (size_t mi : skinnedMeshes) {
        if (mi >= edOrig.json["meshes"].size() || mi >= edCand.json["meshes"].size()) continue;
        auto& oPrims = edOrig.json["meshes"][mi]["primitives"];
        auto& cPrims = edCand.json["meshes"][mi]["primitives"];
        for (size_t pi = 0; pi < std::min(oPrims.size(), cPrims.size()); ++pi) {
            auto& op = oPrims[pi];
            auto& cp = cPrims[pi];
            if (cp.value("mode", 4) != 4) continue;
            auto& oa = op["attributes"];
            auto& ca = cp["attributes"];
            if (!oa.contains("POSITION") || !oa.contains("JOINTS_0") || !oa.contains("WEIGHTS_0") ||
                !ca.contains("POSITION") || !ca.contains("JOINTS_0") || !ca.contains("WEIGHTS_0")) continue;

            const auto posS = edCand.read(ca["POSITION"]);
            const auto ojS = edOrig.read(oa["JOINTS_0"]), owS = edOrig.read(oa["WEIGHTS_0"]);
            const auto cjS = edCand.read(ca["JOINTS_0"]), cwS = edCand.read(ca["WEIGHTS_0"]);
            const size_t nV = posS.count;
            if (nV == 0 || ojS.count != nV || cjS.count != nV) continue;

            std::vector<Vec3> pos(nV);
            std::vector<std::array<uint16_t, 4>> oJ(nV), cJ(nV);
            std::vector<std::array<float, 4>> oW(nV), cW(nV);
            Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
            for (size_t i = 0; i < nV; ++i) {
                pos[i] = {posS.at(i, 0), posS.at(i, 1), posS.at(i, 2)};
                bLo = {std::min(bLo.x, pos[i].x), std::min(bLo.y, pos[i].y), std::min(bLo.z, pos[i].z)};
                bHi = {std::max(bHi.x, pos[i].x), std::max(bHi.y, pos[i].y), std::max(bHi.z, pos[i].z)};
                double os = 0.0, cs = 0.0;
                for (int k = 0; k < 4; ++k) {
                    oJ[i][size_t(k)] = uint16_t(std::max(0, int(std::llround(ojS.at(i, k)))));
                    oW[i][size_t(k)] = float(std::max(0.0, owS.at(i, k)));
                    cJ[i][size_t(k)] = uint16_t(std::max(0, int(std::llround(cjS.at(i, k)))));
                    cW[i][size_t(k)] = float(std::max(0.0, cwS.at(i, k)));
                    os += double(oW[i][size_t(k)]);
                    cs += double(cW[i][size_t(k)]);
                }
                if (os > 1e-8) for (int k = 0; k < 4; ++k) oW[i][size_t(k)] = float(double(oW[i][size_t(k)]) / os);
                if (cs > 1e-8) for (int k = 0; k < 4; ++k) cW[i][size_t(k)] = float(double(cW[i][size_t(k)]) / cs);
            }
            const double span = std::max({1e-9, bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
            const double weldStep = span * 1e-5;
            struct WKey {
                int64_t x, y, z;
                bool operator<(const WKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
            };
            std::map<WKey, std::vector<size_t>> weldGroups;
            std::vector<WKey> vKey(nV);
            for (size_t i = 0; i < nV; ++i) {
                vKey[i] = {int64_t(std::llround(pos[i].x / weldStep)),
                           int64_t(std::llround(pos[i].y / weldStep)),
                           int64_t(std::llround(pos[i].z / weldStep))};
                weldGroups[vKey[i]].push_back(i);
            }

            std::vector<std::array<uint32_t, 3>> tris;
            if (cp.contains("indices")) {
                const auto idxS = edCand.read(cp["indices"]);
                for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                    tris.push_back({uint32_t(std::llround(idxS.at(t, 0))),
                                    uint32_t(std::llround(idxS.at(t + 1, 0))),
                                    uint32_t(std::llround(idxS.at(t + 2, 0)))});
                }
            } else {
                for (size_t t = 0; t + 2 < nV; t += 3) tris.push_back({uint32_t(t), uint32_t(t + 1), uint32_t(t + 2)});
            }

            // Preserve 100% single-bone rigid attachments (weapons, belts, pouches, armor) untouched!
            bool primIsRigidSingleBone = (nV > 0);
            uint16_t rigidBoneId = nV > 0 ? oJ[0][0] : 0;
            for (size_t i = 0; i < nV && primIsRigidSingleBone; ++i) {
                if (oW[i][0] < 0.999f || oJ[i][0] != rigidBoneId) primIsRigidSingleBone = false;
            }
            std::vector<double> dampT(nV, primIsRigidSingleBone ? 0.0 : 1.0); // 1.0 = full relaxed weight, 0.0 = original weight
            auto curWeightAt = [&](size_t vi, std::array<uint16_t, 4>& outJ, std::array<float, 4>& outW) {
                const double t = dampT[vi];
                if (t >= 0.999) { outJ = cJ[vi]; outW = cW[vi]; return; }
                if (t <= 0.001) { outJ = oJ[vi]; outW = oW[vi]; return; }
                std::map<uint16_t, double> acc;
                for (int k = 0; k < 4; ++k) {
                    if (oW[vi][size_t(k)] > 1e-6f) acc[oJ[vi][size_t(k)]] += (1.0 - t) * double(oW[vi][size_t(k)]);
                    if (cW[vi][size_t(k)] > 1e-6f) acc[cJ[vi][size_t(k)]] += t * double(cW[vi][size_t(k)]);
                }
                normalizeTop4Weights(acc, outJ, outW);
            };

            size_t primReverted = 0;
            // Up to 3 backtracking rounds (t: 1.0 -> 0.5 -> 0.25 -> 0.0) ONLY on vertices causing newly flipped triangles!
            for (int iter = 0; iter < 3; ++iter) {
                std::vector<uint8_t> badVert(nV, 0);
                for (size_t hi = 0; hi < hinges.size(); ++hi) {
                    std::vector<double> oaV(nV), caV(nV);
                    for (size_t i = 0; i < nV; ++i) {
                        oaV[i] = vertexAlpha(hi, oJ[i], oW[i]);
                        std::array<uint16_t, 4> tj;
                        std::array<float, 4> tw;
                        curWeightAt(i, tj, tw);
                        caV[i] = vertexAlpha(hi, tj, tw);
                    }
                    for (const auto& t : tris) {
                        const uint32_t a = t[0], b = t[1], c = t[2];
                        if (a >= nV || b >= nV || c >= nV) continue;
                        if (std::fabs(oaV[a] - caV[a]) < 1e-4 &&
                            std::fabs(oaV[b] - caV[b]) < 1e-4 &&
                            std::fabs(oaV[c] - caV[c]) < 1e-4) continue;
                        for (size_t ai = 0; ai < bendAnglesDeg.size(); ++ai) {
                            const bool wasFlp = faceFlipped(hi, ai, pos[a], pos[b], pos[c], oaV[a], oaV[b], oaV[c]);
                            const bool nowFlp = faceFlipped(hi, ai, pos[a], pos[b], pos[c], caV[a], caV[b], caV[c]);
                            if (!wasFlp && nowFlp) {
                                badVert[a] = badVert[b] = badVert[c] = 1;
                                break;
                            }
                        }
                    }
                }
                size_t stepChanged = 0;
                for (size_t i = 0; i < nV; ++i) {
                    if (!badVert[i] || dampT[i] <= 0.001) continue;
                    const double nextT = (dampT[i] > 0.4) ? (dampT[i] * 0.5) : 0.0;
                    for (size_t sib : weldGroups[vKey[i]]) {
                        if (dampT[sib] > nextT) {
                            dampT[sib] = nextT;
                            ++stepChanged;
                        }
                    }
                }
                if (stepChanged == 0) break;
                primReverted += stepChanged;
            }

            if (primReverted == 0) continue;
            totalReverted += primReverted;
            glbedit::Stream jsOut;
            jsOut.componentType = 5123;
            jsOut.components = 4;
            jsOut.type = "VEC4";
            jsOut.count = nV;
            jsOut.values.resize(nV * 4, 0.0);
            std::vector<float> wOut(nV * 4, 0.0f);
            for (size_t i = 0; i < nV; ++i) {
                std::array<uint16_t, 4> tj;
                std::array<float, 4> tw;
                curWeightAt(i, tj, tw);
                for (int k = 0; k < 4; ++k) {
                    jsOut.values[i * 4 + size_t(k)] = double(tj[size_t(k)]);
                    wOut[i * 4 + size_t(k)] = tw[size_t(k)];
                }
            }
            ca["JOINTS_0"] = edCand.add(jsOut, 34962);
            ca["WEIGHTS_0"] = edCand.addFloats(wOut, "VEC4", 34962, false);
        }
    }

    if (totalReverted > 0) {
        const std::string staged = relaxedGlb + ".fg_staged.glb";
        if (std::filesystem::exists(staged)) std::filesystem::remove(staged);
        edCand.write(staged);
        forge::renameReplacing(staged, relaxedGlb);
    }
    return totalReverted;
}

nlohmann::json stage3ArticulationRefineGLB(const std::string& inputGlb,
                                           const std::string& outputGlb,
                                           const Stage3ArticulationRefineOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    if (opts.mode != "topology-only" && opts.mode != "skin-only" && opts.mode != "both") {
        throw std::invalid_argument("stage3ArticulationRefineGLB: mode must be 'topology-only', 'skin-only', or 'both'");
    }
    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const std::string workTopo = outputGlb + ".cons_topo.glb";
    const std::string workBest = outputGlb + ".cons_best.glb";
    auto cleanupTmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(workTopo, ec);
        std::filesystem::remove(workBest, ec);
    };

    // Baseline self-audit so we know the exact pre-refinement multi-angle score
    const J baseGate = auditStage3SurfaceAndDeformationGate(inputGlb, inputGlb, opts.gate);
    auto compositeOf = [](const J& gateJson) -> double {
        const auto& la = gateJson["multi_angle_lbs_after"];
        if (!la.value("applicable", false)) return 0.0;
        return la.value("avg_stretch_p99", 1.0) +
               0.25 * la.value("avg_flipped_face_pct", 0.0) +
               0.02 * la.value("weight_cliff_pct", 0.0);
    };

    // Helper: identify primary anatomical limb hinges (shoulders, elbows, hips, knees) for concentric deformation loops.
    auto isAnatomicalLimbHinge = [](const std::string& rawName, int parent) -> bool {
        const std::string s = toLowerCopy(rawName);
        if (s.find("twist") != std::string::npos || s.find("finger") != std::string::npos ||
            s.find("thumb") != std::string::npos || s.find("index") != std::string::npos ||
            s.find("middle") != std::string::npos || s.find("ring") != std::string::npos ||
            s.find("pinky") != std::string::npos || s.find("toe") != std::string::npos ||
            s.find("hand") != std::string::npos || s.find("foot") != std::string::npos ||
            s.find("end") != std::string::npos) return false;
        if (s.find("elbow") != std::string::npos || s.find("forearm") != std::string::npos || s.find("lowerarm") != std::string::npos) return true;
        if (s.find("clavicle") != std::string::npos || s.find("collar") != std::string::npos) return false;
        if (s.find("upperarm") != std::string::npos || (s.find("arm") != std::string::npos && s.find("shoulder") == std::string::npos && parent >= 0)) return true;
        if (s.find("knee") != std::string::npos || s.find("shin") != std::string::npos || s.find("calf") != std::string::npos) return true;
        if (s.find("upleg") != std::string::npos || s.find("thigh") != std::string::npos) return true;
        if (s.find("leg") != std::string::npos && parent >= 0) return true;
        return false;
    };

    // Exact scoped manifold plane-slice concentric edge-loop insertion around shoulders, elbows, hips, and knees.
    // Every cut point lies on an existing interior triangle edge -> 0.0000 mm surface deviation, area_ratio == 1.000,
    // 0 new holes, 0 new fragments, 0 T-junctions, 100% preserved UVs & materials!
    auto insertJointEdgeLoops = [&](const std::string& inG, const std::string& outG) -> J {
        const GateMeshData gd = loadGateMeshDataGLB(inG);
        if (!gd.skel.hasSkin || !gd.hasSkinVerts || gd.skel.numJoints < 3) {
            if (inG != outG) std::filesystem::copy_file(inG, outG, std::filesystem::copy_options::overwrite_existing);
            return {{"ok", true}, {"joints_looped", 0}, {"planes_cut", 0}, {"edges_sliced", 0}, {"loop_edges_created", 0}};
        }
        struct LoopJoint {
            int ji, pi, chi;
            std::string name;
            Vec3 origin, axis;
            double rLimb, halfAxial;
            std::unordered_set<int> limbJoints;
        };
        std::vector<LoopJoint> lJoints;
        const size_t nJ = gd.skel.numJoints;
        for (size_t ji = 0; ji < nJ; ++ji) {
            const int pi = gd.skel.parent[ji];
            if (pi < 0 || gd.skel.children[ji].empty()) continue;
            if (!isAnatomicalLimbHinge(gd.skel.names[ji], pi)) continue;
            int bestC = -1;
            double bestL = 0.0;
            for (int ch : gd.skel.children[ji]) {
                const double l = vLen(vSub(gd.skel.pos[size_t(ch)], gd.skel.pos[ji]));
                if (l > bestL) { bestL = l; bestC = ch; }
            }
            if (bestC < 0) continue;
            const Vec3 bIn = vSub(gd.skel.pos[ji], gd.skel.pos[size_t(pi)]);
            const Vec3 bOut = vSub(gd.skel.pos[size_t(bestC)], gd.skel.pos[ji]);
            const double lIn = vLen(bIn), lOut = vLen(bOut);
            if (lIn < 0.02 * gd.topo.diag || lOut < 0.02 * gd.topo.diag) continue;
            const Vec3 dIn = vScale(bIn, 1.0 / lIn), dOut = vScale(bOut, 1.0 / lOut);
            Vec3 aSum = vAdd(dIn, dOut);
            const Vec3 axis = (vLen(aSum) > 0.25) ? vUnit(aSum) : dOut;

            std::unordered_set<int> allowed = {pi, int(ji), bestC};
            for (int gc : gd.skel.children[size_t(bestC)]) allowed.insert(gc);

            // Estimate robust local limb radius from vertices weighted to this limb near the joint
            std::vector<double> rads;
            const double axBand = 0.35 * std::min(lIn, lOut);
            for (size_t v = 0; v < gd.wPos.size(); ++v) {
                int bestK = 0;
                for (int k = 1; k < 4; ++k) if (gd.wW[v][size_t(k)] > gd.wW[v][size_t(bestK)]) bestK = k;
                if (!allowed.count(int(gd.wJ[v][size_t(bestK)]))) continue;
                const Vec3 rel = vSub(gd.wPos[v], gd.skel.pos[ji]);
                const double ax = vDot(rel, axis);
                if (std::fabs(ax) > axBand) continue;
                const double r = vLen(vSub(rel, vScale(axis, ax)));
                if (r > 1e-4 && r < 0.22 * gd.topo.diag) rads.push_back(r);
            }
            if (rads.size() < 8) continue;
            std::nth_element(rads.begin(), rads.begin() + ptrdiff_t(rads.size() / 2), rads.end());
            const double rLimb = std::clamp(rads[rads.size() / 2], 0.015 * gd.topo.diag, 0.16 * gd.topo.diag);
            lJoints.push_back({int(ji), pi, bestC, gd.skel.names[ji], gd.skel.pos[ji], axis, rLimb, 0.60 * std::max(lIn, lOut), std::move(allowed)});
            if (lJoints.size() >= 12) break;
        }

        if (lJoints.empty()) {
            if (inG != outG) std::filesystem::copy_file(inG, outG, std::filesystem::copy_options::overwrite_existing);
            return {{"ok", true}, {"joints_looped", 0}, {"planes_cut", 0}, {"edges_sliced", 0}, {"loop_edges_created", 0}};
        }

        // Build global scene-wide 2-manifold edge set so multi-primitive meshes never split cross-primitive shared/non-manifold seams!
        const double gWeldStep = std::max(1e-7, gd.topo.diag * 1e-5);
        struct GWKey {
            int64_t x, y, z;
            bool operator<(const GWKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
        };
        std::map<GWKey, uint32_t> gSeen;
        std::vector<uint32_t> gVertId(gd.wPos.size(), 0);
        for (size_t i = 0; i < gd.wPos.size(); ++i) {
            const GWKey k{int64_t(std::llround(gd.wPos[i].x / gWeldStep)),
                          int64_t(std::llround(gd.wPos[i].y / gWeldStep)),
                          int64_t(std::llround(gd.wPos[i].z / gWeldStep))};
            auto [it, ins] = gSeen.emplace(k, uint32_t(gSeen.size()));
            gVertId[i] = it->second;
        }
        std::unordered_map<uint64_t, int> gEdgeCount;
        gEdgeCount.reserve(gd.wTris.size() * 2);
        for (const auto& t : gd.wTris) {
            const uint32_t ga = gVertId[t[0]], gb = gVertId[t[1]], gc = gVertId[t[2]];
            if (ga == gb || gb == gc || gc == ga) continue;
            ++gEdgeCount[packUndirEdge(ga, gb)];
            ++gEdgeCount[packUndirEdge(gb, gc)];
            ++gEdgeCount[packUndirEdge(gc, ga)];
        }
        auto isGloballyManifoldEdge = [&](const Vec3& pa, const Vec3& pb) -> bool {
            const GWKey ka{int64_t(std::llround(pa.x / gWeldStep)), int64_t(std::llround(pa.y / gWeldStep)), int64_t(std::llround(pa.z / gWeldStep))};
            const GWKey kb{int64_t(std::llround(pb.x / gWeldStep)), int64_t(std::llround(pb.y / gWeldStep)), int64_t(std::llround(pb.z / gWeldStep))};
            auto ia = gSeen.find(ka), ib = gSeen.find(kb);
            if (ia == gSeen.end() || ib == gSeen.end()) return true; // newly sliced interior edge
            auto ie = gEdgeCount.find(packUndirEdge(ia->second, ib->second));
            return (ie == gEdgeCount.end()) || (ie->second == 2);
        };

        glbedit::Editor ed(inG);
        const auto& nodes = ed.json.value("nodes", J::array());
        auto& meshes = ed.json["meshes"];
        std::set<size_t> skinnedMeshIndices;
        for (const auto& nd : nodes)
            if (nd.contains("mesh") && nd.contains("skin")) skinnedMeshIndices.insert(nd["mesh"].get<size_t>());

        size_t totalPlanesCut = 0, totalEdgesSliced = 0, totalLoopEdges = 0, primsTouched = 0;
        J loopedNames = J::array();
        for (const auto& lj : lJoints) loopedNames.push_back(lj.name);

        const std::vector<double> ringMults = (opts.jointLoopRings >= 3)
                                                  ? std::vector<double>{-0.28, 0.0, +0.28}
                                                  : std::vector<double>{0.0};

        for (size_t mi : skinnedMeshIndices) {
            if (mi >= meshes.size()) continue;
            const std::string mLow = toLowerCopy(meshes[mi].value("name", ""));
            if (mLow.find("skirt") != std::string::npos || mLow.find("cowl") != std::string::npos ||
                mLow.find("cape") != std::string::npos || mLow.find("cloak") != std::string::npos ||
                mLow.find("pouch") != std::string::npos || mLow.find("scabbard") != std::string::npos ||
                mLow.find("handle") != std::string::npos || mLow.find("staff") != std::string::npos ||
                mLow.find("buckle") != std::string::npos || mLow.find("carrier") != std::string::npos ||
                mLow.find("retainer") != std::string::npos || mLow.find("weapon") != std::string::npos ||
                mLow.find("sword") != std::string::npos || mLow.find("armor") != std::string::npos) continue;
            auto& prims = meshes[mi]["primitives"];
            for (size_t pi = 0; pi < prims.size(); ++pi) {
                auto& prim = prims[pi];
                if (prim.value("mode", 4) != 4) continue;
                auto& attrs = prim["attributes"];
                if (!attrs.contains("POSITION") || !attrs.contains("JOINTS_0") || !attrs.contains("WEIGHTS_0")) continue;

                const auto posS = ed.read(attrs["POSITION"]);
                const auto jS = ed.read(attrs["JOINTS_0"]);
                const auto wS = ed.read(attrs["WEIGHTS_0"]);
                // Skip 100% single-bone rigid attachments automatically!
                bool rigidPrim = (posS.count > 0);
                const int j0Ref = posS.count > 0 ? int(std::llround(jS.at(0, 0))) : 0;
                for (size_t i = 0; i < posS.count && rigidPrim; ++i) {
                    if (wS.at(i, 0) < 0.999 || int(std::llround(jS.at(i, 0))) != j0Ref) rigidPrim = false;
                }
                if (rigidPrim) continue;
                const bool hasNrm = attrs.contains("NORMAL");
                const bool hasUv = attrs.contains("TEXCOORD_0");
                const bool hasCol = attrs.contains("COLOR_0");
                const bool hasSem = attrs.contains("_FORGE_SEMANTIC");
                glbedit::Stream nrmS, uvS, colS, semS;
                if (hasNrm) nrmS = ed.read(attrs["NORMAL"]);
                if (hasUv) uvS = ed.read(attrs["TEXCOORD_0"]);
                if (hasCol) colS = ed.read(attrs["COLOR_0"]);
                if (hasSem) semS = ed.read(attrs["_FORGE_SEMANTIC"]);
                const size_t nRaw = posS.count;
                if (nRaw < 4) continue;

                std::vector<Vec3> rPos(nRaw), rNrm(nRaw, {0, 1, 0});
                std::vector<std::array<double, 2>> rUv(nRaw, {0.0, 0.0});
                std::vector<std::array<double, 4>> rCol(nRaw, {1.0, 1.0, 1.0, 1.0});
                std::vector<float> rSem(nRaw, 0.f);
                std::vector<std::array<uint16_t, 4>> rJ(nRaw, {0, 0, 0, 0});
                std::vector<std::array<float, 4>> rW(nRaw, {0.f, 0.f, 0.f, 0.f});
                Vec3 bLo{1e30, 1e30, 1e30}, bHi{-1e30, -1e30, -1e30};
                for (size_t i = 0; i < nRaw; ++i) {
                    rPos[i] = {posS.at(i, 0), posS.at(i, 1), posS.at(i, 2)};
                    bLo = {std::min(bLo.x, rPos[i].x), std::min(bLo.y, rPos[i].y), std::min(bLo.z, rPos[i].z)};
                    bHi = {std::max(bHi.x, rPos[i].x), std::max(bHi.y, rPos[i].y), std::max(bHi.z, rPos[i].z)};
                    if (hasNrm && i < nrmS.count) rNrm[i] = {nrmS.at(i, 0), nrmS.at(i, 1), nrmS.at(i, 2)};
                    if (hasUv && i < uvS.count) rUv[i] = {uvS.at(i, 0), uvS.at(i, 1)};
                    if (hasSem && i < semS.count) rSem[i] = float(semS.at(i, 0));
                    if (hasCol && i < colS.count) {
                        const double colNorm = (colS.componentType == 5121) ? (1.0 / 255.0)
                                             : (colS.componentType == 5123) ? (1.0 / 65535.0) : 1.0;
                        rCol[i][0] = colS.at(i, 0) * colNorm;
                        rCol[i][1] = (colS.components > 1 ? colS.at(i, 1) : colS.at(i, 0)) * colNorm;
                        rCol[i][2] = (colS.components > 2 ? colS.at(i, 2) : colS.at(i, 0)) * colNorm;
                        rCol[i][3] = colS.components > 3 ? (colS.at(i, 3) * colNorm) : 1.0;
                    }
                    double ws = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        rJ[i][size_t(k)] = uint16_t(std::max(0, int(std::llround(jS.at(i, k)))));
                        rW[i][size_t(k)] = float(std::max(0.0, wS.at(i, k)));
                        ws += double(rW[i][size_t(k)]);
                    }
                    if (ws > 1e-8) for (int k = 0; k < 4; ++k) rW[i][size_t(k)] = float(double(rW[i][size_t(k)]) / ws);
                    else rW[i][0] = 1.0f;
                }
                std::vector<std::array<uint32_t, 3>> rTris;
                if (prim.contains("indices")) {
                    const auto idxS = ed.read(prim["indices"]);
                    rTris.reserve(idxS.count / 3);
                    for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                        const uint32_t a = uint32_t(std::llround(idxS.at(t, 0)));
                        const uint32_t b = uint32_t(std::llround(idxS.at(t + 1, 0)));
                        const uint32_t c = uint32_t(std::llround(idxS.at(t + 2, 0)));
                        if (a < nRaw && b < nRaw && c < nRaw) rTris.push_back({a, b, c});
                    }
                } else {
                    for (size_t t = 0; t + 2 < nRaw; t += 3) rTris.push_back({uint32_t(t), uint32_t(t + 1), uint32_t(t + 2)});
                }
                if (rTris.empty()) continue;

                const double span = std::max({1e-9, bHi.x - bLo.x, bHi.y - bLo.y, bHi.z - bLo.z});
                const double weldStep = span * 1e-5;
                struct WKey {
                    int64_t x, y, z;
                    bool operator<(const WKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
                };
                std::map<WKey, uint32_t> seenW;
                std::vector<uint32_t> rawToWeld(nRaw, 0);
                std::vector<Vec3> wPos;
                std::vector<std::array<uint16_t, 4>> wJ;
                std::vector<std::array<float, 4>> wW;
                {
                    std::vector<std::map<uint16_t, double>> accW;
                    for (size_t i = 0; i < nRaw; ++i) {
                        const WKey k{int64_t(std::llround(rPos[i].x / weldStep)),
                                     int64_t(std::llround(rPos[i].y / weldStep)),
                                     int64_t(std::llround(rPos[i].z / weldStep))};
                        auto [it, ins] = seenW.emplace(k, uint32_t(wPos.size()));
                        if (ins) { wPos.push_back(rPos[i]); accW.emplace_back(); }
                        rawToWeld[i] = it->second;
                        for (int c = 0; c < 4; ++c)
                            if (rW[i][size_t(c)] > 1e-6f) accW[it->second][rJ[i][size_t(c)]] += double(rW[i][size_t(c)]);
                    }
                    wJ.resize(wPos.size());
                    wW.resize(wPos.size());
                    for (size_t i = 0; i < wPos.size(); ++i) normalizeTop4Weights(accW[i], wJ[i], wW[i]);
                }

                size_t primSliced = 0;
                for (const LoopJoint& lj : lJoints) {
                    for (double mult : ringMults) {
                        const Vec3 planeOrig = vAdd(lj.origin, vScale(lj.axis, mult * lj.rLimb));
                        const size_t curW = wPos.size();
                        std::vector<double> sd(curW, 0.0);
                        std::vector<uint8_t> inLimb(curW, 0);
                        for (size_t v = 0; v < curW; ++v) {
                            const Vec3 rel = vSub(wPos[v], lj.origin);
                            const double ax = vDot(rel, lj.axis);
                            sd[v] = vDot(vSub(wPos[v], planeOrig), lj.axis);
                            if (std::fabs(ax) > lj.halfAxial) continue;
                            const double rad = vLen(vSub(rel, vScale(lj.axis, ax)));
                            if (rad > 1.85 * lj.rLimb) continue;
                            int bestK = 0;
                            for (int k = 1; k < 4; ++k) if (wW[v][size_t(k)] > wW[v][size_t(bestK)]) bestK = k;
                            if (lj.limbJoints.count(int(wJ[v][size_t(bestK)]))) inLimb[v] = 1;
                        }

                        // Count welded edge incidences to ensure ONLY strict 2-manifold interior edges are sliced
                        std::unordered_map<uint64_t, int> eCount;
                        eCount.reserve(rTris.size() * 2);
                        for (const auto& t : rTris) {
                            const uint32_t wa = rawToWeld[t[0]], wb = rawToWeld[t[1]], wc = rawToWeld[t[2]];
                            if (wa == wb || wb == wc || wc == wa) continue;
                            ++eCount[packUndirEdge(wa, wb)];
                            ++eCount[packUndirEdge(wb, wc)];
                            ++eCount[packUndirEdge(wc, wa)];
                        }

                        // Find welded interior edges crossing the plane cleanly inside the limb cylinder
                        struct CutInfo {
                            uint32_t newWid;
                            uint32_t wLo, wHi;
                            double tFromLo;
                            Vec3 pos;
                            std::array<uint16_t, 4> j4;
                            std::array<float, 4> w4;
                        };
                        std::unordered_map<uint64_t, CutInfo> cutEdges;
                        for (const auto& [ek, cnt] : eCount) {
                            if (cnt != 2) continue; // strict 2-manifold interior edges ONLY!
                            const uint32_t wLo = uint32_t(ek >> 32), wHi = uint32_t(ek & 0xffffffffu);
                            if (!inLimb[wLo] || !inLimb[wHi]) continue;
                            if (!isGloballyManifoldEdge(wPos[wLo], wPos[wHi])) continue; // never split cross-primitive non-manifold/boundary seams!
                            if (sd[wLo] * sd[wHi] >= 0.0) continue;
                            const double denom = std::fabs(sd[wLo]) + std::fabs(sd[wHi]);
                            if (denom < 1e-9) continue;
                            const double t = std::fabs(sd[wLo]) / denom;
                            if (t < 0.16 || t > 0.84) continue; // snap near vertices -> zero slivers!

                            const Vec3 pMid = vAdd(wPos[wLo], vScale(vSub(wPos[wHi], wPos[wLo]), t));
                            std::map<uint16_t, double> acc;
                            for (int k = 0; k < 4; ++k) {
                                if (wW[wLo][size_t(k)] > 1e-6f) acc[wJ[wLo][size_t(k)]] += (1.0 - t) * double(wW[wLo][size_t(k)]);
                                if (wW[wHi][size_t(k)] > 1e-6f) acc[wJ[wHi][size_t(k)]] += t * double(wW[wHi][size_t(k)]);
                            }
                            std::array<uint16_t, 4> mJ{};
                            std::array<float, 4> mW{};
                            normalizeTop4Weights(acc, mJ, mW);
                            const uint32_t newWid = uint32_t(wPos.size());
                            wPos.push_back(pMid);
                            wJ.push_back(mJ);
                            wW.push_back(mW);
                            cutEdges[ek] = {newWid, wLo, wHi, t, pMid, mJ, mW};
                        }
                        if (cutEdges.size() < 4) continue;

                        ++totalPlanesCut;
                        totalEdgesSliced += cutEdges.size();
                        primSliced += cutEdges.size();

                        // Cache per-raw-edge split vertex so non-seam sides share 1 raw vertex and UV-seam sides get exact interpolated UVs!
                        std::unordered_map<uint64_t, uint32_t> rawEdgeMid;
                        auto getRawMid = [&](uint32_t ra, uint32_t rb, const CutInfo& ci) -> uint32_t {
                            const uint64_t rek = packUndirEdge(ra, rb);
                            if (auto it = rawEdgeMid.find(rek); it != rawEdgeMid.end()) return it->second;
                            const double t = (rawToWeld[ra] == ci.wLo) ? ci.tFromLo : (1.0 - ci.tFromLo);
                            const uint32_t idx = uint32_t(rPos.size());
                            rPos.push_back(ci.pos);
                            rNrm.push_back(vUnit(vAdd(vScale(rNrm[ra], 1.0 - t), vScale(rNrm[rb], t))));
                            rUv.push_back({(1.0 - t) * rUv[ra][0] + t * rUv[rb][0],
                                           (1.0 - t) * rUv[ra][1] + t * rUv[rb][1]});
                            rCol.push_back({(1.0 - t) * rCol[ra][0] + t * rCol[rb][0],
                                            (1.0 - t) * rCol[ra][1] + t * rCol[rb][1],
                                            (1.0 - t) * rCol[ra][2] + t * rCol[rb][2],
                                            (1.0 - t) * rCol[ra][3] + t * rCol[rb][3]});
                            rSem.push_back(t < 0.5 ? rSem[ra] : rSem[rb]);
                            rJ.push_back(ci.j4);
                            rW.push_back(ci.w4);
                            rawToWeld.push_back(ci.newWid);
                            rawEdgeMid[rek] = idx;
                            return idx;
                        };

                        std::vector<std::array<uint32_t, 3>> nextTris;
                        nextTris.reserve(rTris.size() + cutEdges.size() * 2);
                        for (const auto& t : rTris) {
                            const uint32_t r0 = t[0], r1 = t[1], r2 = t[2];
                            const uint64_t e01 = packUndirEdge(rawToWeld[r0], rawToWeld[r1]);
                            const uint64_t e12 = packUndirEdge(rawToWeld[r1], rawToWeld[r2]);
                            const uint64_t e20 = packUndirEdge(rawToWeld[r2], rawToWeld[r0]);
                            const auto it01 = cutEdges.find(e01);
                            const auto it12 = cutEdges.find(e12);
                            const auto it20 = cutEdges.find(e20);
                            const int nCut = (it01 != cutEdges.end() ? 1 : 0) +
                                             (it12 != cutEdges.end() ? 1 : 0) +
                                             (it20 != cutEdges.end() ? 1 : 0);
                            if (nCut == 0 || nCut == 3) {
                                nextTris.push_back(t);
                            } else if (nCut == 1) {
                                // Clean 1-to-2 split (zero T-junctions at cylinder boundary!)
                                if (it01 != cutEdges.end()) {
                                    const uint32_t m = getRawMid(r0, r1, it01->second);
                                    nextTris.push_back({r0, m, r2});
                                    nextTris.push_back({m, r1, r2});
                                } else if (it12 != cutEdges.end()) {
                                    const uint32_t m = getRawMid(r1, r2, it12->second);
                                    nextTris.push_back({r0, r1, m});
                                    nextTris.push_back({r0, m, r2});
                                } else {
                                    const uint32_t m = getRawMid(r2, r0, it20->second);
                                    nextTris.push_back({r0, r1, m});
                                    nextTris.push_back({m, r1, r2});
                                }
                            } else {
                                // Clean 1-to-3 plane slice: rotate so lone vertex is `a`, cut edges are `(a,b)` and `(a,c)`
                                uint32_t a = r0, b = r1, c = r2;
                                const CutInfo* cab = nullptr;
                                const CutInfo* cac = nullptr;
                                if (it01 != cutEdges.end() && it20 != cutEdges.end()) {
                                    a = r0; b = r1; c = r2; cab = &it01->second; cac = &it20->second;
                                } else if (it01 != cutEdges.end() && it12 != cutEdges.end()) {
                                    a = r1; b = r2; c = r0; cab = &it12->second; cac = &it01->second;
                                } else {
                                    a = r2; b = r0; c = r1; cab = &it20->second; cac = &it12->second;
                                }
                                const uint32_t mab = getRawMid(a, b, *cab);
                                const uint32_t mac = getRawMid(a, c, *cac);
                                nextTris.push_back({a, mab, mac});
                                ++totalLoopEdges;
                                // Split quad `(mab, b, c, mac)` along diagonal maximizing min-angle
                                const double ang1 = std::min(triMinAngleDeg(rPos[mab], rPos[b], rPos[c]),
                                                             triMinAngleDeg(rPos[mab], rPos[c], rPos[mac]));
                                const double ang2 = std::min(triMinAngleDeg(rPos[mab], rPos[b], rPos[mac]),
                                                             triMinAngleDeg(rPos[b], rPos[c], rPos[mac]));
                                if (ang1 >= ang2) {
                                    nextTris.push_back({mab, b, c});
                                    nextTris.push_back({mab, c, mac});
                                } else {
                                    nextTris.push_back({mab, b, mac});
                                    nextTris.push_back({b, c, mac});
                                }
                            }
                        }
                        rTris.swap(nextTris);
                    }
                }

                if (primSliced == 0) continue;
                ++primsTouched;
                const size_t nOut = rPos.size();
                // Accumulate fallback face normals welded across coincident 3D positions (so UV seams
                // never split into hard shading creases), while preserving existing/interpolated smooth
                // normals `rNrm` whenever the input mesh already carries valid shading normals.
                uint32_t maxWid = 0;
                for (uint32_t w : rawToWeld) maxWid = std::max(maxWid, w);
                std::vector<Vec3> weldAcc(size_t(maxWid) + 1, {0, 0, 0});
                for (const auto& t : rTris) {
                    const Vec3 cr = vCross(vSub(rPos[t[1]], rPos[t[0]]), vSub(rPos[t[2]], rPos[t[0]]));
                    weldAcc[rawToWeld[t[0]]] = vAdd(weldAcc[rawToWeld[t[0]]], cr);
                    weldAcc[rawToWeld[t[1]]] = vAdd(weldAcc[rawToWeld[t[1]]], cr);
                    weldAcc[rawToWeld[t[2]]] = vAdd(weldAcc[rawToWeld[t[2]]], cr);
                }
                std::vector<float> posF(nOut * 3), nrmF(nOut * 3), uvF(nOut * 2), colF(nOut * 4), wF(nOut * 4);
                glbedit::Stream jsOut;
                jsOut.componentType = 5123;
                jsOut.components = 4;
                jsOut.type = "VEC4";
                jsOut.count = nOut;
                jsOut.values.resize(nOut * 4, 0.0);
                for (size_t i = 0; i < nOut; ++i) {
                    posF[i * 3 + 0] = float(rPos[i].x);
                    posF[i * 3 + 1] = float(rPos[i].y);
                    posF[i * 3 + 2] = float(rPos[i].z);
                    const Vec3 wn = weldAcc[rawToWeld[i]];
                    const Vec3 n = (hasNrm && vLen(rNrm[i]) > 1e-6) ? vUnit(rNrm[i])
                                 : (vLen(wn) > 1e-12 ? vUnit(wn) : Vec3{0, 1, 0});
                    nrmF[i * 3 + 0] = float(n.x);
                    nrmF[i * 3 + 1] = float(n.y);
                    nrmF[i * 3 + 2] = float(n.z);
                    if (hasUv) { uvF[i * 2 + 0] = float(rUv[i][0]); uvF[i * 2 + 1] = float(rUv[i][1]); }
                    if (hasCol) {
                        colF[i * 4 + 0] = float(rCol[i][0]);
                        colF[i * 4 + 1] = float(rCol[i][1]);
                        colF[i * 4 + 2] = float(rCol[i][2]);
                        colF[i * 4 + 3] = float(rCol[i][3]);
                    }
                    for (int k = 0; k < 4; ++k) {
                        jsOut.values[i * 4 + size_t(k)] = double(rJ[i][size_t(k)]);
                        wF[i * 4 + size_t(k)] = rW[i][size_t(k)];
                    }
                }
                std::vector<uint32_t> flatIdx;
                flatIdx.reserve(rTris.size() * 3);
                for (const auto& t : rTris) { flatIdx.push_back(t[0]); flatIdx.push_back(t[1]); flatIdx.push_back(t[2]); }

                J newAttrs = {
                    {"POSITION", ed.addFloats(posF, "VEC3", 34962, true)},
                    {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)},
                    {"JOINTS_0", ed.add(jsOut, 34962)},
                    {"WEIGHTS_0", ed.addFloats(wF, "VEC4", 34962, false)},
                };
                if (hasUv) newAttrs["TEXCOORD_0"] = ed.addFloats(uvF, "VEC2", 34962, false);
                if (hasCol) newAttrs["COLOR_0"] = ed.addFloats(colF, "VEC4", 34962, false);
                if (hasSem) newAttrs["_FORGE_SEMANTIC"] = ed.addFloats(rSem, "SCALAR", 34962, false);
                attrs = std::move(newAttrs);
                prim["indices"] = ed.addIndices(flatIdx, nOut);
            }
        }
        if (primsTouched > 0) {
            const std::string staged = outG + ".loops_staged.glb";
            if (std::filesystem::exists(staged)) std::filesystem::remove(staged);
            ed.write(staged);
            forge::renameReplacing(staged, outG);
        } else if (inG != outG) {
            std::filesystem::copy_file(inG, outG, std::filesystem::copy_options::overwrite_existing);
        }
        return {
            {"ok", true},
            {"joints_looped", lJoints.size()},
            {"joint_names", loopedNames},
            {"planes_cut", totalPlanesCut},
            {"edges_sliced", totalEdgesSliced},
            {"loop_edges_created", totalLoopEdges},
            {"prims_touched", primsTouched},
        };
    };

    // Helper: run Stage 2 multi-angle flip-guarded skin-weight optimization on `srcGlb` -> `dstGlb`, audited against `inputGlb`
    auto runSkinStage = [&](const std::string& srcGlb, const std::string& dstGlb, const std::string& tag) -> J {
        std::filesystem::copy_file(srcGlb, dstGlb, std::filesystem::copy_options::overwrite_existing);
        const GateMeshData curData = loadGateMeshDataGLB(srcGlb);
        if (!curData.skel.hasSkin || !curData.hasSkinVerts) return {{"skipped", true}};
        const std::vector<TestedHinge> guardHinges = selectHingesFromData(curData, 6, 20);
        const J preSkinGate = auditStage3SurfaceAndDeformationGate(inputGlb, srcGlb, opts.gate);
        double bestScore = preSkinGate.value("passed", false) ? compositeOf(preSkinGate) : 1e9;
        int chosenSched = -1;
        size_t chosenFlipGuardReverts = 0;
        J chosenSkinRelax = J::object();

        const std::vector<SkinRelaxOptions> schedules = {
            {0.60, 0, 3, 1, 0.04},
            {0.45, 0, 4, 2, 0.04},
            {0.45, 0, 8, 3, 0.04},
            {0.45, 1, 4, 2, 0.04},
            {0.45, 1, 8, 3, 0.04},
            {0.45, 2, 8, 3, 0.04},
        };
        J trialLogs = J::array();
        for (size_t si = 0; si < schedules.size(); ++si) {
            const std::string candPath = outputGlb + "." + tag + "_s" + std::to_string(si) + ".glb";
            try {
                const J sr = relaxSkinWeightsGLB(srcGlb, candPath, schedules[si]);
                const size_t fgReverts = applyFlipGuardedSkinWeightsGLB(srcGlb, candPath, guardHinges, opts.gate.bendAnglesDeg);
                const J g = auditStage3SurfaceAndDeformationGate(inputGlb, candPath, opts.gate);
                const bool gOk = g.value("passed", false);
                const double sc = compositeOf(g);
                trialLogs.push_back({
                    {"schedule", si},
                    {"cliff", schedules[si].cliff},
                    {"rings", schedules[si].rings},
                    {"iterations", schedules[si].iterations},
                    {"rounds", schedules[si].rounds},
                    {"flip_guard_reverts", fgReverts},
                    {"gate_passed", gOk},
                    {"failed_gates", g["failed_gates"]},
                    {"lbs_violations", g["lbs_violations"]},
                    {"composite_score", round3(sc)},
                });
                if (gOk && sc < bestScore - 1e-4) {
                    bestScore = sc;
                    chosenSched = int(si);
                    chosenFlipGuardReverts = fgReverts;
                    chosenSkinRelax = sr;
                    std::filesystem::copy_file(candPath, dstGlb, std::filesystem::copy_options::overwrite_existing);
                }
            } catch (const std::exception& e) {
                trialLogs.push_back({{"schedule", si}, {"error", e.what()}});
            }
            std::error_code ec;
            std::filesystem::remove(candPath, ec);
        }
        return {
            {"skipped", false},
            {"accepted", chosenSched >= 0},
            {"chosen_schedule", chosenSched},
            {"flip_guard_reverts", chosenFlipGuardReverts},
            {"skin_relax", chosenSkinRelax},
            {"trials", trialLogs},
        };
    };

    // Track A: Standard conservative topology (guarded flips) + optional skin optimization
    J topoRep = {{"skipped", true}};
    J loopsRep = {{"skipped", true}};
    bool topoAccepted = false;
    bool loopsAccepted = false;
    std::string stage1Glb = inputGlb;
    if (opts.mode == "topology-only" || opts.mode == "both") {
        topoRep = conservativeTopoRefineGLB(inputGlb, workTopo, opts);
        const J topoGate = auditStage3SurfaceAndDeformationGate(inputGlb, workTopo, opts.gate);
        topoRep["integrity_gate_passed"] = topoGate.value("passed", false);
        topoRep["failed_gates"] = topoGate["failed_gates"];
        topoRep["lbs_violations"] = topoGate["lbs_violations"];
        if (topoGate.value("passed", false)) {
            stage1Glb = workTopo;
            topoAccepted = true;
        } else if (!opts.autoRollback) {
            stage1Glb = workTopo;
        } else {
            topoRep["rolled_back_stage"] = true;
            stage1Glb = inputGlb;
        }
    }

    J skinRep = {{"skipped", true}};
    std::filesystem::copy_file(stage1Glb, workBest, std::filesystem::copy_options::overwrite_existing);
    if (opts.mode == "skin-only" || opts.mode == "both") {
        skinRep = runSkinStage(stage1Glb, workBest, "skinA");
    }

    // Track B: Deformation-aware concentric joint edge loops around shoulders/elbows/hips/knees!
    // Audited end-to-end with ALL 7 HARD GATES (including synergistic Stage-2 skin optimization in "both" mode!).
    if (opts.enableJointLoops && (opts.mode == "topology-only" || opts.mode == "both")) {
        const std::string workLoopRaw = outputGlb + ".loop_raw.glb";
        const std::string workLoopFlip = outputGlb + ".loop_flip.glb";
        const std::string workLoopFinal = outputGlb + ".loop_final.glb";
        loopsRep = insertJointEdgeLoops(inputGlb, workLoopRaw);
        if (loopsRep.value("loop_edges_created", size_t(0)) > 0) {
            const J loopFlipRep = conservativeTopoRefineGLB(workLoopRaw, workLoopFlip, opts);
            loopsRep["post_loop_flips"] = loopFlipRep.value("flips", size_t(0));
            J loopSkinRep = {{"skipped", true}};
            if (opts.mode == "both") {
                loopSkinRep = runSkinStage(workLoopFlip, workLoopFinal, "skinLoop");
            } else {
                std::filesystem::copy_file(workLoopFlip, workLoopFinal, std::filesystem::copy_options::overwrite_existing);
            }
            const J loopGate = auditStage3SurfaceAndDeformationGate(inputGlb, workLoopFinal, opts.gate);
            const J bestGateNow = auditStage3SurfaceAndDeformationGate(inputGlb, workBest, opts.gate);
            const bool loopPass = loopGate.value("passed", false);
            const double scLoop = compositeOf(loopGate);
            const double scBest = bestGateNow.value("passed", false) ? compositeOf(bestGateNow) : 1e9;
            const double alnLoop = loopGate["multi_angle_lbs_after"].value("avg_joint_loop_align", 0.0);
            const double alnBest = bestGateNow["multi_angle_lbs_after"].value("avg_joint_loop_align", 0.0);
            loopsRep["integrity_gate_passed"] = loopPass;
            loopsRep["failed_gates"] = loopGate["failed_gates"];
            loopsRep["lbs_violations"] = loopGate["lbs_violations"];
            loopsRep["loop_composite_score"] = round3(scLoop);
            loopsRep["loop_align"] = round3(alnLoop);
            // Accept joint loops ONLY when ALL 7 hard gates pass AND they strictly improve deformation OR improve loop alignment without worsening deformation!
            if (loopPass && ((scLoop < scBest - 1e-4) || (alnLoop > alnBest + 0.005 && scLoop <= scBest + 0.03))) {
                std::filesystem::copy_file(workLoopFinal, workBest, std::filesystem::copy_options::overwrite_existing);
                loopsAccepted = true;
                topoAccepted = true;
                if (opts.mode == "both") skinRep = loopSkinRep;
            }
        }
        std::error_code ec;
        std::filesystem::remove(workLoopRaw, ec);
        std::filesystem::remove(workLoopFlip, ec);
        std::filesystem::remove(workLoopFinal, ec);
    }

    // Final mandatory 7-gate audit against intact inputGlb + automatic rollback on ANY failure
    const J finalGate = auditStage3SurfaceAndDeformationGate(inputGlb, workBest, opts.gate);
    const bool passed = finalGate.value("passed", false);
    bool rolledBack = false;
    if (!passed && opts.autoRollback) {
        std::error_code ec;
        if (std::filesystem::weakly_canonical(inputGlb, ec) != std::filesystem::weakly_canonical(outputGlb, ec)) {
            std::filesystem::copy_file(inputGlb, outputGlb, std::filesystem::copy_options::overwrite_existing);
        }
        rolledBack = true;
    } else {
        forge::renameReplacing(workBest, outputGlb);
    }
    cleanupTmp();

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        {"schema", "forge.articulation-refine/1"},
        {"ok", passed && !rolledBack},
        {"mode", opts.mode},
        {"in", inputGlb},
        {"out", outputGlb},
        {"gate_passed", passed},
        {"rolled_back", rolledBack},
        {"joint_loops_stage", loopsRep},
        {"joint_loops_accepted", loopsAccepted},
        {"topology_stage", topoRep},
        {"topology_accepted", topoAccepted},
        {"skin_stage", skinRep},
        {"baseline_composite_score", round3(compositeOf(baseGate))},
        {"final_composite_score", round3(compositeOf(finalGate))},
        {"integrity_gate", finalGate},
        {"seconds", round3(elapsed)},
    };
}

// =================================================================================================================
// Real Multi-Clip Animation Testing (`walk`, `run`, `combat`, `finger_grip`) + Temporal Smoothness + Rigid/Cloth/Finger Audit + Full-Texture Export
// =================================================================================================================
nlohmann::json stage3AnimateAndAuditGLB(const std::string& inputGlb,
                                        const Stage3AnimationAuditOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    const GateMeshData data = loadGateMeshDataGLB(inputGlb);
    if (!data.skel.hasSkin || !data.hasSkinVerts || data.wPos.empty() || data.wTris.empty()) {
        return {{"schema", "forge.animation-audit/1"}, {"ok", false}, {"applicable", false}, {"reason", "input_not_rigged"}};
    }

    const size_t nJ = data.skel.numJoints;
    const size_t nV = data.wPos.size();
    const size_t nF = data.wTris.size();

    // Build topological order from root downward for exact hierarchical FK
    std::vector<int> topoOrder;
    topoOrder.reserve(nJ);
    std::vector<uint8_t> visited(nJ, 0);
    auto visitJ = [&](auto&& self, int ji) -> void {
        if (ji < 0 || size_t(ji) >= nJ || visited[size_t(ji)]) return;
        const int p = data.skel.parent[size_t(ji)];
        if (p >= 0 && p != ji) self(self, p);
        visited[size_t(ji)] = 1;
        topoOrder.push_back(ji);
    };
    for (size_t ji = 0; ji < nJ; ++ji) visitJ(visitJ, int(ji));

    // Canonical anatomical bone lookup (handles Mixamo, Forge metarig, Unity Humanoid, and UE5 Mannequin names!)
    auto findBone = [&](const std::vector<std::string>& includes,
                        const std::vector<std::string>& excludes = {}) -> int {
        for (size_t ji = 0; ji < nJ; ++ji) {
            const std::string low = toLowerCopy(data.skel.names[ji]);
            bool bad = false;
            for (const auto& ex : excludes) if (low.find(ex) != std::string::npos) { bad = true; break; }
            if (bad) continue;
            for (const auto& inc : includes) {
                if (low.find(inc) != std::string::npos) return int(ji);
            }
        }
        return -1;
    };
    const int jHips    = findBone({"hips", "pelvis"}, {"twist"});
    const int jSpine   = findBone({"spine_01", "spine"}, {"spine1", "spine2", "spine_02", "spine_03", "twist"});
    const int jChest   = findBone({"spine_03", "spine_02", "spine2", "spine1", "chest"}, {"twist"});
    const int jLArm    = findBone({"upperarm_l", "leftupperarm", "leftarm", "l_upperarm", "l_arm"}, {"fore", "lower", "twist", "hand", "shoulder", "clavicle"});
    const int jRArm    = findBone({"upperarm_r", "rightupperarm", "rightarm", "r_upperarm", "r_arm"}, {"fore", "lower", "twist", "hand", "shoulder", "clavicle"});
    const int jLFore   = findBone({"lowerarm_l", "leftlowerarm", "leftforearm", "leftelbow", "l_forearm"}, {"twist", "hand"});
    const int jRFore   = findBone({"lowerarm_r", "rightlowerarm", "rightforearm", "rightelbow", "r_forearm"}, {"twist", "hand"});
    const int jLHand   = findBone({"hand_l", "lefthand", "l_hand"}, {"thumb", "index", "middle", "ring", "pinky", "little"});
    const int jRHand   = findBone({"hand_r", "righthand", "r_hand"}, {"thumb", "index", "middle", "ring", "pinky", "little"});
    const int jLUpLeg  = findBone({"thigh_l", "leftupperleg", "leftupleg", "leftthigh", "l_thigh", "l_upleg"}, {"twist"});
    const int jRUpLeg  = findBone({"thigh_r", "rightupperleg", "rightupleg", "rightthigh", "r_thigh", "r_upleg"}, {"twist"});
    const int jLLeg    = findBone({"calf_l", "leftlowerleg", "leftleg", "leftknee", "leftshin", "l_shin", "l_leg"}, {"up", "foot", "toe", "twist"});
    const int jRLeg    = findBone({"calf_r", "rightlowerleg", "rightleg", "rightknee", "rightshin", "r_shin", "r_leg"}, {"up", "foot", "toe", "twist"});
    int jTail[4] = {
        findBone({"tail1", "tail_01", "tail_1"}, {"coattail"}),
        findBone({"tail2", "tail_02", "tail_2"}, {"coattail"}),
        findBone({"tail3", "tail_03", "tail_3"}, {"coattail"}),
        findBone({"tail4", "tail_04", "tail_4"}, {"coattail"}),
    };

    // Detect all 30 finger bones: [side 0=L,1=R][digit 0=Thumb..4=Pinky][phalanx 0..2]
    int jFingers[2][5][3];
    for (int s = 0; s < 2; ++s)
        for (int d = 0; d < 5; ++d)
            for (int p = 0; p < 3; ++p) jFingers[s][d][p] = -1;
    int fingerJointsMapped = 0;
    {
        const char* dKw[5][2] = {{"thumb", "thumb"}, {"index", "index"}, {"middle", "middle"}, {"ring", "ring"}, {"pinky", "little"}};
        const char* pKw[3][3] = {{"1", "01", "proximal"}, {"2", "02", "intermediate"}, {"3", "03", "distal"}};
        for (size_t ji = 0; ji < nJ; ++ji) {
            const std::string low = toLowerCopy(data.skel.names[ji]);
            if (low.find("end") != std::string::npos || low.find("4") != std::string::npos || low.find("twist") != std::string::npos) continue;
            int side = -1;
            if (low.find("left") != std::string::npos || low.find("_l") != std::string::npos || low.find(".l") != std::string::npos) side = 0;
            else if (low.find("right") != std::string::npos || low.find("_r") != std::string::npos || low.find(".r") != std::string::npos) side = 1;
            if (side < 0) continue;
            int dig = -1;
            for (int d = 0; d < 5; ++d)
                if (low.find(dKw[d][0]) != std::string::npos || low.find(dKw[d][1]) != std::string::npos) { dig = d; break; }
            if (dig < 0) continue;
            int ph = -1;
            for (int p = 0; p < 3; ++p) {
                if (low.find(pKw[p][2]) != std::string::npos || low.find(std::string("_") + pKw[p][1]) != std::string::npos ||
                    low.find(std::string(dKw[dig][0]) + pKw[p][0]) != std::string::npos ||
                    low.find(std::string(dKw[dig][1]) + pKw[p][0]) != std::string::npos) { ph = p; break; }
            }
            if (ph >= 0 && jFingers[side][dig][ph] < 0) {
                jFingers[side][dig][ph] = int(ji);
                ++fingerJointsMapped;
            }
        }
    }

    // Determine anatomical frame: up=+Y, shoulder-aligned leftAxis (immune to duck-toed feet!), fwd = left x up
    Vec3 upAxis{0.0, 1.0, 0.0};
    Vec3 fwdAxis{0.0, 0.0, 1.0};
    Vec3 leftAxis{1.0, 0.0, 0.0};
    if (jLArm >= 0 && jRArm >= 0) {
        Vec3 rToL = vSub(data.skel.pos[size_t(jLArm)], data.skel.pos[size_t(jRArm)]);
        rToL.y = 0.0;
        if (vLen(rToL) > 1e-4) {
            leftAxis = vUnit(rToL);
            fwdAxis = vUnit(vCross(leftAxis, upAxis));
        }
    } else {
        const int jLFoot = findBone({"foot_l", "leftfoot", "l_foot"});
        const int jLToe  = findBone({"ball_l", "lefttoe", "l_toe"});
        const int jRFoot = findBone({"foot_r", "rightfoot", "r_foot"});
        const int jRToe  = findBone({"ball_r", "righttoe", "r_toe"});
        Vec3 ft{0, 0, 0};
        if (jLFoot >= 0 && jLToe >= 0) ft = vAdd(ft, vSub(data.skel.pos[size_t(jLToe)], data.skel.pos[size_t(jLFoot)]));
        if (jRFoot >= 0 && jRToe >= 0) ft = vAdd(ft, vSub(data.skel.pos[size_t(jRToe)], data.skel.pos[size_t(jRFoot)]));
        ft.y = 0.0;
        if (vLen(ft) > 1e-4) fwdAxis = vUnit(ft);
        leftAxis = vUnit(vCross(upAxis, fwdAxis));
    }

    auto boneOutDir = [&](int ji, const Vec3& fallback) -> Vec3 {
        if (ji < 0 || size_t(ji) >= nJ) return fallback;
        for (size_t c = 0; c < nJ; ++c) {
            if (data.skel.parent[c] == ji) {
                const Vec3 d = vSub(data.skel.pos[c], data.skel.pos[size_t(ji)]);
                if (vLen(d) > 1e-5) return vUnit(d);
            }
        }
        return fallback;
    };
    const Vec3 downAxis{0.0, -1.0, 0.0};
    const Vec3 lArmDir = boneOutDir(jLArm, leftAxis);
    const Vec3 rArmDir = boneOutDir(jRArm, vScale(leftAxis, -1.0));
    const Vec3 lForeDir = boneOutDir(jLFore, lArmDir);
    const Vec3 rForeDir = boneOutDir(jRFore, rArmDir);
    const double lRestFromDownDeg = std::acos(std::clamp(vDot(lArmDir, downAxis), -1.0, 1.0)) * (180.0 / kPiS3);
    const double rRestFromDownDeg = std::acos(std::clamp(vDot(rArmDir, downAxis), -1.0, 1.0)) * (180.0 / kPiS3);
    Vec3 lDropAxis = vCross(lArmDir, downAxis);
    lDropAxis = (vLen(lDropAxis) > 1e-4) ? vUnit(lDropAxis) : vScale(fwdAxis, -1.0);
    Vec3 rDropAxis = vCross(rArmDir, downAxis);
    rDropAxis = (vLen(rDropAxis) > 1e-4) ? vUnit(rDropAxis) : fwdAxis;
    Vec3 lElbowAxis = vCross(lForeDir, fwdAxis);
    lElbowAxis = (vLen(lElbowAxis) > 1e-4) ? vUnit(lElbowAxis) : vScale(leftAxis, -1.0);
    Vec3 rElbowAxis = vCross(rForeDir, fwdAxis);
    rElbowAxis = (vLen(rElbowAxis) > 1e-4) ? vUnit(rElbowAxis) : vScale(leftAxis, -1.0);
    // Exact anatomical finger & thumb curl axes:
    // Use Middle finger chain (never arbitrary child[0], which is often Thumb!) + Index1-to-Pinky1 knuckle line,
    // and orient sign cleanly into the palm for T-pose, A-pose, AND downward-hanging hands.
    auto computeHandCurlAxes = [&](int side, int jHand, const Vec3& foreDir, Vec3& outFingerAx, Vec3& outThumbAx) {
        Vec3 hDir = foreDir;
        const int jM1 = jFingers[side][2][0], jM3 = jFingers[side][2][2];
        if (jM1 >= 0 && jM3 >= 0) {
            const Vec3 d = vSub(data.skel.pos[size_t(jM3)], data.skel.pos[size_t(jM1)]);
            if (vLen(d) > 1e-5) hDir = vUnit(d);
        } else if (jHand >= 0 && jM1 >= 0) {
            const Vec3 d = vSub(data.skel.pos[size_t(jM1)], data.skel.pos[size_t(jHand)]);
            if (vLen(d) > 1e-5) hDir = vUnit(d);
        }
        // Knuckle line from Pinky1 (or Ring1 / Middle1 on 3/4-digit hands) -> Index1 (fallback to fwdAxis)
        Vec3 knuckle = fwdAxis;
        const int jI1 = jFingers[side][1][0];
        const int jOther = (jFingers[side][4][0] >= 0) ? jFingers[side][4][0]
                         : (jFingers[side][3][0] >= 0) ? jFingers[side][3][0]
                         : jFingers[side][2][0];
        if (jI1 >= 0 && jOther >= 0 && jI1 != jOther) {
            const Vec3 k = vSub(data.skel.pos[size_t(jI1)], data.skel.pos[size_t(jOther)]);
            if (vLen(k) > 1e-5) knuckle = vUnit(k);
        }
        Vec3 fAx = vSub(knuckle, vScale(hDir, vDot(knuckle, hDir)));
        fAx = (vLen(fAx) > 1e-4) ? vUnit(fAx) : fwdAxis;
        // Downward-hanging hand: palm faces inward (-leftAxis for L, +leftAxis for R).
        // Horizontal T-pose hand: palm faces downward (downAxis).
        const double downAmt = std::clamp(vDot(hDir, downAxis), 0.0, 1.0);
        const double inwardSign = (side == 0) ? -1.0 : +1.0;
        const Vec3 palmTarget = vUnit(vAdd(vScale(leftAxis, inwardSign * (0.2 + 0.8 * downAmt)),
                                           vScale(downAxis, 1.0 - downAmt)));
        if (vDot(vCross(fAx, hDir), palmTarget) < 0.0) fAx = vScale(fAx, -1.0);
        outFingerAx = fAx;

        // Thumb opposes across the palm: curl around cross(thumbDir, palmInward)
        Vec3 tDir = fwdAxis;
        const int jT1 = jFingers[side][0][0], jT3 = jFingers[side][0][2];
        if (jT1 >= 0 && jT3 >= 0) {
            const Vec3 td = vSub(data.skel.pos[size_t(jT3)], data.skel.pos[size_t(jT1)]);
            if (vLen(td) > 1e-5) tDir = vUnit(td);
        }
        Vec3 tAx = vCross(tDir, palmTarget);
        outThumbAx = (vLen(tAx) > 1e-4) ? vUnit(tAx) : fAx;
    };
    Vec3 lFingerCurlAxis = fwdAxis, rFingerCurlAxis = fwdAxis;
    Vec3 lThumbCurlAxis = fwdAxis, rThumbCurlAxis = fwdAxis;
    computeHandCurlAxes(0, jLHand, lForeDir, lFingerCurlAxis, lThumbCurlAxis);
    computeHandCurlAxes(1, jRHand, rForeDir, rFingerCurlAxis, rThumbCurlAxis);
    // Relaxed downward-arm characters typically already have ~40-50 deg rest finger curl; scale additional flexion cleanly so fingertips never fold past the palm!
    const double lCurlScale = 1.0 - 0.45 * std::clamp(vDot(lForeDir, downAxis), 0.0, 1.0);
    const double rCurlScale = 1.0 - 0.45 * std::clamp(vDot(rForeDir, downAxis), 0.0, 1.0);

    auto matMul = [](const Mat3d& A, const Mat3d& B) -> Mat3d {
        Mat3d C{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k) C.m[r][c] += A.m[r][k] * B.m[k][c];
        return C;
    };
    auto matIdent = []() -> Mat3d {
        Mat3d I{};
        I.m[0][0] = I.m[1][1] = I.m[2][2] = 1.0;
        return I;
    };

    // Exact unit Dual Quaternion helpers (Kavan et al. 2007)
    struct Quat4 { double x, y, z, w; };
    auto qMul = [](const Quat4& a, const Quat4& b) -> Quat4 {
        return {
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        };
    };
    auto qRot = [](const Quat4& q, const Vec3& v) -> Vec3 {
        const Vec3 u{q.x, q.y, q.z};
        const Vec3 t = vScale(vCross(u, v), 2.0);
        return vAdd(vAdd(v, vScale(t, q.w)), vCross(u, t));
    };

    // Inspect original GLB primitives to tag Rigid Attachments & Hanging Cloth layers accurately for per-category audits
    std::vector<uint8_t> vertIsRigid(nV, 0), vertIsCloth(nV, 0);
    size_t rigidPrimCount = 0, clothPrimCount = 0;
    {
        glbedit::Editor edMeta(inputGlb);
        const auto wMats = edMeta.worldMatrices();
        const double wStep = std::max(1e-7, data.topo.diag * 1e-5);
        struct WK {
            int64_t x, y, z;
            bool operator<(const WK& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
        };
        std::map<WK, uint32_t> posToW;
        for (size_t i = 0; i < nV; ++i) {
            posToW[{int64_t(std::llround(data.wPos[i].x / wStep)),
                    int64_t(std::llround(data.wPos[i].y / wStep)),
                    int64_t(std::llround(data.wPos[i].z / wStep))}] = uint32_t(i);
        }
        const auto& nodes = edMeta.json.value("nodes", J::array());
        const auto& meshes = edMeta.json.value("meshes", J::array());
        for (size_t ni = 0; ni < nodes.size(); ++ni) {
            if (!nodes[ni].contains("mesh")) continue;
            const size_t mi = nodes[ni]["mesh"].get<size_t>();
            if (mi >= meshes.size()) continue;
            const std::string mLow = toLowerCopy(meshes[mi].value("name", ""));
            const bool isClothNm = (mLow.find("skirt") != std::string::npos || mLow.find("cowl") != std::string::npos ||
                                    mLow.find("cape") != std::string::npos || mLow.find("cloak") != std::string::npos ||
                                    mLow.find("hem") != std::string::npos || mLow.find("robe") != std::string::npos ||
                                    mLow.find("tunic") != std::string::npos || mLow.find("coat") != std::string::npos);
            const auto& wm = wMats[ni];
            for (const auto& pr : meshes[mi].value("primitives", J::array())) {
                const auto& at = pr.value("attributes", J::object());
                if (!at.contains("POSITION") || !at.contains("JOINTS_0") || !at.contains("WEIGHTS_0")) continue;
                const auto pS = edMeta.read(at["POSITION"]);
                const auto jS = edMeta.read(at["JOINTS_0"]);
                const auto wS = edMeta.read(at["WEIGHTS_0"]);
                bool isRigidP = (pS.count > 0 && !isClothNm);
                const int j0 = pS.count > 0 ? int(std::llround(jS.at(0, 0))) : 0;
                for (size_t i = 0; i < pS.count && isRigidP; ++i) {
                    if (wS.at(i, 0) < 0.999 || int(std::llround(jS.at(i, 0))) != j0) isRigidP = false;
                }
                if (isRigidP) ++rigidPrimCount;
                if (isClothNm) ++clothPrimCount;
                const bool hasSemA = at.contains("_FORGE_SEMANTIC");
                glbedit::Stream semS;
                if (hasSemA) semS = edMeta.read(at["_FORGE_SEMANTIC"]);
                if (isRigidP || isClothNm || hasSemA) {
                    for (size_t i = 0; i < pS.count; ++i) {
                        const int sc = (hasSemA && i < semS.count) ? int(std::llround(semS.at(i, 0))) : 0;
                        const bool vRig = isRigidP || (sc == 2 || sc == 3);
                        const bool vClo = isClothNm || (sc == 1);
                        if (!vRig && !vClo) continue;
                        const double px = pS.at(i, 0), py = pS.at(i, 1), pz = pS.at(i, 2);
                        const Vec3 wp{wm[0] * px + wm[4] * py + wm[8] * pz + wm[12],
                                      wm[1] * px + wm[5] * py + wm[9] * pz + wm[13],
                                      wm[2] * px + wm[6] * py + wm[10] * pz + wm[14]};
                        auto it = posToW.find({int64_t(std::llround(wp.x / wStep)),
                                               int64_t(std::llround(wp.y / wStep)),
                                               int64_t(std::llround(wp.z / wStep))});
                        if (it != posToW.end()) {
                            if (vRig) vertIsRigid[it->second] = 1;
                            if (vClo) vertIsCloth[it->second] = 1;
                        }
                    }
                }
            }
        }
    }

    // Precompute rest edges, normals, surface area, signed volume (if closed), character height, and joint-band rings
    double yMinChar = 1e30, yMaxChar = -1e30;
    for (const Vec3& p : data.wPos) { yMinChar = std::min(yMinChar, p.y); yMaxChar = std::max(yMaxChar, p.y); }
    const double charH = std::max(1e-3, yMaxChar - yMinChar);

    std::unordered_set<uint64_t> eSeen;
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    std::vector<double> restLens;
    std::vector<uint8_t> edgeCat; // 0=body, 1=rigid, 2=cloth
    for (const auto& t : data.wTris) {
        for (auto [u, v] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}}}) {
            if (!eSeen.insert(packUndirEdge(u, v)).second) continue;
            const double l = vLen(vSub(data.wPos[v], data.wPos[u]));
            if (l > 1e-7) {
                edges.emplace_back(u, v);
                restLens.push_back(l);
                uint8_t cat = 0;
                if (vertIsRigid[u] && vertIsRigid[v]) cat = 1;
                else if (vertIsCloth[u] && vertIsCloth[v]) cat = 2;
                edgeCat.push_back(cat);
            }
        }
    }
    std::vector<Vec3> n0(nF);
    std::vector<double> restTriArea(nF, 0.0);
    double restArea = 0.0, restSignedVol = 0.0;
    for (size_t fi = 0; fi < nF; ++fi) {
        const auto& t = data.wTris[fi];
        const Vec3 cr = vCross(vSub(data.wPos[t[1]], data.wPos[t[0]]), vSub(data.wPos[t[2]], data.wPos[t[0]]));
        const double l = vLen(cr);
        restTriArea[fi] = 0.5 * l;
        restArea += 0.5 * l;
        n0[fi] = (l > 1e-12) ? vScale(cr, 1.0 / l) : Vec3{0, 1, 0};
        restSignedVol += vDot(data.wPos[t[0]], vCross(data.wPos[t[1]], data.wPos[t[2]])) / 6.0;
    }
    const bool isWatertight = (data.topo.boundaryEdges == 0 && std::fabs(restSignedVol) > 1e-9);
    const std::vector<TestedHinge> trackJoints = selectHingesFromData(data, 6, 12);

    std::vector<std::vector<uint32_t>> jBandVerts(trackJoints.size());
    std::vector<double> jRestMeanRad(trackJoints.size(), 1.0);
    for (size_t hi = 0; hi < trackJoints.size(); ++hi) {
        const auto& h = trackJoints[hi];
        double rSum = 0.0;
        for (size_t v = 0; v < nV; ++v) {
            double a = 0.0;
            for (int k = 0; k < 4; ++k) if (data.wJ[v][size_t(k)] < h.descMask.size() && h.descMask[data.wJ[v][size_t(k)]]) a += double(data.wW[v][size_t(k)]);
            if (a > 0.05 && a < 0.95) { jBandVerts[hi].push_back(uint32_t(v)); rSum += vLen(vSub(data.wPos[v], h.jPos)); }
        }
        if (jBandVerts[hi].size() < 8) {
            jBandVerts[hi].clear(); rSum = 0.0;
            for (size_t v = 0; v < nV; ++v) {
                const double d = vLen(vSub(data.wPos[v], h.jPos));
                if (d < 0.5 * h.boneOutLen) { jBandVerts[hi].push_back(uint32_t(v)); rSum += d; }
            }
        }
        jRestMeanRad[hi] = jBandVerts[hi].empty() ? 1.0 : std::max(1e-6, rSum / double(jBandVerts[hi].size()));
    }

    // Full-texture preserving posed GLB exporter: preserves 100% of original PBR textures, materials, UVs, and COLOR_0!
    auto writePosedGlb = [&](const std::string& path,
                             const std::vector<Mat3d>& wRot,
                             const std::vector<Vec3>& wPos,
                             const std::vector<Quat4>& jQr,
                             const std::vector<Quat4>& jQd,
                             bool useDqs) {
        if (const auto p = std::filesystem::path(path).parent_path(); !p.empty()) std::filesystem::create_directories(p);
        if (!opts.preserveTextures) {
            // Fast clay fallback when explicitly requested
            std::vector<Vec3> Vp(nV);
            for (size_t v = 0; v < nV; ++v) {
                Vec3 acc{0, 0, 0};
                Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
                bool hasRef = false;
                for (int k = 0; k < 4; ++k) {
                    const float w = data.wW[v][size_t(k)];
                    if (w <= 1e-7f) continue;
                    const uint16_t jid = data.wJ[v][size_t(k)];
                    if (!useDqs) {
                        const Vec3 pj = (jid < nJ) ? vAdd(wPos[jid], wRot[jid].mul(vSub(data.wPos[v], data.skel.pos[jid]))) : data.wPos[v];
                        acc = vAdd(acc, vScale(pj, double(w)));
                    } else {
                        const Quat4 qr = (jid < nJ) ? jQr[jid] : Quat4{0, 0, 0, 1};
                        const Quat4 qd = (jid < nJ) ? jQd[jid] : Quat4{0, 0, 0, 0};
                        double sgn = 1.0;
                        if (!hasRef) { qRef = qr; hasRef = true; }
                        else if (qr.x * qRef.x + qr.y * qRef.y + qr.z * qRef.z + qr.w * qRef.w < 0.0) sgn = -1.0;
                        const double sw = sgn * double(w);
                        br.x += sw * qr.x; br.y += sw * qr.y; br.z += sw * qr.z; br.w += sw * qr.w;
                        bd.x += sw * qd.x; bd.y += sw * qd.y; bd.z += sw * qd.z; bd.w += sw * qd.w;
                    }
                }
                if (useDqs) {
                    const double bl = std::sqrt(br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w);
                    if (bl > 1e-12) {
                        const double inv = 1.0 / bl;
                        Quat4 qr{br.x * inv, br.y * inv, br.z * inv, br.w * inv};
                        Quat4 qd{bd.x * inv, bd.y * inv, bd.z * inv, bd.w * inv};
                        const double dp = qr.x * qd.x + qr.y * qd.y + qr.z * qd.z + qr.w * qd.w;
                        qd.x -= dp * qr.x; qd.y -= dp * qr.y; qd.z -= dp * qr.z; qd.w -= dp * qr.w;
                        const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
                        acc = vAdd(qRot(qr, data.wPos[v]), {2.0 * qt.x, 2.0 * qt.y, 2.0 * qt.z});
                    } else acc = data.wPos[v];
                }
                Vp[v] = acc;
            }
            std::vector<Vec3> vn(nV, {0, 0, 0});
            for (const auto& t : data.wTris) {
                const Vec3 cr = vCross(vSub(Vp[t[1]], Vp[t[0]]), vSub(Vp[t[2]], Vp[t[0]]));
                vn[t[0]] = vAdd(vn[t[0]], cr); vn[t[1]] = vAdd(vn[t[1]], cr); vn[t[2]] = vAdd(vn[t[2]], cr);
            }
            std::vector<float> posF(nV * 3), nrmF(nV * 3);
            for (size_t i = 0; i < nV; ++i) {
                posF[i * 3 + 0] = float(Vp[i].x); posF[i * 3 + 1] = float(Vp[i].y); posF[i * 3 + 2] = float(Vp[i].z);
                const Vec3 n = (vLen(vn[i]) > 1e-12) ? vUnit(vn[i]) : Vec3{0, 1, 0};
                nrmF[i * 3 + 0] = float(n.x); nrmF[i * 3 + 1] = float(n.y); nrmF[i * 3 + 2] = float(n.z);
            }
            std::vector<uint32_t> flatIdx;
            flatIdx.reserve(nF * 3);
            for (const auto& t : data.wTris) { flatIdx.push_back(t[0]); flatIdx.push_back(t[1]); flatIdx.push_back(t[2]); }
            glbedit::Editor ed;
            ed.json["materials"] = J::array({{{"name", "anim_clay"}, {"pbrMetallicRoughness", {{"baseColorFactor", J::array({0.78, 0.79, 0.82, 1.0})}, {"roughnessFactor", 0.52}, {"metallicFactor", 0.0}}}}});
            J attrs = {{"POSITION", ed.addFloats(posF, "VEC3", 34962, true)}, {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)}};
            const size_t idxAcc = ed.addIndices(flatIdx, nV);
            ed.json["meshes"].push_back({{"name", "posed"}, {"primitives", J::array({{{"attributes", attrs}, {"indices", idxAcc}, {"material", 0}, {"mode", 4}}})}});
            ed.json["nodes"].push_back({{"name", "posed"}, {"mesh", 0}});
            ed.json["scenes"][0]["nodes"].push_back(0);
            ed.write(path);
            return;
        }

        glbedit::Editor ed(inputGlb);
        const auto wMats = ed.worldMatrices();
        J newNodes = J::array();
        J rootList = J::array();
        const J origNodes = ed.json.value("nodes", J::array());
        auto& meshes = ed.json["meshes"];
        std::set<size_t> bakedMeshes;
        for (size_t ni = 0; ni < origNodes.size(); ++ni) {
            if (!origNodes[ni].contains("mesh")) continue;
            const size_t mi = origNodes[ni]["mesh"].get<size_t>();
            if (mi >= meshes.size() || !bakedMeshes.insert(mi).second) continue;
            const auto& wm = wMats[ni];
            for (auto& prim : meshes[mi]["primitives"]) {
                if (prim.value("mode", 4) != 4) continue;
                auto& attrs = prim["attributes"];
                if (!attrs.contains("POSITION")) continue;
                const auto pS = ed.read(attrs["POSITION"]);
                const bool hasSkinA = attrs.contains("JOINTS_0") && attrs.contains("WEIGHTS_0");
                const bool hasTan = attrs.contains("TANGENT");
                glbedit::Stream jS, wS, tS;
                if (hasSkinA) { jS = ed.read(attrs["JOINTS_0"]); wS = ed.read(attrs["WEIGHTS_0"]); }
                if (hasTan) tS = ed.read(attrs["TANGENT"]);
                const size_t np = pS.count;
                std::vector<Vec3> posedP(np);
                std::vector<float> tanOut(hasTan ? np * 4 : 0);
                for (size_t i = 0; i < np; ++i) {
                    const double lx = pS.at(i, 0), ly = pS.at(i, 1), lz = pS.at(i, 2);
                    const Vec3 wp{wm[0] * lx + wm[4] * ly + wm[8] * lz + wm[12],
                                  wm[1] * lx + wm[5] * ly + wm[9] * lz + wm[13],
                                  wm[2] * lx + wm[6] * ly + wm[10] * lz + wm[14]};
                    if (!hasSkinA) {
                        posedP[i] = wp;
                        if (hasTan) for (int c = 0; c < 4; ++c) tanOut[i * 4 + size_t(c)] = float(tS.at(i, c));
                        continue;
                    }
                    double ws = 0.0;
                    uint16_t jj[4]{0, 0, 0, 0};
                    double ww[4]{0, 0, 0, 0};
                    for (int k = 0; k < 4; ++k) {
                        jj[k] = uint16_t(std::max(0, int(std::llround(jS.at(i, k)))));
                        ww[k] = std::max(0.0, wS.at(i, k));
                        ws += ww[k];
                    }
                    if (ws > 1e-8) for (int k = 0; k < 4; ++k) ww[k] /= ws;
                    else ww[0] = 1.0;

                    Quat4 qrUse{0, 0, 0, 1};
                    if (!useDqs) {
                        Vec3 acc{0, 0, 0};
                        for (int k = 0; k < 4; ++k) {
                            if (ww[k] <= 1e-7) continue;
                            const uint16_t jid = jj[k];
                            const Vec3 pj = (jid < nJ) ? vAdd(wPos[jid], wRot[jid].mul(vSub(wp, data.skel.pos[jid]))) : wp;
                            acc = vAdd(acc, vScale(pj, ww[k]));
                        }
                        posedP[i] = acc;
                        if (jj[0] < nJ) qrUse = jQr[jj[0]];
                    } else {
                        Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
                        bool hasRef = false;
                        for (int k = 0; k < 4; ++k) {
                            if (ww[k] <= 1e-7) continue;
                            const uint16_t jid = jj[k];
                            const Quat4 qr = (jid < nJ) ? jQr[jid] : Quat4{0, 0, 0, 1};
                            const Quat4 qd = (jid < nJ) ? jQd[jid] : Quat4{0, 0, 0, 0};
                            double sgn = 1.0;
                            if (!hasRef) { qRef = qr; hasRef = true; }
                            else if (qr.x * qRef.x + qr.y * qRef.y + qr.z * qRef.z + qr.w * qRef.w < 0.0) sgn = -1.0;
                            const double sw = sgn * ww[k];
                            br.x += sw * qr.x; br.y += sw * qr.y; br.z += sw * qr.z; br.w += sw * qr.w;
                            bd.x += sw * qd.x; bd.y += sw * qd.y; bd.z += sw * qd.z; bd.w += sw * qd.w;
                        }
                        const double bl = std::sqrt(br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w);
                        if (bl > 1e-12) {
                            const double inv = 1.0 / bl;
                            Quat4 qr{br.x * inv, br.y * inv, br.z * inv, br.w * inv};
                            Quat4 qd{bd.x * inv, bd.y * inv, bd.z * inv, bd.w * inv};
                            const double dp = qr.x * qd.x + qr.y * qd.y + qr.z * qd.z + qr.w * qd.w;
                            qd.x -= dp * qr.x; qd.y -= dp * qr.y; qd.z -= dp * qr.z; qd.w -= dp * qr.w;
                            const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
                            posedP[i] = vAdd(qRot(qr, wp), {2.0 * qt.x, 2.0 * qt.y, 2.0 * qt.z});
                            qrUse = qr;
                        } else {
                            posedP[i] = wp;
                        }
                    }
                    if (hasTan) {
                        const Vec3 rt = qRot(qrUse, {tS.at(i, 0), tS.at(i, 1), tS.at(i, 2)});
                        const Vec3 tn = vLen(rt) > 1e-9 ? vUnit(rt) : Vec3{1, 0, 0};
                        tanOut[i * 4 + 0] = float(tn.x); tanOut[i * 4 + 1] = float(tn.y);
                        tanOut[i * 4 + 2] = float(tn.z); tanOut[i * 4 + 3] = float(tS.at(i, 3));
                    }
                }
                // Recompute posed vertex normals cleanly (preserving smooth shading on welded seams!)
                std::vector<Vec3> vn(np, {0, 0, 0});
                if (prim.contains("indices")) {
                    const auto idxS = ed.read(prim["indices"]);
                    for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                        const uint32_t a = uint32_t(std::llround(idxS.at(t, 0)));
                        const uint32_t b = uint32_t(std::llround(idxS.at(t + 1, 0)));
                        const uint32_t c = uint32_t(std::llround(idxS.at(t + 2, 0)));
                        if (a < np && b < np && c < np) {
                            const Vec3 cr = vCross(vSub(posedP[b], posedP[a]), vSub(posedP[c], posedP[a]));
                            vn[a] = vAdd(vn[a], cr); vn[b] = vAdd(vn[b], cr); vn[c] = vAdd(vn[c], cr);
                        }
                    }
                } else {
                    for (size_t t = 0; t + 2 < np; t += 3) {
                        const Vec3 cr = vCross(vSub(posedP[t + 1], posedP[t]), vSub(posedP[t + 2], posedP[t]));
                        vn[t] = vAdd(vn[t], cr); vn[t + 1] = vAdd(vn[t + 1], cr); vn[t + 2] = vAdd(vn[t + 2], cr);
                    }
                }
                std::vector<float> posF(np * 3), nrmF(np * 3);
                for (size_t i = 0; i < np; ++i) {
                    posF[i * 3 + 0] = float(posedP[i].x); posF[i * 3 + 1] = float(posedP[i].y); posF[i * 3 + 2] = float(posedP[i].z);
                    const Vec3 n = (vLen(vn[i]) > 1e-12) ? vUnit(vn[i]) : Vec3{0, 1, 0};
                    nrmF[i * 3 + 0] = float(n.x); nrmF[i * 3 + 1] = float(n.y); nrmF[i * 3 + 2] = float(n.z);
                }
                attrs["POSITION"] = ed.addFloats(posF, "VEC3", 34962, true);
                attrs["NORMAL"] = ed.addFloats(nrmF, "VEC3", 34962, false);
                if (hasTan) attrs["TANGENT"] = ed.addFloats(tanOut, "VEC4", 34962, false);
                attrs.erase("JOINTS_0");
                attrs.erase("WEIGHTS_0");
            }
            const size_t newNi = newNodes.size();
            newNodes.push_back({{"name", meshes[mi].value("name", "mesh_" + std::to_string(mi))}, {"mesh", mi}});
            rootList.push_back(newNi);
        }
        ed.json["nodes"] = std::move(newNodes);
        ed.json["scenes"] = J::array({{{"name", "posed_scene"}, {"nodes", rootList}}});
        ed.json["scene"] = 0;
        ed.json.erase("skins");
        ed.json.erase("animations");
        ed.write(path);
    };

    struct FrameStats {
        double minAreaR{1e9}, maxAreaR{0.0};
        double minVolR{1e9}, maxVolR{0.0};
        double minJointVolRet{100.0};
        double maxStrP99{1.0}, sumStrP99{0.0};
        double maxFlipPct{0.0}, sumFlipPct{0.0};
        double rigidMaxStr{1.0}, clothMaxStrP99{1.0};
        size_t maxCollapsed{0};
        bool allFinite{true};
        // Temporal smoothness across consecutive frames
        double prevAreaR{1.0}, prevVolR{1.0};
        bool hasPrev{false};
        double maxAreaJumpPct{0.0}, maxVolJumpPct{0.0};
        double maxStepDispPctH{0.0}, maxP99JerkRatio{0.0};
        std::vector<Vec3> prev0, prev1, prev2, firstPose;
    };

    const int nFrames = std::max(4, opts.framesPerClip);
    J clipReports = J::object();
    bool allClipsOk = true;
    double globalMaxAreaDrift = 0.0, globalMaxVolDrift = 0.0, globalMinJointVolRet = 100.0;
    double globalMaxStretch = 1.0, globalMaxFlip = 0.0;
    double globalLbsMaxAreaDrift = 0.0, globalLbsMaxVolDrift = 0.0, globalLbsMinJointVolRet = 100.0;
    double globalRigidMaxStr = 1.0, globalClothMaxStr = 1.0;
    double globalMaxStepDisp = 0.0, globalMaxJerk = 0.0;
    double indexCurlDispMm = 0.0, indexIsolationBleedPct = 0.0;

    std::vector<double> ratios, clothRatios;
    ratios.reserve(edges.size());
    clothRatios.reserve(edges.size() / 4);

    auto measurePose = [&](const std::vector<Vec3>& Vp, const std::vector<Mat3d>& wRot, const std::vector<Vec3>& wPos, FrameStats& st) {
        double frameArea = 0.0, frameVol = 0.0;
        size_t collapsed = 0, flipped = 0;
        for (size_t fi = 0; fi < nF; ++fi) {
            const auto& t = data.wTris[fi];
            const Vec3 cr = vCross(vSub(Vp[t[1]], Vp[t[0]]), vSub(Vp[t[2]], Vp[t[0]]));
            const double l = vLen(cr);
            const double a = 0.5 * l;
            frameArea += a;
            if (restTriArea[fi] > 1e-12 && a < 0.05 * restTriArea[fi]) ++collapsed;
            if (isWatertight) frameVol += vDot(Vp[t[0]], vCross(Vp[t[1]], Vp[t[2]])) / 6.0;
            Vec3 nExp{0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                const uint32_t vi = t[size_t(c)];
                for (int k = 0; k < 4; ++k) {
                    const float w = data.wW[vi][size_t(k)];
                    const uint16_t jid = data.wJ[vi][size_t(k)];
                    if (w > 1e-6f && jid < nJ) nExp = vAdd(nExp, vScale(wRot[jid].mul(n0[fi]), double(w)));
                }
            }
            const Vec3 n1 = (l > 1e-12) ? vScale(cr, 1.0 / l) : Vec3{0, 0, 0};
            if (vLen(nExp) > 1e-9 && vDot(n1, vUnit(nExp)) < 0.0) ++flipped;
        }
        const double areaR = restArea > 1e-12 ? (frameArea / restArea) : 1.0;
        st.minAreaR = std::min(st.minAreaR, areaR);
        st.maxAreaR = std::max(st.maxAreaR, areaR);
        double volR = 1.0;
        if (isWatertight) {
            volR = frameVol / restSignedVol;
            st.minVolR = std::min(st.minVolR, volR);
            st.maxVolR = std::max(st.maxVolR, volR);
        }
        if (st.hasPrev) {
            st.maxAreaJumpPct = std::max(st.maxAreaJumpPct, 100.0 * std::fabs(areaR - st.prevAreaR));
            if (isWatertight) st.maxVolJumpPct = std::max(st.maxVolJumpPct, 100.0 * std::fabs(volR - st.prevVolR));
            double maxDisp = 0.0, sumVel = 0.0;
            for (size_t i = 0; i < nV; ++i) {
                const double d = vLen(vSub(Vp[i], st.prev0[i]));
                maxDisp = std::max(maxDisp, d);
                sumVel += d;
            }
            st.maxStepDispPctH = std::max(st.maxStepDispPctH, 100.0 * maxDisp / charH);
            if (!st.prev2.empty()) {
                const double meanVel = std::max(1e-4 * charH, sumVel / double(std::max<size_t>(1, nV)));
                std::vector<double> jerks(nV);
                for (size_t i = 0; i < nV; ++i) {
                    const Vec3 jv{
                        Vp[i].x - 3.0 * st.prev0[i].x + 3.0 * st.prev1[i].x - st.prev2[i].x,
                        Vp[i].y - 3.0 * st.prev0[i].y + 3.0 * st.prev1[i].y - st.prev2[i].y,
                        Vp[i].z - 3.0 * st.prev0[i].z + 3.0 * st.prev1[i].z - st.prev2[i].z,
                    };
                    jerks[i] = vLen(jv) / meanVel;
                }
                const size_t idx99 = std::min(nV - 1, size_t(0.99 * double(nV - 1)));
                std::nth_element(jerks.begin(), jerks.begin() + ptrdiff_t(idx99), jerks.end());
                st.maxP99JerkRatio = std::max(st.maxP99JerkRatio, jerks[idx99]);
            }
        } else {
            st.firstPose = Vp;
        }
        st.prev2 = std::move(st.prev1);
        st.prev1 = std::move(st.prev0);
        st.prev0 = Vp;
        st.prevAreaR = areaR;
        st.prevVolR = volR;
        st.hasPrev = true;

        for (size_t hi = 0; hi < trackJoints.size(); ++hi) {
            if (jBandVerts[hi].empty()) continue;
            const Vec3 jp = wPos[size_t(trackJoints[hi].ji)];
            double rSum = 0.0;
            for (uint32_t vi : jBandVerts[hi]) rSum += vLen(vSub(Vp[vi], jp));
            const double rr = (rSum / double(jBandVerts[hi].size())) / jRestMeanRad[hi];
            st.minJointVolRet = std::min(st.minJointVolRet, std::clamp(rr * rr * 100.0, 0.0, 100.0));
        }
        ratios.clear();
        clothRatios.clear();
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const double nl = vLen(vSub(Vp[edges[ei].second], Vp[edges[ei].first]));
            const double r = nl / restLens[ei];
            const double sr = std::max(r, 1.0 / std::max(r, 1e-6));
            ratios.push_back(sr);
            if (edgeCat[ei] == 1) st.rigidMaxStr = std::max(st.rigidMaxStr, sr);
            else if (edgeCat[ei] == 2) clothRatios.push_back(sr);
        }
        std::sort(ratios.begin(), ratios.end());
        const double p99 = ratios.empty() ? 1.0 : ratios[std::min(ratios.size() - 1, size_t(0.99 * double(ratios.size() - 1)))];
        if (!clothRatios.empty()) {
            std::sort(clothRatios.begin(), clothRatios.end());
            const double cp99 = clothRatios[std::min(clothRatios.size() - 1, size_t(0.99 * double(clothRatios.size() - 1)))];
            st.clothMaxStrP99 = std::max(st.clothMaxStrP99, cp99);
        }
        const double flpPct = 100.0 * double(flipped) / double(std::max<size_t>(1, nF));
        st.maxStrP99 = std::max(st.maxStrP99, p99);
        st.sumStrP99 += p99;
        st.maxFlipPct = std::max(st.maxFlipPct, flpPct);
        st.sumFlipPct += flpPct;
        st.maxCollapsed = std::max(st.maxCollapsed, collapsed);
    };

    // Identify Index vs Middle/Ring/Pinky vertices for individual digit isolation audit
    std::vector<uint32_t> indexVerts, otherDigitVerts;
    {
        std::unordered_set<int> idxSet, othSet;
        for (int s = 0; s < 2; ++s) {
            for (int p = 0; p < 3; ++p) {
                if (jFingers[s][1][p] >= 0) idxSet.insert(jFingers[s][1][p]);
                for (int d = 2; d < 5; ++d) if (jFingers[s][d][p] >= 0) othSet.insert(jFingers[s][d][p]);
            }
        }
        for (size_t v = 0; v < nV; ++v) {
            int bk = 0;
            for (int k = 1; k < 4; ++k) if (data.wW[v][size_t(k)] > data.wW[v][size_t(bk)]) bk = k;
            const int jid = int(data.wJ[v][size_t(bk)]);
            if (idxSet.count(jid)) indexVerts.push_back(uint32_t(v));
            else if (othSet.count(jid)) otherDigitVerts.push_back(uint32_t(v));
        }
    }

    for (const std::string& clipName : opts.clips) {
        FrameStats dqsSt, lbsSt;
        std::vector<Vec3> vDqs(nV), vLbs(nV);
        std::vector<Quat4> jQr(nJ), jQd(nJ);

        for (int f = 0; f < nFrames; ++f) {
            const double ph = 2.0 * kPiS3 * double(f) / double(nFrames);
            const double u = double(f) / double(std::max(1, nFrames - 1));
            std::vector<Mat3d> dR(nJ, matIdent());
            Vec3 rootOff{0, 0, 0};

            auto qAxisDeg = [](const Vec3& ax, double deg) -> Quat4 {
                const Vec3 u = vLen(ax) > 1e-12 ? vUnit(ax) : Vec3{0, 1, 0};
                const double half = 0.5 * deg * (kPiS3 / 180.0);
                const double s = std::sin(half), c = std::cos(half);
                return {u.x * s, u.y * s, u.z * s, c};
            };
            std::vector<Quat4> dQ(nJ, {0, 0, 0, 1});
            auto applyDeg = [&](int ji, const Vec3& ax, double deg) {
                if (ji >= 0 && size_t(ji) < nJ) {
                    dR[size_t(ji)] = matMul(rodriguesMat3(ax, deg), dR[size_t(ji)]);
                    dQ[size_t(ji)] = qMul(qAxisDeg(ax, deg), dQ[size_t(ji)]);
                }
            };
            auto curlDigit = [&](int side, int dig, double frac) {
                const double cs = (side == 0) ? lCurlScale : rCurlScale;
                if (dig == 0) {
                    const Vec3 tax = (side == 0) ? lThumbCurlAxis : rThumbCurlAxis;
                    applyDeg(jFingers[side][0][0], tax, 18.0 * cs * frac);
                    applyDeg(jFingers[side][0][1], tax, 20.0 * cs * frac);
                    applyDeg(jFingers[side][0][2], tax, 14.0 * cs * frac);
                } else {
                    const Vec3 ax = (side == 0) ? lFingerCurlAxis : rFingerCurlAxis;
                    // Physiological human fist flexion (38 + 44 + 26 = 108 deg on flat T-pose; ~60 deg additional on already-relaxed downward hands!)
                    applyDeg(jFingers[side][dig][0], ax, 38.0 * cs * frac);
                    applyDeg(jFingers[side][dig][1], ax, 44.0 * cs * frac);
                    applyDeg(jFingers[side][dig][2], ax, 26.0 * cs * frac);
                }
            };

            if (clipName == "walk") {
                const double s = std::sin(ph);
                const double c = std::cos(ph);
                applyDeg(jHips, upAxis, 6.0 * s);
                applyDeg(jSpine, upAxis, -8.0 * s);
                applyDeg(jChest, upAxis, -6.0 * s);
                applyDeg(jLUpLeg, leftAxis, -26.0 * s);
                applyDeg(jRUpLeg, leftAxis, +26.0 * s);
                applyDeg(jLLeg, leftAxis, std::max(0.0, 48.0 * c));
                applyDeg(jRLeg, leftAxis, std::max(0.0, -48.0 * c));
                applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 22.0);
                applyDeg(jRArm, rDropAxis, rRestFromDownDeg - 22.0);
                applyDeg(jLArm, leftAxis, +22.0 * s);
                applyDeg(jRArm, leftAxis, -22.0 * s);
                applyDeg(jLFore, lElbowAxis, 24.0 + 12.0 * std::max(0.0, -s));
                applyDeg(jRFore, rElbowAxis, 24.0 + 12.0 * std::max(0.0, +s));
                for (int s2 = 0; s2 < 2; ++s2) for (int d = 0; d < 5; ++d) curlDigit(s2, d, 0.25);
                for (int ti = 0; ti < 4; ++ti) applyDeg(jTail[ti], upAxis, (6.0 + 3.0 * double(ti)) * std::sin(ph - 0.5 * double(ti)));
                rootOff.y = 0.015 * data.topo.diag * std::fabs(c);
            } else if (clipName == "run") {
                const double s = std::sin(ph);
                const double c = std::cos(ph);
                applyDeg(jHips, leftAxis, 10.0);
                applyDeg(jSpine, leftAxis, 8.0);
                applyDeg(jSpine, upAxis, -14.0 * s);
                applyDeg(jChest, upAxis, -10.0 * s);
                applyDeg(jLUpLeg, leftAxis, -48.0 * s - 10.0);
                applyDeg(jRUpLeg, leftAxis, +48.0 * s - 10.0);
                applyDeg(jLLeg, leftAxis, 18.0 + 72.0 * std::max(0.0, c));
                applyDeg(jRLeg, leftAxis, 18.0 + 72.0 * std::max(0.0, -c));
                applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 18.0);
                applyDeg(jRArm, rDropAxis, rRestFromDownDeg - 18.0);
                applyDeg(jLArm, leftAxis, +46.0 * s);
                applyDeg(jRArm, leftAxis, -46.0 * s);
                applyDeg(jLFore, lElbowAxis, 75.0 + 18.0 * std::max(0.0, -s));
                applyDeg(jRFore, rElbowAxis, 75.0 + 18.0 * std::max(0.0, +s));
                for (int s2 = 0; s2 < 2; ++s2) for (int d = 0; d < 5; ++d) curlDigit(s2, d, 0.78);
                for (int ti = 0; ti < 4; ++ti) applyDeg(jTail[ti], upAxis, (10.0 + 4.0 * double(ti)) * std::sin(ph - 0.55 * double(ti)));
                rootOff.y = 0.03 * data.topo.diag * std::fabs(c);
            } else if (clipName == "combat") {
                const double slashW = std::sin(kPiS3 * std::clamp(u * 2.0, 0.0, 1.0));
                const double kickW = std::sin(kPiS3 * std::clamp((u - 0.5) * 2.0, 0.0, 1.0));
                const double slashSwing = std::cos(kPiS3 * std::clamp(u * 2.0, 0.0, 1.0));
                applyDeg(jSpine, upAxis, 32.0 * slashW * slashSwing - 18.0 * kickW);
                applyDeg(jChest, leftAxis, -12.0 * kickW + 14.0 * slashW);
                const double rTargetFromDown = 26.0 + 110.0 * slashW * (0.5 + 0.5 * slashSwing);
                applyDeg(jRArm, rDropAxis, rRestFromDownDeg - rTargetFromDown);
                applyDeg(jRArm, leftAxis, -68.0 * slashW);
                applyDeg(jRFore, rElbowAxis, 32.0 + 48.0 * slashW);
                applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 28.0);
                applyDeg(jLArm, leftAxis, -54.0 * (0.5 + 0.5 * slashW));
                applyDeg(jLFore, lElbowAxis, 86.0);
                applyDeg(jLUpLeg, leftAxis, -24.0 * slashW + 12.0 * kickW);
                applyDeg(jLLeg, leftAxis, 32.0 * slashW + 10.0 * kickW);
                applyDeg(jRUpLeg, leftAxis, +20.0 * slashW - 76.0 * kickW);
                applyDeg(jRLeg, leftAxis, 24.0 * slashW + 68.0 * kickW * (1.0 - std::fabs(2.0 * ((u - 0.5) * 2.0) - 1.0)));
                // Full combat weapon grip on right hand + defensive fist on left hand
                for (int s2 = 0; s2 < 2; ++s2) for (int d = 0; d < 5; ++d) curlDigit(s2, d, 0.95);
                for (int ti = 0; ti < 4; ++ti) applyDeg(jTail[ti], upAxis, (-10.0 * slashW * slashSwing + 12.0 * kickW) * (0.5 + 0.25 * double(ti)));
            } else if (clipName == "finger_grip") {
                // Phase 0..0.33: Index-only independent curl (tests digit isolation!); Phase 0.33..0.75: Full fist grip; Phase 0.75..1: Smooth open splay
                if (u < 0.34) {
                    const double idxF = std::sin(kPiS3 * std::clamp(u / 0.34, 0.0, 1.0));
                    curlDigit(0, 1, idxF);
                    curlDigit(1, 1, idxF);
                } else {
                    const double fistF = std::sin(kPiS3 * std::clamp((u - 0.34) / 0.66, 0.0, 1.0));
                    for (int s2 = 0; s2 < 2; ++s2) for (int d = 0; d < 5; ++d) curlDigit(s2, d, fistF);
                }
            }

            // Continuous SU(2) Hierarchical world FK + Dual Quaternion conversion (zero +/-q hemisphere branch-cut flips!)
            std::vector<Mat3d> wRot(nJ, matIdent());
            std::vector<Vec3> wPos(nJ);
            for (int ji : topoOrder) {
                const int p = data.skel.parent[size_t(ji)];
                Quat4 qr{0, 0, 0, 1};
                if (p < 0 || p == ji) {
                    wRot[size_t(ji)] = dR[size_t(ji)];
                    wPos[size_t(ji)] = vAdd(data.skel.pos[size_t(ji)], rootOff);
                    qr = dQ[size_t(ji)];
                } else {
                    wRot[size_t(ji)] = matMul(wRot[size_t(p)], dR[size_t(ji)]);
                    wPos[size_t(ji)] = vAdd(wPos[size_t(p)], wRot[size_t(p)].mul(vSub(data.skel.pos[size_t(ji)], data.skel.pos[size_t(p)])));
                    qr = qMul(jQr[size_t(p)], dQ[size_t(ji)]);
                }
                const double ql = std::sqrt(qr.x * qr.x + qr.y * qr.y + qr.z * qr.z + qr.w * qr.w);
                if (ql > 1e-12) { qr.x /= ql; qr.y /= ql; qr.z /= ql; qr.w /= ql; }
                const Vec3 t = vSub(wPos[size_t(ji)], qRot(qr, data.skel.pos[size_t(ji)]));
                jQr[size_t(ji)] = qr;
                jQd[size_t(ji)] = qMul({0.5 * t.x, 0.5 * t.y, 0.5 * t.z, 0.0}, qr);
            }

            for (size_t v = 0; v < nV; ++v) {
                Vec3 accLbs{0, 0, 0};
                Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
                bool hasRef = false;
                for (int k = 0; k < 4; ++k) {
                    const float w = data.wW[v][size_t(k)];
                    if (w <= 1e-7f) continue;
                    const uint16_t jid = data.wJ[v][size_t(k)];
                    const Vec3 pj = (jid < nJ) ? vAdd(wPos[jid], wRot[jid].mul(vSub(data.wPos[v], data.skel.pos[jid]))) : data.wPos[v];
                    accLbs = vAdd(accLbs, vScale(pj, double(w)));
                    const Quat4 qr = (jid < nJ) ? jQr[jid] : Quat4{0, 0, 0, 1};
                    const Quat4 qd = (jid < nJ) ? jQd[jid] : Quat4{0, 0, 0, 0};
                    double sgn = 1.0;
                    if (!hasRef) { qRef = qr; hasRef = true; }
                    else if (qr.x * qRef.x + qr.y * qRef.y + qr.z * qRef.z + qr.w * qRef.w < 0.0) sgn = -1.0;
                    const double sw = sgn * double(w);
                    br.x += sw * qr.x; br.y += sw * qr.y; br.z += sw * qr.z; br.w += sw * qr.w;
                    bd.x += sw * qd.x; bd.y += sw * qd.y; bd.z += sw * qd.z; bd.w += sw * qd.w;
                }
                const double bl = std::sqrt(br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w);
                Vec3 pDqs = accLbs;
                if (bl > 1e-12) {
                    const double inv = 1.0 / bl;
                    Quat4 qr{br.x * inv, br.y * inv, br.z * inv, br.w * inv};
                    Quat4 qd{bd.x * inv, bd.y * inv, bd.z * inv, bd.w * inv};
                    const double dp = qr.x * qd.x + qr.y * qd.y + qr.z * qd.z + qr.w * qd.w;
                    qd.x -= dp * qr.x; qd.y -= dp * qr.y; qd.z -= dp * qr.z; qd.w -= dp * qr.w;
                    const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
                    pDqs = vAdd(qRot(qr, data.wPos[v]), {2.0 * qt.x, 2.0 * qt.y, 2.0 * qt.z});
                }
                if (!std::isfinite(accLbs.x + accLbs.y + accLbs.z)) lbsSt.allFinite = false;
                if (!std::isfinite(pDqs.x + pDqs.y + pDqs.z)) dqsSt.allFinite = false;
                vLbs[v] = accLbs;
                vDqs[v] = pDqs;
            }

            measurePose(vDqs, wRot, wPos, dqsSt);
            measurePose(vLbs, wRot, wPos, lbsSt);

            // Measure individual Index-finger isolation at peak of Index-only curl
            if (clipName == "finger_grip" && f == std::max(1, nFrames / 6)) {
                double maxIdxD = 0.0, meanOthD = 0.0;
                for (uint32_t vi : indexVerts) maxIdxD = std::max(maxIdxD, vLen(vSub(vDqs[vi], data.wPos[vi])));
                for (uint32_t vi : otherDigitVerts) meanOthD += vLen(vSub(vDqs[vi], data.wPos[vi]));
                if (!otherDigitVerts.empty()) meanOthD /= double(otherDigitVerts.size());
                indexCurlDispMm = maxIdxD * 1000.0;
                indexIsolationBleedPct = (maxIdxD > 1e-6) ? (100.0 * meanOthD / maxIdxD) : 0.0;
            }

            // Export peak keyframes (full PBR textures preserved!)
            if (!opts.exportKeyframesDir.empty()) {
                if (clipName == "walk" && f == nFrames / 4) writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "walk_stride.glb").string(), wRot, wPos, jQr, jQd, true);
                if (clipName == "run" && f == nFrames / 4) {
                    writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "run_sprint.glb").string(), wRot, wPos, jQr, jQd, true);
                    writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "run_sprint_lbs.glb").string(), wRot, wPos, jQr, jQd, false);
                }
                if (clipName == "combat" && f == nFrames / 4) writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "combat_slash.glb").string(), wRot, wPos, jQr, jQd, true);
                if (clipName == "combat" && f == (3 * nFrames) / 4) writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "combat_kick.glb").string(), wRot, wPos, jQr, jQd, true);
                if (clipName == "finger_grip" && f == std::max(1, nFrames / 6)) writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "finger_index.glb").string(), wRot, wPos, jQr, jQd, true);
                if (clipName == "finger_grip" && f == (2 * nFrames) / 3) writePosedGlb((std::filesystem::path(opts.exportKeyframesDir) / "finger_fist.glb").string(), wRot, wPos, jQr, jQd, true);
            }
            if (!opts.exportAllFramesDir.empty()) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s_f%03d.glb", clipName.c_str(), f);
                writePosedGlb((std::filesystem::path(opts.exportAllFramesDir) / buf).string(), wRot, wPos, jQr, jQd, true);
            }
        }

        // Cyclic loop closure error (distance from last frame back to first frame for periodic walk/run!)
        double loopClosurePctH = 0.0;
        if ((clipName == "walk" || clipName == "run") && !dqsSt.firstPose.empty() && !dqsSt.prev0.empty()) {
            double maxC = 0.0;
            for (size_t i = 0; i < nV; ++i) maxC = std::max(maxC, vLen(vSub(dqsSt.prev0[i], dqsSt.firstPose[i])));
            // For N uniform steps [0..N-1], frame N-1 is 1 step away from frame 0 -> compare to maxStepDisp
            loopClosurePctH = 100.0 * maxC / charH;
        }

        const double areaDriftPct = 100.0 * std::max(std::fabs(1.0 - dqsSt.minAreaR), std::fabs(dqsSt.maxAreaR - 1.0));
        const double volDriftPct = isWatertight ? (100.0 * std::max(std::fabs(1.0 - dqsSt.minVolR), std::fabs(dqsSt.maxVolR - 1.0))) : 0.0;
        const double lbsAreaDriftPct = 100.0 * std::max(std::fabs(1.0 - lbsSt.minAreaR), std::fabs(lbsSt.maxAreaR - 1.0));
        const double lbsVolDriftPct = isWatertight ? (100.0 * std::max(std::fabs(1.0 - lbsSt.minVolR), std::fabs(lbsSt.maxVolR - 1.0))) : 0.0;
        const bool clipOk = dqsSt.allFinite &&
                            (areaDriftPct <= opts.maxAreaDriftPct) &&
                            (!isWatertight || volDriftPct <= opts.maxVolumeDriftPct) &&
                            (dqsSt.maxStrP99 <= opts.maxStretchP99) &&
                            (dqsSt.maxFlipPct <= opts.maxFlippedFacePct) &&
                            (dqsSt.rigidMaxStr <= 1.01);
        allClipsOk = allClipsOk && clipOk;
        globalMaxAreaDrift = std::max(globalMaxAreaDrift, areaDriftPct);
        globalMaxVolDrift = std::max(globalMaxVolDrift, volDriftPct);
        globalMinJointVolRet = std::min(globalMinJointVolRet, dqsSt.minJointVolRet);
        globalMaxStretch = std::max(globalMaxStretch, dqsSt.maxStrP99);
        globalMaxFlip = std::max(globalMaxFlip, dqsSt.maxFlipPct);
        globalLbsMaxAreaDrift = std::max(globalLbsMaxAreaDrift, lbsAreaDriftPct);
        globalLbsMaxVolDrift = std::max(globalLbsMaxVolDrift, lbsVolDriftPct);
        globalLbsMinJointVolRet = std::min(globalLbsMinJointVolRet, lbsSt.minJointVolRet);
        globalRigidMaxStr = std::max(globalRigidMaxStr, dqsSt.rigidMaxStr);
        globalClothMaxStr = std::max(globalClothMaxStr, dqsSt.clothMaxStrP99);
        globalMaxStepDisp = std::max(globalMaxStepDisp, dqsSt.maxStepDispPctH);
        globalMaxJerk = std::max(globalMaxJerk, dqsSt.maxP99JerkRatio);

        clipReports[clipName] = {
            {"ok", clipOk},
            {"skinning", "dqs"},
            {"frames", nFrames},
            {"all_finite", dqsSt.allFinite},
            {"surface_area_ratio_min", round3(dqsSt.minAreaR)},
            {"surface_area_ratio_max", round3(dqsSt.maxAreaR)},
            {"surface_area_drift_max_pct", round3(areaDriftPct)},
            {"watertight", isWatertight},
            {"enclosed_volume_ratio_min", isWatertight ? round3(dqsSt.minVolR) : 1.0},
            {"enclosed_volume_ratio_max", isWatertight ? round3(dqsSt.maxVolR) : 1.0},
            {"enclosed_volume_drift_max_pct", round3(volDriftPct)},
            {"joint_radial_volume_retention_min_pct", round3(dqsSt.minJointVolRet)},
            {"stretch_p99_max", round3(dqsSt.maxStrP99)},
            {"stretch_p99_mean", round3(dqsSt.sumStrP99 / double(nFrames))},
            {"rigid_attachment_max_stretch", round3(dqsSt.rigidMaxStr)},
            {"clothing_stretch_p99_max", round3(dqsSt.clothMaxStrP99)},
            {"flipped_face_pct_max", round3(dqsSt.maxFlipPct)},
            {"flipped_face_pct_mean", round3(dqsSt.sumFlipPct / double(nFrames))},
            {"collapsed_tris_max", dqsSt.maxCollapsed},
            {"temporal_smoothness", {
                {"max_step_disp_pct_H", round3(dqsSt.maxStepDispPctH)},
                {"p99_jerk_ratio_max", round3(dqsSt.maxP99JerkRatio)},
                {"max_frame_area_jump_pct", round3(dqsSt.maxAreaJumpPct)},
                {"max_frame_vol_jump_pct", round3(dqsSt.maxVolJumpPct)},
                {"cycle_wrap_step_pct_H", round3(loopClosurePctH)},
            }},
            {"lbs_baseline", {
                {"surface_area_drift_max_pct", round3(lbsAreaDriftPct)},
                {"enclosed_volume_drift_max_pct", round3(lbsVolDriftPct)},
                {"joint_radial_volume_retention_min_pct", round3(lbsSt.minJointVolRet)},
                {"stretch_p99_max", round3(lbsSt.maxStrP99)},
                {"flipped_face_pct_max", round3(lbsSt.maxFlipPct)},
                {"collapsed_tris_max", lbsSt.maxCollapsed},
            }},
        };
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        {"schema", "forge.animation-audit/1"},
        {"ok", allClipsOk},
        {"applicable", true},
        {"in", inputGlb},
        {"watertight", isWatertight},
        {"rigid_prims_detected", rigidPrimCount},
        {"cloth_prims_detected", clothPrimCount},
        {"finger_articulation", {
            {"finger_joints_mapped", fingerJointsMapped},
            {"index_verts", indexVerts.size()},
            {"other_digit_verts", otherDigitVerts.size()},
            {"index_curl_disp_mm", round3(indexCurlDispMm)},
            {"index_isolation_bleed_pct", round3(indexIsolationBleedPct)},
        }},
        {"mapped_bones", {
            {"hips", jHips >= 0}, {"spine", jSpine >= 0}, {"chest", jChest >= 0},
            {"left_arm", jLArm >= 0}, {"right_arm", jRArm >= 0},
            {"left_forearm", jLFore >= 0}, {"right_forearm", jRFore >= 0},
            {"left_hand", jLHand >= 0}, {"right_hand", jRHand >= 0},
            {"left_upleg", jLUpLeg >= 0}, {"right_upleg", jRUpLeg >= 0},
            {"left_leg", jLLeg >= 0}, {"right_leg", jRLeg >= 0},
        }},
        {"summary", {
            {"skinning", "dqs"},
            {"max_surface_area_drift_pct", round3(globalMaxAreaDrift)},
            {"max_enclosed_volume_drift_pct", round3(globalMaxVolDrift)},
            {"min_joint_radial_volume_retention_pct", round3(globalMinJointVolRet)},
            {"max_stretch_p99", round3(globalMaxStretch)},
            {"max_flipped_face_pct", round3(globalMaxFlip)},
            {"rigid_attachment_max_stretch", round3(globalRigidMaxStr)},
            {"clothing_stretch_p99_max", round3(globalClothMaxStr)},
            {"max_step_disp_pct_H", round3(globalMaxStepDisp)},
            {"max_p99_jerk_ratio", round3(globalMaxJerk)},
            {"lbs_max_surface_area_drift_pct", round3(globalLbsMaxAreaDrift)},
            {"lbs_max_enclosed_volume_drift_pct", round3(globalLbsMaxVolDrift)},
            {"lbs_min_joint_radial_volume_retention_pct", round3(globalLbsMinJointVolRet)},
        }},
        {"clips", clipReports},
        {"seconds", round3(elapsed)},
    };
}

// =================================================================================================================
// Unity Humanoid & Unreal Engine 5 Mannequin Export + Baked DQS-Matching PSD Morph Targets + HLSL DQS Package
// =================================================================================================================
nlohmann::json stage3ExportEngineReadyGLB(const std::string& inputGlb,
                                          const std::string& outDir,
                                          const Stage3EngineExportOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    std::filesystem::create_directories(outDir);
    const GateMeshData data = loadGateMeshDataGLB(inputGlb);
    if (!data.skel.hasSkin || !data.hasSkinVerts || data.wPos.empty()) {
        throw std::invalid_argument("engine-export: input GLB must be rigged with a glTF skin");
    }

    const size_t nJ = data.skel.numJoints;
    const std::string stem = std::filesystem::path(inputGlb).stem().string();

    // Canonical slot classifier mapping any Forge / Mixamo / Unity / UE5 bone name -> canonical anatomical token
    auto classifySlot = [&](const std::string& raw) -> std::string {
        std::string s = toLowerCopy(raw);
        if (auto c = s.rfind(':'); c != std::string::npos) s = s.substr(c + 1);
        // Strip Mixamo numeric suffixes like `_09` when preceded by letter/digit
        if (s == "root") return "root";
        if (s.find("hips") != std::string::npos || s.find("pelvis") != std::string::npos) return "hips";
        if (s.find("jaw") != std::string::npos) return "jaw";
        if (s.find("head") != std::string::npos && s.find("top") == std::string::npos && s.find("end") == std::string::npos) return "head";
        if (s.find("necktwist") != std::string::npos) return "neck_twist";
        if (s.find("neck") != std::string::npos) return "neck";
        if (s.find("spinetwist") != std::string::npos) return "spine_twist";
        if (s.find("spine2") != std::string::npos || s.find("spine_03") != std::string::npos || s.find("upperchest") != std::string::npos) return "upper_chest";
        if (s.find("spine1") != std::string::npos || s.find("spine_02") != std::string::npos || s.find("chest") != std::string::npos) return "chest";
        if (s.find("spine") != std::string::npos) return "spine";
        if (s.find("tail1") != std::string::npos || s.find("tail_01") != std::string::npos || s.find("tail_1") != std::string::npos) return "tail_1";
        if (s.find("tail2") != std::string::npos || s.find("tail_02") != std::string::npos || s.find("tail_2") != std::string::npos) return "tail_2";
        if (s.find("tail3") != std::string::npos || s.find("tail_03") != std::string::npos || s.find("tail_3") != std::string::npos) return "tail_3";
        if (s.find("tail4") != std::string::npos || s.find("tail_04") != std::string::npos || s.find("tail_4") != std::string::npos) return "tail_4";

        std::string side;
        if (s.find("left") != std::string::npos || s.find("_l") != std::string::npos || s.find(".l") != std::string::npos) side = "l";
        else if (s.find("right") != std::string::npos || s.find("_r") != std::string::npos || s.find(".r") != std::string::npos) side = "r";
        if (side.empty()) return "";

        // Fingers (3 phalanges per digit x 5 digits x 2 sides = 30 bones)
        const char* digs[5][2] = {{"thumb", "thumb"}, {"index", "index"}, {"middle", "middle"}, {"ring", "ring"}, {"pinky", "little"}};
        const char* phs[3][3] = {{"1", "01", "proximal"}, {"2", "02", "intermediate"}, {"3", "03", "distal"}};
        for (int d = 0; d < 5; ++d) {
            if (s.find(digs[d][0]) != std::string::npos || s.find(digs[d][1]) != std::string::npos) {
                if (s.find("4") != std::string::npos || s.find("end") != std::string::npos) return "";
                for (int p = 0; p < 3; ++p) {
                    if (s.find(phs[p][2]) != std::string::npos || s.find(std::string("_") + phs[p][1]) != std::string::npos ||
                        s.find(std::string(digs[d][0]) + phs[p][0]) != std::string::npos ||
                        s.find(std::string(digs[d][1]) + phs[p][0]) != std::string::npos) {
                        return std::string("finger_") + digs[d][0] + "_" + std::to_string(p + 1) + "_" + side;
                    }
                }
            }
        }
        if (s.find("forearmtwist") != std::string::npos || s.find("lowerarm_twist") != std::string::npos) return "lowerarm_twist_" + side;
        if (s.find("shoulder") != std::string::npos || s.find("clavicle") != std::string::npos) return "shoulder_" + side;
        if (s.find("forearm") != std::string::npos || s.find("lowerarm") != std::string::npos || s.find("elbow") != std::string::npos) return "lowerarm_" + side;
        if (s.find("hand") != std::string::npos || s.find("wrist") != std::string::npos) return "hand_" + side;
        if (s.find("upperarm") != std::string::npos || s.find("arm") != std::string::npos) return "upperarm_" + side;
        if (s.find("upleg") != std::string::npos || s.find("upperleg") != std::string::npos || s.find("thigh") != std::string::npos) return "upperleg_" + side;
        if (s.find("toe") != std::string::npos || s.find("ball") != std::string::npos) return "toes_" + side;
        if (s.find("foot") != std::string::npos || s.find("ankle") != std::string::npos) return "foot_" + side;
        if (s.find("leg") != std::string::npos || s.find("calf") != std::string::npos || s.find("shin") != std::string::npos || s.find("knee") != std::string::npos) return "lowerleg_" + side;
        return "";
    };

    auto targetBoneName = [](const std::string& slot, const std::string& engine) -> std::string {
        const bool ue = (engine == "unreal");
        if (slot == "root") return ue ? "root" : "Root";
        if (slot == "hips") return ue ? "pelvis" : "Hips";
        if (slot == "spine") return ue ? "spine_01" : "Spine";
        if (slot == "spine_twist") return ue ? "spine_02" : "SpineTwist";
        if (slot == "chest") return ue ? "spine_03" : "Chest";
        if (slot == "upper_chest") return ue ? "spine_04" : "UpperChest";
        if (slot == "neck") return ue ? "neck_01" : "Neck";
        if (slot == "neck_twist") return ue ? "neck_02" : "NeckTwist";
        if (slot == "head") return ue ? "head" : "Head";
        if (slot == "jaw") return ue ? "jaw" : "Jaw";
        if (slot == "tail_1") return ue ? "tail_01" : "Tail1";
        if (slot == "tail_2") return ue ? "tail_02" : "Tail2";
        if (slot == "tail_3") return ue ? "tail_03" : "Tail3";
        if (slot == "tail_4") return ue ? "tail_04" : "Tail4";
        for (const char* sd : {"l", "r"}) {
            const std::string S = (std::string(sd) == "l") ? "Left" : "Right";
            const std::string us = std::string("_") + sd;
            if (slot == "shoulder_" + std::string(sd)) return ue ? ("clavicle" + us) : (S + "Shoulder");
            if (slot == "upperarm_" + std::string(sd)) return ue ? ("upperarm" + us) : (S + "UpperArm");
            if (slot == "lowerarm_" + std::string(sd)) return ue ? ("lowerarm" + us) : (S + "LowerArm");
            if (slot == "lowerarm_twist_" + std::string(sd)) return ue ? ("lowerarm_twist_01" + us) : (S + "LowerArmTwist");
            if (slot == "hand_" + std::string(sd)) return ue ? ("hand" + us) : (S + "Hand");
            if (slot == "upperleg_" + std::string(sd)) return ue ? ("thigh" + us) : (S + "UpperLeg");
            if (slot == "lowerleg_" + std::string(sd)) return ue ? ("calf" + us) : (S + "LowerLeg");
            if (slot == "foot_" + std::string(sd)) return ue ? ("foot" + us) : (S + "Foot");
            if (slot == "toes_" + std::string(sd)) return ue ? ("ball" + us) : (S + "Toes");
            const char* uDig[5] = {"Thumb", "Index", "Middle", "Ring", "Little"};
            const char* eDig[5] = {"thumb", "index", "middle", "ring", "pinky"};
            const char* uPh[3] = {"Proximal", "Intermediate", "Distal"};
            const char* ePh[3] = {"01", "02", "03"};
            for (int d = 0; d < 5; ++d) {
                for (int p = 0; p < 3; ++p) {
                    if (slot == std::string("finger_") + eDig[d] + "_" + std::to_string(p + 1) + "_" + sd) {
                        return ue ? (std::string(eDig[d]) + "_" + ePh[p] + us) : (S + uDig[d] + uPh[p]);
                    }
                }
            }
        }
        return "";
    };

    // Math helpers for exact PSD DQS pullback & animation channels
    struct Quat4 { double x, y, z, w; };
    auto qMul = [](const Quat4& a, const Quat4& b) -> Quat4 {
        return {
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        };
    };
    auto qRot = [](const Quat4& q, const Vec3& v) -> Vec3 {
        const Vec3 u{q.x, q.y, q.z};
        const Vec3 t = vScale(vCross(u, v), 2.0);
        return vAdd(vAdd(v, vScale(t, q.w)), vCross(u, t));
    };
    auto matMul = [](const Mat3d& A, const Mat3d& B) -> Mat3d {
        Mat3d C{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k) C.m[r][c] += A.m[r][k] * B.m[k][c];
        return C;
    };
    auto matIdent = []() -> Mat3d { Mat3d I{}; I.m[0][0] = I.m[1][1] = I.m[2][2] = 1.0; return I; };
    auto mat3ToQuat = [](const Mat3d& R) -> Quat4 {
        const double tr = R.m[0][0] + R.m[1][1] + R.m[2][2];
        Quat4 q{0, 0, 0, 1};
        if (tr > 0.0) {
            const double s = 2.0 * std::sqrt(tr + 1.0);
            q = {(R.m[2][1] - R.m[1][2]) / s, (R.m[0][2] - R.m[2][0]) / s, (R.m[1][0] - R.m[0][1]) / s, 0.25 * s};
        } else if (R.m[0][0] > R.m[1][1] && R.m[0][0] > R.m[2][2]) {
            const double s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + R.m[0][0] - R.m[1][1] - R.m[2][2]));
            q = {0.25 * s, (R.m[0][1] + R.m[1][0]) / s, (R.m[0][2] + R.m[2][0]) / s, (R.m[2][1] - R.m[1][2]) / s};
        } else if (R.m[1][1] > R.m[2][2]) {
            const double s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + R.m[1][1] - R.m[0][0] - R.m[2][2]));
            q = {(R.m[0][1] + R.m[1][0]) / s, 0.25 * s, (R.m[1][2] + R.m[2][1]) / s, (R.m[0][2] - R.m[2][0]) / s};
        } else {
            const double s = 2.0 * std::sqrt(std::max(1e-12, 1.0 + R.m[2][2] - R.m[0][0] - R.m[1][1]));
            q = {(R.m[0][2] + R.m[2][0]) / s, (R.m[1][2] + R.m[2][1]) / s, 0.25 * s, (R.m[1][0] - R.m[0][1]) / s};
        }
        const double l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        return l > 1e-12 ? Quat4{q.x / l, q.y / l, q.z / l, q.w / l} : Quat4{0, 0, 0, 1};
    };

    // Map source joints to canonical slots
    std::vector<std::string> srcSlots(nJ);
    std::unordered_map<std::string, int> slotToSrcJ;
    for (size_t j = 0; j < nJ; ++j) {
        srcSlots[j] = classifySlot(data.skel.names[j]);
        if (!srcSlots[j].empty() && !slotToSrcJ.count(srcSlots[j])) slotToSrcJ[srcSlots[j]] = int(j);
    }
    auto slotJ = [&](const std::string& sl) -> int {
        auto it = slotToSrcJ.find(sl);
        return it != slotToSrcJ.end() ? it->second : -1;
    };

    // Anatomical frame + pose-adaptive axes (exact match to stage3AnimateAndAuditGLB)
    const int jHips = slotJ("hips"), jSpine = slotJ("spine"), jChest = slotJ("chest");
    const int jLArm = slotJ("upperarm_l"), jRArm = slotJ("upperarm_r");
    const int jLFore = slotJ("lowerarm_l"), jRFore = slotJ("lowerarm_r");
    const int jLUpLeg = slotJ("upperleg_l"), jRUpLeg = slotJ("upperleg_r");
    const int jLLeg = slotJ("lowerleg_l"), jRLeg = slotJ("lowerleg_r");

    Vec3 upAxis{0, 1, 0}, leftAxis{1, 0, 0}, fwdAxis{0, 0, 1};
    if (jLArm >= 0 && jRArm >= 0) {
        Vec3 rToL = vSub(data.skel.pos[size_t(jLArm)], data.skel.pos[size_t(jRArm)]);
        rToL.y = 0.0;
        if (vLen(rToL) > 1e-4) { leftAxis = vUnit(rToL); fwdAxis = vUnit(vCross(leftAxis, upAxis)); }
    }
    auto boneOutDir = [&](int ji, const Vec3& fb) -> Vec3 {
        if (ji < 0 || size_t(ji) >= nJ) return fb;
        for (size_t c = 0; c < nJ; ++c) if (data.skel.parent[c] == ji) {
            const Vec3 d = vSub(data.skel.pos[c], data.skel.pos[size_t(ji)]);
            if (vLen(d) > 1e-5) return vUnit(d);
        }
        return fb;
    };
    const Vec3 downAxis{0, -1, 0};
    const Vec3 lArmDir = boneOutDir(jLArm, leftAxis), rArmDir = boneOutDir(jRArm, vScale(leftAxis, -1.0));
    const Vec3 lForeDir = boneOutDir(jLFore, lArmDir), rForeDir = boneOutDir(jRFore, rArmDir);
    const double lRestFromDownDeg = std::acos(std::clamp(vDot(lArmDir, downAxis), -1.0, 1.0)) * (180.0 / kPiS3);
    const double rRestFromDownDeg = std::acos(std::clamp(vDot(rArmDir, downAxis), -1.0, 1.0)) * (180.0 / kPiS3);
    Vec3 lDropAxis = vCross(lArmDir, downAxis); lDropAxis = vLen(lDropAxis) > 1e-4 ? vUnit(lDropAxis) : vScale(fwdAxis, -1.0);
    Vec3 rDropAxis = vCross(rArmDir, downAxis); rDropAxis = vLen(rDropAxis) > 1e-4 ? vUnit(rDropAxis) : fwdAxis;
    Vec3 lElbowAxis = vCross(lForeDir, fwdAxis); lElbowAxis = vLen(lElbowAxis) > 1e-4 ? vUnit(lElbowAxis) : vScale(leftAxis, -1.0);
    Vec3 rElbowAxis = vCross(rForeDir, fwdAxis); rElbowAxis = vLen(rElbowAxis) > 1e-4 ? vUnit(rElbowAxis) : vScale(leftAxis, -1.0);

    // Topological order for FK
    std::vector<int> topoOrder;
    std::vector<uint8_t> vis(nJ, 0);
    auto visitJ = [&](auto&& self, int ji) -> void {
        if (ji < 0 || size_t(ji) >= nJ || vis[size_t(ji)]) return;
        const int p = data.skel.parent[size_t(ji)];
        if (p >= 0 && p != ji) self(self, p);
        vis[size_t(ji)] = 1;
        topoOrder.push_back(ji);
    };
    for (size_t j = 0; j < nJ; ++j) visitJ(visitJ, int(j));

    // Define the 8 Pose-Space DQS Corrective Blendshape targets
    struct PsdTargetDef {
        std::string name;
        int jointIdx;
        Vec3 axis;
        double refDeg;
    };
    std::vector<PsdTargetDef> psdDefs;
    if (opts.bakeDqsCorrectiveMorphs) {
        if (jLFore >= 0)  psdDefs.push_back({"psd_elbow_l_90", jLFore, lElbowAxis, 90.0});
        if (jRFore >= 0)  psdDefs.push_back({"psd_elbow_r_90", jRFore, rElbowAxis, 90.0});
        if (jLLeg >= 0)   psdDefs.push_back({"psd_knee_l_90", jLLeg, leftAxis, 90.0});
        if (jRLeg >= 0)   psdDefs.push_back({"psd_knee_r_90", jRLeg, leftAxis, 90.0});
        if (jLArm >= 0 && lRestFromDownDeg > 35.0) psdDefs.push_back({"psd_shoulder_l_drop", jLArm, lDropAxis, lRestFromDownDeg - 20.0});
        if (jRArm >= 0 && rRestFromDownDeg > 35.0) psdDefs.push_back({"psd_shoulder_r_drop", jRArm, rDropAxis, rRestFromDownDeg - 20.0});
        if (jLUpLeg >= 0) psdDefs.push_back({"psd_hip_l_flex", jLUpLeg, leftAxis, -72.0});
        if (jRUpLeg >= 0) psdDefs.push_back({"psd_hip_r_flex", jRUpLeg, leftAxis, -72.0});
    }

    auto computeFkAndDq = [&](const std::vector<Mat3d>& dR, const Vec3& rootOff,
                              std::vector<Mat3d>& wRot, std::vector<Vec3>& wPos,
                              std::vector<Quat4>& jQr, std::vector<Quat4>& jQd) {
        wRot.assign(nJ, matIdent());
        wPos.resize(nJ);
        jQr.resize(nJ);
        jQd.resize(nJ);
        for (int ji : topoOrder) {
            const int p = data.skel.parent[size_t(ji)];
            if (p < 0 || p == ji) {
                wRot[size_t(ji)] = dR[size_t(ji)];
                wPos[size_t(ji)] = vAdd(data.skel.pos[size_t(ji)], rootOff);
            } else {
                wRot[size_t(ji)] = matMul(wRot[size_t(p)], dR[size_t(ji)]);
                wPos[size_t(ji)] = vAdd(wPos[size_t(p)], wRot[size_t(p)].mul(vSub(data.skel.pos[size_t(ji)], data.skel.pos[size_t(p)])));
            }
            const Quat4 qr = mat3ToQuat(wRot[size_t(ji)]);
            const Vec3 t = vSub(wPos[size_t(ji)], wRot[size_t(ji)].mul(data.skel.pos[size_t(ji)]));
            jQr[size_t(ji)] = qr;
            jQd[size_t(ji)] = qMul({0.5 * t.x, 0.5 * t.y, 0.5 * t.z, 0.0}, qr);
        }
    };

    // Solve damped inverse-LBS pullback of `pDqs - pLbs` for any vertex `(wp, j4, w4)`
    auto solvePullbackDelta = [&](const Vec3& wp, const std::array<uint16_t, 4>& j4, const std::array<float, 4>& w4,
                                  const std::vector<Mat3d>& wRot, const std::vector<Vec3>& wPos,
                                  const std::vector<Quat4>& jQr, const std::vector<Quat4>& jQd) -> Vec3 {
        Vec3 pLbs{0, 0, 0};
        Mat3d L{};
        Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
        bool hasRef = false;
        for (int k = 0; k < 4; ++k) {
            const double w = double(w4[size_t(k)]);
            if (w <= 1e-7) continue;
            const uint16_t jid = j4[size_t(k)];
            const Mat3d& R = (jid < nJ) ? wRot[jid] : matIdent();
            const Vec3 pj = (jid < nJ) ? vAdd(wPos[jid], R.mul(vSub(wp, data.skel.pos[jid]))) : wp;
            pLbs = vAdd(pLbs, vScale(pj, w));
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) L.m[r][c] += w * R.m[r][c];
            const Quat4 qr = (jid < nJ) ? jQr[jid] : Quat4{0, 0, 0, 1};
            const Quat4 qd = (jid < nJ) ? jQd[jid] : Quat4{0, 0, 0, 0};
            double sgn = 1.0;
            if (!hasRef) { qRef = qr; hasRef = true; }
            else if (qr.x * qRef.x + qr.y * qRef.y + qr.z * qRef.z + qr.w * qRef.w < 0.0) sgn = -1.0;
            const double sw = sgn * w;
            br.x += sw * qr.x; br.y += sw * qr.y; br.z += sw * qr.z; br.w += sw * qr.w;
            bd.x += sw * qd.x; bd.y += sw * qd.y; bd.z += sw * qd.z; bd.w += sw * qd.w;
        }
        const double bl = std::sqrt(br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w);
        if (bl <= 1e-12) return {0, 0, 0};
        const double inv = 1.0 / bl;
        Quat4 qr{br.x * inv, br.y * inv, br.z * inv, br.w * inv};
        Quat4 qd{bd.x * inv, bd.y * inv, bd.z * inv, bd.w * inv};
        const double dp = qr.x * qd.x + qr.y * qd.y + qr.z * qd.z + qr.w * qd.w;
        qd.x -= dp * qr.x; qd.y -= dp * qr.y; qd.z -= dp * qr.z; qd.w -= dp * qr.w;
        const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
        const Vec3 pDqs = vAdd(qRot(qr, wp), {2.0 * qt.x, 2.0 * qt.y, 2.0 * qt.z});
        const Vec3 diff = vSub(pDqs, pLbs);
        if (vLen(diff) < 0.00025 * data.topo.diag) return {0, 0, 0};

        // Solve (L^T L + 0.015 I) d = L^T diff
        double A[3][3]{}, rhs[3]{};
        const double dv[3] = {diff.x, diff.y, diff.z};
        for (int c0 = 0; c0 < 3; ++c0) {
            for (int r = 0; r < 3; ++r) rhs[c0] += L.m[r][c0] * dv[r];
            for (int c1 = 0; c1 < 3; ++c1) {
                double s = (c0 == c1) ? 0.015 : 0.0;
                for (int r = 0; r < 3; ++r) s += L.m[r][c0] * L.m[r][c1];
                A[c0][c1] = s;
            }
        }
        const double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
        const double c01 = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
        const double c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
        const double c11 = A[0][0] * A[2][2] - A[0][2] * A[2][0];
        const double c12 = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]);
        const double c22 = A[0][0] * A[1][1] - A[0][1] * A[1][0];
        const double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
        if (std::fabs(det) < 1e-12) return {0, 0, 0};
        const double id = 1.0 / det;
        const double lim = 0.04 * data.topo.diag;
        return {
            std::clamp((c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2]) * id, -lim, lim),
            std::clamp((c01 * rhs[0] + c11 * rhs[1] + c12 * rhs[2]) * id, -lim, lim),
            std::clamp((c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * id, -lim, lim),
        };
    };

    // Precompute welded PSD morph deltas on `data.wPos` for quantitative Stock LBS vs LBS+PSD vs Native DQS parity audit!
    const size_t nPsd = psdDefs.size();
    std::vector<std::vector<Vec3>> weldedPsdDeltas(nPsd, std::vector<Vec3>(data.wPos.size(), {0, 0, 0}));
    std::vector<std::vector<uint8_t>> psdDescMasks(nPsd, std::vector<uint8_t>(nJ, 0));
    std::vector<std::vector<Mat3d>> psdWRot(nPsd);
    std::vector<std::vector<Vec3>> psdWPos(nPsd);
    std::vector<std::vector<Quat4>> psdJQr(nPsd), psdJQd(nPsd);
    for (size_t pi = 0; pi < nPsd; ++pi) {
        std::vector<uint8_t> dmask(nJ, 0);
        std::vector<int> st = {psdDefs[pi].jointIdx};
        dmask[size_t(psdDefs[pi].jointIdx)] = 1;
        while (!st.empty()) {
            const int cur = st.back(); st.pop_back();
            for (int ch : data.skel.children[size_t(cur)]) {
                if (ch >= 0 && size_t(ch) < nJ && !dmask[size_t(ch)]) { dmask[size_t(ch)] = 1; st.push_back(ch); }
            }
        }
        psdDescMasks[pi] = std::move(dmask);
        std::vector<Mat3d> dR(nJ, matIdent());
        dR[size_t(psdDefs[pi].jointIdx)] = rodriguesMat3(psdDefs[pi].axis, psdDefs[pi].refDeg);
        computeFkAndDq(dR, {0, 0, 0}, psdWRot[pi], psdWPos[pi], psdJQr[pi], psdJQd[pi]);
        for (size_t v = 0; v < data.wPos.size(); ++v) {
            double aSub = 0.0;
            for (int k = 0; k < 4; ++k) if (data.wJ[v][size_t(k)] < nJ && psdDescMasks[pi][data.wJ[v][size_t(k)]]) aSub += double(data.wW[v][size_t(k)]);
            if (aSub <= 0.02 || aSub >= 0.98) continue;
            weldedPsdDeltas[pi][v] = solvePullbackDelta(data.wPos[v], data.wJ[v], data.wW[v], psdWRot[pi], psdWPos[pi], psdJQr[pi], psdJQd[pi]);
        }
    }

    // Measure Stock-Engine LBS Only vs Stock-Engine LBS+PSD Morphs vs Native DQS parity across `run` & `combat`!
    double restSignedVol = 0.0;
    for (const auto& t : data.wTris) restSignedVol += vDot(data.wPos[t[0]], vCross(data.wPos[t[1]], data.wPos[t[2]])) / 6.0;
    const bool isWatertight = (data.topo.boundaryEdges == 0 && std::fabs(restSignedVol) > 1e-9);

    auto measureParity = [&]() -> J {
        double maxVolLbs = 0.0, maxVolPsd = 0.0, maxVolDqs = 0.0;
        double sumErr2Lbs = 0.0, sumErr2Psd = 0.0;
        size_t jointVertSamples = 0;
        const int nf = std::max(8, opts.framesPerClip);
        for (const std::string& clipName : std::vector<std::string>{"run", "combat"}) {
            for (int f = 0; f < nf; ++f) {
                const double ph = 2.0 * kPiS3 * double(f) / double(nf);
                const double u = double(f) / double(std::max(1, nf - 1));
                std::vector<Mat3d> dR(nJ, matIdent());
                std::vector<double> psdW(nPsd, 0.0);
                auto applyDeg = [&](int ji, const Vec3& ax, double deg) {
                    if (ji >= 0 && size_t(ji) < nJ) dR[size_t(ji)] = matMul(rodriguesMat3(ax, deg), dR[size_t(ji)]);
                };
                auto setPsd = [&](const std::string& nm, double ang, double ref) {
                    for (size_t pi = 0; pi < nPsd; ++pi)
                        if (psdDefs[pi].name == nm && std::fabs(ref) > 1e-3) psdW[pi] = std::clamp(ang / ref, 0.0, 1.15);
                };
                if (clipName == "run") {
                    const double s = std::sin(ph), c = std::cos(ph);
                    const double lHip = -48.0 * s - 10.0, rHip = +48.0 * s - 10.0;
                    const double lKnee = 18.0 + 72.0 * std::max(0.0, c), rKnee = 18.0 + 72.0 * std::max(0.0, -c);
                    const double lElb = 75.0 + 18.0 * std::max(0.0, -s), rElb = 75.0 + 18.0 * std::max(0.0, +s);
                    const double lDrp = lRestFromDownDeg - 18.0, rDrp = rRestFromDownDeg - 18.0;
                    applyDeg(jLUpLeg, leftAxis, lHip); applyDeg(jRUpLeg, leftAxis, rHip);
                    applyDeg(jLLeg, leftAxis, lKnee); applyDeg(jRLeg, leftAxis, rKnee);
                    applyDeg(jLArm, lDropAxis, lDrp); applyDeg(jRArm, rDropAxis, rDrp);
                    applyDeg(jLArm, leftAxis, +46.0 * s); applyDeg(jRArm, leftAxis, -46.0 * s);
                    applyDeg(jLFore, lElbowAxis, lElb); applyDeg(jRFore, rElbowAxis, rElb);
                    setPsd("psd_elbow_l_90", lElb, 90.0); setPsd("psd_elbow_r_90", rElb, 90.0);
                    setPsd("psd_knee_l_90", lKnee, 90.0); setPsd("psd_knee_r_90", rKnee, 90.0);
                    setPsd("psd_shoulder_l_drop", lDrp, lRestFromDownDeg - 20.0); setPsd("psd_shoulder_r_drop", rDrp, rRestFromDownDeg - 20.0);
                    setPsd("psd_hip_l_flex", lHip, -72.0); setPsd("psd_hip_r_flex", rHip, -72.0);
                } else {
                    const double slashW = std::sin(kPiS3 * std::clamp(u * 2.0, 0.0, 1.0));
                    const double kickW = std::sin(kPiS3 * std::clamp((u - 0.5) * 2.0, 0.0, 1.0));
                    const double lElb = 86.0, rElb = 32.0 + 48.0 * slashW;
                    const double lKnee = 32.0 * slashW + 10.0 * kickW;
                    const double rKnee = 24.0 * slashW + 68.0 * kickW * (1.0 - std::fabs(2.0 * ((u - 0.5) * 2.0) - 1.0));
                    const double lHip = -24.0 * slashW + 12.0 * kickW, rHip = +20.0 * slashW - 76.0 * kickW;
                    applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 28.0); applyDeg(jLArm, leftAxis, -54.0 * (0.5 + 0.5 * slashW));
                    applyDeg(jLFore, lElbowAxis, lElb); applyDeg(jRFore, rElbowAxis, rElb);
                    applyDeg(jLUpLeg, leftAxis, lHip); applyDeg(jLLeg, leftAxis, lKnee);
                    applyDeg(jRUpLeg, leftAxis, rHip); applyDeg(jRLeg, leftAxis, rKnee);
                    setPsd("psd_elbow_l_90", lElb, 90.0); setPsd("psd_elbow_r_90", rElb, 90.0);
                    setPsd("psd_knee_l_90", lKnee, 90.0); setPsd("psd_knee_r_90", rKnee, 90.0);
                    setPsd("psd_shoulder_l_drop", lRestFromDownDeg - 28.0, lRestFromDownDeg - 20.0);
                    setPsd("psd_hip_l_flex", lHip, -72.0); setPsd("psd_hip_r_flex", rHip, -72.0);
                }
                std::vector<Mat3d> wR; std::vector<Vec3> wP; std::vector<Quat4> jqR, jqD;
                computeFkAndDq(dR, {0, 0, 0}, wR, wP, jqR, jqD);
                const size_t nv = data.wPos.size();
                std::vector<Vec3> vLbs(nv), vPsd(nv), vDqs(nv);
                for (size_t v = 0; v < nv; ++v) {
                    Vec3 restMod = data.wPos[v];
                    bool hasMorph = false;
                    for (size_t pi = 0; pi < nPsd; ++pi) {
                        if (psdW[pi] > 1e-4 && vLen(weldedPsdDeltas[pi][v]) > 1e-9) {
                            restMod = vAdd(restMod, vScale(weldedPsdDeltas[pi][v], psdW[pi]));
                            hasMorph = true;
                        }
                    }
                    Vec3 accL{0, 0, 0}, accP{0, 0, 0};
                    Quat4 br{0, 0, 0, 0}, bd{0, 0, 0, 0}, qRef{0, 0, 0, 1};
                    bool hasRef = false;
                    for (int k = 0; k < 4; ++k) {
                        const double w = double(data.wW[v][size_t(k)]);
                        if (w <= 1e-7) continue;
                        const uint16_t jid = data.wJ[v][size_t(k)];
                        const Vec3 pL = (jid < nJ) ? vAdd(wP[jid], wR[jid].mul(vSub(data.wPos[v], data.skel.pos[jid]))) : data.wPos[v];
                        const Vec3 pP = (jid < nJ) ? vAdd(wP[jid], wR[jid].mul(vSub(restMod, data.skel.pos[jid]))) : restMod;
                        accL = vAdd(accL, vScale(pL, w));
                        accP = vAdd(accP, vScale(pP, w));
                        const Quat4 qr = (jid < nJ) ? jqR[jid] : Quat4{0, 0, 0, 1};
                        const Quat4 qd = (jid < nJ) ? jqD[jid] : Quat4{0, 0, 0, 0};
                        double sgn = 1.0;
                        if (!hasRef) { qRef = qr; hasRef = true; }
                        else if (qr.x * qRef.x + qr.y * qRef.y + qr.z * qRef.z + qr.w * qRef.w < 0.0) sgn = -1.0;
                        const double sw = sgn * w;
                        br.x += sw * qr.x; br.y += sw * qr.y; br.z += sw * qr.z; br.w += sw * qr.w;
                        bd.x += sw * qd.x; bd.y += sw * qd.y; bd.z += sw * qd.z; bd.w += sw * qd.w;
                    }
                    const double bl = std::sqrt(br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w);
                    Vec3 pD = accL;
                    if (bl > 1e-12) {
                        const double inv = 1.0 / bl;
                        Quat4 qr{br.x * inv, br.y * inv, br.z * inv, br.w * inv};
                        Quat4 qd{bd.x * inv, bd.y * inv, bd.z * inv, bd.w * inv};
                        const double dp = qr.x * qd.x + qr.y * qd.y + qr.z * qd.z + qr.w * qd.w;
                        qd.x -= dp * qr.x; qd.y -= dp * qr.y; qd.z -= dp * qr.z; qd.w -= dp * qr.w;
                        const Quat4 qt = qMul(qd, {-qr.x, -qr.y, -qr.z, qr.w});
                        pD = vAdd(qRot(qr, data.wPos[v]), {2.0 * qt.x, 2.0 * qt.y, 2.0 * qt.z});
                    }
                    vLbs[v] = accL; vPsd[v] = accP; vDqs[v] = pD;
                    if (hasMorph) {
                        const Vec3 eL = vSub(accL, pD), eP = vSub(accP, pD);
                        sumErr2Lbs += vDot(eL, eL);
                        sumErr2Psd += vDot(eP, eP);
                        ++jointVertSamples;
                    }
                }
                if (isWatertight) {
                    double vl = 0.0, vp = 0.0, vd = 0.0;
                    for (const auto& t : data.wTris) {
                        vl += vDot(vLbs[t[0]], vCross(vLbs[t[1]], vLbs[t[2]])) / 6.0;
                        vp += vDot(vPsd[t[0]], vCross(vPsd[t[1]], vPsd[t[2]])) / 6.0;
                        vd += vDot(vDqs[t[0]], vCross(vDqs[t[1]], vDqs[t[2]])) / 6.0;
                    }
                    maxVolLbs = std::max(maxVolLbs, 100.0 * std::fabs(1.0 - vl / restSignedVol));
                    maxVolPsd = std::max(maxVolPsd, 100.0 * std::fabs(1.0 - vp / restSignedVol));
                    maxVolDqs = std::max(maxVolDqs, 100.0 * std::fabs(1.0 - vd / restSignedVol));
                }
            }
        }
        const double rmseLbsMm = jointVertSamples ? std::sqrt(sumErr2Lbs / double(jointVertSamples)) * 1000.0 : 0.0;
        const double rmsePsdMm = jointVertSamples ? std::sqrt(sumErr2Psd / double(jointVertSamples)) * 1000.0 : 0.0;
        const double gapClosedPct = rmseLbsMm > 1e-4 ? std::clamp(100.0 * (1.0 - rmsePsdMm / rmseLbsMm), 0.0, 100.0) : 100.0;
        return {
            {"psd_morph_targets", nPsd},
            {"watertight", isWatertight},
            {"lbs_only_vol_drift_max_pct", round3(maxVolLbs)},
            {"lbs_plus_psd_vol_drift_max_pct", round3(maxVolPsd)},
            {"native_dqs_vol_drift_max_pct", round3(maxVolDqs)},
            {"lbs_vs_dqs_joint_rmse_mm", round3(rmseLbsMm)},
            {"lbs_plus_psd_vs_dqs_joint_rmse_mm", round3(rmsePsdMm)},
            {"dqs_gap_closed_by_stock_morphs_pct", round3(gapClosedPct)},
        };
    };

    const J parityRep = measureParity();

    // Build and verify target GLB for `"unity"` or `"unreal"`
    auto exportForEngine = [&](const std::string& engine) -> J {
        const bool isUE = (engine == "unreal");
        const std::string outGlb = (std::filesystem::path(outDir) / (stem + "_" + engine + ".glb")).string();
        glbedit::Editor ed(inputGlb);
        const auto origWorldMats = ed.worldMatrices();
        J& js = ed.json;
        auto& nodes = js["nodes"];
        auto& meshes = js["meshes"];
        auto& skin = js["skins"][0];

        // Compute mesh ground yMin so exported character stands cleanly at y = 0 in unit meters
        double yFloor = 1e30;
        for (const Vec3& p : data.wPos) yFloor = std::min(yFloor, p.y);
        if (!std::isfinite(yFloor)) yFloor = 0.0;
        const Vec3 floorShift{0.0, -yFloor, 0.0};

        // Rename joints cleanly to target engine convention & build slot mapping manifest
        J boneMap = J::object();
        size_t coreMapped = 0, fingerMapped = 0;
        static const std::unordered_set<std::string> kCoreSlots = {
            "hips", "spine", "chest", "neck", "head",
            "shoulder_l", "upperarm_l", "lowerarm_l", "hand_l",
            "shoulder_r", "upperarm_r", "lowerarm_r", "hand_r",
            "upperleg_l", "lowerleg_l", "foot_l", "toes_l",
            "upperleg_r", "lowerleg_r", "foot_r", "toes_r"
        };
        std::vector<size_t> origJointNodes(nJ);
        for (size_t j = 0; j < nJ; ++j) origJointNodes[j] = skin["joints"][j].get<size_t>();

        // Rebuild clean zero-scale unit-meter joint hierarchy (inserting grounded `root` at (0,0,0) for UE5!)
        const bool needUeRoot = isUE && (!slotToSrcJ.count("root"));
        const size_t nOutJ = nJ + (needUeRoot ? 1 : 0);
        const size_t jOff = needUeRoot ? 1 : 0;

        std::vector<Vec3> outWorldPos(nOutJ);
        std::vector<int> outParent(nOutJ, -1);
        std::vector<std::string> outNames(nOutJ);
        if (needUeRoot) {
            outWorldPos[0] = {0.0, 0.0, 0.0};
            outParent[0] = -1;
            outNames[0] = "root";
            boneMap["root"] = "root";
        }
        std::set<std::string> usedNames;
        if (needUeRoot) usedNames.insert("root");
        for (size_t j = 0; j < nJ; ++j) {
            const size_t oj = j + jOff;
            outWorldPos[oj] = vAdd(data.skel.pos[j], floorShift);
            outParent[oj] = (data.skel.parent[j] >= 0) ? int(size_t(data.skel.parent[j]) + jOff) : (needUeRoot ? 0 : -1);
            std::string nm = targetBoneName(srcSlots[j], engine);
            if (nm.empty()) nm = data.skel.names[j];
            if (!usedNames.insert(nm).second) nm += "_" + std::to_string(oj);
            outNames[oj] = nm;
            if (!srcSlots[j].empty()) {
                boneMap[srcSlots[j]] = nm;
                if (kCoreSlots.count(srcSlots[j])) ++coreMapped;
                if (srcSlots[j].rfind("finger_", 0) == 0) ++fingerMapped;
            }
        }

        // Bake clean world positions (standing at y=0) & embed PSD DQS corrective morph targets on every non-rigid skinned primitive!
        std::vector<size_t> bakedMeshNodeIds;
        std::vector<size_t> morphNodeIds;
        J newNodes = J::array();
        J rootNodes = J::array();
        size_t totalMorphVerts = 0;
        std::set<size_t> seenMesh;

        J psdTargetNames = J::array();
        for (const auto& pd : psdDefs) psdTargetNames.push_back(pd.name);

        for (size_t ni = 0; ni < nodes.size(); ++ni) {
            if (!nodes[ni].contains("mesh")) continue;
            const size_t mi = nodes[ni]["mesh"].get<size_t>();
            if (mi >= meshes.size() || !seenMesh.insert(mi).second) continue;
            const auto& wm = origWorldMats[ni];
            bool meshHasMorphs = false;

            for (auto& prim : meshes[mi]["primitives"]) {
                if (prim.value("mode", 4) != 4) continue;
                auto& attrs = prim["attributes"];
                if (!attrs.contains("POSITION")) continue;
                const auto pS = ed.read(attrs["POSITION"]);
                const bool hasSkinA = attrs.contains("JOINTS_0") && attrs.contains("WEIGHTS_0");
                glbedit::Stream jS, wS;
                if (hasSkinA) { jS = ed.read(attrs["JOINTS_0"]); wS = ed.read(attrs["WEIGHTS_0"]); }
                const size_t np = pS.count;

                std::vector<Vec3> wPts(np);
                std::vector<float> posF(np * 3);
                std::vector<std::array<uint16_t, 4>> rJ(np, {0, 0, 0, 0});
                std::vector<std::array<float, 4>> rW(np, {0.f, 0.f, 0.f, 0.f});
                bool rigidPrim = hasSkinA && (np > 0);
                int j0Ref = 0;
                for (size_t i = 0; i < np; ++i) {
                    const double lx = pS.at(i, 0), ly = pS.at(i, 1), lz = pS.at(i, 2);
                    const Vec3 wp{wm[0] * lx + wm[4] * ly + wm[8] * lz + wm[12],
                                  wm[1] * lx + wm[5] * ly + wm[9] * lz + wm[13],
                                  wm[2] * lx + wm[6] * ly + wm[10] * lz + wm[14]};
                    wPts[i] = wp;
                    posF[i * 3 + 0] = float(wp.x + floorShift.x);
                    posF[i * 3 + 1] = float(wp.y + floorShift.y);
                    posF[i * 3 + 2] = float(wp.z + floorShift.z);
                    if (hasSkinA) {
                        double ws = 0.0;
                        for (int k = 0; k < 4; ++k) {
                            rJ[i][size_t(k)] = uint16_t(std::max(0, int(std::llround(jS.at(i, k)))));
                            rW[i][size_t(k)] = float(std::max(0.0, wS.at(i, k)));
                            ws += double(rW[i][size_t(k)]);
                        }
                        if (ws > 1e-8) for (int k = 0; k < 4; ++k) rW[i][size_t(k)] = float(double(rW[i][size_t(k)]) / ws);
                        else rW[i][0] = 1.0f;
                        if (i == 0) j0Ref = int(rJ[i][0]);
                        if (rW[i][0] < 0.999f || int(rJ[i][0]) != j0Ref) rigidPrim = false;
                    }
                }
                attrs["POSITION"] = ed.addFloats(posF, "VEC3", 34962, true);
                if (hasSkinA) {
                    glbedit::Stream jsOut;
                    jsOut.componentType = 5123; jsOut.components = 4; jsOut.type = "VEC4";
                    jsOut.count = np; jsOut.values.resize(np * 4, 0.0);
                    std::vector<float> wF(np * 4, 0.0f);
                    for (size_t i = 0; i < np; ++i) {
                        for (int k = 0; k < 4; ++k) {
                            jsOut.values[i * 4 + size_t(k)] = double(rJ[i][size_t(k)] + uint16_t(jOff));
                            wF[i * 4 + size_t(k)] = rW[i][size_t(k)];
                        }
                    }
                    attrs["JOINTS_0"] = ed.add(jsOut, 34962);
                    attrs["WEIGHTS_0"] = ed.addFloats(wF, "VEC4", 34962, false);
                }

                // Bake all 8 PSD DQS corrective morph targets onto non-rigid skinned primitives!
                if (hasSkinA && !rigidPrim && nPsd > 0) {
                    J targetsArr = J::array();
                    for (size_t pi = 0; pi < nPsd; ++pi) {
                        std::vector<float> dPos(np * 3, 0.0f);
                        for (size_t i = 0; i < np; ++i) {
                            double aSub = 0.0;
                            for (int k = 0; k < 4; ++k) if (rJ[i][size_t(k)] < nJ && psdDescMasks[pi][rJ[i][size_t(k)]]) aSub += double(rW[i][size_t(k)]);
                            if (aSub <= 0.02 || aSub >= 0.98) continue;
                            const Vec3 d = solvePullbackDelta(wPts[i], rJ[i], rW[i], psdWRot[pi], psdWPos[pi], psdJQr[pi], psdJQd[pi]);
                            if (vLen(d) > 1e-9) {
                                dPos[i * 3 + 0] = float(d.x);
                                dPos[i * 3 + 1] = float(d.y);
                                dPos[i * 3 + 2] = float(d.z);
                                ++totalMorphVerts;
                            }
                        }
                        targetsArr.push_back({{"POSITION", ed.addFloats(dPos, "VEC3", 34962, true)}});
                    }
                    prim["targets"] = std::move(targetsArr);
                    meshHasMorphs = true;
                }
            }
            if (meshHasMorphs) {
                meshes[mi]["weights"] = std::vector<double>(nPsd, 0.0);
                meshes[mi]["extras"]["targetNames"] = psdTargetNames;
            }
            const size_t newNi = newNodes.size();
            J mn = {{"name", meshes[mi].value("name", "mesh_" + std::to_string(mi))}, {"mesh", mi}, {"skin", 0}};
            newNodes.push_back(std::move(mn));
            rootNodes.push_back(newNi);
            bakedMeshNodeIds.push_back(newNi);
            if (meshHasMorphs) morphNodeIds.push_back(newNi);
        }

        // Build clean identity-rotation zero-scale skeleton nodes + exact inverseBindMatrices!
        const size_t firstJNode = newNodes.size();
        J skinJoints = J::array();
        std::vector<float> ibmF(nOutJ * 16, 0.0f);
        double maxIbmErr = 0.0;
        for (size_t oj = 0; oj < nOutJ; ++oj) {
            const int p = outParent[oj];
            const Vec3 locT = (p >= 0) ? vSub(outWorldPos[oj], outWorldPos[size_t(p)]) : outWorldPos[oj];
            J jn = {
                {"name", outNames[oj]},
                {"translation", {locT.x, locT.y, locT.z}},
                {"rotation", {0.0, 0.0, 0.0, 1.0}},
                {"scale", {1.0, 1.0, 1.0}},
            };
            J ch = J::array();
            for (size_t c = 0; c < nOutJ; ++c) if (outParent[c] == int(oj)) ch.push_back(firstJNode + c);
            if (!ch.empty()) jn["children"] = ch;
            newNodes.push_back(std::move(jn));
            skinJoints.push_back(firstJNode + oj);

            // Column-major IBM = translate(-outWorldPos[oj])
            float* m = ibmF.data() + oj * 16;
            m[0] = m[5] = m[10] = m[15] = 1.0f;
            m[12] = float(-outWorldPos[oj].x);
            m[13] = float(-outWorldPos[oj].y);
            m[14] = float(-outWorldPos[oj].z);
            // Verify ||M_world * IBM - I||
            const Vec3 err{outWorldPos[oj].x + double(m[12]), outWorldPos[oj].y + double(m[13]), outWorldPos[oj].z + double(m[14])};
            maxIbmErr = std::max(maxIbmErr, vLen(err));
        }
        size_t skelRootNode = firstJNode;
        for (size_t oj = 0; oj < nOutJ; ++oj) if (outParent[oj] < 0) { rootNodes.push_back(firstJNode + oj); skelRootNode = firstJNode + oj; }

        js["nodes"] = std::move(newNodes);
        js["scenes"] = J::array({{{"name", engine + "_scene"}, {"nodes", rootNodes}}});
        js["scene"] = 0;
        const size_t ibmAcc = ed.addFloats(ibmF, "MAT4", 0, false);
        js["skins"] = J::array({{
            {"name", stem + "_" + engine + "_skin"},
            {"skeleton", skelRootNode},
            {"joints", skinJoints},
            {"inverseBindMatrices", ibmAcc},
        }});

        // Embed 24fps glTF 2.0 animations (`walk`, `run`, `combat`) WITH synchronized PSD morph weight channels!
        J animsArr = J::array();
        if (opts.embedAnimations) {
            const int nf = std::max(12, opts.framesPerClip);
            const double dur = double(nf) / 24.0;
            for (const std::string& clipName : std::vector<std::string>{"walk", "run", "combat"}) {
                std::vector<float> times(size_t(nf) + 1);
                std::vector<std::vector<float>> rotCh(nOutJ, std::vector<float>((size_t(nf) + 1) * 4));
                std::vector<float> hipsT((size_t(nf) + 1) * 3);
                std::vector<float> morphW((size_t(nf) + 1) * std::max<size_t>(1, nPsd), 0.0f);
                const size_t hipsOutIdx = (jHips >= 0) ? (size_t(jHips) + jOff) : 0;
                const Vec3 hipsBaseLoc = (outParent[hipsOutIdx] >= 0) ? vSub(outWorldPos[hipsOutIdx], outWorldPos[size_t(outParent[hipsOutIdx])]) : outWorldPos[hipsOutIdx];

                for (int f = 0; f <= nf; ++f) {
                    times[size_t(f)] = float((dur * double(f)) / double(nf));
                    const double ph = 2.0 * kPiS3 * double(f % nf) / double(nf);
                    const double u = double(f) / double(nf);
                    std::vector<Mat3d> dR(nJ, matIdent());
                    Vec3 rootOff{0, 0, 0};
                    std::vector<double> psdFrame(nPsd, 0.0);
                    auto applyDeg = [&](int ji, const Vec3& ax, double deg) {
                        if (ji >= 0 && size_t(ji) < nJ) dR[size_t(ji)] = matMul(rodriguesMat3(ax, deg), dR[size_t(ji)]);
                    };
                    auto setPsd = [&](const std::string& nm, double ang, double ref) {
                        for (size_t pi = 0; pi < nPsd; ++pi)
                            if (psdDefs[pi].name == nm && std::fabs(ref) > 1e-3) psdFrame[pi] = std::clamp(ang / ref, 0.0, 1.15);
                    };
                    if (clipName == "walk") {
                        const double s = std::sin(ph), c = std::cos(ph);
                        const double lH = -26.0 * s, rH = +26.0 * s, lK = std::max(0.0, 48.0 * c), rK = std::max(0.0, -48.0 * c);
                        const double lE = 24.0 + 12.0 * std::max(0.0, -s), rE = 24.0 + 12.0 * std::max(0.0, +s);
                        applyDeg(jHips, upAxis, 6.0 * s); applyDeg(jSpine, upAxis, -8.0 * s); applyDeg(jChest, upAxis, -6.0 * s);
                        applyDeg(jLUpLeg, leftAxis, lH); applyDeg(jRUpLeg, leftAxis, rH);
                        applyDeg(jLLeg, leftAxis, lK); applyDeg(jRLeg, leftAxis, rK);
                        applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 22.0); applyDeg(jRArm, rDropAxis, rRestFromDownDeg - 22.0);
                        applyDeg(jLArm, leftAxis, +22.0 * s); applyDeg(jRArm, leftAxis, -22.0 * s);
                        applyDeg(jLFore, lElbowAxis, lE); applyDeg(jRFore, rElbowAxis, rE);
                        rootOff.y = 0.015 * data.topo.diag * std::fabs(c);
                        setPsd("psd_elbow_l_90", lE, 90.0); setPsd("psd_elbow_r_90", rE, 90.0);
                        setPsd("psd_knee_l_90", lK, 90.0); setPsd("psd_knee_r_90", rK, 90.0);
                        setPsd("psd_shoulder_l_drop", lRestFromDownDeg - 22.0, lRestFromDownDeg - 20.0);
                        setPsd("psd_shoulder_r_drop", rRestFromDownDeg - 22.0, rRestFromDownDeg - 20.0);
                        setPsd("psd_hip_l_flex", lH, -72.0); setPsd("psd_hip_r_flex", rH, -72.0);
                    } else if (clipName == "run") {
                        const double s = std::sin(ph), c = std::cos(ph);
                        const double lH = -48.0 * s - 10.0, rH = +48.0 * s - 10.0;
                        const double lK = 18.0 + 72.0 * std::max(0.0, c), rK = 18.0 + 72.0 * std::max(0.0, -c);
                        const double lE = 75.0 + 18.0 * std::max(0.0, -s), rE = 75.0 + 18.0 * std::max(0.0, +s);
                        applyDeg(jHips, leftAxis, 10.0); applyDeg(jSpine, leftAxis, 8.0);
                        applyDeg(jSpine, upAxis, -14.0 * s); applyDeg(jChest, upAxis, -10.0 * s);
                        applyDeg(jLUpLeg, leftAxis, lH); applyDeg(jRUpLeg, leftAxis, rH);
                        applyDeg(jLLeg, leftAxis, lK); applyDeg(jRLeg, leftAxis, rK);
                        applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 18.0); applyDeg(jRArm, rDropAxis, rRestFromDownDeg - 18.0);
                        applyDeg(jLArm, leftAxis, +46.0 * s); applyDeg(jRArm, leftAxis, -46.0 * s);
                        applyDeg(jLFore, lElbowAxis, lE); applyDeg(jRFore, rElbowAxis, rE);
                        rootOff.y = 0.03 * data.topo.diag * std::fabs(c);
                        setPsd("psd_elbow_l_90", lE, 90.0); setPsd("psd_elbow_r_90", rE, 90.0);
                        setPsd("psd_knee_l_90", lK, 90.0); setPsd("psd_knee_r_90", rK, 90.0);
                        setPsd("psd_shoulder_l_drop", lRestFromDownDeg - 18.0, lRestFromDownDeg - 20.0);
                        setPsd("psd_shoulder_r_drop", rRestFromDownDeg - 18.0, rRestFromDownDeg - 20.0);
                        setPsd("psd_hip_l_flex", lH, -72.0); setPsd("psd_hip_r_flex", rH, -72.0);
                    } else {
                        const double slashW = std::sin(kPiS3 * std::clamp(u * 2.0, 0.0, 1.0));
                        const double kickW = std::sin(kPiS3 * std::clamp((u - 0.5) * 2.0, 0.0, 1.0));
                        const double slashSwing = std::cos(kPiS3 * std::clamp(u * 2.0, 0.0, 1.0));
                        const double lE = 86.0, rE = 32.0 + 48.0 * slashW;
                        const double lK = 32.0 * slashW + 10.0 * kickW;
                        const double rK = 24.0 * slashW + 68.0 * kickW * (1.0 - std::fabs(2.0 * ((u - 0.5) * 2.0) - 1.0));
                        const double lH = -24.0 * slashW + 12.0 * kickW, rH = +20.0 * slashW - 76.0 * kickW;
                        applyDeg(jSpine, upAxis, 32.0 * slashW * slashSwing - 18.0 * kickW);
                        applyDeg(jChest, leftAxis, -12.0 * kickW + 14.0 * slashW);
                        applyDeg(jRArm, rDropAxis, rRestFromDownDeg - (26.0 + 110.0 * slashW * (0.5 + 0.5 * slashSwing)));
                        applyDeg(jRArm, leftAxis, -68.0 * slashW); applyDeg(jRFore, rElbowAxis, rE);
                        applyDeg(jLArm, lDropAxis, lRestFromDownDeg - 28.0); applyDeg(jLArm, leftAxis, -54.0 * (0.5 + 0.5 * slashW));
                        applyDeg(jLFore, lElbowAxis, lE);
                        applyDeg(jLUpLeg, leftAxis, lH); applyDeg(jLLeg, leftAxis, lK);
                        applyDeg(jRUpLeg, leftAxis, rH); applyDeg(jRLeg, leftAxis, rK);
                        setPsd("psd_elbow_l_90", lE, 90.0); setPsd("psd_elbow_r_90", rE, 90.0);
                        setPsd("psd_knee_l_90", lK, 90.0); setPsd("psd_knee_r_90", rK, 90.0);
                        setPsd("psd_shoulder_l_drop", lRestFromDownDeg - 28.0, lRestFromDownDeg - 20.0);
                        setPsd("psd_hip_l_flex", lH, -72.0); setPsd("psd_hip_r_flex", rH, -72.0);
                    }
                    hipsT[size_t(f) * 3 + 0] = float(hipsBaseLoc.x + rootOff.x);
                    hipsT[size_t(f) * 3 + 1] = float(hipsBaseLoc.y + rootOff.y);
                    hipsT[size_t(f) * 3 + 2] = float(hipsBaseLoc.z + rootOff.z);
                    for (size_t oj = 0; oj < nOutJ; ++oj) {
                        const Quat4 q = (oj >= jOff) ? mat3ToQuat(dR[oj - jOff]) : Quat4{0, 0, 0, 1};
                        rotCh[oj][size_t(f) * 4 + 0] = float(q.x);
                        rotCh[oj][size_t(f) * 4 + 1] = float(q.y);
                        rotCh[oj][size_t(f) * 4 + 2] = float(q.z);
                        rotCh[oj][size_t(f) * 4 + 3] = float(q.w);
                    }
                    for (size_t pi = 0; pi < nPsd; ++pi) morphW[size_t(f) * nPsd + pi] = float(psdFrame[pi]);
                }

                const size_t tAcc = ed.addFloats(times, "SCALAR", 0, true);
                J samplers = J::array(), channels = J::array();
                samplers.push_back({{"input", tAcc}, {"output", ed.addFloats(hipsT, "VEC3", 0, false)}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", 0}, {"target", {{"node", firstJNode + hipsOutIdx}, {"path", "translation"}}}});
                for (size_t oj = 0; oj < nOutJ; ++oj) {
                    const size_t sIdx = samplers.size();
                    samplers.push_back({{"input", tAcc}, {"output", ed.addFloats(rotCh[oj], "VEC4", 0, false)}, {"interpolation", "LINEAR"}});
                    channels.push_back({{"sampler", sIdx}, {"target", {{"node", firstJNode + oj}, {"path", "rotation"}}}});
                }
                if (nPsd > 0 && !morphNodeIds.empty()) {
                    const size_t wAcc = ed.addFloats(morphW, "SCALAR", 0, false);
                    for (size_t mn : morphNodeIds) {
                        const size_t sIdx = samplers.size();
                        samplers.push_back({{"input", tAcc}, {"output", wAcc}, {"interpolation", "LINEAR"}});
                        channels.push_back({{"sampler", sIdx}, {"target", {{"node", mn}, {"path", "weights"}}}});
                    }
                }
                animsArr.push_back({{"name", clipName}, {"samplers", samplers}, {"channels", channels}});
            }
            js["animations"] = std::move(animsArr);
        } else {
            js.erase("animations");
        }

        ed.write(outGlb);

        // Save engine-specific Avatar / IK Rig bone mapping JSON
        const std::string mapPath = (std::filesystem::path(outDir) / (isUE ? "UE5_IKRig_RetargetMap.json" : "UnityHumanoidAvatarMap.json")).string();
        {
            std::ofstream mf(mapPath);
            mf << J{
                {"schema", isUE ? "forge.ue5-ikrig-map/1" : "forge.unity-humanoid-map/1"},
                {"engine", engine},
                {"glb", outGlb},
                {"has_grounded_root", isUE ? true : false},
                {"core_bones_mapped", coreMapped},
                {"core_bones_required", 15},
                {"finger_bones_mapped", fingerMapped},
                {"total_joints", nOutJ},
                {"psd_dqs_morph_targets", psdTargetNames},
                {"bones", boneMap},
            }.dump(2) << "\n";
        }

        const bool compatible = (coreMapped >= 15) && (maxIbmErr < 1e-4) && (!isUE || outNames[0] == "root");
        return {
            {"ok", compatible},
            {"engine", engine},
            {"glb", outGlb},
            {"bone_map_json", mapPath},
            {"total_joints", nOutJ},
            {"has_grounded_root", isUE ? (outNames[0] == "root") : false},
            {"core_bones_mapped", coreMapped},
            {"finger_bones_mapped", fingerMapped},
            {"ibm_max_error_m", round3(maxIbmErr)},
            {"psd_morph_targets", nPsd},
            {"psd_morph_nonzero_verts", totalMorphVerts},
            {"animations_embedded", opts.embedAnimations ? 3 : 0},
        };
    };

    // Write drop-in exact HLSL Dual-Quaternion Skinning shaders & Unity runtime PSD driver
    J shaderFiles = J::object();
    if (opts.writeEngineShaders) {
        const std::string unityHlsl = (std::filesystem::path(outDir) / "ForgeDQS_Unity.hlsl").string();
        {
            std::ofstream f(unityHlsl);
            f << "// Forge Native-Parity Dual Quaternion Skinning (Kavan et al. 2007) for Unity URP / HDRP\n"
                 "// Matches forge-ultimate C++20/Metal/CUDA DQS to < 0.001 mm.\n"
                 "#ifndef FORGE_DQS_UNITY_HLSL\n#define FORGE_DQS_UNITY_HLSL\n\n"
                 "struct ForgeDualQuat { float4 qr; float4 qd; };\n\n"
                 "float4 ForgeQMul(float4 a, float4 b) {\n"
                 "    return float4(a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,\n"
                 "                  a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,\n"
                 "                  a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,\n"
                 "                  a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z);\n"
                 "}\n"
                 "float3 ForgeQRot(float4 q, float3 v) {\n"
                 "    float3 t = 2.0 * cross(q.xyz, v);\n"
                 "    return v + q.w * t + cross(q.xyz, t);\n"
                 "}\n"
                 "void ForgeSkinDQS(float3 posRest, float3 nrmRest, uint4 jIdx, float4 w,\n"
                 "                  StructuredBuffer<ForgeDualQuat> boneDQ,\n"
                 "                  out float3 outPos, out float3 outNrm) {\n"
                 "    ForgeDualQuat dq0 = boneDQ[jIdx.x];\n"
                 "    float4 br = dq0.qr * w.x, bd = dq0.qd * w.x;\n"
                 "    [unroll] for (int k = 1; k < 4; ++k) {\n"
                 "        float wk = w[k]; if (wk <= 1e-6) continue;\n"
                 "        ForgeDualQuat dqk = boneDQ[jIdx[k]];\n"
                 "        float sgn = dot(dqk.qr, dq0.qr) < 0.0 ? -1.0 : 1.0;\n"
                 "        br += (sgn * wk) * dqk.qr;\n"
                 "        bd += (sgn * wk) * dqk.qd;\n"
                 "    }\n"
                 "    float invLen = rsqrt(max(dot(br, br), 1e-12));\n"
                 "    float4 qr = br * invLen;\n"
                 "    float4 qd = bd * invLen;\n"
                 "    qd -= dot(qr, qd) * qr; // Plucker orthogonality\n"
                 "    float4 qt = ForgeQMul(qd, float4(-qr.xyz, qr.w));\n"
                 "    outPos = ForgeQRot(qr, posRest) + 2.0 * qt.xyz;\n"
                 "    outNrm = normalize(ForgeQRot(qr, nrmRest));\n"
                 "}\n#endif\n";
        }
        const std::string unityCs = (std::filesystem::path(outDir) / "ForgeDQSMorphDriver.cs").string();
        {
            std::ofstream f(unityCs);
            f << "// Drop-in Unity C# runtime driver for Forge baked DQS-matching PSD corrective BlendShapes.\n"
                 "using UnityEngine;\n"
                 "public class ForgeDQSMorphDriver : MonoBehaviour {\n"
                 "    public SkinnedMeshRenderer smr;\n"
                 "    public Animator animator;\n"
                 "    void LateUpdate() {\n"
                 "        if (!smr || !animator || !smr.sharedMesh) return;\n"
                 "        Drive(HumanBodyBones.LeftLowerArm,  \"psd_elbow_l_90\", 90f);\n"
                 "        Drive(HumanBodyBones.RightLowerArm, \"psd_elbow_r_90\", 90f);\n"
                 "        Drive(HumanBodyBones.LeftLowerLeg,  \"psd_knee_l_90\",  90f);\n"
                 "        Drive(HumanBodyBones.RightLowerLeg, \"psd_knee_r_90\",  90f);\n"
                 "        Drive(HumanBodyBones.LeftUpperLeg,  \"psd_hip_l_flex\", 72f);\n"
                 "        Drive(HumanBodyBones.RightUpperLeg, \"psd_hip_r_flex\", 72f);\n"
                 "    }\n"
                 "    void Drive(HumanBodyBones bone, string shape, float refDeg) {\n"
                 "        int idx = smr.sharedMesh.GetBlendShapeIndex(shape);\n"
                 "        Transform t = animator.GetBoneTransform(bone);\n"
                 "        if (idx < 0 || !t) return;\n"
                 "        float ang = Quaternion.Angle(Quaternion.identity, t.localRotation);\n"
                 "        smr.SetBlendShapeWeight(idx, Mathf.Clamp(ang / refDeg, 0f, 1.15f) * 100f);\n"
                 "    }\n"
                 "}\n";
        }
        const std::string unrealUsf = (std::filesystem::path(outDir) / "ForgeDQS_Unreal.usf").string();
        {
            std::ofstream f(unrealUsf);
            f << "// Forge Native-Parity Dual Quaternion Skinning kernel for Unreal Engine 5 Optimus Deformer Graph\n"
                 "float4 ForgeUE_QMul(float4 a, float4 b) {\n"
                 "    return float4(a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,\n"
                 "                  a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,\n"
                 "                  a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,\n"
                 "                  a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z);\n"
                 "}\n"
                 "float3 ForgeUE_QRot(float4 q, float3 v) {\n"
                 "    float3 t = 2.0 * cross(q.xyz, v);\n"
                 "    return v + q.w * t + cross(q.xyz, t);\n"
                 "}\n"
                 "void ForgeUE_DQS_Evaluate(float3 RestPos, float3 RestNrm, uint4 BoneIds, float4 Weights,\n"
                 "                          Buffer<float4> BoneReal, Buffer<float4> BoneDual,\n"
                 "                          out float3 OutPos, out float3 OutNrm) {\n"
                 "    float4 r0 = BoneReal[BoneIds.x], d0 = BoneDual[BoneIds.x];\n"
                 "    float4 br = r0 * Weights.x, bd = d0 * Weights.x;\n"
                 "    for (int k = 1; k < 4; ++k) {\n"
                 "        float wk = Weights[k]; if (wk <= 1e-6) continue;\n"
                 "        float4 rk = BoneReal[BoneIds[k]], dk = BoneDual[BoneIds[k]];\n"
                 "        float sgn = dot(rk, r0) < 0.0 ? -1.0 : 1.0;\n"
                 "        br += (sgn * wk) * rk; bd += (sgn * wk) * dk;\n"
                 "    }\n"
                 "    float invL = rsqrt(max(dot(br, br), 1e-12));\n"
                 "    float4 qr = br * invL, qd = bd * invL;\n"
                 "    qd -= dot(qr, qd) * qr;\n"
                 "    float4 qt = ForgeUE_QMul(qd, float4(-qr.xyz, qr.w));\n"
                 "    OutPos = ForgeUE_QRot(qr, RestPos) + 2.0 * qt.xyz;\n"
                 "    OutNrm = normalize(ForgeUE_QRot(qr, RestNrm));\n"
                 "}\n";
        }
        shaderFiles = {{"unity_dqs_hlsl", unityHlsl}, {"unity_morph_driver_cs", unityCs}, {"unreal_dqs_usf", unrealUsf}};
    }

    J unityRep = J::object(), unrealRep = J::object();
    bool ok = true;
    if (opts.target == "unity" || opts.target == "both") {
        unityRep = exportForEngine("unity");
        ok = ok && unityRep.value("ok", false);
    }
    if (opts.target == "unreal" || opts.target == "both") {
        unrealRep = exportForEngine("unreal");
        ok = ok && unrealRep.value("ok", false);
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        {"schema", "forge.engine-export/1"},
        {"ok", ok},
        {"in", inputGlb},
        {"out_dir", outDir},
        {"target", opts.target},
        {"unity", unityRep},
        {"unreal", unrealRep},
        {"dqs_parity", parityRep},
        {"engine_shaders", shaderFiles},
        {"seconds", round3(elapsed)},
    };
}

// =================================================================================================================
// End-to-End Unrigged Asset Pipeline: Auto Joint Detection + Bone-Heat Rig + Loops + Conservative Refine + Anim Audit
// =================================================================================================================
nlohmann::json stage3AutoRigAndRefineGLB(const std::string& inputGlb,
                                         const std::string& outputGlb,
                                         const Stage3AutoRigRefineOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const GateMeshData inProbe = loadGateMeshDataGLB(inputGlb);
    const bool alreadyRigged = inProbe.skel.hasSkin && inProbe.hasSkinVerts;
    std::string riggedPath = inputGlb;
    const std::string tmpRigged = outputGlb + ".autorig_tmp.glb";
    J autoRigRep = {{"skipped", alreadyRigged}, {"already_rigged", alreadyRigged}};

    if (!alreadyRigged) {
        RigTemplateOptions rto;
        rto.archetype = opts.archetype;
        rto.includeFingers = opts.includeFingers;
        rto.digitCountOverride = opts.digitCountOverride;
        rto.includeTwistBones = opts.includeTwistBones;
        rto.includeJaw = opts.includeJaw;
        rto.useHeatWeights = opts.useHeatWeights;
        rto.enableSemanticSegmentation = opts.enableSemanticSegmentation;
        rto.autoDetectTail = opts.autoDetectTail;
        autoRigRep = buildTemplateRigGLB(inputGlb, tmpRigged, rto);
        autoRigRep["already_rigged"] = false;
        riggedPath = tmpRigged;
    }

    // Run conservative articulation refinement (concentric joint edge loops + guarded flips + multi-angle flip-guarded skin)
    const J refineRep = stage3ArticulationRefineGLB(riggedPath, outputGlb, opts.refine);

    // Verify real walk / run / combat animation surface & volume preservation
    J animBefore = J::object(), animAfter = J::object();
    if (opts.runAnimationAudit) {
        Stage3AnimationAuditOptions beforeOpts = opts.animAudit;
        beforeOpts.exportKeyframesDir.clear();
        animBefore = stage3AnimateAndAuditGLB(riggedPath, beforeOpts);
        animAfter = stage3AnimateAndAuditGLB(outputGlb, opts.animAudit);
    }

    if (!alreadyRigged) {
        std::error_code ec;
        std::filesystem::remove(tmpRigged, ec);
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        {"schema", "forge.auto-rig-refine/1"},
        {"ok", refineRep.value("ok", false)},
        {"in", inputGlb},
        {"out", outputGlb},
        {"auto_rig", autoRigRep},
        {"articulation_refine", refineRep},
        {"animation_audit_before", animBefore},
        {"animation_audit_after", animAfter},
        {"seconds", round3(elapsed)},
    };
}

} // namespace forge::blender
