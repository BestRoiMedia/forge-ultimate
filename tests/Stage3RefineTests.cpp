#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/Stage3Refine.hpp"
#include "forge/blender/SemanticSegment.hpp"
#include "forge/blender/NedoClothSolver.hpp"
#include "forge/blender/Tessimate.hpp"
#include "GlbEdit.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

using namespace forge;
using namespace forge::blender;
using J = nlohmann::json;

#define REQUIRE(cond)                                                                                    \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " REQUIRE(" #cond ") failed\n";     \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

namespace {

// Build a closed, outward-oriented manifold triangulated cylinder along +Y.
ForgeMesh makeCylinder(double radius, double height, int segs, int rings) {
    ForgeMesh m;
    m.name = "limb";
    constexpr double kPi = 3.14159265358979323846;
    for (int r = 0; r <= rings; ++r) {
        const double y = height * double(r) / double(rings);
        for (int s = 0; s < segs; ++s) {
            const double a = 2.0 * kPi * double(s) / double(segs);
            m.appendPoint({radius * std::cos(a), y, radius * std::sin(a)});
        }
    }
    const uint32_t botCtr = m.appendPoint({0.0, 0.0, 0.0});
    const uint32_t topCtr = m.appendPoint({0.0, height, 0.0});
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t s1 = uint32_t((s + 1) % segs);
            const uint32_t a = uint32_t(r * segs + s);
            const uint32_t b = uint32_t(r * segs + int(s1));
            const uint32_t c = uint32_t((r + 1) * segs + int(s1));
            const uint32_t d = uint32_t((r + 1) * segs + s);
            // Outward normal: (d - a) x (c - a) points radially outward (+cos, 0, +sin)
            m.appendFace({a, d, c});
            m.appendFace({a, c, b});
        }
    }
    for (int s = 0; s < segs; ++s) {
        const uint32_t s1 = uint32_t((s + 1) % segs);
        m.appendFace({botCtr, uint32_t(s), s1});
        const uint32_t base = uint32_t(rings * segs);
        m.appendFace({topCtr, base + s1, base + uint32_t(s)});
    }
    m.buildTopology();
    return m;
}

void testNonManifoldRepairGuarantee() {
    ForgeMesh m = makeCylinder(0.08, 0.6, 16, 12);
    // Inject an internal non-manifold fin triangle sharing an interior edge + duplicate face + loose point.
    const uint32_t extraV = m.appendPoint({0.0, 0.3, 0.0});
    const uint32_t looseV = m.appendPoint({2.0, 2.0, 2.0});
    (void)looseV;
    m.appendFace({0, 1, extraV}); // shares edge (0,1) -> valence 3!
    m.appendFace({0, 16, 17});    // duplicate face
    m.buildTopology();
    const TopologySummary bad = m.summarizeTopology();
    REQUIRE(bad.nonManifoldEdges > 0);
    REQUIRE(bad.loosePoints > 0);

    MeshCleanOptions opts;
    opts.weldMm = 0.0;
    opts.repairNonManifold = true;
    const J rep = cleanForgeMesh(m, opts);
    const TopologySummary fixed = m.summarizeTopology();
    REQUIRE(rep["ok"].get<bool>());
    REQUIRE(fixed.nonManifoldEdges == 0);
    REQUIRE(fixed.loosePoints == 0);
    REQUIRE(fixed.manifold);
    REQUIRE(rep["removed_non_manifold_faces"].get<size_t>() >= 1);
    std::cout << "[PASS] testNonManifoldRepairGuarantee (removed_nm=" << rep["removed_non_manifold_faces"] << ")\n";
}

void testSkeletonFlowGuidesAndDensity() {
    ForgeMesh m = makeCylinder(0.08, 0.8, 24, 24);
    m.skinJoints.resize(m.numPoints(), {0, 1, 2, 0});
    m.skinWeights.resize(m.numPoints(), {0.f, 0.f, 0.f, 0.f});
    for (size_t i = 0; i < m.numPoints(); ++i) {
        const double y = m.positions[i].y;
        if (y < 0.25) {
            m.skinJoints[i] = {0, 1, 0, 0};
            m.skinWeights[i] = {0.9f, 0.1f, 0.f, 0.f};
        } else if (y < 0.55) {
            m.skinJoints[i] = {1, 0, 2, 0};
            m.skinWeights[i] = {0.7f, 0.15f, 0.15f, 0.f};
        } else {
            m.skinJoints[i] = {2, 1, 0, 0};
            m.skinWeights[i] = {0.9f, 0.1f, 0.f, 0.f};
        }
    }

    J gltf = {
        {"nodes", J::array({
            {{"name", "LeftUpperArm"}, {"translation", J::array({0.0, 0.0, 0.0})}, {"children", J::array({1})}},
            {{"name", "LeftElbow"},    {"translation", J::array({0.0, 0.4, 0.0})}, {"children", J::array({2})}},
            {{"name", "LeftWrist"},    {"translation", J::array({0.0, 0.4, 0.0})}},
        })},
        {"skins", J::array({
            {{"name", "ArmRig"}, {"joints", J::array({0, 1, 2})}},
        })},
    };

    SkeletonFlowOptions sOpts;
    sOpts.enabled = true;
    sOpts.ringsPerJoint = 3;
    sOpts.includeAxialGuides = true;
    sOpts.jointDensity = 2.2;
    const SkeletonFlowResult skel = buildSkeletonFlowGuides(m, gltf, sOpts);
    REQUIRE(skel.jointsDetected == 1);
    REQUIRE(skel.ringsGenerated >= 3);
    REQUIRE(skel.axialGuidesGenerated >= 4);
    REQUIRE(skel.densityBoostedPoints > 20);
    const auto* dens = m.findAttribute(AttrDomain::Point, "density");
    REQUIRE(dens != nullptr && dens->fdata.size() == m.numPoints());

    DensityRemeshOptions ro;
    ro.targetQuads = 400;
    ro.method = "field";
    ro.guides = skel.guides;
    ro.densityAttr = "density";
    const J rem = densityRemesh(m, ro);
    const TopologySummary after = m.summarizeTopology();
    REQUIRE(after.faces > 0);
    REQUIRE(after.nonManifoldEdges == 0);
    REQUIRE(after.loosePoints == 0);
    REQUIRE(rem["field"]["guided_points"].get<size_t>() > 0);
    std::cout << "[PASS] testSkeletonFlowGuidesAndDensity (rings=" << skel.ringsGenerated
              << ", axial=" << skel.axialGuidesGenerated
              << ", guided_pts=" << rem["field"]["guided_points"]
              << ", density_pts=" << skel.densityBoostedPoints
              << ", quads=" << after.quads << ")\n";
}

void writeRiggedLimbGlb(const std::string& outGlb,
                        const ForgeMesh& fm,
                        const std::vector<std::array<uint16_t, 4>>& joints,
                        const std::vector<std::array<float, 4>>& weights,
                        bool dropSkin = false) {
    const Mesh tri = fm.toMesh();
    const auto nrm = fm.computePointNormals();
    const size_t np = tri.positions.size();
    std::vector<float> posF(np * 3), nrmF(np * 3), wF(np * 4, 0.0f);
    glbedit::Stream js;
    js.componentType = 5123;
    js.components = 4;
    js.type = "VEC4";
    js.count = np;
    js.values.assign(np * 4, 0.0);
    for (size_t i = 0; i < np; ++i) {
        posF[i * 3 + 0] = float(tri.positions[i].x);
        posF[i * 3 + 1] = float(tri.positions[i].y);
        posF[i * 3 + 2] = float(tri.positions[i].z);
        const Vec3 n = i < nrm.size() ? nrm[i] : Vec3{0, 1, 0};
        nrmF[i * 3 + 0] = float(n.x);
        nrmF[i * 3 + 1] = float(n.y);
        nrmF[i * 3 + 2] = float(n.z);
        if (i < joints.size() && i < weights.size()) {
            for (int k = 0; k < 4; ++k) {
                js.values[i * 4 + size_t(k)] = double(joints[i][size_t(k)]);
                wF[i * 4 + size_t(k)] = weights[i][size_t(k)];
            }
        }
    }
    glbedit::Editor ed;
    ed.json["materials"] = J::array({{{"name", "clay"}, {"pbrMetallicRoughness", {{"baseColorFactor", J::array({0.8, 0.8, 0.8, 1.0})}, {"roughnessFactor", 0.5}, {"metallicFactor", 0.0}}}}});
    J attrs = {
        {"POSITION", ed.addFloats(posF, "VEC3", 34962, true)},
        {"NORMAL", ed.addFloats(nrmF, "VEC3", 34962, false)},
    };
    if (!dropSkin) {
        attrs["JOINTS_0"] = ed.add(js, 34962);
        attrs["WEIGHTS_0"] = ed.addFloats(wF, "VEC4", 34962, false);
    }
    const size_t idxAcc = ed.addIndices(tri.triangles, np);
    ed.json["meshes"].push_back({{"name", "limb"}, {"primitives", J::array({{{"attributes", attrs}, {"indices", idxAcc}, {"material", 0}, {"mode", 4}}})}});

    if (dropSkin) {
        ed.json["nodes"].push_back({{"name", "limb_node"}, {"mesh", 0}});
        ed.json["scenes"][0]["nodes"].push_back(0);
    } else {
        // 3-joint hierarchy: UpperArm (0,0,0) -> Elbow (0,0.4,0) -> Wrist (0,0.8,0)
        ed.json["nodes"].push_back({{"name", "LeftUpperArm"}, {"translation", J::array({0.0, 0.0, 0.0})}, {"children", J::array({1})}});
        ed.json["nodes"].push_back({{"name", "LeftElbow"},    {"translation", J::array({0.0, 0.4, 0.0})}, {"children", J::array({2})}});
        ed.json["nodes"].push_back({{"name", "LeftWrist"},    {"translation", J::array({0.0, 0.4, 0.0})}});
        ed.json["nodes"].push_back({{"name", "limb_node"},    {"mesh", 0}, {"skin", 0}});
        // Column-major inverse bind matrices: translate by -jointPos
        std::vector<float> ibms = {
            1,0,0,0, 0,1,0,0, 0,0,1,0, 0.0f,  0.0f, 0.0f, 1,
            1,0,0,0, 0,1,0,0, 0,0,1,0, 0.0f, -0.4f, 0.0f, 1,
            1,0,0,0, 0,1,0,0, 0,0,1,0, 0.0f, -0.8f, 0.0f, 1,
        };
        const size_t ibmAcc = ed.addFloats(ibms, "MAT4", 0, false);
        ed.json["skins"] = J::array({{{"name", "ArmRig"}, {"joints", J::array({0, 1, 2})}, {"inverseBindMatrices", ibmAcc}}});
        ed.json["scenes"][0]["nodes"] = J::array({0, 3});
    }
    ed.write(outGlb);
}

void testIntegrityGatesAndConservativeArticulation(const std::filesystem::path& workDir) {
    std::filesystem::create_directories(workDir);
    // Coarse watertight rigged limb with a sharp hard weight cliff right at the elbow y = 0.4
    ForgeMesh limb = makeCylinder(0.08, 0.8, 16, 8);
    std::vector<std::array<uint16_t, 4>> jts(limb.numPoints(), {0, 0, 0, 0});
    std::vector<std::array<float, 4>> wts(limb.numPoints(), {0.f, 0.f, 0.f, 0.f});
    for (size_t i = 0; i < limb.numPoints(); ++i) {
        const double y = limb.positions[i].y;
        if (y < 0.39) {
            jts[i] = {0, 1, 0, 0};
            wts[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        } else if (y < 0.65) {
            jts[i] = {1, 0, 0, 0};
            wts[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        } else {
            jts[i] = {2, 1, 0, 0};
            wts[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    const std::string srcGlb = (workDir / "limb_cliff.glb").string();
    writeRiggedLimbGlb(srcGlb, limb, jts, wts, false);

    // 1. Self-check passes all 6 technical gates cleanly
    const J selfGate = auditStage3SurfaceAndDeformationGate(srcGlb, srcGlb);
    REQUIRE(selfGate.value("passed", false));
    REQUIRE(selfGate["multi_angle_lbs_before"]["applicable"].get<bool>());
    REQUIRE(selfGate["multi_angle_lbs_before"]["angles"].size() == 3);

    // 2. Hole injection (delete 2 faces) MUST fail no_new_holes & boundary_seam_complete & no_surface_loss
    {
        ForgeMesh holed = limb;
        holed.faceOffsets.pop_back();
        holed.faceOffsets.pop_back();
        holed.cornerVerts.resize(holed.faceOffsets.back());
        holed.buildTopology();
        const std::string holeGlb = (workDir / "limb_hole.glb").string();
        writeRiggedLimbGlb(holeGlb, holed, jts, wts, false);
        const J g = auditStage3SurfaceAndDeformationGate(srcGlb, holeGlb);
        REQUIRE(!g.value("passed", true));
        REQUIRE(!g["gates"]["no_new_holes"].get<bool>());
        REQUIRE(!g["gates"]["boundary_seam_complete"].get<bool>());
    }

    // 3. Disconnected fragment injection MUST fail no_new_fragments
    {
        ForgeMesh frag = limb;
        auto j2 = jts;
        auto w2 = wts;
        const uint32_t a = frag.appendPoint({0.25, 0.4, 0.0});
        const uint32_t b = frag.appendPoint({0.28, 0.4, 0.0});
        const uint32_t c = frag.appendPoint({0.26, 0.43, 0.0});
        frag.appendFace({a, b, c});
        for (int k = 0; k < 3; ++k) { j2.push_back({1, 0, 0, 0}); w2.push_back({1.f, 0.f, 0.f, 0.f}); }
        frag.buildTopology();
        const std::string fragGlb = (workDir / "limb_frag.glb").string();
        writeRiggedLimbGlb(fragGlb, frag, j2, w2, false);
        const J g = auditStage3SurfaceAndDeformationGate(srcGlb, fragGlb);
        REQUIRE(!g.value("passed", true));
        REQUIRE(!g["gates"]["no_new_fragments"].get<bool>());
    }

    // 4. Dropped skin MUST fail skin_preserved
    {
        const std::string noskinGlb = (workDir / "limb_noskin.glb").string();
        writeRiggedLimbGlb(noskinGlb, limb, jts, wts, true);
        const J g = auditStage3SurfaceAndDeformationGate(srcGlb, noskinGlb);
        REQUIRE(!g.value("passed", true));
        REQUIRE(!g["gates"]["skin_preserved"].get<bool>());
    }

    // 5. Separated conservative topology-only refinement (guarded manifold flips: zero new holes/verts, zero drift)
    {
        const std::string topoGlb = (workDir / "limb_topo_only.glb").string();
        Stage3ArticulationRefineOptions o;
        o.mode = "topology-only";
        const J r = stage3ArticulationRefineGLB(srcGlb, topoGlb, o);
        REQUIRE(r.value("ok", false));
        REQUIRE(r.value("gate_passed", false));
        REQUIRE(!r.value("rolled_back", true));
        REQUIRE(r["integrity_gate"]["topology_after"]["boundary_edges"].get<size_t>() == 0);
        REQUIRE(r["integrity_gate"]["topology_after"]["connected_components"].get<size_t>() == 1);
        REQUIRE(std::fabs(r["integrity_gate"]["surface_deviation"]["area_ratio"].get<double>() - 1.0) < 1e-3);
        REQUIRE(r["integrity_gate"]["multi_angle_lbs_after"]["avg_stretch_p99"].get<double>() <=
                r["integrity_gate"]["multi_angle_lbs_before"]["avg_stretch_p99"].get<double>() + 1e-4);
    }

    // 6. Separated conservative skin-only refinement
    {
        const std::string skinGlb = (workDir / "limb_skin_only.glb").string();
        Stage3ArticulationRefineOptions o;
        o.mode = "skin-only";
        const J r = stage3ArticulationRefineGLB(srcGlb, skinGlb, o);
        REQUIRE(r.value("ok", false));
        REQUIRE(r.value("gate_passed", false));
        REQUIRE(!r.value("rolled_back", true));
        REQUIRE(r["integrity_gate"]["topology_after"]["tris"].get<size_t>() ==
                r["integrity_gate"]["topology_before"]["tris"].get<size_t>());
        REQUIRE(r["integrity_gate"]["multi_angle_lbs_after"]["weight_cliff_edges"].get<size_t>() <
                r["integrity_gate"]["multi_angle_lbs_before"]["weight_cliff_edges"].get<size_t>());
    }

    // 7. Conservative combined (topology + multi-angle-guarded skin) refinement
    {
        const std::string bothGlb = (workDir / "limb_conservative_both.glb").string();
        Stage3ArticulationRefineOptions o;
        o.mode = "both";
        const J r = stage3ArticulationRefineGLB(srcGlb, bothGlb, o);
        REQUIRE(r.value("ok", false));
        REQUIRE(r.value("gate_passed", false));
        REQUIRE(!r.value("rolled_back", true));
        REQUIRE(r["integrity_gate"]["topology_after"]["boundary_edges"].get<size_t>() == 0);
        REQUIRE(r["integrity_gate"]["topology_after"]["connected_components"].get<size_t>() == 1);
        REQUIRE(r["integrity_gate"]["multi_angle_lbs_after"]["avg_stretch_p99"].get<double>() <
                r["integrity_gate"]["multi_angle_lbs_before"]["avg_stretch_p99"].get<double>());
        REQUIRE(r["joint_loops_stage"]["loop_edges_created"].get<size_t>() > 0);
        std::cout << "[PASS] testIntegrityGatesAndConservativeArticulation (loop_edges="
                  << r["joint_loops_stage"]["loop_edges_created"]
                  << ", loops_accepted=" << r["joint_loops_accepted"]
                  << ", flips=" << r["topology_stage"]["flips"]
                  << ", cliffs=" << r["integrity_gate"]["multi_angle_lbs_before"]["weight_cliff_edges"]
                  << "->" << r["integrity_gate"]["multi_angle_lbs_after"]["weight_cliff_edges"]
                  << ", avgStr=" << r["integrity_gate"]["multi_angle_lbs_before"]["avg_stretch_p99"]
                  << "->" << r["integrity_gate"]["multi_angle_lbs_after"]["avg_stretch_p99"] << ")\n";
    }

    // 8. Kiln default policy: existing rigged meshes auto-route to conservative refinement without needing experimental neural checkpoints
    {
        const std::string kilnDefGlb = (workDir / "limb_kiln_default.glb").string();
        Stage3KilnRefineOptions ko;
        ko.mode = "auto";
        ko.experimentalNeural = false;
        const J kr = stage3KilnRefineGLB(srcGlb, kilnDefGlb, ko);
        REQUIRE(kr.value("ok", false));
        REQUIRE(kr.value("policy", std::string()) == "conservative_default_for_rigged");
        REQUIRE(kr.value("gate_passed", false));
        REQUIRE(!kr.value("rolled_back", true));
        std::cout << "[PASS] testKilnDefaultConservativePolicyForRigged (policy=" << kr["policy"] << ")\n";
    }
}

// Build an unrigged multi-limb procedural humanoid (torso + head + 2 legs + 2 T-pose arms) to test geometric auto-joint-detection, rigging, joint loops, and walk/run/combat animation.
ForgeMesh makeUnriggedHumanoid() {
    ForgeMesh m;
    m.name = "humanoid";
    auto addPart = [&](double rx, double rz, double x0, double y0, double z0, double x1, double y1, double z1, int segs, int rings) {
        const Vec3 p0{x0, y0, z0}, p1{x1, y1, z1};
        const Vec3 d{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
        const double len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        const Vec3 ax{d.x / len, d.y / len, d.z / len};
        Vec3 ref = (std::fabs(ax.y) < 0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 u{ax.y * ref.z - ax.z * ref.y, ax.z * ref.x - ax.x * ref.z, ax.x * ref.y - ax.y * ref.x};
        const double ul = std::sqrt(u.x * u.x + u.y * u.y + u.z * u.z);
        u = {u.x / ul, u.y / ul, u.z / ul};
        const Vec3 v{ax.y * u.z - ax.z * u.y, ax.z * u.x - ax.x * u.z, ax.x * u.y - ax.y * u.x};
        const uint32_t base = uint32_t(m.numPoints());
        constexpr double kPi = 3.14159265358979323846;
        for (int r = 0; r <= rings; ++r) {
            const double t = double(r) / double(rings);
            const Vec3 c{p0.x + d.x * t, p0.y + d.y * t, p0.z + d.z * t};
            for (int s = 0; s < segs; ++s) {
                const double a = 2.0 * kPi * double(s) / double(segs);
                const double ca = rx * std::cos(a), sa = rz * std::sin(a);
                m.appendPoint({c.x + u.x * ca + v.x * sa, c.y + u.y * ca + v.y * sa, c.z + u.z * ca + v.z * sa});
            }
        }
        const uint32_t botC = m.appendPoint(p0);
        const uint32_t topC = m.appendPoint(p1);
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                const uint32_t s1 = uint32_t((s + 1) % segs);
                const uint32_t a = base + uint32_t(r * segs + s);
                const uint32_t b = base + uint32_t(r * segs + int(s1));
                const uint32_t c = base + uint32_t((r + 1) * segs + int(s1));
                const uint32_t dd = base + uint32_t((r + 1) * segs + s);
                m.appendFace({a, dd, c});
                m.appendFace({a, c, b});
            }
        }
        for (int s = 0; s < segs; ++s) {
            const uint32_t s1 = uint32_t((s + 1) % segs);
            m.appendFace({botC, base + uint32_t(s), base + s1});
            const uint32_t topB = base + uint32_t(rings * segs);
            m.appendFace({topC, topB + s1, topB + uint32_t(s)});
        }
    };
    // 1.75m tall humanoid in Y-up T-pose
    addPart(0.16, 0.11,  0.00, 0.85, 0.0,  0.00, 1.44, 0.0, 16, 10); // torso
    addPart(0.09, 0.10,  0.00, 1.48, 0.0,  0.00, 1.75, 0.0, 12,  6); // head
    addPart(0.075, 0.075, -0.10, 0.00, 0.0, -0.10, 0.88, 0.0, 14, 14); // right leg
    addPart(0.075, 0.075,  0.10, 0.00, 0.0,  0.10, 0.88, 0.0, 14, 14); // left leg
    addPart(0.055, 0.055, -0.14, 1.38, 0.0, -0.78, 1.36, 0.0, 12, 12); // right arm
    addPart(0.055, 0.055,  0.14, 1.38, 0.0,  0.78, 1.36, 0.0, 12, 12); // left arm
    m.buildTopology();
    return m;
}

void testAutoRigJointLoopsAndRealAnimations(const std::filesystem::path& workDir) {
    std::filesystem::create_directories(workDir);
    const ForgeMesh hum = makeUnriggedHumanoid();
    const std::string unriggedGlb = (workDir / "unrigged_humanoid.glb").string();
    const std::string riggedOutGlb = (workDir / "autorigged_humanoid.glb").string();
    const std::string kfDir = (workDir / "anim_keyframes").string();
    writeRiggedLimbGlb(unriggedGlb, hum, {}, {}, true);

    Stage3AutoRigRefineOptions opts;
    opts.archetype = "human";
    opts.useHeatWeights = true;
    opts.runAnimationAudit = true;
    opts.refine.enableJointLoops = true;
    opts.refine.jointLoopRings = 3;
    opts.animAudit.framesPerClip = 12;
    opts.animAudit.exportKeyframesDir = kfDir;

    const J rep = stage3AutoRigAndRefineGLB(unriggedGlb, riggedOutGlb, opts);
    REQUIRE(rep.value("ok", false));
    REQUIRE(!rep["auto_rig"].value("already_rigged", true));
    REQUIRE(rep["auto_rig"]["joint_count"].get<size_t>() >= 50);
    REQUIRE(rep["auto_rig"]["finger_joints"].get<int>() == 30);
    REQUIRE(rep["articulation_refine"].value("gate_passed", false));
    REQUIRE(!rep["articulation_refine"].value("rolled_back", true));
    REQUIRE(rep["articulation_refine"]["joint_loops_stage"]["joints_looped"].get<size_t>() >= 4);
    REQUIRE(rep["articulation_refine"]["joint_loops_stage"]["loop_edges_created"].get<size_t>() > 0);
    REQUIRE(rep["articulation_refine"]["integrity_gate"]["topology_after"]["boundary_edges"].get<size_t>() == 0);
    REQUIRE(std::fabs(rep["articulation_refine"]["integrity_gate"]["surface_deviation"]["area_ratio"].get<double>() - 1.0) < 1e-3);

    const J& anim = rep["animation_audit_after"];
    REQUIRE(anim.value("applicable", false));
    REQUIRE(anim["clips"].contains("walk"));
    REQUIRE(anim["clips"].contains("run"));
    REQUIRE(anim["clips"].contains("combat"));
    REQUIRE(anim["clips"].contains("finger_grip"));
    REQUIRE(anim["finger_articulation"]["finger_joints_mapped"].get<int>() == 30);
    REQUIRE(anim["clips"]["walk"].value("all_finite", false));
    REQUIRE(anim["clips"]["run"].value("all_finite", false));
    REQUIRE(anim["clips"]["combat"].value("all_finite", false));
    REQUIRE(anim["clips"]["walk"]["temporal_smoothness"]["max_frame_vol_jump_pct"].get<double>() < 5.0);
    REQUIRE(std::filesystem::exists(std::filesystem::path(kfDir) / "walk_stride.glb"));
    REQUIRE(std::filesystem::exists(std::filesystem::path(kfDir) / "run_sprint.glb"));
    REQUIRE(std::filesystem::exists(std::filesystem::path(kfDir) / "combat_slash.glb"));
    REQUIRE(std::filesystem::exists(std::filesystem::path(kfDir) / "combat_kick.glb"));
    REQUIRE(std::filesystem::exists(std::filesystem::path(kfDir) / "finger_fist.glb"));

    std::cout << "[PASS] testAutoRigJointLoopsAndRealAnimations (joints=" << rep["auto_rig"]["joint_count"]
              << ", fingers=" << anim["finger_articulation"]["finger_joints_mapped"]
              << ", looped=" << rep["articulation_refine"]["joint_loops_stage"]["joints_looped"]
              << ", loop_edges=" << rep["articulation_refine"]["joint_loops_stage"]["loop_edges_created"]
              << ", anim_ok=" << anim["ok"]
              << ", max_area_drift=" << anim["summary"]["max_surface_area_drift_pct"] << "%"
              << ", max_vol_drift=" << anim["summary"]["max_enclosed_volume_drift_pct"] << "%)\n";

    // Engine export test: Unity Humanoid + UE5 Mannequin + baked PSD DQS morph targets + HLSL shaders
    const std::string engDir = (workDir / "engine_export").string();
    Stage3EngineExportOptions eOpts;
    eOpts.target = "both";
    eOpts.framesPerClip = 12;
    const J erep = stage3ExportEngineReadyGLB(riggedOutGlb, engDir, eOpts);
    REQUIRE(erep.value("ok", false));
    REQUIRE(erep["unity"].value("ok", false));
    REQUIRE(erep["unreal"].value("ok", false));
    REQUIRE(erep["unity"]["core_bones_mapped"].get<size_t>() >= 19);
    REQUIRE(erep["unity"]["finger_bones_mapped"].get<size_t>() == 30);
    REQUIRE(erep["unreal"].value("has_grounded_root", false));
    REQUIRE(erep["unreal"]["finger_bones_mapped"].get<size_t>() == 30);
    REQUIRE(erep["unity"]["ibm_max_error_m"].get<double>() < 1e-3);
    REQUIRE(erep["unreal"]["ibm_max_error_m"].get<double>() < 1e-3);
    REQUIRE(erep["dqs_parity"]["psd_morph_targets"].get<size_t>() >= 6);
    REQUIRE(std::filesystem::exists(erep["unity"]["glb"].get<std::string>()));
    REQUIRE(std::filesystem::exists(erep["unreal"]["glb"].get<std::string>()));
    REQUIRE(std::filesystem::exists(erep["engine_shaders"]["unity_dqs_hlsl"].get<std::string>()));
    REQUIRE(std::filesystem::exists(erep["engine_shaders"]["unreal_dqs_usf"].get<std::string>()));

    // Verify re-auditing BOTH exported Unity & Unreal GLBs passes cleanly!
    Stage3AnimationAuditOptions engAnimO;
    engAnimO.framesPerClip = 8;
    const J uAnim = stage3AnimateAndAuditGLB(erep["unity"]["glb"].get<std::string>(), engAnimO);
    const J eAnim = stage3AnimateAndAuditGLB(erep["unreal"]["glb"].get<std::string>(), engAnimO);
    REQUIRE(uAnim.value("applicable", false));
    REQUIRE(eAnim.value("applicable", false));
    REQUIRE(uAnim["finger_articulation"]["finger_joints_mapped"].get<int>() == 30);
    REQUIRE(eAnim["finger_articulation"]["finger_joints_mapped"].get<int>() == 30);

    std::cout << "[PASS] testUnityAndUnrealEngineExportWithDqsParity (unity_bones=" << erep["unity"]["total_joints"]
              << ", ue5_bones=" << erep["unreal"]["total_joints"]
              << ", psd_targets=" << erep["dqs_parity"]["psd_morph_targets"]
              << ", vol_lbs=" << erep["dqs_parity"]["lbs_only_vol_drift_max_pct"] << "%"
              << " -> lbs+psd=" << erep["dqs_parity"]["lbs_plus_psd_vol_drift_max_pct"] << "%"
              << " (dqs=" << erep["dqs_parity"]["native_dqs_vol_drift_max_pct"] << "%)"
              << ", gap_closed=" << erep["dqs_parity"]["dqs_gap_closed_by_stock_morphs_pct"] << "%)\n";
}

void testSemanticSegmentationTailsAndVariableDigits(const std::filesystem::path& workDir) {
    // Build a synthetic unnamed single-mesh humanoid wearing a FUSED bell skirt AND a FUSED posterior tail!
    std::vector<Vec3> pos;
    std::vector<uint32_t> idx;
    auto addCyl = [&](Vec3 p0, Vec3 p1, double r0, double r1, int segs, int rings) {
        const Vec3 axis = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
        const double len = std::sqrt(axis.x*axis.x + axis.y*axis.y + axis.z*axis.z);
        Vec3 u = {axis.x/len, axis.y/len, axis.z/len};
        Vec3 ref = (std::fabs(u.y) < 0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 a = {u.y*ref.z - u.z*ref.y, u.z*ref.x - u.x*ref.z, u.x*ref.y - u.y*ref.x};
        const double al = std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z);
        a = {a.x/al, a.y/al, a.z/al};
        Vec3 b = {u.y*a.z - u.z*a.y, u.z*a.x - u.x*a.z, u.x*a.y - u.y*a.x};
        const uint32_t base = uint32_t(pos.size());
        for (int r = 0; r <= rings; ++r) {
            const double t = double(r) / double(rings);
            const double rad = r0 * (1.0 - t) + r1 * t;
            const Vec3 c = {p0.x + axis.x*t, p0.y + axis.y*t, p0.z + axis.z*t};
            for (int s = 0; s < segs; ++s) {
                const double ang = 2.0 * 3.14159265358979323846 * double(s) / double(segs);
                const double cs = std::cos(ang), sn = std::sin(ang);
                pos.push_back({c.x + rad*(a.x*cs + b.x*sn), c.y + rad*(a.y*cs + b.y*sn), c.z + rad*(a.z*cs + b.z*sn)});
            }
        }
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                const uint32_t i0 = base + uint32_t(r * segs + s);
                const uint32_t i1 = base + uint32_t(r * segs + ((s + 1) % segs));
                const uint32_t i2 = base + uint32_t((r + 1) * segs + ((s + 1) % segs));
                const uint32_t i3 = base + uint32_t((r + 1) * segs + s);
                idx.insert(idx.end(), {i0, i1, i2, i0, i2, i3});
            }
        }
    };
    // Continuous single-island welded torso + flared bell skirt (`y=1.48` down to `y=0.44`) + fused posterior tail (`z=-0.05..-0.56`)!
    {
        const int segs = 24, rings = 16;
        const uint32_t base = uint32_t(pos.size());
        for (int r = 0; r <= rings; ++r) {
            const double t = double(r) / double(rings);
            const double y = 1.48 * (1.0 - t) + 0.44 * t;
            const double rad = (y >= 0.88) ? 0.165 : (0.165 + 0.11 * ((0.88 - y) / 0.44));
            for (int s = 0; s < segs; ++s) {
                const double ang = 2.0 * 3.14159265358979323846 * double(s) / double(segs);
                pos.push_back({rad * std::cos(ang), y, rad * std::sin(ang)});
            }
        }
        for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
                const uint32_t i0 = base + uint32_t(r * segs + s);
                const uint32_t i1 = base + uint32_t(r * segs + ((s + 1) % segs));
                const uint32_t i2 = base + uint32_t((r + 1) * segs + ((s + 1) % segs));
                const uint32_t i3 = base + uint32_t((r + 1) * segs + s);
                idx.insert(idx.end(), {i0, i1, i2, i0, i2, i3});
            }
        }
    }
    addCyl({0, 1.48, 0}, {0, 1.72, 0}, 0.10, 0.11, 14, 5);          // Head
    addCyl({0.11, 0.46, 0}, {0.11, 0.02, 0}, 0.065, 0.055, 12, 6);  // Left lower leg below skirt
    addCyl({-0.11, 0.46, 0}, {-0.11, 0.02, 0}, 0.065, 0.055, 12, 6);// Right lower leg below skirt
    addCyl({0.18, 1.38, 0}, {0.72, 1.38, 0}, 0.06, 0.045, 12, 8);   // Left arm
    addCyl({-0.18, 1.38, 0}, {-0.72, 1.38, 0}, 0.06, 0.045, 12, 8); // Right arm
    addCyl({0, 0.86, -0.05}, {0, 0.72, -0.56}, 0.055, 0.022, 12, 8);// Fused posterior tail!

    const std::string srcGlb = (workDir / "unnamed_skirt_tail.glb").string();
    const std::string segGlb = (workDir / "unnamed_skirt_tail_seg.glb").string();
    const std::string rig3Glb = (workDir / "unnamed_skirt_tail_3dig_rig.glb").string();
    {
        glbedit::Editor ed;
        std::vector<float> pF(pos.size() * 3), nF(pos.size() * 3, 0.f);
        for (size_t i = 0; i < pos.size(); ++i) {
            pF[i*3] = float(pos[i].x); pF[i*3+1] = float(pos[i].y); pF[i*3+2] = float(pos[i].z);
            nF[i*3+1] = 1.f;
        }
        J attrs = {{"POSITION", ed.addFloats(pF, "VEC3", 34962, true)}, {"NORMAL", ed.addFloats(nF, "VEC3", 34962, false)}};
        ed.json["meshes"].push_back({{"name", "Object_0"}, {"primitives", J::array({{{"attributes", attrs}, {"indices", ed.addIndices(idx, pos.size())}, {"mode", 4}}})}});
        ed.json["nodes"].push_back({{"name", "Object_0"}, {"mesh", 0}});
        ed.json["scenes"][0]["nodes"].push_back(0);
        ed.write(srcGlb);
    }

    SemanticSegmentOptions sOpts;
    sOpts.visualizeColors = true;
    const J segRep = segmentMeshSemanticGLB(srcGlb, segGlb, sOpts);
    REQUIRE(segRep.value("ok", false));
    REQUIRE(segRep.value("fused_skirt_detected", false));
    REQUIRE(segRep["tail"].value("detected", false));
    REQUIRE(segRep["vertex_counts"]["deformable_cloth"].get<size_t>() > 60);
    REQUIRE(segRep["vertex_counts"]["tail"].get<size_t>() > 40);

    // Auto-rig with 3-digit anatomical exception (`digitCountOverride = 3` -> 18 finger joints + 4 Tail joints!)
    Stage3AutoRigRefineOptions aOpts;
    aOpts.digitCountOverride = 3;
    aOpts.animAudit.framesPerClip = 10;
    const J rigRep = stage3AutoRigAndRefineGLB(srcGlb, rig3Glb, aOpts);
    REQUIRE(rigRep.value("ok", false));
    REQUIRE(rigRep["auto_rig"]["detected_digits_per_hand"].get<int>() == 3);
    REQUIRE(rigRep["auto_rig"]["finger_joints"].get<int>() == 18);
    REQUIRE(rigRep["auto_rig"]["tail_joints"].get<int>() == 4);

    // Export 3-digit + 4-tail character to Unity & UE5 cleanly!
    const std::string eng3Dir = (workDir / "engine_3dig_tail").string();
    Stage3EngineExportOptions e3;
    e3.target = "both";
    e3.framesPerClip = 8;
    const J eRep = stage3ExportEngineReadyGLB(rig3Glb, eng3Dir, e3);
    REQUIRE(eRep.value("ok", false));
    REQUIRE(eRep["unity"].value("ok", false));
    REQUIRE(eRep["unreal"].value("ok", false));
    REQUIRE(eRep["unity"]["finger_bones_mapped"].get<size_t>() == 18);
    REQUIRE(eRep["unreal"]["finger_bones_mapped"].get<size_t>() == 18);

    std::cout << "[PASS] testSemanticSegmentationTailsAndVariableDigits (fused_skirt=true, tail_verts="
              << segRep["vertex_counts"]["tail"] << ", cloth_verts=" << segRep["vertex_counts"]["deformable_cloth"]
              << ", digits=3/hand -> 18 finger_joints + 4 tail_joints, unity/ue5=OK)\n";

    // Priority B: End-to-end Zero-Python C++20 ForgeNeDO Cloth Solver wired directly to Priority A's `_FORGE_SEMANTIC == 1` cloth shell!
    std::string weightsPath;
    for (const auto& cand : {
             std::filesystem::path(FORGE_SOURCE_DIR) / "models" / "forge_nedo_cloth_v1.safetensors",
             std::filesystem::path("models") / "forge_nedo_cloth_v1.safetensors",
         }) {
        if (std::filesystem::exists(cand)) { weightsPath = cand.string(); break; }
    }
    NedoClothOptions nOpts;
    nOpts.solver = weightsPath.empty() ? "xpbd" : "nedo";
    nOpts.weightsPath = weightsPath;
    nOpts.clip = "combat";
    nOpts.frames = 8;
    nOpts.substeps = 2;
    nOpts.solverIterations = 8;
    nOpts.compareBaseline = !weightsPath.empty();
    const std::string nedoGlb = (workDir / "unnamed_skirt_tail_nedo_combat.glb").string();
    const J nRep = runNedoClothSimGLB(rig3Glb, nedoGlb, nOpts);
    REQUIRE(nRep.value("ok", false));
    REQUIRE(nRep["cloth_verts_simulated"].get<size_t>() > 60);
    REQUIRE(nRep["cloth_stretch_springs"].get<size_t>() > 100);
    REQUIRE(std::filesystem::exists(nedoGlb));
    const double pStretch = nRep["primary"]["cloth_stretch_p99_max"].get<double>();
    REQUIRE(std::isfinite(pStretch) && pStretch < 4.5);
    if (!weightsPath.empty()) {
        REQUIRE(nRep["nedo_params"].get<size_t>() == 101444);
        const double nedoER = nRep["primary"]["mean_energy_ratio"].get<double>();
        const double xpbdER = nRep["xpbd_baseline"]["mean_energy_ratio"].get<double>();
        const double xpbdStr = nRep["xpbd_baseline"]["cloth_stretch_p99_max"].get<double>();
        REQUIRE(std::isfinite(nedoER) && std::isfinite(xpbdER));
        REQUIRE(nedoER < xpbdER);
        REQUIRE(pStretch <= xpbdStr + 0.05);
        std::cout << "[PASS] testNedoClothSolverZeroPython (params=101444, cloth_verts="
                  << nRep["cloth_verts_simulated"] << ", nedo_ER=" << nedoER
                  << " vs xpbd_ER=" << xpbdER << ", speedup=" << nRep["energy_reduction_vs_xpbd_x"]
                  << "x, stretch_p99=" << pStretch << " vs xpbd=" << xpbdStr << ")\n";
    } else {
        std::cout << "[PASS] testNedoClothSolverZeroPython (xpbd fallback, cloth_verts="
                  << nRep["cloth_verts_simulated"] << ", stretch_p99=" << pStretch << ")\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path workDir =
        argc > 1 ? std::filesystem::path(argv[1]) : (std::filesystem::temp_directory_path() / "forge_stage3_refine_test");
    testNonManifoldRepairGuarantee();
    testSkeletonFlowGuidesAndDensity();
    testIntegrityGatesAndConservativeArticulation(workDir);
    testAutoRigJointLoopsAndRealAnimations(workDir);
    testSemanticSegmentationTailsAndVariableDigits(workDir);
    std::cout << "All Stage3Refine tests passed.\n";
    return 0;
}
