#include "forge/Morphs.hpp"
#include "forge/Rigging.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace forge {
using J = nlohmann::json;

namespace {
static double len3(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-9 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}

// Compact C2 Wendland radial basis weight: (1 - r)^4 * (4r + 1) for r in [0, 1]
static double wendlandC2(Vec3 p, Vec3 center, Vec3 radii) {
    double dx = (p.x - center.x) / std::max(1e-5, radii.x);
    double dy = (p.y - center.y) / std::max(1e-5, radii.y);
    double dz = (p.z - center.z) / std::max(1e-5, radii.z);
    double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r >= 1.0) {
        return 0.0;
    }
    double omr = 1.0 - r;
    return (omr * omr * omr * omr) * (4.0 * r + 1.0);
}

static std::vector<Vec3> computeSmoothNormals(const Mesh& m) {
    std::vector<Vec3> n(m.positions.size(), {0, 0, 0});
    size_t nf = m.triangles.size() / 3;
    for (size_t f = 0; f < nf; f++) {
        uint32_t i0 = m.triangles[f * 3];
        uint32_t i1 = m.triangles[f * 3 + 1];
        uint32_t i2 = m.triangles[f * 3 + 2];
        Vec3 fn =
            cross3(sub3(m.positions[i1], m.positions[i0]), sub3(m.positions[i2], m.positions[i0]));
        n[i0] = {n[i0].x + fn.x, n[i0].y + fn.y, n[i0].z + fn.z};
        n[i1] = {n[i1].x + fn.x, n[i1].y + fn.y, n[i1].z + fn.z};
        n[i2] = {n[i2].x + fn.x, n[i2].y + fn.y, n[i2].z + fn.z};
    }
    for (auto& v : n) {
        v = norm3(v);
    }
    return n;
}

static void refineHeadRegion(Mesh& m, RiggedModel* rig, double yThreshold, double maxEdgeLen) {
    for (int pass = 0; pass < 4; pass++) {
        size_t nf = m.triangles.size() / 3;
        bool splitAny = false;
        std::vector<uint32_t> nextTris;
        std::vector<std::string> nextMats;
        std::vector<uint32_t> nextIDs;
        std::vector<uint8_t> nextCuts;
        nextTris.reserve(nf * 6);
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;

        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto key = std::minmax(a, b);
            if (auto it = midCache.find(key); it != midCache.end()) {
                return it->second;
            }
            const Vec3& pa = m.positions[a];
            const Vec3& pb = m.positions[b];
            uint32_t idx = uint32_t(m.positions.size());
            m.positions.push_back({(pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5, (pa.z + pb.z) * 0.5});
            if (rig && a < rig->skinWeights.size() && b < rig->skinWeights.size()) {
                std::map<uint16_t, float> acc;
                for (int k = 0; k < 4; k++) {
                    if (rig->skinWeights[a][size_t(k)] > 0.0f) {
                        acc[rig->skinJoints[a][size_t(k)]] += 0.5f * rig->skinWeights[a][size_t(k)];
                    }
                    if (rig->skinWeights[b][size_t(k)] > 0.0f) {
                        acc[rig->skinJoints[b][size_t(k)]] += 0.5f * rig->skinWeights[b][size_t(k)];
                    }
                }
                std::vector<std::pair<float, uint16_t>> sorted;
                for (auto& [j, w] : acc) {
                    sorted.push_back({w, j});
                }
                std::sort(sorted.begin(), sorted.end(),
                          [](const auto& x, const auto& y) { return x.first > y.first; });
                std::array<uint16_t, 4> sj{0, 0, 0, 0};
                std::array<float, 4> sw{0, 0, 0, 0};
                float sum = 0.0f;
                for (size_t k = 0; k < std::min<size_t>(4, sorted.size()); k++) {
                    sw[k] = sorted[k].first;
                    sj[k] = sorted[k].second;
                    sum += sw[k];
                }
                if (sum > 1e-6f) {
                    for (float& w : sw) {
                        w /= sum;
                    }
                } else {
                    sw[0] = 1.0f;
                }
                rig->skinJoints.push_back(sj);
                rig->skinWeights.push_back(sw);
            }
            midCache[key] = idx;
            return idx;
        };

        for (size_t f = 0; f < nf; f++) {
            uint32_t i0 = m.triangles[f * 3];
            uint32_t i1 = m.triangles[f * 3 + 1];
            uint32_t i2 = m.triangles[f * 3 + 2];
            const Vec3& p0 = m.positions[i0];
            const Vec3& p1 = m.positions[i1];
            const Vec3& p2 = m.positions[i2];
            std::string mat = f < m.faceMaterials.size() ? m.faceMaterials[f] : "stone";
            uint32_t fid = f < m.faceIDs.size() ? m.faceIDs[f] : uint32_t(f);
            uint8_t cut = f < m.cutFaces.size() ? m.cutFaces[f] : uint8_t(0);

            bool inHead =
                (std::max({p0.y, p1.y, p2.y}) >= yThreshold) && !isRigidFacialMaterial(mat);
            double l01 = len3(sub3(p1, p0));
            double l12 = len3(sub3(p2, p1));
            double l20 = len3(sub3(p0, p2));
            double longest = std::max({l01, l12, l20});
            if (!inHead || longest <= maxEdgeLen) {
                nextTris.insert(nextTris.end(), {i0, i1, i2});
                nextMats.push_back(mat);
                nextIDs.push_back(fid);
                nextCuts.push_back(cut);
                continue;
            }
            splitAny = true;
            if (l01 >= l12 && l01 >= l20) {
                uint32_t mid = midpoint(i0, i1);
                nextTris.insert(nextTris.end(), {i0, mid, i2, mid, i1, i2});
            } else if (l12 >= l01 && l12 >= l20) {
                uint32_t mid = midpoint(i1, i2);
                nextTris.insert(nextTris.end(), {i0, i1, mid, i0, mid, i2});
            } else {
                uint32_t mid = midpoint(i2, i0);
                nextTris.insert(nextTris.end(), {i0, i1, mid, mid, i1, i2});
            }
            nextMats.push_back(mat);
            nextMats.push_back(mat);
            nextIDs.push_back(fid);
            nextIDs.push_back(fid);
            nextCuts.push_back(cut);
            nextCuts.push_back(cut);
        }
        m.triangles = std::move(nextTris);
        m.faceMaterials = std::move(nextMats);
        m.faceIDs = std::move(nextIDs);
        m.cutFaces = std::move(nextCuts);
        if (!splitAny) {
            break;
        }
    }
    if (rig) {
        rig->mesh = m;
    }
}
} // namespace

bool isRigidFacialMaterial(const std::string& matName) {
    return matName == "eyeball" || matName == "eye" || matName == "eye_glass" ||
           matName == "glass" || matName == "teeth" || matName == "teeth_upper" ||
           matName == "helmet" || matName == "visor" || matName == "forged_steel" ||
           matName == "iron_mask";
}

FacialMorphSet synthesizeFacialMorphs(const Mesh& inputMesh, const std::string& preset,
                                      RiggedModel* optionalRigToSync) {
    if (inputMesh.positions.empty() || inputMesh.triangles.empty()) {
        throw std::invalid_argument("facial_morphs requires non-empty mesh");
    }
    if (preset != "expressions" && preset != "visemes" && preset != "arkit" && preset != "combat") {
        throw std::invalid_argument(
            "facial_morphs preset must be 'expressions', 'visemes', 'arkit' or 'combat'");
    }

    Mesh mesh = inputMesh;
    Metrics bounds = inspect(mesh);
    double totalH = std::max(0.05, bounds.maximum.y - bounds.minimum.y);

    // Determine head bounding region (-Z is canonical forward in Forge)
    double headMinY = bounds.minimum.y + 0.80 * totalH;
    if (totalH < 0.55) {
        // Standalone head/bust mesh
        headMinY = bounds.minimum.y + 0.12 * totalH;
    }
    if (optionalRigToSync) {
        for (const auto& j : optionalRigToSync->joints) {
            if (j.name == "Neck") {
                headMinY = j.restWorldPos.y;
                break;
            }
        }
    }

    double estHeadH = std::max(0.06, bounds.maximum.y - headMinY);
    refineHeadRegion(mesh, optionalRigToSync, headMinY, 0.14 * estHeadH);

    // Compute exact deformable head bounds; any vertex on a rigid face is locked rigid
    size_t nv = mesh.positions.size();
    size_t nf = mesh.triangles.size() / 3;
    std::vector<bool> vertRigid(nv, false);
    std::vector<Vec3> rigidPositions;
    for (size_t f = 0; f < nf; f++) {
        std::string mat = f < mesh.faceMaterials.size() ? mesh.faceMaterials[f] : "stone";
        if (isRigidFacialMaterial(mat)) {
            vertRigid[mesh.triangles[f * 3]] = true;
            vertRigid[mesh.triangles[f * 3 + 1]] = true;
            vertRigid[mesh.triangles[f * 3 + 2]] = true;
        }
    }
    for (size_t v = 0; v < nv; v++) {
        if (vertRigid[v] && mesh.positions[v].y >= headMinY - 0.05 * totalH) {
            rigidPositions.push_back(mesh.positions[v]);
        }
    }

    Vec3 hLo{1e9, 1e9, 1e9}, hHi{-1e9, -1e9, -1e9};
    size_t headVerts = 0;
    for (size_t v = 0; v < nv; v++) {
        const Vec3& p = mesh.positions[v];
        if (!vertRigid[v] && p.y >= headMinY - 0.01 * totalH) {
            hLo = {std::min(hLo.x, p.x), std::min(hLo.y, p.y), std::min(hLo.z, p.z)};
            hHi = {std::max(hHi.x, p.x), std::max(hHi.y, p.y), std::max(hHi.z, p.z)};
            headVerts++;
        }
    }
    if (headVerts == 0) {
        throw std::invalid_argument(
            "facial_morphs found zero deformable head vertices (entire head uses rigid armor/glass "
            "materials)");
    }

    double hx = 0.5 * (hLo.x + hHi.x);
    double hw = std::max(0.04, hHi.x - hLo.x);
    double hh = std::max(0.05, hHi.y - hLo.y);
    double hd = std::max(0.04, hHi.z - hLo.z);
    double frontZ = hLo.z; // -Z is forward in Forge

    // Anatomical landmarks on canonical -Z face surface
    Vec3 jawCenter{hx, hLo.y + 0.18 * hh, frontZ + 0.22 * hd};
    Vec3 mouthCenter{hx, hLo.y + 0.30 * hh, frontZ + 0.10 * hd};
    Vec3 mouthL{hx + 0.22 * hw, hLo.y + 0.31 * hh, frontZ + 0.14 * hd};
    Vec3 mouthR{hx - 0.22 * hw, hLo.y + 0.31 * hh, frontZ + 0.14 * hd};
    Vec3 eyeL{hx + 0.21 * hw, hLo.y + 0.60 * hh, frontZ + 0.12 * hd};
    Vec3 eyeR{hx - 0.21 * hw, hLo.y + 0.60 * hh, frontZ + 0.12 * hd};
    Vec3 browL{hx + 0.21 * hw, hLo.y + 0.72 * hh, frontZ + 0.10 * hd};
    Vec3 browR{hx - 0.21 * hw, hLo.y + 0.72 * hh, frontZ + 0.10 * hd};
    Vec3 cheekL{hx + 0.32 * hw, hLo.y + 0.42 * hh, frontZ + 0.24 * hd};
    Vec3 cheekR{hx - 0.32 * hw, hLo.y + 0.42 * hh, frontZ + 0.24 * hd};

    auto baseNormals = computeSmoothNormals(mesh);

    // Smooth boundary feather around rigid armor/visor/eyeball seams to prevent seam triangle folds
    std::vector<double> rigidFeather(nv, 1.0);
    if (!rigidPositions.empty()) {
        double featherRadius = 0.16 * hh;
        for (size_t v = 0; v < nv; v++) {
            if (vertRigid[v] || mesh.positions[v].y < headMinY - 0.02 * hh) {
                rigidFeather[v] = 0.0;
                continue;
            }
            double minD = featherRadius;
            for (const auto& rp : rigidPositions) {
                double d = len3(sub3(mesh.positions[v], rp));
                if (d < minD) {
                    minD = d;
                }
            }
            double t = std::clamp(minD / featherRadius, 0.0, 1.0);
            rigidFeather[v] = t * t * (3.0 - 2.0 * t);
        }
    }

    struct Lobe {
        Vec3 center;
        Vec3 radii;
        Vec3 disp;
    };

    auto buildTarget = [&](const std::string& name, const std::vector<Lobe>& lobes) -> MorphTarget {
        MorphTarget t;
        t.name = name;
        std::vector<Vec3> fullPos = mesh.positions;
        bool anyMoved = false;
        std::vector<Vec3> deltas(nv, {0, 0, 0});

        for (size_t v = 0; v < nv; v++) {
            if (vertRigid[v]) {
                continue;
            }
            const Vec3& p = mesh.positions[v];
            if (p.y < headMinY - 0.02 * hh) {
                continue;
            }
            Vec3 d{0, 0, 0};
            for (const auto& lb : lobes) {
                double w = wendlandC2(p, lb.center, lb.radii) * rigidFeather[v];
                if (w > 0.0) {
                    d.x += lb.disp.x * w;
                    d.y += lb.disp.y * w;
                    d.z += lb.disp.z * w;
                }
            }
            if (len3(d) > 1e-4) {
                deltas[v] = d;
                fullPos[v] = {p.x + d.x, p.y + d.y, p.z + d.z};
                anyMoved = true;
            }
        }

        // Fallback wider capture if head mesh has vertices slightly outside narrow facial lobes
        if (!anyMoved) {
            for (size_t v = 0; v < nv; v++) {
                if (vertRigid[v] || mesh.positions[v].y < headMinY) {
                    continue;
                }
                const Vec3& p = mesh.positions[v];
                Vec3 d{0, 0, 0};
                for (const auto& lb : lobes) {
                    Vec3 wideR{lb.radii.x * 2.4, lb.radii.y * 2.4, lb.radii.z * 2.8};
                    double w = wendlandC2(p, lb.center, wideR);
                    d.x += lb.disp.x * w;
                    d.y += lb.disp.y * w;
                    d.z += lb.disp.z * w;
                }
                if (len3(d) > 1e-4) {
                    deltas[v] = d;
                    fullPos[v] = {p.x + d.x, p.y + d.y, p.z + d.z};
                }
            }
        }

        Mesh morphed = mesh;
        morphed.positions = std::move(fullPos);
        auto morphedNormals = computeSmoothNormals(morphed);

        for (size_t v = 0; v < nv; v++) {
            if (len3(deltas[v]) > 1e-4) {
                t.sparseIndices.push_back(uint32_t(v));
                t.positionDeltas.push_back(deltas[v]);
                t.normalDeltas.push_back(sub3(morphedNormals[v], baseNormals[v]));
            }
        }
        return t;
    };

    std::vector<MorphTarget> targets;
    double amp = hh;

    auto addExpressions = [&]() {
        targets.push_back(buildTarget(
            "jawOpen",
            {{jawCenter, {0.42 * hw, 0.34 * hh, 0.55 * hd}, {0, -0.11 * amp, 0.03 * amp}},
             {mouthCenter, {0.32 * hw, 0.22 * hh, 0.38 * hd}, {0, -0.06 * amp, 0}}}));
        targets.push_back(buildTarget(
            "mouthSmileLeft",
            {{mouthL, {0.30 * hw, 0.25 * hh, 0.40 * hd}, {0.045 * hw, 0.055 * amp, 0.02 * hd}},
             {cheekL, {0.28 * hw, 0.24 * hh, 0.38 * hd}, {0.015 * hw, 0.025 * amp, -0.015 * hd}}}));
        targets.push_back(buildTarget(
            "mouthSmileRight",
            {{mouthR, {0.30 * hw, 0.25 * hh, 0.40 * hd}, {-0.045 * hw, 0.055 * amp, 0.02 * hd}},
             {cheekR,
              {0.28 * hw, 0.24 * hh, 0.38 * hd},
              {-0.015 * hw, 0.025 * amp, -0.015 * hd}}}));
        targets.push_back(buildTarget(
            "browDownLeft",
            {{browL, {0.30 * hw, 0.22 * hh, 0.40 * hd}, {-0.02 * hw, -0.05 * amp, -0.015 * hd}}}));
        targets.push_back(buildTarget(
            "browDownRight",
            {{browR, {0.30 * hw, 0.22 * hh, 0.40 * hd}, {0.02 * hw, -0.05 * amp, -0.015 * hd}}}));
        targets.push_back(
            buildTarget("eyeBlinkLeft",
                        {{eyeL, {0.26 * hw, 0.20 * hh, 0.36 * hd}, {0, -0.045 * amp, 0.01 * hd}}}));
        targets.push_back(
            buildTarget("eyeBlinkRight",
                        {{eyeR, {0.26 * hw, 0.20 * hh, 0.36 * hd}, {0, -0.045 * amp, 0.01 * hd}}}));
    };

    auto addVisemes = [&]() {
        targets.push_back(buildTarget(
            "viseme_aa",
            {{jawCenter, {0.40 * hw, 0.32 * hh, 0.50 * hd}, {0, -0.095 * amp, 0.02 * hd}}}));
        targets.push_back(buildTarget(
            "viseme_ee",
            {{mouthL, {0.30 * hw, 0.22 * hh, 0.38 * hd}, {0.05 * hw, 0.015 * amp, 0.01 * hd}},
             {mouthR, {0.30 * hw, 0.22 * hh, 0.38 * hd}, {-0.05 * hw, 0.015 * amp, 0.01 * hd}}}));
        targets.push_back(buildTarget(
            "viseme_oh",
            {{mouthCenter, {0.34 * hw, 0.28 * hh, 0.44 * hd}, {0, -0.05 * amp, -0.04 * hd}},
             {mouthL, {0.26 * hw, 0.22 * hh, 0.36 * hd}, {-0.035 * hw, 0, -0.02 * hd}},
             {mouthR, {0.26 * hw, 0.22 * hh, 0.36 * hd}, {0.035 * hw, 0, -0.02 * hd}}}));
        targets.push_back(buildTarget(
            "viseme_ou",
            {{mouthCenter, {0.32 * hw, 0.24 * hh, 0.42 * hd}, {0, -0.02 * amp, -0.055 * hd}},
             {mouthL, {0.26 * hw, 0.22 * hh, 0.36 * hd}, {-0.045 * hw, 0, -0.03 * hd}},
             {mouthR, {0.26 * hw, 0.22 * hh, 0.36 * hd}, {0.045 * hw, 0, -0.03 * hd}}}));
        targets.push_back(buildTarget(
            "viseme_fv",
            {{mouthCenter, {0.32 * hw, 0.22 * hh, 0.38 * hd}, {0, 0.025 * amp, 0.025 * hd}}}));
        targets.push_back(buildTarget(
            "viseme_mbp",
            {{mouthCenter, {0.34 * hw, 0.22 * hh, 0.38 * hd}, {0, 0.018 * amp, 0.02 * hd}},
             {jawCenter, {0.36 * hw, 0.24 * hh, 0.42 * hd}, {0, 0.022 * amp, 0}}}));
    };

    if (preset == "expressions" || preset == "combat") {
        addExpressions();
        if (preset == "combat") {
            targets.push_back(buildTarget(
                "battleCry",
                {{jawCenter, {0.44 * hw, 0.36 * hh, 0.55 * hd}, {0, -0.13 * amp, 0.03 * hd}},
                 {browL, {0.32 * hw, 0.24 * hh, 0.42 * hd}, {-0.025 * hw, -0.06 * amp, 0}},
                 {browR, {0.32 * hw, 0.24 * hh, 0.42 * hd}, {0.025 * hw, -0.06 * amp, 0}}}));
        }
    } else if (preset == "visemes") {
        addVisemes();
    } else if (preset == "arkit") {
        addExpressions();
        addVisemes();
        targets.push_back(buildTarget(
            "cheekPuff",
            {{cheekL, {0.34 * hw, 0.28 * hh, 0.44 * hd}, {0.05 * hw, 0, -0.03 * hd}},
             {cheekR, {0.34 * hw, 0.28 * hh, 0.44 * hd}, {-0.05 * hw, 0, -0.03 * hd}}}));
        targets.push_back(buildTarget("browInnerUp", {{Vec3{hx, browL.y, browL.z},
                                                       {0.36 * hw, 0.24 * hh, 0.42 * hd},
                                                       {0, 0.055 * amp, 0}}}));
    }

    MorphIntegrityReport rep = checkMorphIntegrity(mesh, targets);
    if (optionalRigToSync) {
        optionalRigToSync->morphTargets = targets;
        optionalRigToSync->morphIntegrity = rep;
    }
    return {std::move(mesh), std::move(targets), std::move(rep)};
}

Mesh evaluateMorphTargets(const Mesh& baseMesh, const std::vector<MorphTarget>& targets,
                          const std::string& activeName, double weight) {
    if (activeName.empty() || std::abs(weight) < 1e-6) {
        return baseMesh;
    }
    const MorphTarget* chosen = nullptr;
    for (const auto& t : targets) {
        if (t.name == activeName) {
            chosen = &t;
            break;
        }
    }
    if (!chosen) {
        throw std::invalid_argument("unknown morph target '" + activeName + "'");
    }
    Mesh out = baseMesh;
    for (size_t k = 0; k < chosen->sparseIndices.size(); k++) {
        uint32_t idx = chosen->sparseIndices[k];
        if (idx < out.positions.size()) {
            const Vec3& d = chosen->positionDeltas[k];
            out.positions[idx].x += d.x * weight;
            out.positions[idx].y += d.y * weight;
            out.positions[idx].z += d.z * weight;
        }
    }
    return out;
}

MorphIntegrityReport checkMorphIntegrity(const Mesh& baseMesh,
                                         const std::vector<MorphTarget>& targets) {
    MorphIntegrityReport rep;
    rep.targetCount = targets.size();
    if (targets.empty()) {
        rep.violationCount = 1;
        rep.valid = false;
        rep.hint = "morph target bank is empty";
        return rep;
    }

    size_t nv = baseMesh.positions.size();
    size_t nf = baseMesh.triangles.size() / 3;
    std::vector<bool> strictlyRigidVert(nv, false);
    for (size_t f = 0; f < nf; f++) {
        std::string mat = f < baseMesh.faceMaterials.size() ? baseMesh.faceMaterials[f] : "stone";
        if (isRigidFacialMaterial(mat)) {
            strictlyRigidVert[baseMesh.triangles[f * 3]] = true;
            strictlyRigidVert[baseMesh.triangles[f * 3 + 1]] = true;
            strictlyRigidVert[baseMesh.triangles[f * 3 + 2]] = true;
        }
    }

    std::vector<Vec3> restFaceNormals(nf);
    std::vector<double> restFaceArea2(nf);
    for (size_t f = 0; f < nf; f++) {
        Vec3 cr = cross3(sub3(baseMesh.positions[baseMesh.triangles[f * 3 + 1]],
                              baseMesh.positions[baseMesh.triangles[f * 3]]),
                         sub3(baseMesh.positions[baseMesh.triangles[f * 3 + 2]],
                              baseMesh.positions[baseMesh.triangles[f * 3]]));
        restFaceArea2[f] = len3(cr);
        restFaceNormals[f] = norm3(cr);
    }

    for (const auto& t : targets) {
        if (t.sparseIndices.empty() || t.sparseIndices.size() != t.positionDeltas.size()) {
            rep.emptyTargets++;
            continue;
        }
        std::vector<Vec3> posed = baseMesh.positions;
        for (size_t k = 0; k < t.sparseIndices.size(); k++) {
            uint32_t v = t.sparseIndices[k];
            const Vec3& d = t.positionDeltas[k];
            if (!std::isfinite(d.x + d.y + d.z) || v >= nv) {
                rep.nonFiniteDeltas++;
                continue;
            }
            if (strictlyRigidVert[v] && len3(d) > 1e-5) {
                rep.rigidLeakVertices++;
            }
            posed[v] = {posed[v].x + d.x, posed[v].y + d.y, posed[v].z + d.z};
        }
        for (size_t f = 0; f < nf; f++) {
            if (restFaceArea2[f] < 4e-5) {
                continue;
            }
            Vec3 cr = cross3(
                sub3(posed[baseMesh.triangles[f * 3 + 1]], posed[baseMesh.triangles[f * 3]]),
                sub3(posed[baseMesh.triangles[f * 3 + 2]], posed[baseMesh.triangles[f * 3]]));
            double a2 = len3(cr);
            if (a2 < restFaceArea2[f] * 0.02 || dot3(norm3(cr), restFaceNormals[f]) < -0.35) {
                rep.invertedTriangles++;
            }
        }
    }

    rep.violationCount =
        rep.emptyTargets + rep.nonFiniteDeltas + rep.rigidLeakVertices + rep.invertedTriangles;
    rep.valid = (rep.violationCount == 0);
    if (!rep.valid) {
        rep.hint = "facial morph integrity failed (empty=" + std::to_string(rep.emptyTargets) +
                   ", rigid_leak=" + std::to_string(rep.rigidLeakVertices) +
                   ", inverted_tris=" + std::to_string(rep.invertedTriangles) + ")";
    } else {
        rep.hint = "all sparse morph targets pass rigid-isolation and non-inversion checks";
    }
    return rep;
}

J morphTargetsToJSON(const std::vector<MorphTarget>& targets,
                     const MorphIntegrityReport& integrity) {
    J arr = J::array();
    for (const auto& t : targets) {
        J pos = J::array(), nrm = J::array();
        for (const auto& d : t.positionDeltas) {
            pos.push_back({d.x, d.y, d.z});
        }
        for (const auto& d : t.normalDeltas) {
            nrm.push_back({d.x, d.y, d.z});
        }
        arr.push_back({{"name", t.name},
                       {"sparse_indices", t.sparseIndices},
                       {"position_deltas", pos},
                       {"normal_deltas", nrm},
                       {"default_weight", t.defaultWeight}});
    }
    return {{"targets", arr},
            {"integrity",
             {{"target_count", integrity.targetCount},
              {"empty_targets", integrity.emptyTargets},
              {"non_finite_deltas", integrity.nonFiniteDeltas},
              {"rigid_leak_vertices", integrity.rigidLeakVertices},
              {"inverted_triangles", integrity.invertedTriangles},
              {"violation_count", integrity.violationCount},
              {"valid", integrity.valid},
              {"hint", integrity.hint}}}};
}

std::pair<std::vector<MorphTarget>, MorphIntegrityReport> morphTargetsFromJSON(const J& j) {
    std::vector<MorphTarget> targets;
    for (const auto& tj : j.at("targets")) {
        MorphTarget t;
        t.name = tj.at("name").get<std::string>();
        t.sparseIndices = tj.at("sparse_indices").get<std::vector<uint32_t>>();
        for (const auto& p : tj.at("position_deltas")) {
            t.positionDeltas.push_back(
                {p[0].get<double>(), p[1].get<double>(), p[2].get<double>()});
        }
        for (const auto& n : tj.at("normal_deltas")) {
            t.normalDeltas.push_back({n[0].get<double>(), n[1].get<double>(), n[2].get<double>()});
        }
        t.defaultWeight = tj.value("default_weight", 0.0f);
        targets.push_back(std::move(t));
    }
    MorphIntegrityReport rep;
    if (j.contains("integrity")) {
        const auto& ig = j["integrity"];
        rep.targetCount = ig.value("target_count", targets.size());
        rep.emptyTargets = ig.value("empty_targets", size_t(0));
        rep.nonFiniteDeltas = ig.value("non_finite_deltas", size_t(0));
        rep.rigidLeakVertices = ig.value("rigid_leak_vertices", size_t(0));
        rep.invertedTriangles = ig.value("inverted_triangles", size_t(0));
        rep.violationCount = ig.value("violation_count", size_t(0));
        rep.valid = ig.value("valid", true);
        rep.hint = ig.value("hint", "");
    }
    return {std::move(targets), std::move(rep)};
}

} // namespace forge
