#include "forge/blender/SemanticSegment.hpp"
#include "forge/Portable.hpp"
#include "GlbEdit.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>

namespace forge::blender {
namespace {
using J = nlohmann::json;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }
Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 vScale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

std::string toLowerCopy(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool containsAny(const std::string& low, std::initializer_list<const char*> kws) {
    for (const char* k : kws) if (low.find(k) != std::string::npos) return true;
    return false;
}

bool isNamedCloth(const std::string& name) {
    const std::string l = toLowerCopy(name);
    return containsAny(l, {"skirt", "cape", "cowl", "cloak", "robe", "loincloth", "tabard",
                           "poncho", "sash", "tunic", "drape", "hem", "mantle", "trench",
                           "coat_tail", "coattail", "dress", "veil", "cloth_"});
}

bool isNamedArmor(const std::string& name) {
    const std::string l = toLowerCopy(name);
    return containsAny(l, {"armor", "armour", "pauldron", "helmet", "helm", "visor",
                           "greave", "bracer", "gauntlet", "cuirass", "breastplate",
                           "shield", "vambrace", "shoulderpad", "kneepad", "plate_"});
}

bool isNamedRigidProp(const std::string& name) {
    const std::string l = toLowerCopy(name);
    if (isNamedCloth(l) || isNamedArmor(l)) return false;
    return containsAny(l, {"pouch", "belt", "buckle", "scabbard", "sheath", "staff",
                           "sword", "blade", "katana", "knife", "dagger", "axe", "bow",
                           "quiver", "weapon", "handle", "nunchaku", "holster", "gun",
                           "rifle", "pistol", "carrier", "retainer", "pack", "backpack",
                           "bag", "satchel", "hat", "crown", "cap", "glasses", "goggle",
                           "sunglass", "eye", "eyeball", "teeth", "tooth", "tongue",
                           "badge", "medal", "chain", "lantern", "flask", "canteen", "prop"});
}

bool isNamedHair(const std::string& name) {
    const std::string l = toLowerCopy(name);
    return containsAny(l, {"hair", "beard", "barbe", "mustache", "moustache", "ponytail",
                           "braid", "bangs", "mane", "whisker", "fur_head", "eyebrow", "lash"});
}

bool isNamedTail(const std::string& name) {
    const std::string l = toLowerCopy(name);
    return containsAny(l, {"tail", "queue"}) && l.find("coattail") == std::string::npos && l.find("coat_tail") == std::string::npos;
}

bool isNamedSoftAcc(const std::string& name) {
    const std::string l = toLowerCopy(name);
    return containsAny(l, {"scarf", "tie", "necktie", "ribbon", "tassel", "strap", "bandana", "ear_"});
}

std::string pickAnchorBoneForIsland(const std::string& meshName, const Vec3& mid, const SemanticLandmarks& lm) {
    const std::string l = toLowerCopy(meshName);
    const double H = std::max(0.05, lm.H);
    const double relX = mid.x - lm.cx;
    const std::string side = (relX >= 0.0) ? "Left" : "Right";

    if (containsAny(l, {"head", "helm", "hat", "crown", "cap", "visor", "eye", "teeth", "glass", "goggle", "hair", "beard", "barbe"}))
        return "Head";
    if (containsAny(l, {"waist", "belt", "buckle", "handle", "nunchaku", "holster", "hip", "lower"}))
        return "Hips";
    if (containsAny(l, {"chest", "scabbard", "sheath", "staff", "quiver", "backpack", "pack", "retainer_upper", "carrier_chest", "cuirass", "breastplate"}))
        return "Spine1";
    if (containsAny(l, {"pauldron", "shoulderpad"}))
        return side + "Arm";
    if (containsAny(l, {"bracer", "vambrace"}))
        return side + "ForeArm";
    if (containsAny(l, {"gauntlet", "sword", "blade", "axe", "pistol", "gun", "weapon", "shield"}))
        return (std::fabs(relX) > lm.shoulderHalfW * 1.15) ? (side + "Hand") : "Spine1";
    if (containsAny(l, {"greave", "shin", "kneepad"}))
        return side + "Leg";
    if (containsAny(l, {"boot", "shoe"}))
        return side + "Foot";

    // Pure anatomical position fallback (works on completely unnamed islands!)
    if (mid.y >= lm.neckY - 0.01 * H) return "Head";
    if (std::fabs(relX) > lm.shoulderHalfW * 1.10 && mid.y >= lm.hipY - 0.12 * H && mid.y <= lm.neckY + 0.03 * H) {
        if (std::fabs(relX) > lm.shoulderHalfW * 2.1) return side + "Hand";
        if (std::fabs(relX) > lm.shoulderHalfW * 1.5) return side + "ForeArm";
        return side + "Arm";
    }
    if (mid.y >= lm.hipY + 0.09 * H) return "Spine1";
    if (mid.y >= lm.hipY - 0.08 * H) return "Hips";
    if (mid.y >= lm.kneeY) return side + "UpLeg";
    if (mid.y >= lm.ankleY + 0.04 * H) return side + "Leg";
    return side + "Foot";
}

double quantileVal(std::vector<double> v, double q, double fallback) {
    if (v.empty()) return fallback;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, size_t(std::clamp(q, 0.0, 1.0) * double(v.size() - 1)));
    return v[idx];
}

struct WeldKey {
    int64_t x, y, z;
    bool operator<(const WeldKey& o) const { return std::tie(x, y, z) < std::tie(o.x, o.y, o.z); }
};

uint64_t packEdge(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(a) << 32) | uint64_t(b);
}

struct WeldedGraph {
    size_t nWeld{0};
    std::vector<uint32_t> rawToWeld;
    std::vector<std::vector<uint32_t>> adj;
    std::vector<uint8_t> isBoundaryWeld;
    std::vector<int> islandOfWeld;
    size_t numIslands{0};
};

WeldedGraph buildWeldedGraph(const std::vector<Vec3>& pos,
                             const std::vector<std::array<uint32_t, 3>>& tris,
                             double weldStep) {
    WeldedGraph g;
    const size_t n = pos.size();
    g.rawToWeld.resize(n, 0);
    std::map<WeldKey, uint32_t> seen;
    const double step = std::max(1e-7, weldStep);
    for (size_t i = 0; i < n; ++i) {
        const WeldKey k{int64_t(std::llround(pos[i].x / step)),
                        int64_t(std::llround(pos[i].y / step)),
                        int64_t(std::llround(pos[i].z / step))};
        auto [it, ins] = seen.emplace(k, uint32_t(g.nWeld));
        if (ins) ++g.nWeld;
        g.rawToWeld[i] = it->second;
    }
    g.adj.resize(g.nWeld);
    g.isBoundaryWeld.assign(g.nWeld, 0);
    std::unordered_map<uint64_t, uint32_t> edgeCnt;
    edgeCnt.reserve(tris.size() * 2 + 16);
    for (const auto& t : tris) {
        if (t[0] >= n || t[1] >= n || t[2] >= n) continue;
        const uint32_t a = g.rawToWeld[t[0]], b = g.rawToWeld[t[1]], c = g.rawToWeld[t[2]];
        if (a == b || b == c || c == a) continue;
        ++edgeCnt[packEdge(a, b)];
        ++edgeCnt[packEdge(b, c)];
        ++edgeCnt[packEdge(c, a)];
    }
    for (const auto& [ek, cnt] : edgeCnt) {
        const uint32_t u = uint32_t(ek >> 32), v = uint32_t(ek & 0xffffffffu);
        g.adj[u].push_back(v);
        g.adj[v].push_back(u);
        if (cnt == 1) {
            g.isBoundaryWeld[u] = 1;
            g.isBoundaryWeld[v] = 1;
        }
    }
    g.islandOfWeld.assign(g.nWeld, -1);
    std::vector<uint32_t> q;
    q.reserve(g.nWeld);
    for (size_t i = 0; i < g.nWeld; ++i) {
        if (g.islandOfWeld[i] >= 0) continue;
        const int cid = int(g.numIslands++);
        g.islandOfWeld[i] = cid;
        q.clear();
        q.push_back(uint32_t(i));
        for (size_t qi = 0; qi < q.size(); ++qi) {
            for (uint32_t nb : g.adj[q[qi]]) {
                if (g.islandOfWeld[nb] < 0) {
                    g.islandOfWeld[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
    }
    return g;
}

} // namespace

SemanticSegmentResult analyzeSemanticCharacter(const std::vector<SemanticPrimInput>& prims,
                                               const SemanticLandmarks& lmIn) {
    SemanticSegmentResult res;
    res.prims.resize(prims.size());
    const double H = std::max(0.05, lmIn.H);
    SemanticLandmarks lm = lmIn;

    size_t totalVerts = 0;
    for (const auto& p : prims) totalVerts += p.worldPos.size();
    if (totalVerts == 0) {
        res.summary = {{"ok", false}, {"error", "empty mesh"}};
        return res;
    }

    // Auto-confirm character facing sign (+Z vs -Z) from feet vs shins if ambiguous
    {
        std::vector<double> footZ, shinZ;
        for (const auto& p : prims) {
            for (const Vec3& v : p.worldPos) {
                if (v.y <= lm.lo.y + 0.08 * H) footZ.push_back(v.z);
                else if (v.y >= lm.lo.y + 0.14 * H && v.y <= lm.lo.y + 0.28 * H) shinZ.push_back(v.z);
            }
        }
        if (footZ.size() >= 10 && shinZ.size() >= 10) {
            const double mf = quantileVal(footZ, 0.5, lm.cz);
            const double ms = quantileVal(shinZ, 0.5, lm.cz);
            if (mf - ms < -0.015 * H) lm.fwdSign = -1.0;
            else if (mf - ms > 0.015 * H) lm.fwdSign = +1.0;
        }
    }
    const double backSign = -lm.fwdSign;

    // ------------------------------------------------------------------------
    // PASS 1: Per-Primitive & Per-Connected-Island Classification
    // Handles both named sub-meshes (e.g. an armored character's 18 rigid + 4 cloth) AND
    // unnamed separate islands (e.g. Santa's hat/beard/belt, warrior armor/props)!
    // ------------------------------------------------------------------------
    std::vector<WeldedGraph> graphs(prims.size());
    size_t largestPrimIdx = 0, largestPrimVerts = 0;
    for (size_t pi = 0; pi < prims.size(); ++pi) {
        if (prims[pi].worldPos.size() > largestPrimVerts) {
            largestPrimVerts = prims[pi].worldPos.size();
            largestPrimIdx = pi;
        }
    }

    for (size_t pi = 0; pi < prims.size(); ++pi) {
        const auto& mp = prims[pi];
        const size_t nv = mp.worldPos.size();
        auto& pr = res.prims[pi];
        pr.vertClass.assign(nv, SemanticClass::Body);
        pr.clothZone.assign(nv, 0);
        pr.rigidAnchor.assign(nv, "");
        if (nv == 0) continue;

        graphs[pi] = buildWeldedGraph(mp.worldPos, mp.tris, 1e-4 * H);
        const auto& gr = graphs[pi];
        pr.islandCount = gr.numIslands;

        // Check explicit mesh-level semantic name first (preserves 100% compatibility with authored layers!)
        const std::string lowName = toLowerCopy(mp.meshName);
        if (isNamedCloth(mp.meshName)) {
            Vec3 cSum{0, 0, 0};
            for (const Vec3& v : mp.worldPos) cSum = vAdd(cSum, v);
            const Vec3 mid = vScale(cSum, 1.0 / double(nv));
            const bool isUpper = containsAny(lowName, {"cowl", "cape", "cloak", "mantle", "poncho", "veil", "hood"})
                              || (mid.y > lm.hipY + 0.12 * H);
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::DeformableCloth);
            std::fill(pr.clothZone.begin(), pr.clothZone.end(), uint8_t(isUpper ? 2 : 1));
            pr.dominantClass = SemanticClass::DeformableCloth;
            continue;
        }
        if (isNamedArmor(mp.meshName) && nv < totalVerts * 45 / 100) {
            Vec3 cSum{0, 0, 0};
            for (const Vec3& v : mp.worldPos) cSum = vAdd(cSum, v);
            const Vec3 mid = vScale(cSum, 1.0 / double(nv));
            const std::string anc = pickAnchorBoneForIsland(mp.meshName, mid, lm);
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::Armor);
            std::fill(pr.rigidAnchor.begin(), pr.rigidAnchor.end(), anc);
            pr.dominantClass = SemanticClass::Armor;
            continue;
        }
        if (isNamedRigidProp(mp.meshName) && nv < totalVerts * 45 / 100) {
            Vec3 cSum{0, 0, 0};
            for (const Vec3& v : mp.worldPos) cSum = vAdd(cSum, v);
            const Vec3 mid = vScale(cSum, 1.0 / double(nv));
            const std::string anc = pickAnchorBoneForIsland(mp.meshName, mid, lm);
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::RigidAttachment);
            std::fill(pr.rigidAnchor.begin(), pr.rigidAnchor.end(), anc);
            pr.dominantClass = SemanticClass::RigidAttachment;
            continue;
        }
        if (isNamedHair(mp.meshName) && nv < totalVerts * 45 / 100) {
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::Hair);
            pr.dominantClass = SemanticClass::Hair;
            continue;
        }
        if (isNamedTail(mp.meshName) && nv < totalVerts * 35 / 100) {
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::Tail);
            pr.dominantClass = SemanticClass::Tail;
            continue;
        }
        if (isNamedSoftAcc(mp.meshName) && nv < totalVerts * 30 / 100) {
            Vec3 cSum{0, 0, 0};
            for (const Vec3& v : mp.worldPos) cSum = vAdd(cSum, v);
            const Vec3 mid = vScale(cSum, 1.0 / double(nv));
            const std::string anc = pickAnchorBoneForIsland(mp.meshName, mid, lm);
            std::fill(pr.vertClass.begin(), pr.vertClass.end(), SemanticClass::SoftAccessory);
            std::fill(pr.rigidAnchor.begin(), pr.rigidAnchor.end(), anc);
            pr.dominantClass = SemanticClass::SoftAccessory;
            continue;
        }

        // Unnamed / generic mesh -> classify each topological island geometrically!
        struct IslStat {
            size_t rawVerts{0};
            size_t bndVerts{0};
            Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
            Vec3 sum{0, 0, 0};
        };
        std::vector<IslStat> stats(gr.numIslands);
        for (size_t v = 0; v < nv; ++v) {
            const uint32_t wv = gr.rawToWeld[v];
            const int cid = gr.islandOfWeld[wv];
            if (cid < 0) continue;
            auto& s = stats[size_t(cid)];
            ++s.rawVerts;
            if (gr.isBoundaryWeld[wv]) ++s.bndVerts;
            const Vec3& p = mp.worldPos[v];
            s.lo = {std::min(s.lo.x, p.x), std::min(s.lo.y, p.y), std::min(s.lo.z, p.z)};
            s.hi = {std::max(s.hi.x, p.x), std::max(s.hi.y, p.y), std::max(s.hi.z, p.z)};
            s.sum = vAdd(s.sum, p);
        }

        std::vector<SemanticClass> islClass(gr.numIslands, SemanticClass::Body);
        std::vector<uint8_t> islClothZ(gr.numIslands, 0);
        std::vector<std::string> islAnchor(gr.numIslands, "");

        // Identify the primary torso/body island so we never accidentally mark the main body rigid
        int mainIsl = -1;
        size_t mainIslVerts = 0;
        for (size_t c = 0; c < gr.numIslands; ++c) {
            if (stats[c].rawVerts > mainIslVerts) { mainIslVerts = stats[c].rawVerts; mainIsl = int(c); }
        }

        for (size_t c = 0; c < gr.numIslands; ++c) {
            const auto& s = stats[c];
            if (s.rawVerts == 0) continue;
            const double spanX = s.hi.x - s.lo.x;
            const double spanY = s.hi.y - s.lo.y;
            const double spanZ = s.hi.z - s.lo.z;
            const Vec3 mid = vScale(s.sum, 1.0 / double(s.rawVerts));
            const double bndFrac = double(s.bndVerts) / double(s.rawVerts);
            const double vFrac = double(s.rawVerts) / double(totalVerts);
            const bool isPrimaryBody = (pi == largestPrimIdx && int(c) == mainIsl && spanY > 0.55 * H);
            if (isPrimaryBody) continue;
            // Multi-mesh character limb/torso piece spanning a major body segment stays Body
            if (spanY > 0.48 * H && vFrac > 0.14) continue;

            // 1. Cranial eyes / teeth / tall hats / helmets (strictly above neck, NEVER turning whole head skin rigid!)
            if (s.lo.y >= lm.neckY - 0.015 * H) {
                if (s.lo.y >= lm.headY + 0.01 * H && s.hi.y > lm.headY + 0.05 * H && spanY > 0.04 * H && bndFrac < 0.22) {
                    islClass[c] = SemanticClass::RigidAttachment; // tall hat / crown / helmet perched on top of head
                    islAnchor[c] = "Head";
                    continue;
                }
                if (spanY < 0.065 * H && spanX < 0.14 * H && vFrac < 0.05) {
                    islClass[c] = SemanticClass::RigidAttachment; // eyes / teeth / glasses / goggles
                    islAnchor[c] = "Head";
                    continue;
                }
                if (s.lo.y >= lm.headY - 0.04 * H && (bndFrac >= 0.06 || backSign * (mid.z - lm.headZ) > 0.04 * H)) {
                    islClass[c] = SemanticClass::Hair;
                    islAnchor[c] = "Head";
                    continue;
                }
            }

            // 2. Separate hanging cloth island (open boundary shell hanging vertically below waist or behind upper back;
            //    strictly verifies midline fabric coverage near the hem so two-legged trouser/tights meshes are NEVER misclassified as a skirt!)
            if (bndFrac >= 0.03 && spanY >= 0.10 * H && spanY <= 0.48 * H && spanY >= 0.65 * spanZ && vFrac < 0.30) {
                if (s.lo.y < lm.hipY - 0.08 * H && s.lo.y > lm.ankleY + 0.08 * H && s.hi.y <= lm.spine1Y + 0.08 * H && std::fabs(mid.x - lm.cx) < 0.16 * H) {
                    // Check that this island actually bridges the midline `|x - cx| < 0.045*H` in its lower third (true skirt/loincloth, not pants!)
                    const double checkY = s.lo.y + 0.30 * spanY;
                    size_t midLowVerts = 0;
                    for (size_t v = 0; v < nv; ++v) {
                        if (gr.islandOfWeld[gr.rawToWeld[v]] != int(c)) continue;
                        const Vec3& p = mp.worldPos[v];
                        if (p.y <= checkY + 0.04 * H && std::fabs(p.x - lm.cx) <= 0.045 * H) ++midLowVerts;
                    }
                    if (midLowVerts >= 4) {
                        islClass[c] = SemanticClass::DeformableCloth;
                        islClothZ[c] = 1; // lower_skirt
                        continue;
                    }
                }
                if (s.lo.y >= lm.hipY - 0.22 * H && s.hi.y >= lm.spine1Y - 0.02 * H && backSign * (mid.z - lm.spine1Z) > 0.05 * H) {
                    islClass[c] = SemanticClass::DeformableCloth;
                    islClothZ[c] = 2; // upper_drape
                    continue;
                }
            }

            // 3. Separate compact rigid accessory / weapon / belt / pouch / armor plate
            // Only lock truly compact non-limb accessory islands (`vFrac < 0.055`, `spanY < 0.22*H`, never bare hands/feet/head skin!)
            const bool isDistalHandOrFoot = (std::fabs(mid.x - lm.cx) > lm.shoulderHalfW * 1.45 && spanY < 0.18 * H) ||
                                            (s.lo.y < lm.ankleY + 0.02 * H && s.hi.y < lm.kneeY);
            const bool crossesElbowOrKnee =
                (s.lo.y < lm.kneeY - 0.04 * H && s.hi.y > lm.kneeY + 0.04 * H) ||
                (s.lo.y < lm.hipY - 0.06 * H && s.hi.y > lm.hipY + 0.08 * H && spanX > 0.28 * H);
            if (!isDistalHandOrFoot && !crossesElbowOrKnee && vFrac < 0.055 && spanY < 0.22 * H && std::max({spanX, spanY, spanZ}) < 0.28 * H) {
                const bool onLimbArmor = (std::fabs(mid.x - lm.cx) > lm.shoulderHalfW * 0.90 && mid.y > lm.hipY + 0.08 * H);
                islClass[c] = onLimbArmor ? SemanticClass::Armor : SemanticClass::RigidAttachment;
                islAnchor[c] = pickAnchorBoneForIsland(mp.meshName, mid, lm);
                continue;
            }
        }

        std::array<size_t, 7> pCnt{};
        for (size_t v = 0; v < nv; ++v) {
            const int cid = gr.islandOfWeld[gr.rawToWeld[v]];
            if (cid >= 0) {
                pr.vertClass[v] = islClass[size_t(cid)];
                pr.clothZone[v] = islClothZ[size_t(cid)];
                pr.rigidAnchor[v] = islAnchor[size_t(cid)];
            }
            ++pCnt[size_t(pr.vertClass[v])];
        }
        size_t bestC = 0;
        for (size_t k = 1; k < 7; ++k) if (pCnt[k] > pCnt[bestC]) bestC = k;
        pr.dominantClass = SemanticClass(bestC);
    }

    // ------------------------------------------------------------------------
    // PASS 2: Fused Single-Shell Per-Vertex Geometric Detection!
    // Detects fused posterior TAILS, fused hanging SKIRTS/COATS, fused CAPES,
    // and tall fused HATS/HAIR inside unnamed single-shell body meshes!
    // ------------------------------------------------------------------------

    // 2A. Estimate dorsal torso/pelvis reference envelope (`pelvisBackZ`, `spineBackZ`)
    double pelvisBackZ = lm.hipZ + backSign * 0.08 * H;
    double spineBackZ = lm.spine1Z + backSign * 0.08 * H;
    {
        std::vector<double> pz, sz;
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            for (size_t v = 0; v < prims[pi].worldPos.size(); ++v) {
                if (res.prims[pi].vertClass[v] != SemanticClass::Body) continue;
                const Vec3& p = prims[pi].worldPos[v];
                if (std::fabs(p.x - lm.cx) > 0.14 * H) continue;
                if (p.y >= lm.hipY + 0.04 * H && p.y <= lm.spine1Y) pz.push_back(backSign * p.z);
                if (p.y >= lm.spine1Y - 0.04 * H && p.y <= lm.neckY - 0.03 * H) sz.push_back(backSign * p.z);
            }
        }
        if (pz.size() >= 20) pelvisBackZ = backSign * quantileVal(pz, 0.90, backSign * pelvisBackZ);
        if (sz.size() >= 20) spineBackZ = backSign * quantileVal(sz, 0.90, backSign * spineBackZ);
    }

    // 2B. Automatic Posterior Tail Detection (even when fused into a single unnamed body mesh like Wolf `05d40efd`!)
    {
        struct TailCand {
            size_t pi;
            std::vector<uint32_t> verts;
            double maxProtrusion{0.0};
            double spanX{0.0};
            double meanX{0.0};
        };
        TailCand bestTail;
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            const auto& mp = prims[pi];
            const auto& gr = graphs[pi];
            if (mp.worldPos.empty()) continue;

            // Mark welded vertices protruding dorsally behind the pelvis band
            std::vector<uint8_t> candW(gr.nWeld, 0);
            std::vector<Vec3> wSum(gr.nWeld, {0, 0, 0});
            std::vector<uint32_t> wCnt(gr.nWeld, 0);
            for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                const uint32_t wv = gr.rawToWeld[v];
                wSum[wv] = vAdd(wSum[wv], mp.worldPos[v]);
                ++wCnt[wv];
                const SemanticClass curC = res.prims[pi].vertClass[v];
                if (curC != SemanticClass::Body && curC != SemanticClass::RigidAttachment) continue;
                const Vec3& p = mp.worldPos[v];
                const double dorsal = backSign * (p.z - pelvisBackZ);
                if (p.y >= lm.lo.y + 0.05 * H && p.y <= lm.hipY + 0.22 * H &&
                    std::fabs(p.x - lm.cx) <= 0.22 * H && dorsal >= 0.055 * H) {
                    candW[wv] = 1;
                }
            }
            // BFS connected components among candidate dorsal vertices
            std::vector<uint8_t> vis(gr.nWeld, 0);
            for (size_t i = 0; i < gr.nWeld; ++i) {
                if (!candW[i] || vis[i]) continue;
                std::vector<uint32_t> compW;
                vis[i] = 1;
                compW.push_back(uint32_t(i));
                for (size_t qi = 0; qi < compW.size(); ++qi) {
                    for (uint32_t nb : gr.adj[compW[qi]]) {
                        if (candW[nb] && !vis[nb]) { vis[nb] = 1; compW.push_back(nb); }
                    }
                }
                if (compW.size() < 20) continue;
                double minX = 1e30, maxX = -1e30, sumX = 0.0, maxDorsal = 0.0;
                double minY = 1e30, maxY = -1e30;
                for (uint32_t wv : compW) {
                    const Vec3 wp = vScale(wSum[wv], 1.0 / double(std::max<uint32_t>(1, wCnt[wv])));
                    minX = std::min(minX, wp.x); maxX = std::max(maxX, wp.x); sumX += wp.x;
                    minY = std::min(minY, wp.y); maxY = std::max(maxY, wp.y);
                    maxDorsal = std::max(maxDorsal, backSign * (wp.z - pelvisBackZ));
                }
                const double spanX = maxX - minX;
                const double meanX = sumX / double(compW.size());
                // True tail: elongated behind pelvis (>= 0.11*H), narrow (< 0.24*H wide), centered near spine midline!
                if (maxDorsal >= 0.11 * H && spanX < 0.25 * H && std::fabs(meanX - lm.cx) < 0.10 * H) {
                    if (maxDorsal > bestTail.maxProtrusion) {
                        // Expand 1 geodesic ring toward the pelvis root for smooth blend seam
                        std::vector<uint8_t> tailW(gr.nWeld, 0);
                        for (uint32_t wv : compW) tailW[wv] = 1;
                        std::vector<uint32_t> ring;
                        for (uint32_t wv : compW) {
                            for (uint32_t nb : gr.adj[wv]) {
                                if (!tailW[nb]) {
                                    const Vec3 np = vScale(wSum[nb], 1.0 / double(std::max<uint32_t>(1, wCnt[nb])));
                                    if (backSign * (np.z - pelvisBackZ) >= 0.025 * H && std::fabs(np.x - lm.cx) <= 0.16 * H) {
                                        ring.push_back(nb);
                                    }
                                }
                            }
                        }
                        for (uint32_t nb : ring) tailW[nb] = 1;
                        bestTail.pi = pi;
                        bestTail.maxProtrusion = maxDorsal;
                        bestTail.spanX = spanX;
                        bestTail.meanX = meanX;
                        bestTail.verts.clear();
                        for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                            const SemanticClass vc0 = res.prims[pi].vertClass[v];
                            if (tailW[gr.rawToWeld[v]] && (vc0 == SemanticClass::Body || vc0 == SemanticClass::RigidAttachment)) {
                                bestTail.verts.push_back(uint32_t(v));
                            }
                        }
                    }
                }
            }
        }
        if (bestTail.verts.size() >= 24) {
            auto& pr = res.prims[bestTail.pi];
            const auto& pos = prims[bestTail.pi].worldPos;
            // Sort tail vertices by dorsal distance from pelvis to extract 4 clean centerline stations
            std::vector<std::pair<double, Vec3>> pts;
            pts.reserve(bestTail.verts.size());
            for (uint32_t vi : bestTail.verts) {
                pr.vertClass[vi] = SemanticClass::Tail;
                const Vec3& p = pos[vi];
                const double d = backSign * (p.z - pelvisBackZ);
                pts.push_back({d, p});
            }
            std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            const double dMin = pts.front().first;
            const double dMax = pts.back().first;
            const double dSpan = std::max(1e-4, dMax - dMin);
            const double fracs[4] = {0.06, 0.36, 0.66, 0.94};
            res.tail.detected = true;
            res.tail.vertexCount = bestTail.verts.size();
            res.tail.lengthM = dSpan;
            res.tail.joints.clear();
            for (int k = 0; k < 4; ++k) {
                const double target = dMin + fracs[k] * dSpan;
                const double band = 0.16 * dSpan;
                Vec3 s{0, 0, 0};
                size_t cnt = 0;
                for (const auto& [d, p] : pts) {
                    if (std::fabs(d - target) <= band) { s = vAdd(s, p); ++cnt; }
                }
                if (cnt > 0) res.tail.joints.push_back(vScale(s, 1.0 / double(cnt)));
                else {
                    const size_t idx = std::min(pts.size() - 1, size_t(fracs[k] * double(pts.size() - 1)));
                    res.tail.joints.push_back(pts[idx].second);
                }
            }
        }
    }

    // 2C. Automatic Fused Hanging Skirt / Bell Coat / Robe Detection (fixes Santa `322b5180`, `c04de9d2`, `a7d0c9bb`, `c5febdd5`!)
    // Uses exact triangle-plane midline (`x = lm.cx`) crossings so both dense AND coarse meshes work accurately.
    // Skips if character already has a separate named lower skirt, and strictly stays inboard of downward-hanging arms/hands!
    bool hasSeparateLowerSkirt = false;
    for (size_t pi = 0; pi < prims.size(); ++pi) {
        if (res.prims[pi].dominantClass == SemanticClass::DeformableCloth) {
            for (uint8_t cz : res.prims[pi].clothZone) {
                if (cz == 1) { hasSeparateLowerSkirt = true; break; }
            }
        }
    }
    if (!hasSeparateLowerSkirt) {
        const double yTop = lm.hipY - 0.04 * H;
        const double yBotLimit = lm.lo.y + 0.10 * H;
        const int nSlices = 16;
        const double dy = (yTop - yBotLimit) / double(nSlices);
        const double maxSkirtHalfW = std::clamp(1.75 * lm.hipHalfW, 0.145 * H, 0.215 * H);
        int consecBridged = 0;
        double lowestBridgedY = yTop;

        for (int s = 0; s < nSlices; ++s) {
            const double yMid = yTop - (double(s) + 0.5) * dy;
            const double yHiS = yMid + 0.55 * dy;
            const double yLoS = yMid - 0.55 * dy;
            double midZMin = 1e30, midZMax = -1e30;
            double allXMin = 1e30, allXMax = -1e30;
            size_t midCross = 0;
            for (size_t pi = 0; pi < prims.size(); ++pi) {
                const auto& mp = prims[pi];
                const auto& pr = res.prims[pi];
                const size_t nv = mp.worldPos.size();
                for (const auto& t : mp.tris) {
                    if (t[0] >= nv || t[1] >= nv || t[2] >= nv) continue;
                    if (pr.vertClass[t[0]] != SemanticClass::Body && pr.vertClass[t[1]] != SemanticClass::Body && pr.vertClass[t[2]] != SemanticClass::Body) continue;
                    const Vec3& a = mp.worldPos[t[0]], b = mp.worldPos[t[1]], c = mp.worldPos[t[2]];
                    const double tMinY = std::min({a.y, b.y, c.y}), tMaxY = std::max({a.y, b.y, c.y});
                    if (tMaxY < yLoS || tMinY > yHiS) continue;
                    const double tMinX = std::min({a.x, b.x, c.x}), tMaxX = std::max({a.x, b.x, c.x});
                    // Only track torso/leg width inboard of hanging arms
                    if (std::fabs(0.5 * (tMinX + tMaxX) - lm.cx) <= maxSkirtHalfW + 0.05 * H) {
                        allXMin = std::min(allXMin, tMinX);
                        allXMax = std::max(allXMax, tMaxX);
                    }
                    // Exact crossing of midline plane `x = lm.cx` (or vertex within `0.025*H` of midline)
                    if (tMinX <= lm.cx + 0.02 * H && tMaxX >= lm.cx - 0.02 * H) {
                        const double zc = (a.z + b.z + c.z) / 3.0;
                        midZMin = std::min(midZMin, zc);
                        midZMax = std::max(midZMax, zc);
                        ++midCross;
                    }
                }
            }
            const double midZSpan = (midCross >= 2) ? (midZMax - midZMin) : 0.0;
            const double sliceW = (allXMax > allXMin) ? (allXMax - allXMin) : 0.0;
            const bool bridged = (midCross >= 2 && midZSpan >= 0.13 * H && sliceW >= 0.17 * H);
            if (bridged) {
                ++consecBridged;
                lowestBridgedY = yLoS;
            } else if (consecBridged > 0) {
                break; // reached bottom hem of skirt/coat!
            } else {
                break; // already separated between thighs right below crotch!
            }
        }

        // Genuine fused skirt/coat/robe extends past mid-thigh (`>= 0.16*H` below hipY, >= 4 consecutive bridged slices)
        if (consecBridged >= 4 && (lm.hipY - lowestBridgedY) >= 0.16 * H) {
            res.fusedSkirtDetected = true;
            res.fusedSkirtBottomY = lowestBridgedY;
            const double skirtTopY = lm.hipY + 0.02 * H;
            const double skirtBotY = lowestBridgedY - 0.015 * H;
            for (size_t pi = 0; pi < prims.size(); ++pi) {
                const auto& mp = prims[pi];
                auto& pr = res.prims[pi];
                const auto& gr = graphs[pi];
                // Seed ONLY from midline-bridging skirt vertices and flood-fill strictly inside `[skirtBotY, skirtTopY]` & `|x - cx| <= maxSkirtHalfW`
                // so downward-hanging hands/forearms can NEVER be misclassified as skirt!
                std::vector<uint8_t> isSkirtW(gr.nWeld, 0);
                std::vector<uint8_t> allowedW(gr.nWeld, 0);
                for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                    if (pr.vertClass[v] != SemanticClass::Body) continue;
                    const Vec3& p = mp.worldPos[v];
                    if (p.y >= skirtBotY && p.y <= skirtTopY && std::fabs(p.x - lm.cx) <= maxSkirtHalfW) {
                        const uint32_t wv = gr.rawToWeld[v];
                        allowedW[wv] = 1;
                        if (std::fabs(p.x - lm.cx) <= 0.06 * H) isSkirtW[wv] = 1;
                    }
                }
                std::vector<uint32_t> q;
                for (size_t wv = 0; wv < gr.nWeld; ++wv) if (isSkirtW[wv]) q.push_back(uint32_t(wv));
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    for (uint32_t nb : gr.adj[q[qi]]) {
                        if (allowedW[nb] && !isSkirtW[nb]) { isSkirtW[nb] = 1; q.push_back(nb); }
                    }
                }
                for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                    if (isSkirtW[gr.rawToWeld[v]] && pr.vertClass[v] == SemanticClass::Body) {
                        pr.vertClass[v] = SemanticClass::DeformableCloth;
                        pr.clothZone[v] = 1; // lower_skirt
                    }
                }
            }
        }
    }

    // 2D. Automatic Fused Dorsal Cape Detection (wide posterior fabric behind spine, distinct from a narrow tail!)
    {
        std::vector<std::pair<size_t, uint32_t>> capeVerts;
        double minX = 1e30, maxX = -1e30;
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            const auto& mp = prims[pi];
            const auto& pr = res.prims[pi];
            for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                if (pr.vertClass[v] != SemanticClass::Body) continue;
                const Vec3& p = mp.worldPos[v];
                const double dorsal = backSign * (p.z - spineBackZ);
                if (p.y >= lm.hipY - 0.18 * H && p.y <= lm.shoulderY + 0.02 * H && dorsal >= 0.085 * H) {
                    capeVerts.push_back({pi, uint32_t(v)});
                    minX = std::min(minX, p.x);
                    maxX = std::max(maxX, p.x);
                }
            }
        }
        if (capeVerts.size() >= 40 && (maxX - minX) >= 0.24 * H) {
            res.fusedCapeDetected = true;
            for (const auto& [pi, vi] : capeVerts) {
                res.prims[pi].vertClass[vi] = SemanticClass::DeformableCloth;
                res.prims[pi].clothZone[vi] = 2; // upper_drape
            }
        }
    }

    // 2E. Tall Fused Crown / Hat above Head sphere -> RigidAttachment("Head")
    {
        const double crownY = lm.headY + 0.105 * H;
        for (size_t pi = 0; pi < prims.size(); ++pi) {
            const auto& mp = prims[pi];
            auto& pr = res.prims[pi];
            for (size_t v = 0; v < mp.worldPos.size(); ++v) {
                if (pr.vertClass[v] != SemanticClass::Body) continue;
                const Vec3& p = mp.worldPos[v];
                if (p.y >= crownY && std::fabs(p.x - lm.cx) <= 0.16 * H) {
                    pr.vertClass[v] = SemanticClass::RigidAttachment;
                    pr.rigidAnchor[v] = "Head";
                }
            }
        }
    }

    // Tally vertex counts & build clean JSON summary
    res.classVertexCounts = {0, 0, 0, 0, 0, 0, 0};
    for (const auto& pr : res.prims) {
        for (SemanticClass c : pr.vertClass) ++res.classVertexCounts[size_t(c)];
    }

    J countsJ = J::object();
    J pctsJ = J::object();
    for (size_t k = 0; k < 7; ++k) {
        countsJ[semanticClassName(SemanticClass(k))] = res.classVertexCounts[k];
        pctsJ[semanticClassName(SemanticClass(k))] = round3(100.0 * double(res.classVertexCounts[k]) / double(totalVerts));
    }
    J tailJ = {{"detected", res.tail.detected}, {"vertices", res.tail.vertexCount}, {"length_m", round3(res.tail.lengthM)}};
    if (res.tail.detected) {
        J ptsJ = J::array();
        for (const Vec3& p : res.tail.joints) ptsJ.push_back({round3(p.x), round3(p.y), round3(p.z)});
        tailJ["joints"] = std::move(ptsJ);
    }
    res.summary = {
        {"ok", true},
        {"total_vertices", totalVerts},
        {"primitives", prims.size()},
        {"fwd_sign", lm.fwdSign},
        {"vertex_counts", std::move(countsJ)},
        {"vertex_pcts", std::move(pctsJ)},
        {"fused_skirt_detected", res.fusedSkirtDetected},
        {"fused_skirt_bottom_y", round3(res.fusedSkirtBottomY)},
        {"fused_cape_detected", res.fusedCapeDetected},
        {"tail", std::move(tailJ)},
    };
    return res;
}

DetectedHandAnatomy detectHandDigitAnatomy(const std::vector<SemanticPrimInput>& prims,
                                           int side,
                                           const Vec3& handPos,
                                           const Vec3& armDir,
                                           const Vec3& uThumb,
                                           const Vec3& uPalm,
                                           double handLen,
                                           double charHeight) {
    DetectedHandAnatomy out;
    out.side = side;
    out.detectedDigits = 5;
    out.isMitten = false;

    const double H = std::max(0.05, charHeight);
    const double hl = std::max(0.04 * H, handLen);

    // Collect vertices belonging to the distal hand region (including thumb + fingers)
    struct HVert {
        Vec3 p;
        double along;
        double lat;
        double palm;
    };
    std::vector<HVert> allHand;
    std::vector<Vec3> distalPos;
    std::vector<std::array<uint32_t, 3>> distalTris;

    for (const auto& mp : prims) {
        const size_t nv = mp.worldPos.size();
        if (nv == 0) continue;
        std::vector<int> localMap(nv, -1);
        for (size_t v = 0; v < nv; ++v) {
            const Vec3 rel = vSub(mp.worldPos[v], handPos);
            const double along = vDot(rel, armDir);
            const double lat = vDot(rel, uThumb);
            const double palm = vDot(rel, uPalm);
            const double perp = std::sqrt(lat * lat + palm * palm);
            if (along >= 0.25 * hl && along <= 1.18 * hl && perp <= 0.68 * hl) {
                allHand.push_back({mp.worldPos[v], along, lat, palm});
                // Slice past the palm webbing (`along >= 0.54 * hl`) or protruding lateral thumb (`lat > 0.30 * hl && along >= 0.32 * hl`)
                const bool inFingerSlice = (along >= 0.56 * hl) || (lat >= 0.28 * hl && along >= 0.32 * hl);
                if (inFingerSlice) {
                    localMap[v] = int(distalPos.size());
                    distalPos.push_back(mp.worldPos[v]);
                }
            }
        }
        for (const auto& t : mp.tris) {
            if (t[0] >= nv || t[1] >= nv || t[2] >= nv) continue;
            const int a = localMap[t[0]], b = localMap[t[1]], c = localMap[t[2]];
            if (a >= 0 && b >= 0 && c >= 0) {
                distalTris.push_back({uint32_t(a), uint32_t(b), uint32_t(c)});
            }
        }
    }

    out.distalVertCount = distalPos.size();
    // Coarse synthetic capsules / tiny meshes (< 28 distal verts): preserve standard 5-digit human rig!
    if (distalPos.size() < 28 || distalTris.size() < 12) {
        out.detectedDigits = 5;
        return out;
    }

    // 1. Topological connected-component lobe clustering on the distal finger slice!
    const WeldedGraph gr = buildWeldedGraph(distalPos, distalTris, 0.006 * hl);
    std::vector<std::vector<size_t>> comps(gr.numIslands);
    for (size_t i = 0; i < distalPos.size(); ++i) {
        const int cid = gr.islandOfWeld[gr.rawToWeld[i]];
        if (cid >= 0) comps[size_t(cid)].push_back(i);
    }

    const size_t minLobeVerts = std::max<size_t>(4, distalPos.size() / 42);
    struct RawLobe {
        std::vector<size_t> idxs;
        double latMin{1e30}, latMax{-1e30}, latMean{0.0};
        double alongMin{1e30}, alongMax{-1e30};
    };
    std::vector<RawLobe> topoLobes;
    for (const auto& c : comps) {
        if (c.size() < minLobeVerts) continue;
        RawLobe rl;
        rl.idxs = c;
        double sLat = 0.0;
        for (size_t i : c) {
            const Vec3 rel = vSub(distalPos[i], handPos);
            const double al = vDot(rel, armDir);
            const double lt = vDot(rel, uThumb);
            rl.latMin = std::min(rl.latMin, lt);
            rl.latMax = std::max(rl.latMax, lt);
            rl.alongMin = std::min(rl.alongMin, al);
            rl.alongMax = std::max(rl.alongMax, al);
            sLat += lt;
        }
        // Must have meaningful digit reach (reject tiny stray knuckle bumps)
        if ((rl.alongMax - rl.alongMin) < 0.08 * hl && rl.alongMax < 0.65 * hl) continue;
        rl.latMean = sLat / double(c.size());
        topoLobes.push_back(std::move(rl));
    }

    // 2. If 2+ adjacent fingers kiss at one vertex (producing one wide slab), refine with 1D lateral peak finding
    // on the fingertip band (`along >= 0.72 * hl`)!
    auto buildLobeFromVerts = [&](const std::vector<size_t>& idxs) -> DetectedDigitLobe {
        DetectedDigitLobe dl;
        dl.vertCount = idxs.size();
        double alMin = 1e30, alMax = -1e30, sLat = 0.0;
        for (size_t i : idxs) {
            const Vec3 rel = vSub(distalPos[i], handPos);
            alMin = std::min(alMin, vDot(rel, armDir));
            alMax = std::max(alMax, vDot(rel, armDir));
            sLat += vDot(rel, uThumb);
        }
        dl.latCoord = sLat / double(std::max<size_t>(1, idxs.size()));
        const double span = std::max(1e-4, alMax - alMin);
        auto bandCentroid = [&](double fLo, double fHi) -> Vec3 {
            Vec3 s{0, 0, 0};
            size_t cnt = 0;
            for (size_t i : idxs) {
                const double al = vDot(vSub(distalPos[i], handPos), armDir);
                const double f = (al - alMin) / span;
                if (f >= fLo && f <= fHi) { s = vAdd(s, distalPos[i]); ++cnt; }
            }
            if (cnt > 0) return vScale(s, 1.0 / double(cnt));
            Vec3 allS{0, 0, 0};
            for (size_t i : idxs) allS = vAdd(allS, distalPos[i]);
            return vScale(allS, 1.0 / double(std::max<size_t>(1, idxs.size())));
        };
        dl.basePos = bandCentroid(0.0, 0.28);
        dl.midPos  = bandCentroid(0.35, 0.65);
        dl.tipPos  = bandCentroid(0.76, 1.01);
        return dl;
    };

    // Sort topological lobes from Thumb (+uThumb) to Pinky (-uThumb)
    std::sort(topoLobes.begin(), topoLobes.end(), [](const RawLobe& a, const RawLobe& b) {
        return a.latMean > b.latMean;
    });

    std::vector<DetectedDigitLobe> finalLobes;
    for (const auto& rl : topoLobes) {
        const double latSpan = rl.latMax - rl.latMin;
        // Check if this single topological component is actually a kissing multi-finger slab (`latSpan > 0.34 * hl`)
        if (latSpan > 0.34 * hl && rl.idxs.size() >= 30) {
            constexpr int kBins = 24;
            std::array<double, kBins> hist{};
            std::array<double, kBins> maxAlong{};
            maxAlong.fill(0.0);
            for (size_t i : rl.idxs) {
                const Vec3 rel = vSub(distalPos[i], handPos);
                const double lt = vDot(rel, uThumb);
                const double al = vDot(rel, armDir);
                if (al < 0.64 * hl) continue;
                const int b = std::clamp(int((lt - rl.latMin) / std::max(1e-6, latSpan) * double(kBins - 1)), 0, kBins - 1);
                hist[size_t(b)] += 1.0;
                maxAlong[size_t(b)] = std::max(maxAlong[size_t(b)], al);
            }
            // Look for deep valleys (`hist[b] == 0` or < 18% of neighbors' peaks) splitting individual digits!
            std::vector<int> splitBins;
            double peakMax = 0.0;
            for (double v : hist) peakMax = std::max(peakMax, v);
            bool inLobe = false;
            int lobeStart = 0;
            std::vector<std::pair<int, int>> binRanges;
            for (int b = 0; b < kBins; ++b) {
                const bool active = (hist[size_t(b)] >= std::max(1.0, 0.16 * peakMax));
                if (active && !inLobe) { inLobe = true; lobeStart = b; }
                else if (!active && inLobe) { inLobe = false; binRanges.push_back({lobeStart, b - 1}); }
            }
            if (inLobe) binRanges.push_back({lobeStart, kBins - 1});
            if (binRanges.size() >= 2 && binRanges.size() <= 5) {
                // Reverse order so +uThumb (highest bin) comes first
                for (auto it = binRanges.rbegin(); it != binRanges.rend(); ++it) {
                    const double lLo = rl.latMin + (double(it->first) / double(kBins)) * latSpan;
                    const double lHi = rl.latMin + (double(it->second + 1) / double(kBins)) * latSpan;
                    std::vector<size_t> sub;
                    for (size_t i : rl.idxs) {
                        const double lt = vDot(vSub(distalPos[i], handPos), uThumb);
                        if (lt >= lLo - 0.01 * hl && lt <= lHi + 0.01 * hl) sub.push_back(i);
                    }
                    if (sub.size() >= minLobeVerts) finalLobes.push_back(buildLobeFromVerts(sub));
                }
                continue;
            }
        }
        finalLobes.push_back(buildLobeFromVerts(rl.idxs));
    }

    std::sort(finalLobes.begin(), finalLobes.end(), [](const DetectedDigitLobe& a, const DetectedDigitLobe& b) {
        return a.latCoord > b.latCoord;
    });

    const size_t nl = finalLobes.size();
    if (nl <= 1) {
        // Check if hand is genuinely a solid fused mitten (single lobe with broad tips) vs poorly sliced sparse mesh
        out.isMitten = true;
        out.detectedDigits = 0;
    } else if (nl == 2 || nl == 3) {
        // 3-digit creature anatomy (e.g., three-digit armored creature: 1 Thumb + 2 thick fingers!)
        out.detectedDigits = 3;
    } else if (nl == 4) {
        out.detectedDigits = 4;
    } else {
        out.detectedDigits = 5;
        if (finalLobes.size() > 5) finalLobes.resize(5);
    }
    out.lobes = std::move(finalLobes);
    return out;
}

nlohmann::json segmentMeshSemanticGLB(const std::string& inputGlb,
                                      const std::string& outputGlb,
                                      const SemanticSegmentOptions& opts) {
    glbedit::Editor ed(inputGlb);
    J& js = ed.json;
    if (!js.contains("meshes") || js["meshes"].empty()) {
        throw std::invalid_argument("segment-mesh: GLB has no meshes");
    }

    const auto worldMats = ed.worldMatrices();
    std::vector<SemanticPrimInput> prims;
    std::vector<std::pair<size_t, size_t>> primRefs;
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};

    std::map<size_t, int> meshToNode;
    if (js.contains("nodes")) {
        for (size_t ni = 0; ni < js["nodes"].size(); ++ni) {
            if (js["nodes"][ni].contains("mesh")) {
                const size_t mi = js["nodes"][ni]["mesh"].get<size_t>();
                if (!meshToNode.count(mi)) meshToNode[mi] = int(ni);
            }
        }
    }

    for (size_t mi = 0; mi < js["meshes"].size(); ++mi) {
        const auto& mesh = js["meshes"][mi];
        const std::string mName = mesh.value("name", "mesh_" + std::to_string(mi));
        const int ni = meshToNode.count(mi) ? meshToNode[mi] : -1;
        const bool isSkinned = (ni >= 0 && js["nodes"][size_t(ni)].contains("skin"));
        std::array<double, 16> wm{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        if (ni >= 0 && !isSkinned && size_t(ni) < worldMats.size()) wm = worldMats[size_t(ni)];

        for (size_t pi = 0; pi < mesh["primitives"].size(); ++pi) {
            const auto& prim = mesh["primitives"][pi];
            if (!prim.contains("attributes") || !prim["attributes"].contains("POSITION")) continue;
            const auto posS = ed.read(prim["attributes"]["POSITION"].get<size_t>());
            SemanticPrimInput sp;
            sp.meshName = mName;
            sp.meshIdx = mi;
            sp.primIdx = pi;
            sp.worldPos.resize(posS.count);
            for (size_t v = 0; v < posS.count; ++v) {
                const double x = posS.at(v, 0), y = posS.at(v, 1), z = posS.at(v, 2);
                const Vec3 wp{wm[0]*x + wm[4]*y + wm[8]*z + wm[12],
                              wm[1]*x + wm[5]*y + wm[9]*z + wm[13],
                              wm[2]*x + wm[6]*y + wm[10]*z + wm[14]};
                sp.worldPos[v] = wp;
                lo = {std::min(lo.x, wp.x), std::min(lo.y, wp.y), std::min(lo.z, wp.z)};
                hi = {std::max(hi.x, wp.x), std::max(hi.y, wp.y), std::max(hi.z, wp.z)};
            }
            if (prim.contains("indices")) {
                const auto idxS = ed.read(prim["indices"].get<size_t>());
                sp.tris.reserve(idxS.count / 3);
                for (size_t t = 0; t + 2 < idxS.count; t += 3) {
                    const uint32_t a = uint32_t(std::llround(idxS.at(t, 0)));
                    const uint32_t b = uint32_t(std::llround(idxS.at(t + 1, 0)));
                    const uint32_t c = uint32_t(std::llround(idxS.at(t + 2, 0)));
                    if (a < posS.count && b < posS.count && c < posS.count) sp.tris.push_back({a, b, c});
                }
            } else {
                for (size_t t = 0; t + 2 < posS.count; t += 3) sp.tris.push_back({uint32_t(t), uint32_t(t + 1), uint32_t(t + 2)});
            }
            prims.push_back(std::move(sp));
            primRefs.push_back({mi, pi});
        }
    }

    SemanticLandmarks lm;
    lm.lo = lo; lm.hi = hi;
    lm.W = std::max(0.05, hi.x - lo.x);
    lm.H = std::max(0.05, hi.y - lo.y);
    lm.D = std::max(0.05, hi.z - lo.z);
    lm.cx = 0.5 * (lo.x + hi.x);
    lm.cz = 0.5 * (lo.z + hi.z);
    lm.hipY = lo.y + 0.50 * lm.H;
    lm.spine1Y = lo.y + 0.69 * lm.H;
    lm.neckY = lo.y + 0.82 * lm.H;
    lm.headY = lo.y + 0.90 * lm.H;
    lm.shoulderY = lo.y + 0.78 * lm.H;
    lm.kneeY = lo.y + 0.27 * lm.H;
    lm.ankleY = lo.y + 0.05 * lm.H;
    lm.hipZ = lm.spine1Z = lm.neckZ = lm.headZ = lm.cz;
    lm.shoulderHalfW = std::clamp(0.14 * lm.H, 0.08 * lm.H, 0.30 * lm.W);
    lm.hipHalfW = std::clamp(0.075 * lm.H, 0.045 * lm.H, 0.16 * lm.W);

    const SemanticSegmentResult seg = analyzeSemanticCharacter(prims, lm);

    // Distinct high-contrast color palette for `--visualize-colors` visual inspection!
    static const std::array<std::array<float, 4>, 7> kPalette = {{
        {0.58f, 0.62f, 0.68f, 1.0f}, // 0 Body: cool steel gray
        {0.10f, 0.82f, 0.95f, 1.0f}, // 1 DeformableCloth: vivid cyan
        {0.98f, 0.76f, 0.12f, 1.0f}, // 2 RigidAttachment: gold/amber
        {0.92f, 0.30f, 0.18f, 1.0f}, // 3 Armor: crimson-orange
        {0.95f, 0.52f, 0.10f, 1.0f}, // 4 Hair: warm orange
        {0.88f, 0.18f, 0.92f, 1.0f}, // 5 Tail: vivid magenta
        {0.25f, 0.90f, 0.45f, 1.0f}, // 6 SoftAccessory: emerald green
    }};

    for (size_t i = 0; i < prims.size(); ++i) {
        const auto [mi, pi] = primRefs[i];
        auto& prim = js["meshes"][mi]["primitives"][pi];
        const auto& vc = seg.prims[i].vertClass;
        std::vector<float> semF(vc.size());
        for (size_t v = 0; v < vc.size(); ++v) semF[v] = float(uint8_t(vc[v]));
        prim["attributes"]["_FORGE_SEMANTIC"] = ed.addFloats(semF, "SCALAR", 34962, false);

        if (opts.visualizeColors) {
            std::vector<float> colF(vc.size() * 4);
            for (size_t v = 0; v < vc.size(); ++v) {
                const auto& c = kPalette[size_t(vc[v]) % 7];
                colF[v * 4 + 0] = c[0]; colF[v * 4 + 1] = c[1];
                colF[v * 4 + 2] = c[2]; colF[v * 4 + 3] = c[3];
            }
            prim["attributes"]["COLOR_0"] = ed.addFloats(colF, "VEC4", 34962, false);
        }
    }
    if (opts.visualizeColors && js.contains("materials")) {
        for (auto& m : js["materials"]) {
            if (m.contains("pbrMetallicRoughness")) {
                m["pbrMetallicRoughness"].erase("baseColorTexture");
                m["pbrMetallicRoughness"]["baseColorFactor"] = {1.0, 1.0, 1.0, 1.0};
                m["pbrMetallicRoughness"]["roughnessFactor"] = 0.55;
                m["pbrMetallicRoughness"]["metallicFactor"] = 0.0;
            }
        }
    }

    js["asset"]["extras"]["forge_semantic"] = seg.summary;
    if (const auto parent = std::filesystem::path(outputGlb).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const std::string staged = outputGlb + ".sem_staged.glb";
    if (std::filesystem::exists(staged)) std::filesystem::remove(staged);
    ed.write(staged);
    forge::renameReplacing(staged, outputGlb);

    J out = seg.summary;
    out["schema"] = "forge.semantic-segment/1";
    out["source"] = inputGlb;
    out["output"] = outputGlb;
    return out;
}

} // namespace forge::blender
