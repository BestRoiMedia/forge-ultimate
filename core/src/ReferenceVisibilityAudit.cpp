#include "RayTriBVH.hpp"
#include <meshoptimizer.h>
#include "forge/Parallel.hpp"
#include "forge/ReferenceFinish.hpp"
#include "AttachmentBands.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceReview.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Editor;

constexpr uint32_t kEmptyTri = 0xffffffffu;

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

ReviewScene subsetSceneForMesh(const ReviewScene& full, uint16_t meshIdx, std::optional<std::array<double, 2>> yRangeM = std::nullopt) {
    ReviewScene sub;
    sub.positions = full.positions;
    sub.normals = full.normals;
    sub.uv0 = full.uv0;
    sub.uv1 = full.uv1;
    sub.colors = full.colors;
    sub.tangents = full.tangents;
    sub.meshNames = full.meshNames;
    sub.materials = full.materials;
    sub.textures = full.textures;
    for (size_t t = 0; t < full.triangleMesh.size(); ++t) {
        if (full.triangleMesh[t] != meshIdx) continue;
        const uint32_t i0 = full.triangles[3 * t], i1 = full.triangles[3 * t + 1], i2 = full.triangles[3 * t + 2];
        if (yRangeM) {
            const double cy = (full.positions[i0].y + full.positions[i1].y + full.positions[i2].y) / 3.0;
            if (cy < (*yRangeM)[0] || cy > (*yRangeM)[1]) continue;
        }
        sub.triangles.insert(sub.triangles.end(), {i0, i1, i2});
        sub.triangleMesh.push_back(meshIdx);
        sub.triangleMaterial.push_back(full.triangleMaterial[t]);
    }
    return sub;
}

ReviewScene subsetSceneMatchingNames(const ReviewScene& full, const std::vector<uint16_t>& meshIndices) {
    ReviewScene sub;
    sub.positions = full.positions;
    sub.normals = full.normals;
    sub.meshNames = full.meshNames;
    std::set<uint16_t> keep(meshIndices.begin(), meshIndices.end());
    for (size_t t = 0; t < full.triangleMesh.size(); ++t) {
        if (!keep.count(full.triangleMesh[t])) continue;
        sub.triangles.insert(sub.triangles.end(), {full.triangles[3 * t], full.triangles[3 * t + 1], full.triangles[3 * t + 2]});
        sub.triangleMesh.push_back(full.triangleMesh[t]);
        sub.triangleMaterial.push_back(-1);
    }
    return sub;
}

double percentileOf(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = std::clamp(q, 0.0, 1.0) * double(vals.size() - 1);
    const size_t lo = size_t(std::floor(pos)), hi = std::min(vals.size() - 1, lo + 1);
    const double f = pos - double(lo);
    return vals[lo] * (1.0 - f) + vals[hi] * f;
}

double segmentPairDistance2D(attachments::Segment s1, attachments::Segment s2) {
    auto ptSeg = [](attachments::P p, attachments::Segment s) {
        const double dx = s[1].x - s[0].x, dz = s[1].z - s[0].z;
        const double l2 = dx * dx + dz * dz;
        const double t = l2 > 1e-14 ? std::clamp(((p.x - s[0].x) * dx + (p.z - s[0].z) * dz) / l2, 0.0, 1.0) : 0.0;
        return std::hypot(p.x - (s[0].x + t * dx), p.z - (s[0].z + t * dz));
    };
    // Check intersection first
    auto orient = [](attachments::P a, attachments::P b, attachments::P c) {
        return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
    };
    const double o1 = orient(s1[0], s1[1], s2[0]), o2 = orient(s1[0], s1[1], s2[1]);
    const double o3 = orient(s2[0], s2[1], s1[0]), o4 = orient(s2[0], s2[1], s1[1]);
    if (o1 * o2 <= 0.0 && o3 * o4 <= 0.0) return 0.0;
    return std::min({ptSeg(s1[0], s2), ptSeg(s1[1], s2), ptSeg(s2[0], s1), ptSeg(s2[1], s1)});
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Visibility, Axial Segments, Occluder Attribution & Mount Contact Audit
// ---------------------------------------------------------------------------
nlohmann::json auditPartVisibility(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                   const nlohmann::json& rawSpec, const std::string& outDir) {
    const J& spec = (rawSpec.is_object() && rawSpec.contains("visibility_checks")) ? rawSpec.at("visibility_checks") : rawSpec;
    const ReviewScene scene = loadReviewScene(glbPath);
    Editor ed(glbPath);

    struct SegmentSpec {
        std::string name;
        std::array<double, 2> yRangeM{};
    };
    struct TargetPart {
        std::string name;
        uint16_t meshIdx{};
        size_t minVisiblePx{1};
        std::vector<std::string> requiredViews;
        std::vector<SegmentSpec> segments;
    };

    auto findMeshIdx = [&](const std::string& name) -> int {
        for (size_t i = 0; i < scene.meshNames.size(); ++i)
            if (scene.meshNames[i] == name) return int(i);
        return -1;
    };

    // Resolve rear/front view calibration if segment bounds are specified in sheet rows (`row_px`).
    double defaultOy = 864.0, defaultPpm = 471.348;
    if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        for (const auto& rv : loaded) {
            if (rv.camera.name == spec.value("segment_row_view", std::string("rear"))) {
                defaultOy = rv.camera.originY + rv.cropY;
                defaultPpm = rv.camera.pixelsPerMeter;
                break;
            }
        }
    }

    std::vector<TargetPart> targets;
    J missingParts = J::array();
    J partsList = nullptr;
    if (spec.is_array()) {
        partsList = spec;
    } else if (spec.is_object() && spec.contains("parts") && spec.at("parts").is_array()) {
        partsList = spec.at("parts");
    } else if (spec.is_object() && (spec.contains("name") || spec.contains("part"))) {
        partsList = J::array({spec});
    }

    if (partsList.is_array()) {
        for (const auto& item : partsList) {
            std::string pname;
            if (item.is_string()) {
                pname = item.get<std::string>();
            } else if (item.is_object() && item.contains("name")) {
                pname = item.at("name").get<std::string>();
            } else if (item.is_object() && item.contains("part")) {
                pname = item.at("part").get<std::string>();
            } else {
                throw std::invalid_argument("part-visibility: each parts entry must specify 'name' (or 'part')");
            }
            const int mid = findMeshIdx(pname);
            if (mid < 0) {
                missingParts.push_back(pname);
                continue;
            }
            TargetPart tp{pname, uint16_t(mid), 1, {}, {}};
            if (item.is_object()) {
                tp.minVisiblePx = item.value("min_visible_pixels", size_t(1));
                if (item.contains("views") && item.at("views").is_array()) {
                    for (const auto& v : item.at("views")) tp.requiredViews.push_back(v.get<std::string>());
                }
            }
            double partYMin = 1e30, partYMax = -1e30;
            for (size_t t = 0; t < scene.triangleMesh.size(); ++t) {
                if (scene.triangleMesh[t] != size_t(mid)) continue;
                for (size_t k = 0; k < 3; ++k) {
                    const double y = scene.positions[scene.triangles[3 * t + k]].y;
                    partYMin = std::min(partYMin, y);
                    partYMax = std::max(partYMax, y);
                }
            }
            if (item.is_object() && item.contains("segments")) {
                for (const auto& seg : item.at("segments")) {
                    const std::string sname = seg.contains("name") ? seg.at("name").get<std::string>() : seg.at("part").get<std::string>();
                    std::array<double, 2> ym{};
                    if (seg.contains("y_m")) {
                        ym = seg.at("y_m").get<std::array<double, 2>>();
                    } else if (seg.contains("row_px")) {
                        const auto rp = seg.at("row_px").get<std::array<double, 2>>();
                        ym = {(defaultOy - std::max(rp[0], rp[1])) / defaultPpm,
                              (defaultOy - std::min(rp[0], rp[1])) / defaultPpm};
                    } else if (seg.contains("range") && partYMin < partYMax) {
                        const auto rg = seg.at("range").get<std::array<double, 2>>();
                        ym = {partYMin + rg[0] * (partYMax - partYMin),
                              partYMin + rg[1] * (partYMax - partYMin)};
                    }
                    if (ym[0] > ym[1]) std::swap(ym[0], ym[1]);
                    tp.segments.push_back({sname, ym});
                }
            } else {
                if (partYMax - partYMin > 0.22) {
                    const double third = (partYMax - partYMin) / 3.0;
                    tp.segments.push_back({"upper", {partYMax - third, partYMax + 0.002}});
                    tp.segments.push_back({"middle", {partYMin + third, partYMax - third}});
                    tp.segments.push_back({"lower", {partYMin - 0.002, partYMin + third}});
                }
            }
            targets.push_back(std::move(tp));
        }
    } else {
        // Auto-discover all non-body parts and divide elongated ones into upper/middle/lower thirds!
        for (size_t i = 0; i < scene.meshNames.size(); ++i) {
            if (scene.meshNames[i] == "body" || scene.meshNames[i] == "object") continue;
            double yMin = 1e30, yMax = -1e30;
            for (size_t t = 0; t < scene.triangleMesh.size(); ++t) {
                if (scene.triangleMesh[t] != i) continue;
                for (size_t k = 0; k < 3; ++k) {
                    const double y = scene.positions[scene.triangles[3 * t + k]].y;
                    yMin = std::min(yMin, y);
                    yMax = std::max(yMax, y);
                }
            }
            TargetPart tp{scene.meshNames[i], uint16_t(i), 1, {}, {}};
            if (yMax - yMin > 0.22) {
                const double third = (yMax - yMin) / 3.0;
                tp.segments.push_back({"upper", {yMax - third, yMax + 0.002}});
                tp.segments.push_back({"middle", {yMin + third, yMax - third}});
                tp.segments.push_back({"lower", {yMin - 0.002, yMin + third}});
            }
            targets.push_back(std::move(tp));
        }
    }

    // Build camera list: calibrated sheet views + key oblique/turntable views!
    std::vector<ReviewCamera> evalCameras;
    if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        for (const auto& rv : loaded) evalCameras.push_back(rv.camera);
    }
    std::vector<double> angles = {0.0, 35.0, 90.0, 135.0, 180.0, 210.0, 225.0, 270.0, 315.0};
    if (spec.is_object() && spec.contains("angles_deg") && spec.at("angles_deg").is_array()) {
        angles = spec.at("angles_deg").get<std::vector<double>>();
    }
    for (double yaw : angles) {
        ReviewPictureOptions picOpts;
        picOpts.yawDeg = yaw;
        picOpts.width = 576;
        picOpts.height = 870;
        ReviewCamera cam = reviewPictureCamera(scene, picOpts);
        cam.name = "yaw_" + std::to_string(int(std::lround(yaw)));
        evalCameras.push_back(cam);
    }

    const int bodyIdx = findMeshIdx(spec.value("support", std::string("body")));
    std::optional<ReviewScene> bodyOnlyScene;
    if (bodyIdx >= 0) bodyOnlyScene = subsetSceneForMesh(scene, uint16_t(bodyIdx));

    if (!outDir.empty()) std::filesystem::create_directories(outDir);

    J viewsReport = J::object();
    std::map<std::string, size_t> peakVisiblePx;
    std::map<std::string, std::map<std::string, size_t>> peakSegVisiblePx;

    for (const auto& cam : evalCameras) {
        const ReviewRaster fullRaster = rasterizeReview(scene, cam);
        std::optional<ReviewRaster> bodyRaster;
        if (bodyOnlyScene && !bodyOnlyScene->triangles.empty()) bodyRaster = rasterizeReview(*bodyOnlyScene, cam);

        J partsInView = J::object();
        for (const auto& tp : targets) {
            const ReviewScene isoScene = subsetSceneForMesh(scene, tp.meshIdx);
            if (isoScene.triangles.empty()) continue;
            const ReviewRaster isoRaster = rasterizeReview(isoScene, cam);
            size_t isoPx = 0, visPx = 0;
            std::map<std::string, size_t> occluders;
            std::vector<double> clearancesMm;

            J segsJson = J::object();
            struct SegTally {
                size_t iso{0}, vis{0};
                std::map<std::string, size_t> occ;
            };
            std::vector<SegTally> segTallies(tp.segments.size());

            for (size_t p = 0; p < isoRaster.tri.size(); ++p) {
                const uint32_t itri = isoRaster.tri[p];
                if (itri == kEmptyTri) continue;
                ++isoPx;
                const double wa = isoRaster.bary[2 * p], wb = isoRaster.bary[2 * p + 1], wc = 1.0 - wa - wb;
                const uint32_t v0 = isoScene.triangles[3 * itri], v1 = isoScene.triangles[3 * itri + 1], v2 = isoScene.triangles[3 * itri + 2];
                const double worldY = isoScene.positions[v0].y * wa + isoScene.positions[v1].y * wb + isoScene.positions[v2].y * wc;

                const uint32_t ft = fullRaster.tri[p];
                const bool seen = (ft != kEmptyTri && scene.triangleMesh[ft] == tp.meshIdx);
                if (seen) {
                    ++visPx;
                    if (bodyRaster && bodyRaster->tri[p] != kEmptyTri) {
                        clearancesMm.push_back(1000.0 * double(fullRaster.depth[p] - bodyRaster->depth[p]));
                    }
                } else if (ft != kEmptyTri) {
                    occluders[scene.meshNames[scene.triangleMesh[ft]]]++;
                }

                for (size_t si = 0; si < tp.segments.size(); ++si) {
                    if (worldY < tp.segments[si].yRangeM[0] || worldY > tp.segments[si].yRangeM[1]) continue;
                    ++segTallies[si].iso;
                    if (seen) ++segTallies[si].vis;
                    else if (ft != kEmptyTri) segTallies[si].occ[scene.meshNames[scene.triangleMesh[ft]]]++;
                }
            }
            peakVisiblePx[tp.name] = std::max(peakVisiblePx[tp.name], visPx);

            for (size_t si = 0; si < tp.segments.size(); ++si) {
                const auto& seg = tp.segments[si];
                const auto& st = segTallies[si];
                peakSegVisiblePx[tp.name][seg.name] = std::max(peakSegVisiblePx[tp.name][seg.name], st.vis);
                segsJson[seg.name] = {
                    {"isolated_px", st.iso},
                    {"visible_px", st.vis},
                    {"visible_fraction", st.iso ? round3(double(st.vis) / double(st.iso)) : 0.0},
                    {"status", st.iso == 0 ? "out_of_view" : (st.vis == 0 ? "buried" : (double(st.vis) / double(st.iso) < 0.15 ? "heavily_occluded" : "visible"))},
                    {"occluded_by", st.occ}};
            }

            J entry = {{"isolated_px", isoPx},
                       {"visible_px", visPx},
                       {"visible_fraction", isoPx ? round3(double(visPx) / double(isoPx)) : 0.0},
                       {"status", isoPx == 0 ? "out_of_view" : (visPx == 0 ? "buried" : "visible")},
                       {"occluded_by", occluders}};
            if (!clearancesMm.empty()) entry["median_depth_over_support_mm"] = round3(percentileOf(clearancesMm, 0.5));
            if (!segsJson.empty()) entry["segments"] = std::move(segsJson);
            partsInView[tp.name] = std::move(entry);
        }
        viewsReport[cam.name] = std::move(partsInView);

        // Write ownership diagnostic PNG for key views (`rear`, `profile`, `front`, `three-quarter`) when outDir is requested.
        if (!outDir.empty() && (cam.name == "rear" || cam.name == "profile" || cam.name == "front" || cam.name == "three-quarter")) {
            std::vector<uint8_t> visImg(size_t(cam.width) * size_t(cam.height) * 3, 28);
            for (size_t p = 0; p < fullRaster.tri.size(); ++p) {
                const uint32_t ft = fullRaster.tri[p];
                if (ft == kEmptyTri) continue;
                const uint16_t mId = scene.triangleMesh[ft];
                uint8_t r = 115, g = 118, b = 124;
                if (mId > 0) {
                    const uint32_t h = uint32_t(mId) * 2654435761u;
                    r = uint8_t(80 + (h & 0x7F));
                    g = uint8_t(90 + ((h >> 8) & 0x7F));
                    b = uint8_t(70 + ((h >> 16) & 0x7F));
                }
                visImg[3 * p] = r, visImg[3 * p + 1] = g, visImg[3 * p + 2] = b;
            }
            writeReviewPNG((std::filesystem::path(outDir) / ("ownership-" + cam.name + ".png")).string(), cam.width, cam.height, 3, visImg);
        }
    }

    // Mount cross-section contact check across all `attachment_bands` / `retainers`!
    struct SliceMesh {
        std::string name;
        std::vector<Vec3> points;
        std::vector<uint32_t> faces;
    };
    std::map<std::string, SliceMesh> sliceCache;
    auto getSliceMesh = [&](const std::string& mName) -> const SliceMesh* {
        if (auto it = sliceCache.find(mName); it != sliceCache.end()) return &it->second;
        for (const auto& m : ed.json.value("meshes", J::array())) {
            if (m.value("name", std::string()) != mName) continue;
            SliceMesh sm{mName, {}, {}};
            for (const auto& prim : m.at("primitives")) {
                const auto pos = ed.read(prim.at("attributes").at("POSITION"));
                const auto idx = ed.read(prim.at("indices"));
                const uint32_t base = uint32_t(sm.points.size());
                for (size_t i = 0; i < pos.count; ++i) sm.points.push_back({pos.at(i, 0), pos.at(i, 1), pos.at(i, 2)});
                for (double v : idx.values) sm.faces.push_back(base + uint32_t(v));
            }
            return &sliceCache.emplace(mName, std::move(sm)).first->second;
        }
        return nullptr;
    };

    J bandsToCheck = J::array();
    if (spec.is_object() && spec.contains("mounts") && spec.at("mounts").is_array()) {
        bandsToCheck = spec.at("mounts");
    } else if (views.is_object() && views.contains("attachment_bands")) {
        bandsToCheck = views.at("attachment_bands");
    }

    J mountsReport = J::object();
    J mountTargetChecks = J::array();
    J missingMounts = J::array();
    double worstMountGapMm = 0.0;
    size_t mountSamples = 0;
    size_t mountPairsPassed = 0;
    const double maxAllowedGapMm = spec.is_object() ? spec.value("max_mount_gap_mm", 4.0) : 4.0;
    for (const auto& bSpec : bandsToCheck) {
        const std::string bName = bSpec.contains("name") ? bSpec.at("name").get<std::string>() : bSpec.at("mount").get<std::string>();
        const SliceMesh* bandMesh = getSliceMesh(bName);
        if (!bandMesh) missingMounts.push_back(bName);
        double meshYLo = 1e9, meshYHi = -1e9;
        if (bandMesh) {
            for (const auto& pt : bandMesh->points) {
                meshYLo = std::min(meshYLo, pt.y);
                meshYHi = std::max(meshYHi, pt.y);
            }
        }
        const double yCenter = bSpec.contains("height_m")
                                   ? bSpec.at("height_m").get<double>()
                                   : (meshYLo < meshYHi ? 0.5 * (meshYLo + meshYHi) : 1.0);
        const double widthM = bSpec.contains("width_mm")
                                  ? bSpec.at("width_mm").get<double>() * 0.001
                                  : (meshYLo < meshYHi ? std::max(0.012, meshYHi - meshYLo) : 0.025);
        std::vector<std::string> targetsToTouch = {bSpec.value("support", std::string("body"))};
        for (const auto& c : bSpec.value("carries", J::array())) targetsToTouch.push_back(c.get<std::string>());
        for (const auto& c : bSpec.value("targets", J::array()))
            if (std::find(targetsToTouch.begin(), targetsToTouch.end(), c.get<std::string>()) == targetsToTouch.end())
                targetsToTouch.push_back(c.get<std::string>());

        J targetRows = J::object();
        for (const std::string& tName : targetsToTouch) {
            const SliceMesh* targetMesh = getSliceMesh(tName);
            J samples = J::array();
            std::set<double> distinctY;
            double pairWorstGap = 0.0;
            bool hasSample = false;
            if (bandMesh && targetMesh) {
                for (double frac : {-0.32, 0.0, 0.32}) {
                    const double sy = yCenter + frac * widthM;
                    const auto bSegs = attachments::slice(*bandMesh, sy);
                    const auto tSegs = attachments::slice(*targetMesh, sy);
                    if (bSegs.empty() || tSegs.empty()) continue;
                    double minDistM = std::numeric_limits<double>::infinity();
                    for (const auto& bs : bSegs)
                        for (const auto& ts : tSegs) minDistM = std::min(minDistM, segmentPairDistance2D(bs, ts));
                    if (std::isfinite(minDistM)) {
                        const double gapMm = round3(minDistM * 1000.0);
                        const double rSy = round3(sy);
                        worstMountGapMm = std::max(worstMountGapMm, gapMm);
                        pairWorstGap = std::max(pairWorstGap, gapMm);
                        distinctY.insert(rSy);
                        hasSample = true;
                        ++mountSamples;
                        samples.push_back({{"section_y_m", rSy}, {"boundary_distance_mm", gapMm}});
                    }
                }
            }
            const bool pairOk = (distinctY.size() == 3) && hasSample && (pairWorstGap <= maxAllowedGapMm);
            if (pairOk) ++mountPairsPassed;
            mountTargetChecks.push_back({{"mount", bName},
                                         {"target", tName},
                                         {"expected_sections", 3},
                                         {"distinct_observed_sections", distinctY.size()},
                                         {"worst_gap_mm", hasSample ? J(pairWorstGap) : J(nullptr)},
                                         {"ok", pairOk}});
            if (bandMesh && targetMesh) targetRows[tName] = std::move(samples);
        }
        if (bandMesh) mountsReport[bName] = std::move(targetRows);
    }

    J buriedParts = J::array(), buriedSegments = J::array(), uncheckedViews = J::array(), viewChecks = J::array();
    const bool hasCalibratedViews = views.is_object() && views.contains("views") && views.at("views").is_array() && !views.at("views").empty();
    auto resolveViewKey = [&](const std::string& reqView) -> std::string {
        if (viewsReport.contains(reqView)) return reqView;
        if (!hasCalibratedViews) {
            if (reqView == "front" && viewsReport.contains("yaw_0")) return "yaw_0";
            if (reqView == "profile" && viewsReport.contains("yaw_90")) return "yaw_90";
            if (reqView == "rear" && viewsReport.contains("yaw_180")) return "yaw_180";
            if (reqView == "three-quarter" && viewsReport.contains("yaw_35")) return "yaw_35";
        }
        return std::string();
    };

    // Also record failing view_checks when a requested part with explicit `views` is missing altogether!
    if (partsList.is_array()) {
        for (const auto& item : partsList) {
            if (!item.is_object() || !item.contains("views") || !item.at("views").is_array()) continue;
            const std::string pname = item.contains("name") ? item.at("name").get<std::string>() : item.value("part", std::string());
            if (pname.empty() || findMeshIdx(pname) >= 0) continue;
            const size_t minPx = item.value("min_visible_pixels", size_t(1));
            for (const auto& rv : item.at("views")) {
                viewChecks.push_back({{"view", rv.get<std::string>()},
                                      {"owner", pname},
                                      {"visible_px", nullptr},
                                      {"required_min_px", minPx},
                                      {"ok", false}});
            }
        }
    }

    size_t viewChecksPassed = 0;
    for (const auto& tp : targets) {
        bool partBuried = false;
        if (!tp.requiredViews.empty()) {
            for (const std::string& rvName : tp.requiredViews) {
                const std::string key = resolveViewKey(rvName);
                if (key.empty() || !viewsReport[key].contains(tp.name)) {
                    uncheckedViews.push_back(tp.name + "@" + rvName);
                    viewChecks.push_back({{"view", rvName},
                                          {"owner", tp.name},
                                          {"visible_px", nullptr},
                                          {"required_min_px", tp.minVisiblePx},
                                          {"ok", false}});
                    partBuried = true;
                } else {
                    const size_t vpx = viewsReport[key][tp.name]["visible_px"].get<size_t>();
                    const bool vOk = vpx >= tp.minVisiblePx;
                    if (vOk) ++viewChecksPassed;
                    else partBuried = true;
                    viewChecks.push_back({{"view", rvName},
                                          {"owner", tp.name},
                                          {"visible_px", vpx},
                                          {"required_min_px", tp.minVisiblePx},
                                          {"ok", vOk}});
                }
            }
        } else if (peakVisiblePx[tp.name] < tp.minVisiblePx) {
            partBuried = true;
        }
        if (partBuried) buriedParts.push_back(tp.name);
        for (const auto& seg : tp.segments)
            if (peakSegVisiblePx[tp.name][seg.name] == 0) buriedSegments.push_back(tp.name + ":" + seg.name);
    }

    const bool allMountPairsOk = mountTargetChecks.empty() || (mountPairsPassed == mountTargetChecks.size());
    const bool allViewChecksOk = viewChecks.empty() || (viewChecksPassed == viewChecks.size());
    const bool ok = missingParts.empty() && missingMounts.empty() && buriedParts.empty() && buriedSegments.empty() &&
                    uncheckedViews.empty() && allViewChecksOk && allMountPairsOk &&
                    (mountSamples == 0 || worstMountGapMm <= maxAllowedGapMm);
    J out = {{"schema", "forge.part-visibility/1"},
             {"ok", ok},
             {"missing_parts", missingParts},
             {"missing_mounts", missingMounts},
             {"buried_parts", buriedParts},
             {"buried_segments", buriedSegments},
             {"unchecked_views", uncheckedViews},
             {"required_view_checks_passed", viewChecksPassed},
             {"required_view_checks_total", viewChecks.size()},
             {"view_checks", viewChecks},
             {"expected_mount_samples", mountTargetChecks.size() * 3},
             {"mount_samples", mountSamples},
             {"mount_target_pairs_passed", mountPairsPassed},
             {"mount_target_pairs_total", mountTargetChecks.size()},
             {"mount_target_checks", mountTargetChecks},
             {"largest_mount_gap_mm", worstMountGapMm},
             {"mounts", mountsReport},
             {"views", viewsReport}};
    if (!outDir.empty()) {
        std::ofstream(std::filesystem::path(outDir) / "visibility.json") << out.dump(2) << "\n";
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. Overlap Depth-Order Verification (`auditLayerOverlaps`)
// ---------------------------------------------------------------------------
nlohmann::json auditLayerOverlaps(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                  const nlohmann::json& rawSpec) {
    const J& spec = (rawSpec.is_object() && rawSpec.contains("overlap_checks")) ? rawSpec.at("overlap_checks") : rawSpec;
    const ReviewScene scene = loadReviewScene(glbPath);
    const auto loadedViews = loadReviewViews(views, baseDir, false);
    const J checks = spec.is_array() ? spec : (spec.contains("checks") ? spec.at("checks") : J::array({spec}));

    J reports = J::array();
    bool allOk = true;

    for (const auto& chk : checks) {
        const std::string name = chk.value("name", std::string("overlap_stack"));
        const std::string viewName = chk.value("view", std::string("front"));
        auto vi = std::find_if(loadedViews.begin(), loadedViews.end(),
                               [&](const ReviewView& v) { return v.camera.name == viewName; });
        if (vi == loadedViews.end()) throw std::invalid_argument("overlap-check: unknown view " + viewName);

        ReviewCamera cam = vi->camera;
        std::array<int, 4> win = {vi->cropX, vi->cropY, vi->cropX + cam.width - 1, vi->cropY + cam.height - 1};
        if (chk.contains("window_px") && chk.at("window_px").size() == 4) {
            win = chk.at("window_px").get<std::array<int, 4>>();
        }
        const int x0 = win[0] - vi->cropX, y0 = win[1] - vi->cropY;
        const int w = std::max(1, win[2] - win[0] + 1), h = std::max(1, win[3] - win[1] + 1);
        cam.originX -= x0;
        cam.originY -= y0;
        cam.width = w;
        cam.height = h;

        const auto orderSpec = chk.at("order_back_to_front").get<std::vector<std::string>>();
        struct LayerDepth {
            std::string label;
            ReviewRaster raster;
            std::vector<uint8_t> interior1;
        };
        auto buildInteriorMask = [&](const ReviewRaster& r, int radiusPx) {
            std::vector<uint8_t> mask(size_t(w) * size_t(h), 0);
            size_t kept = 0;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t p = size_t(y) * size_t(w) + size_t(x);
                    if (r.tri[p] == kEmptyTri) continue;
                    bool inside = true;
                    for (int dy = -radiusPx; dy <= radiusPx && inside; ++dy) {
                        for (int dx = -radiusPx; dx <= radiusPx; ++dx) {
                            const int nx = x + dx, ny = y + dy;
                            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue; // window clip edge is not a mesh silhouette
                            if (r.tri[size_t(ny) * size_t(w) + size_t(nx)] == kEmptyTri) {
                                inside = false;
                                break;
                            }
                        }
                    }
                    if (inside) {
                        mask[p] = 1;
                        ++kept;
                    }
                }
            }
            if (kept < 16) {
                for (size_t p = 0; p < mask.size(); ++p) mask[p] = (r.tri[p] != kEmptyTri) ? 1 : 0;
            }
            return mask;
        };

        std::vector<LayerDepth> layers;
        for (const std::string& patternGroup : orderSpec) {
            std::vector<uint16_t> matched;
            size_t pos = 0;
            while (pos <= patternGroup.size()) {
                const size_t bar = patternGroup.find('|', pos);
                const std::string subPat = (bar == std::string::npos) ? patternGroup.substr(pos) : patternGroup.substr(pos, bar - pos);
                const bool wildcard = !subPat.empty() && subPat.back() == '*';
                const std::string prefix = wildcard ? subPat.substr(0, subPat.size() - 1) : subPat;
                for (size_t m = 0; m < scene.meshNames.size(); ++m) {
                    if (wildcard ? (scene.meshNames[m].rfind(prefix, 0) == 0) : (scene.meshNames[m] == subPat)) {
                        if (std::find(matched.begin(), matched.end(), uint16_t(m)) == matched.end())
                            matched.push_back(uint16_t(m));
                    }
                }
                if (bar == std::string::npos) break;
                pos = bar + 1;
            }
            if (matched.empty()) continue;
            const ReviewScene sub = subsetSceneMatchingNames(scene, matched);
            ReviewRaster rast = rasterizeReview(sub, cam);
            auto int1 = buildInteriorMask(rast, chk.value("crossing_erode_px", 1));
            layers.push_back({patternGroup, std::move(rast), std::move(int1)});
        }

        // Foremost pixel ownership across the window among the stacked layers
        std::map<std::string, size_t> foremostCount;
        for (const auto& l : layers) foremostCount[l.label] = 0;
        std::vector<int> winnerLayer(size_t(w) * size_t(h), -1);
        for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
            float bestD = -1e29f;
            int bestL = -1;
            for (size_t li = 0; li < layers.size(); ++li) {
                if (layers[li].raster.tri[p] != kEmptyTri && layers[li].raster.depth[p] > bestD) {
                    bestD = layers[li].raster.depth[p];
                    bestL = int(li);
                }
            }
            winnerLayer[p] = bestL;
            if (bestL >= 0) foremostCount[layers[size_t(bestL)].label]++;
        }

        // Pairwise ordering verification:
        // - Against the base support (`backIdx == 0`), measure exposed-face crest clearance where `frontIdx`
        //   is the foremost visible layer (watertight closed attachments intentionally seat their lateral
        //   end-anchors below the base support, just as verified in `Round 2/chest/ownership.py`).
        // - Between foreground attachment layers (`1 <= backIdx < frontIdx`), verify depth ordering across
        //   every interior XY crossing pixel (`crossing_erode_px`), catching any inverted strap/belt/pouch!
        J pairsReport = J::array();
        bool stackOk = true;
        for (size_t backIdx = 0; backIdx < layers.size(); ++backIdx) {
            for (size_t frontIdx = backIdx + 1; frontIdx < layers.size(); ++frontIdx) {
                auto samplePair = [&](bool useEroded) {
                    size_t sharedPx = 0, orderedPx = 0;
                    std::vector<double> diffsMm;
                    for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
                        if (layers[backIdx].raster.tri[p] == kEmptyTri || layers[frontIdx].raster.tri[p] == kEmptyTri) continue;
                        if (backIdx == 0) {
                            if (winnerLayer[p] != int(frontIdx)) continue;
                            if (useEroded && !layers[frontIdx].interior1[p]) continue;
                        } else if (useEroded) {
                            if (!layers[backIdx].interior1[p] || !layers[frontIdx].interior1[p]) continue;
                        }
                        ++sharedPx;
                        const double diffMm = 1000.0 * double(layers[frontIdx].raster.depth[p] - layers[backIdx].raster.depth[p]);
                        diffsMm.push_back(diffMm);
                        if (diffMm > 0.0) ++orderedPx;
                    }
                    return std::tuple<size_t, size_t, std::vector<double>>{sharedPx, orderedPx, std::move(diffsMm)};
                };
                auto [sharedPx, orderedPx, diffsMm] = samplePair(true);
                if (sharedPx == 0) std::tie(sharedPx, orderedPx, diffsMm) = samplePair(false);
                if (sharedPx == 0) {
                    if (backIdx == 0) stackOk = false;
                    continue;
                }
                const double frac = double(orderedPx) / double(sharedPx);
                const double p10Mm = percentileOf(diffsMm, 0.10);
                const double minRequired = chk.value("min_ordered_fraction", 0.95);
                const double minP10Mm = (backIdx == 0) ? chk.value("min_support_clearance_mm", 0.5) : 0.0;
                // A handful of shared pixels (two outlines grazing) cannot say which part is in front: report it,
                // do not fail on it.
                const size_t minShared = size_t(chk.value("min_shared_pixels", 25));
                const bool tooSmall = sharedPx < minShared;
                const bool pairOk = tooSmall || ((frac >= minRequired) && (p10Mm > minP10Mm));
                if (!pairOk) stackOk = false;
                pairsReport.push_back(
                    {{"behind", layers[backIdx].label},
                     {"in_front", layers[frontIdx].label},
                     {"shared_pixels", sharedPx},
                     {"ordered_pixels", orderedPx},
                     {"ordered_fraction", round3(frac)},
                     {"clearance_mm_p10_p50_p90",
                      {round3(percentileOf(diffsMm, 0.10)), round3(percentileOf(diffsMm, 0.50)), round3(percentileOf(diffsMm, 0.90))}},
                     {"too_small_to_judge", tooSmall},
                     {"ok", pairOk}});
            }
        }
        for (const auto& l : layers) {
            if (foremostCount[l.label] == 0) stackOk = false;
        }
        if (!stackOk) allOk = false;
        reports.push_back({{"name", name},
                           {"view", viewName},
                           {"window_px", win},
                           {"ok", stackOk},
                           {"foremost_pixels", foremostCount},
                           {"layer_pairs", pairsReport}});
    }

    return {{"schema", "forge.overlap-check/1"}, {"ok", allOk}, {"stacks", reports}};
}

// ---------------------------------------------------------------------------
// 3. Matched & Reversed Key-Light Material Glare & Relief Depth Diagnostics
// ---------------------------------------------------------------------------
nlohmann::json diagnoseMaterialAndReliefLight(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                              const std::string& outDir, const nlohmann::json& rawSpec) {
    const J& spec = (rawSpec.is_object() && rawSpec.contains("light_checks")) ? rawSpec.at("light_checks") : rawSpec;
    (void)views;
    (void)baseDir;
    const ReviewScene scene = loadReviewScene(glbPath, true);
    Editor ed(glbPath);
    if (!outDir.empty()) std::filesystem::create_directories(outDir);

    // Part A: Inspect actual glTF materials & ORM texels on each mesh so false metallic stipple on skin/cloth/scutes is caught immediately!
    std::set<std::string> allowedMetals;
    if (spec.is_object() && spec.contains("metallic_parts")) {
        for (const auto& m : spec.at("metallic_parts")) allowedMetals.insert(m.get<std::string>());
    } else {
        for (const auto& mName : scene.meshNames) {
            if (mName.find("buckle") != std::string::npos || mName.find("Buckle") != std::string::npos ||
                mName.find("scabbard") != std::string::npos || mName.find("sword") != std::string::npos ||
                mName.find("metal") != std::string::npos || mName.find("blade") != std::string::npos) {
                allowedMetals.insert(mName);
            }
        }
    }

    J materialChecks = J::array();
    bool anyFalseMetalWarning = false;
    for (size_t mIdx = 0; mIdx < scene.meshNames.size(); ++mIdx) {
        const std::string& mName = scene.meshNames[mIdx];
        int matId = -1;
        for (size_t t = 0; t < scene.triangleMesh.size(); ++t) {
            if (scene.triangleMesh[t] == mIdx && scene.triangleMaterial[t] >= 0) {
                matId = scene.triangleMaterial[t];
                break;
            }
        }
        if (matId < 0) continue;
        const auto& mat = scene.materials[size_t(matId)];
        const auto& light = mat.lighting;

        double sumRough = 0.0, sumMetal = 0.0, sumSpec = 0.0, maxMetal = 0.0;
        size_t samples = 0, metalOverTenth = 0;
        for (size_t t = 0; t < scene.triangleMesh.size(); ++t) {
            if (scene.triangleMesh[t] != mIdx) continue;
            const std::array<uint32_t, 3> ids = {scene.triangles[3 * t], scene.triangles[3 * t + 1], scene.triangles[3 * t + 2]};
            double u = (scene.uv0[ids[0]][0] + scene.uv0[ids[1]][0] + scene.uv0[ids[2]][0]) / 3.0;
            double v = (scene.uv0[ids[0]][1] + scene.uv0[ids[1]][1] + scene.uv0[ids[2]][1]) / 3.0;
            u -= std::floor(u);
            v -= std::floor(v);
            double rmG = 1.0, rmB = 1.0, spA = 1.0;
            if (light.roughMetal.image >= 0) {
                const auto& tex = scene.textures[size_t(light.roughMetal.image)];
                const int px = std::clamp(int(u * tex.width), 0, tex.width - 1);
                const int py = std::clamp(int(v * tex.height), 0, tex.height - 1);
                const uint8_t* p = &tex.rgba[(size_t(py) * size_t(tex.width) + size_t(px)) * 4];
                rmG = p[1] / 255.0;
                rmB = p[2] / 255.0;
            }
            if (light.specularStrength.image >= 0) {
                const auto& tex = scene.textures[size_t(light.specularStrength.image)];
                const int px = std::clamp(int(u * tex.width), 0, tex.width - 1);
                const int py = std::clamp(int(v * tex.height), 0, tex.height - 1);
                spA = tex.rgba[(size_t(py) * size_t(tex.width) + size_t(px)) * 4 + 3] / 255.0;
            }
            const double effRough = std::clamp(light.roughness * rmG, 0.0, 1.0);
            const double effMetal = std::clamp(light.metalness * rmB, 0.0, 1.0);
            const double effSpec = std::clamp(light.specular * spA, 0.0, 1.0);
            sumRough += effRough;
            sumMetal += effMetal;
            sumSpec += effSpec;
            maxMetal = std::max(maxMetal, effMetal);
            if (effMetal > 0.10) ++metalOverTenth;
            ++samples;
        }
        if (samples == 0) continue;
        const double metalShare = double(metalOverTenth) / double(samples);
        bool expectedMetal = allowedMetals.count(mName) > 0;
        if (!expectedMetal) {
            for (const auto& pat : allowedMetals) {
                if (!pat.empty() && pat.back() == '*' &&
                    mName.rfind(pat.substr(0, pat.size() - 1), 0) == 0) {
                    expectedMetal = true;
                    break;
                }
            }
        }
        const bool falseMetal = !expectedMetal && metalShare > 0.02;
        if (falseMetal) anyFalseMetalWarning = true;
        materialChecks.push_back({{"part", mName},
                                  {"expected_metallic", expectedMetal},
                                  {"mean_roughness", round3(sumRough / double(samples))},
                                  {"mean_metalness", round3(sumMetal / double(samples))},
                                  {"max_metalness", round3(maxMetal)},
                                  {"metal_over_0_10_share", round3(metalShare)},
                                  {"mean_dielectric_specular", round3(sumSpec / double(samples))},
                                  {"false_metallic_warning", falseMetal}});
    }

    // Part B: Matched & Reversed Key-Light Renders (`keyLeft` vs `keyRight` in clay and `--direct-pbr`)!
    std::vector<double> yaws = {0.0, 90.0, 180.0, 36.0};
    if (spec.is_object() && spec.contains("yaws_deg") && spec.at("yaws_deg").is_array()) {
        yaws = spec.at("yaws_deg").get<std::vector<double>>();
    }
    const Vec3 keyLeft = {-0.62, 0.38, 0.68}, keyRight = {0.62, 0.38, 0.68};
    J reversedLightViews = J::array();

    for (double yaw : yaws) {
        ReviewPictureOptions baseOpts;
        baseOpts.yawDeg = yaw;
        baseOpts.width = 576;
        baseOpts.height = 870;

        ReviewPictureOptions clayL = baseOpts, clayR = baseOpts;
        clayL.clay = true;
        clayL.keyCamera = keyLeft;
        clayR.clay = true;
        clayR.keyCamera = keyRight;

        ReviewPictureOptions pbrL = baseOpts, pbrR = baseOpts;
        pbrL.clay = false;
        pbrL.directPBR = true;
        pbrL.normalMaps = true;
        pbrL.keyCamera = keyLeft;
        pbrR.clay = false;
        pbrR.directPBR = true;
        pbrR.normalMaps = true;
        pbrR.keyCamera = keyRight;

        const auto imgClayL = renderReviewPicture(scene, clayL);
        const auto imgClayR = renderReviewPicture(scene, clayR);
        const auto imgPbrL = renderReviewPicture(scene, pbrL);
        const auto imgPbrR = renderReviewPicture(scene, pbrR);

        const ReviewCamera cam = reviewPictureCamera(scene, baseOpts);
        const ReviewRaster ras = rasterizeReview(scene, cam);
        const auto imgUnlit = shadeReviewColor(scene, ras);

        // Measure interior shading reversal where both pixel and horizontal neighbors are on-model!
        size_t interiorPx = 0, reversedGradPx = 0, activeReliefPx = 0;
        double sumAbsClayDiff = 0.0, sumAbsPbrDiff = 0.0;
        for (int y = 2; y + 2 < cam.height; ++y) {
            for (int x = 2; x + 2 < cam.width; ++x) {
                const size_t i = size_t(y) * size_t(cam.width) + size_t(x);
                if (ras.tri[i] == kEmptyTri || ras.tri[i - 1] == kEmptyTri || ras.tri[i + 1] == kEmptyTri) continue;
                ++interiorPx;
                const double cl = imgClayL[3 * i], cr = imgClayR[3 * i];
                const double pl = 0.2126 * imgPbrL[3 * i] + 0.7152 * imgPbrL[3 * i + 1] + 0.0722 * imgPbrL[3 * i + 2];
                const double pr = 0.2126 * imgPbrR[3 * i] + 0.7152 * imgPbrR[3 * i + 1] + 0.0722 * imgPbrR[3 * i + 2];
                sumAbsClayDiff += std::abs(cl - cr);
                sumAbsPbrDiff += std::abs(pl - pr);

                const double gxL = double(imgClayL[3 * (i + 1)]) - double(imgClayL[3 * (i - 1)]);
                const double gxR = double(imgClayR[3 * (i + 1)]) - double(imgClayR[3 * (i - 1)]);
                if (std::max(std::abs(gxL), std::abs(gxR)) >= 6.0) {
                    ++activeReliefPx;
                    if (gxL * gxR < 0.0) ++reversedGradPx;
                }
            }
        }

        const std::string tag = "yaw-" + std::to_string(int(std::lround(yaw)));
        J files = J::object();
        if (!outDir.empty()) {
            const std::filesystem::path d(outDir);
            writeReviewPNG((d / (tag + "-unlit.png")).string(), cam.width, cam.height, 3, imgUnlit);
            writeReviewPNG((d / (tag + "-clay-key-left.png")).string(), cam.width, cam.height, 3, imgClayL);
            writeReviewPNG((d / (tag + "-clay-key-right.png")).string(), cam.width, cam.height, 3, imgClayR);
            writeReviewPNG((d / (tag + "-pbr-key-left.png")).string(), cam.width, cam.height, 3, imgPbrL);
            writeReviewPNG((d / (tag + "-pbr-key-right.png")).string(), cam.width, cam.height, 3, imgPbrR);
            files = {{"unlit", tag + "-unlit.png"},
                     {"clay_key_left", tag + "-clay-key-left.png"},
                     {"clay_key_right", tag + "-clay-key-right.png"},
                     {"pbr_key_left", tag + "-pbr-key-left.png"},
                     {"pbr_key_right", tag + "-pbr-key-right.png"}};
        }
        reversedLightViews.push_back(
            {{"yaw_deg", yaw},
             {"interior_pixels", interiorPx},
             {"mean_clay_reversal_delta_8bit", interiorPx ? round3(sumAbsClayDiff / double(interiorPx)) : 0.0},
             {"mean_pbr_reversal_delta_8bit", interiorPx ? round3(sumAbsPbrDiff / double(interiorPx)) : 0.0},
             {"active_relief_edge_pixels", activeReliefPx},
             {"reversed_gradient_fraction", activeReliefPx ? round3(double(reversedGradPx) / double(activeReliefPx)) : 0.0},
             {"pictures", files}});
    }

    J out = {{"schema", "forge.light-check/1"},
             {"ok", !anyFalseMetalWarning},
             {"false_metallic_warning", anyFalseMetalWarning},
             {"materials", materialChecks},
             {"reversed_light_views", reversedLightViews}};
    if (!outDir.empty()) {
        std::ofstream(std::filesystem::path(outDir) / "light-check.json") << out.dump(2) << "\n";
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. Registered 3-Pass (Lit / Unlit / Gray) Seam & Joint-Closure Classifier
//    + Lowered/Raised Arm Audit + Posed Cloth Clipping Frequency/Depth Tracker
// ---------------------------------------------------------------------------
nlohmann::json diagnoseSeamsClosuresAndCloth(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDir,
                                             const std::string& outDir, const nlohmann::json& rawSpec,
                                             const std::string& baselineGlbPath) {
    const J& spec = (rawSpec.is_object() && rawSpec.contains("seam_checks")) ? rawSpec.at("seam_checks") : rawSpec;
    const ReviewScene scene = loadReviewScene(glbPath, true);
    Editor ed(glbPath);
    if (!outDir.empty()) std::filesystem::create_directories(outDir);

    // Locate `body` mesh index, its global triangle offset in `scene`, and any tracked `forge_joint_closures`.
    int bodyMeshIdx = -1;
    for (size_t i = 0; i < scene.meshNames.size(); ++i)
        if (scene.meshNames[i] == "body") bodyMeshIdx = int(i);
    uint32_t bodyFirstGlobalTri = 0;
    bool foundBodyTri = false;
    for (uint32_t t = 0; t < scene.triangleMesh.size(); ++t) {
        if (int(scene.triangleMesh[t]) == bodyMeshIdx) {
            bodyFirstGlobalTri = t;
            foundBodyTri = true;
            break;
        }
    }

    size_t closureStartLocal = std::numeric_limits<size_t>::max(), closureEndLocal = 0;
    bool hasTrackedClosures = false;
    for (const auto& m : ed.json.value("meshes", J::array())) {
        if (m.value("name", std::string()) != "body") continue;
        if (m.contains("extras") && m["extras"].is_object() && m["extras"].contains("forge_joint_closures")) {
            const auto& jc = m["extras"]["forge_joint_closures"];
            if (jc.contains("closed_surface_faces") && jc["closed_surface_faces"].size() == 2) {
                closureStartLocal = jc["closed_surface_faces"][0].get<size_t>();
                closureEndLocal = jc["closed_surface_faces"][1].get<size_t>();
                hasTrackedClosures = (closureStartLocal < closureEndLocal);
            }
        }
    }

    // Load optional intentional dark-marking protection polygons (e.g. an armored character's `eye_mask` from `material_depth.body_classification`)
    double frontOx = 250.0, frontOy = 865.0, frontPpm = 471.91;
    if (views.is_object() && views.contains("views")) {
        const auto loaded = loadReviewViews(views, baseDir, false);
        for (const auto& rv : loaded) {
            if (rv.camera.name == "front") {
                frontOx = rv.camera.originX + rv.cropX;
                frontOy = rv.camera.originY + rv.cropY;
                frontPpm = rv.camera.pixelsPerMeter;
                break;
            }
        }
    }
    std::vector<std::vector<std::array<double, 2>>> protectedFrontPolys;
    if (rawSpec.is_object() && rawSpec.contains("material_depth") &&
        rawSpec["material_depth"].contains("body_classification") &&
        rawSpec["material_depth"]["body_classification"].contains("polygon_rules")) {
        for (const auto& pr : rawSpec["material_depth"]["body_classification"]["polygon_rules"]) {
            if (pr.value("profile", std::string()) == "eye_mask" && pr.contains("polygon")) {
                protectedFrontPolys.push_back(pr.at("polygon").get<std::vector<std::array<double, 2>>>());
            }
        }
    }
    if (spec.is_object() && spec.contains("protected_front_polygons")) {
        for (const auto& p : spec.at("protected_front_polygons"))
            protectedFrontPolys.push_back(p.get<std::vector<std::array<double, 2>>>());
    }
    auto inPoly2D = [](const std::vector<std::array<double, 2>>& poly, double x, double y) {
        bool odd = false;
        for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
            const auto& a = poly[i];
            const auto& b = poly[j];
            if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
        }
        return odd;
    };
    auto isProtectedMarking = [&](Vec3 wp) -> bool {
        if (wp.z < -0.01) return false;
        const double sx = frontOx + wp.x * frontPpm, sy = frontOy - wp.y * frontPpm;
        for (const auto& poly : protectedFrontPolys) {
            if (inPoly2D(poly, sx, sy)) return true;
        }
        return false;
    };

    double bodyMinY = 1e9, bodyMaxY = -1e9;
    for (const auto& vp : scene.positions) {
        bodyMinY = std::min(bodyMinY, vp.y);
        bodyMaxY = std::max(bodyMaxY, vp.y);
    }
    double seamHeadYMin = bodyMaxY - 0.22 * std::max(0.20, bodyMaxY - bodyMinY);
    if (rawSpec.is_object() && rawSpec.contains("projection_seam_repairs") &&
        rawSpec["projection_seam_repairs"].contains("head_y_m")) {
        seamHeadYMin = rawSpec["projection_seam_repairs"]["head_y_m"][0].get<double>();
    } else if (spec.is_object() && spec.contains("head_y_m")) {
        seamHeadYMin = spec["head_y_m"][0].get<double>();
    }
    // Note: yaw -60° (300° turntable, 5.00 s!) inspects the right (-X) cheek & underarm; +60° inspects the left (+X) control side.
    std::vector<double> checkYaws = {-60.0, 60.0, 0.0, 90.0, -90.0, 180.0};
    if (spec.is_object() && spec.contains("yaws_deg")) checkYaws = spec.at("yaws_deg").get<std::vector<double>>();

    size_t totalProjectionSeamEdgePx = 0;
    size_t totalExposedInvertedClosurePx = 0;
    double worstUnlitSeamDrop = 0.0;
    J viewFindings = J::array();

    for (double yaw : checkYaws) {
        ReviewPictureOptions baseOpts;
        baseOpts.yawDeg = yaw;
        baseOpts.width = 576;
        baseOpts.height = 870;
        baseOpts.keyCamera = {-0.58, 0.48, 0.66};

        ReviewPictureOptions litOpts = baseOpts;
        litOpts.clay = false;
        litOpts.directPBR = true;
        litOpts.normalMaps = true;

        ReviewPictureOptions clayOpts = baseOpts;
        clayOpts.clay = true;
        clayOpts.directPBR = false;
        clayOpts.normalMaps = false;

        const ReviewCamera cam = reviewPictureCamera(scene, baseOpts);
        const ReviewRaster ras = rasterizeReview(scene, cam);
        const auto imgLit = renderReviewPicture(scene, litOpts);
        const auto imgUnlit = shadeReviewColor(scene, ras);
        const auto imgClay = renderReviewPicture(scene, clayOpts);

        size_t seamEdgePx = 0, invClosurePx = 0, closurePx = 0, intentionalDarkPx = 0, contactShadowPx = 0;
        double maxDropInView = 0.0;
        int sampleSeamTri = -1, sampleClosureTri = -1;

        auto interpWorld = [&](size_t pixIdx) -> Vec3 {
            const uint32_t gt = ras.tri[pixIdx];
            const double wa = ras.bary[2 * pixIdx], wb = ras.bary[2 * pixIdx + 1], wc = 1.0 - wa - wb;
            const Vec3 p0 = scene.positions[scene.triangles[3 * gt]];
            const Vec3 p1 = scene.positions[scene.triangles[3 * gt + 1]];
            const Vec3 p2 = scene.positions[scene.triangles[3 * gt + 2]];
            return {p0.x * wa + p1.x * wb + p2.x * wc,
                    p0.y * wa + p1.y * wb + p2.y * wc,
                    p0.z * wa + p1.z * wb + p2.z * wc};
        };

        for (int y = 3; y + 3 < cam.height; ++y) {
            for (int x = 3; x + 3 < cam.width; ++x) {
                const size_t i = size_t(y) * size_t(cam.width) + size_t(x);
                const uint32_t gt = ras.tri[i];
                if (gt == kEmptyTri) continue;
                const int mId = int(scene.triangleMesh[gt]);
                const Vec3 wp = interpWorld(i);

                const double litY = 0.2126 * imgLit[3 * i] + 0.7152 * imgLit[3 * i + 1] + 0.0722 * imgLit[3 * i + 2];
                const double unlitY = 0.2126 * imgUnlit[3 * i] + 0.7152 * imgUnlit[3 * i + 1] + 0.0722 * imgUnlit[3 * i + 2];

                const bool isBody = (mId == bodyMeshIdx && foundBodyTri);
                const size_t localTri = isBody ? size_t(gt - bodyFirstGlobalTri) : 0;
                const bool isClosure = isBody && hasTrackedClosures && localTri >= closureStartLocal && localTri < closureEndLocal;

                if (isClosure) {
                    ++closurePx;
                    // Check geometric vs shading normal agreement on this visible closure triangle!
                    const Vec3 a = scene.positions[scene.triangles[3 * gt]];
                    const Vec3 b = scene.positions[scene.triangles[3 * gt + 1]];
                    const Vec3 c = scene.positions[scene.triangles[3 * gt + 2]];
                    const Vec3 e1{b.x - a.x, b.y - a.y, b.z - a.z}, e2{c.x - a.x, c.y - a.y, c.z - a.z};
                    Vec3 fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                    const double fl = std::max(1e-12, std::sqrt(fn.x * fn.x + fn.y * fn.y + fn.z * fn.z));
                    fn = {fn.x / fl, fn.y / fl, fn.z / fl};
                    const Vec3 sn = scene.normals[scene.triangles[3 * gt]];
                    const double agree = fn.x * sn.x + fn.y * sn.y + fn.z * sn.z;
                    if (agree < 0.0) {
                        ++invClosurePx;
                        if (sampleClosureTri < 0) sampleClosureTri = int(localTri);
                    }
                    continue;
                }

                if (isBody && isProtectedMarking(wp)) {
                    if (unlitY < 38.0) ++intentionalDarkPx;
                    continue;
                }

                // Check 4-pixel horizontal step on head/skin for baked `projection_seam` (persists in unlit, smooth in neutral gray!)
                const size_t iL = i - 2, iR = i + 2;
                if (isBody && wp.y >= seamHeadYMin && ras.tri[iL] != kEmptyTri && ras.tri[iR] != kEmptyTri &&
                    int(scene.triangleMesh[ras.tri[iL]]) == bodyMeshIdx &&
                    int(scene.triangleMesh[ras.tri[iR]]) == bodyMeshIdx &&
                    scene.triangleMaterial[ras.tri[iL]] == scene.triangleMaterial[ras.tri[iR]]) {
                    const Vec3 wpL = interpWorld(iL), wpR = interpWorld(iR);
                    if (!isProtectedMarking(wpL) && !isProtectedMarking(wpR) &&
                        std::abs(ras.depth[iL] - ras.depth[iR]) < 0.012) {
                        const double uL = 0.2126 * imgUnlit[3 * iL] + 0.7152 * imgUnlit[3 * iL + 1] + 0.0722 * imgUnlit[3 * iL + 2];
                        const double uR = 0.2126 * imgUnlit[3 * iR] + 0.7152 * imgUnlit[3 * iR + 1] + 0.0722 * imgUnlit[3 * iR + 2];
                        const size_t iBright = (uL >= uR) ? iL : iR;
                        const int chromaWarmth = std::max(int(imgUnlit[3 * iBright]) - int(imgUnlit[3 * iBright + 2]),
                                                          int(imgUnlit[3 * iBright + 1]) - int(imgUnlit[3 * iBright + 2]));
                        const double cL = imgClay[3 * iL], cR = imgClay[3 * iR];
                        const double unlitStep = std::abs(uL - uR);
                        const double clayStep = std::abs(cL - cR);
                        if (chromaWarmth >= 12 && unlitStep >= 50.0 && std::min(uL, uR) <= 26.0 &&
                            std::max(uL, uR) >= 68.0 && clayStep <= 14.0) {
                            ++seamEdgePx;
                            maxDropInView = std::max(maxDropInView, unlitStep);
                            if (sampleSeamTri < 0) sampleSeamTri = int(localTri);
                        }
                    }
                }

                if (litY <= 12.0 && unlitY >= 35.0) ++contactShadowPx;
            }
        }

        totalProjectionSeamEdgePx += seamEdgePx;
        totalExposedInvertedClosurePx += invClosurePx;
        worstUnlitSeamDrop = std::max(worstUnlitSeamDrop, maxDropInView);

        std::string controlPic;
        if (!outDir.empty() && (std::abs(yaw - (-60.0)) < 1.0 || std::abs(yaw - 60.0) < 1.0)) {
            // Write side-by-side 3-column strip: Lit PBR | Unlit Base Color | Uniform Neutral Gray
            const int sw = cam.width * 3, sh = cam.height;
            std::vector<uint8_t> strip(size_t(sw) * size_t(sh) * 3, 220);
            auto blit = [&](const std::vector<uint8_t>& src, int colIdx) {
                for (int y = 0; y < cam.height; ++y)
                    for (int x = 0; x < cam.width; ++x) {
                        const size_t si = size_t(y) * size_t(cam.width) + size_t(x);
                        const size_t di = size_t(y) * size_t(sw) + size_t(colIdx * cam.width + x);
                        strip[3 * di] = src[3 * si];
                        strip[3 * di + 1] = src[3 * si + 1];
                        strip[3 * di + 2] = src[3 * si + 2];
                    }
            };
            blit(imgLit, 0);
            blit(imgUnlit, 1);
            blit(imgClay, 2);
            const std::string fname = "three-pass-yaw-" + std::to_string(int(std::lround(yaw))) + ".png";
            writeReviewPNG((std::filesystem::path(outDir) / fname).string(), sw, sh, 3, strip);
            controlPic = fname;
        }

        J entry = {{"yaw_deg", yaw},
                   {"projection_seam_edge_pixels", seamEdgePx},
                   {"max_unlit_seam_drop_8bit", round3(maxDropInView)},
                   {"visible_closure_pixels", closurePx},
                   {"inverted_closure_pixels", invClosurePx},
                   {"preserved_intentional_dark_pixels", intentionalDarkPx},
                   {"natural_contact_shadow_pixels", contactShadowPx}};
        if (sampleSeamTri >= 0) entry["sample_seam_body_triangle"] = sampleSeamTri;
        if (sampleClosureTri >= 0) entry["sample_closure_body_triangle"] = sampleClosureTri;
        if (!controlPic.empty()) entry["three_pass_picture"] = controlPic;
        viewFindings.push_back(std::move(entry));
    }

    // Part B: Raised-arm pose verification (using `trial_stretch` at t = 0.38s when embedded) + internal closure sheet overlap count
    J armPoseCheck = {{"has_tracked_closures", hasTrackedClosures}};
    if (hasTrackedClosures) {
        // Count internal self-intersections of closure triangles at 3 upper-arm horizontal slices
        struct CapSliceMesh {
            std::string name;
            std::vector<Vec3> points;
            std::vector<uint32_t> faces;
        };
        CapSliceMesh capSliceMesh{"body_closures", {}, {}};
        for (size_t t = closureStartLocal; t < closureEndLocal; ++t) {
            const uint32_t gt = bodyFirstGlobalTri + uint32_t(t);
            if (gt >= scene.triangleMesh.size() || int(scene.triangleMesh[gt]) != bodyMeshIdx) break;
            const uint32_t base = uint32_t(capSliceMesh.points.size());
            capSliceMesh.points.push_back(scene.positions[scene.triangles[3 * gt]]);
            capSliceMesh.points.push_back(scene.positions[scene.triangles[3 * gt + 1]]);
            capSliceMesh.points.push_back(scene.positions[scene.triangles[3 * gt + 2]]);
            capSliceMesh.faces.insert(capSliceMesh.faces.end(), {base, base + 1, base + 2});
        }
        J sliceCrossings = J::array();
        auto segProperlyCrosses = [](const attachments::Segment& s1, const attachments::Segment& s2) {
            auto orient = [](attachments::P a, attachments::P b, attachments::P c) {
                return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
            };
            // Ignore shared endpoints
            if (std::hypot(s1[0].x - s2[0].x, s1[0].z - s2[0].z) < 1e-5 ||
                std::hypot(s1[0].x - s2[1].x, s1[0].z - s2[1].z) < 1e-5 ||
                std::hypot(s1[1].x - s2[0].x, s1[1].z - s2[0].z) < 1e-5 ||
                std::hypot(s1[1].x - s2[1].x, s1[1].z - s2[1].z) < 1e-5)
                return false;
            const double o1 = orient(s1[0], s1[1], s2[0]), o2 = orient(s1[0], s1[1], s2[1]);
            const double o3 = orient(s2[0], s2[1], s1[0]), o4 = orient(s2[0], s2[1], s1[1]);
            return (o1 * o2 < -1e-12) && (o3 * o4 < -1e-12);
        };
        for (double sy : {1.24, 1.28, 1.32}) {
            const auto segs = attachments::slice(capSliceMesh, sy);
            size_t crossings = 0;
            for (size_t i = 0; i < segs.size(); ++i)
                for (size_t j = i + 1; j < segs.size(); ++j)
                    if (segProperlyCrosses(segs[i], segs[j])) ++crossings;
            sliceCrossings.push_back({{"section_y_m", sy}, {"segments", segs.size()}, {"internal_crossings", crossings}});
        }
        armPoseCheck["internal_closure_sheet_slices"] = std::move(sliceCrossings);

        // Check raised-arm pose (`trial_stretch` at 0.38s) if animations exist
        if (ed.json.contains("animations") && !ed.json["animations"].empty()) {
            int stretchIdx = -1;
            for (size_t ai = 0; ai < ed.json["animations"].size(); ++ai) {
                if (ed.json["animations"][ai].value("name", std::string()) == "trial_stretch") stretchIdx = int(ai);
            }
            if (stretchIdx >= 0) {
                ReviewPoses posed = loadReviewPoses(glbPath, stretchIdx, {0.38}, false);
                if (!posed.positions.empty()) {
                    posed.scene.positions = posed.positions[0];
                    posed.scene.normals = posed.normals[0];
                    size_t raisedInv = 0, raisedVis = 0;
                    for (double ryaw : {-60.0, 12.0, 60.0}) {
                        ReviewPictureOptions opts;
                        opts.yawDeg = ryaw;
                        opts.width = 480;
                        opts.height = 600;
                        const ReviewCamera rcam = reviewPictureCamera(posed.scene, opts);
                        const ReviewRaster rras = rasterizeReview(posed.scene, rcam);
                        const auto rclay = renderReviewPicture(posed.scene, opts);
                        for (size_t p = 0; p < rras.tri.size(); ++p) {
                            const uint32_t gt = rras.tri[p];
                            if (gt == kEmptyTri || int(posed.scene.triangleMesh[gt]) != bodyMeshIdx) continue;
                            const size_t lt = size_t(gt - bodyFirstGlobalTri);
                            if (lt >= closureStartLocal && lt < closureEndLocal) {
                                ++raisedVis;
                                if (rclay[3 * p] <= 28) ++raisedInv;
                            }
                        }
                    }
                    armPoseCheck["raised_arm_pose_checked"] = true;
                    armPoseCheck["raised_visible_closure_pixels"] = raisedVis;
                    armPoseCheck["raised_inverted_closure_pixels"] = raisedInv;
                }
            }
        }
    }

    // Part C: Cloth-vs-Body Intersection Frequency & Depth Tracker across Poses (5-ray parity voting!)
    auto measureClothClipping = [&](const std::string& targetGlb) -> J {
        Editor ted(targetGlb);
        if (!ted.json.contains("animations") || ted.json["animations"].empty() || bodyMeshIdx < 0) return J::object();
        // Identify cloth meshes (`Cowl_*`, `*skirt*`, `*hem*`)
        const ReviewScene baseSc = loadReviewScene(targetGlb, false);
        int tBodyIdx = -1;
        std::vector<int> clothMeshIds;
        for (size_t mi = 0; mi < baseSc.meshNames.size(); ++mi) {
            const std::string& nm = baseSc.meshNames[mi];
            if (nm == "body") tBodyIdx = int(mi);
            else if (nm.find("skirt") != std::string::npos || nm.find("Skirt") != std::string::npos ||
                     nm.find("hem") != std::string::npos || nm.find("Hem") != std::string::npos ||
                     nm.find("Cowl") != std::string::npos || nm.find("cowl") != std::string::npos) {
                clothMeshIds.push_back(int(mi));
            }
        }
        if (tBodyIdx < 0 || clothMeshIds.empty()) return J::object();

        // Collect Body triangles and per-cloth-mesh unique vertex indices
        std::vector<std::array<uint32_t, 3>> bodyTris;
        std::map<int, std::vector<uint32_t>> clothVerts;
        for (size_t t = 0; t < baseSc.triangleMesh.size(); ++t) {
            const int mId = int(baseSc.triangleMesh[t]);
            const uint32_t i0 = baseSc.triangles[3 * t], i1 = baseSc.triangles[3 * t + 1], i2 = baseSc.triangles[3 * t + 2];
            if (mId == tBodyIdx) {
                bodyTris.push_back({i0, i1, i2});
            } else if (std::find(clothMeshIds.begin(), clothMeshIds.end(), mId) != clothMeshIds.end()) {
                auto& cv = clothVerts[mId];
                cv.insert(cv.end(), {i0, i1, i2});
            }
        }
        // Deduplicate vertices per cloth mesh by rest position (1e-6 m) matching `measure_cloth.py`!
        for (auto& [mId, cv] : clothVerts) {
            std::set<std::array<int64_t, 3>> seen;
            std::vector<uint32_t> uniq;
            for (uint32_t vi : cv) {
                const Vec3 p = baseSc.positions[vi];
                const std::array<int64_t, 3> key = {std::llround(p.x * 1e6), std::llround(p.y * 1e6), std::llround(p.z * 1e6)};
                if (seen.insert(key).second) uniq.push_back(vi);
            }
            cv = std::move(uniq);
        }

        const std::array<Vec3, 5> dirs = {{{0.119604, 0.038859, 0.992059},
                                           {0.976054, 0.097506, 0.194012},
                                           {-0.354156, 0.912402, 0.201089},
                                           {0.240018, -0.419031, -0.875565},
                                           {-0.799199, -0.391097, 0.456914}}};

        std::map<int, std::vector<double>> confirmedDepthsMm;
        size_t totalPosesSampled = 0;

        // Sample key stress poses across embedded clips (or full key list if `all_keys: true`)
        const bool allKeys = spec.is_object() && spec.value("cloth_all_keys", false);
        for (size_t ai = 0; ai < ted.json["animations"].size(); ++ai) {
            const auto& clip = ted.json["animations"][ai];
            std::set<double> timesSet;
            for (const auto& sam : clip.at("samplers")) {
                const glbedit::Stream inS = ted.read(sam.at("input"));
                for (size_t k = 0; k < inS.count; ++k) timesSet.insert(std::round(inS.at(k, 0) * 1e6) / 1e6);
            }
            std::vector<double> times(timesSet.begin(), timesSet.end());
            if (!allKeys && times.size() > 16) {
                std::vector<double> sub;
                for (size_t s = 0; s < 16; ++s) sub.push_back(times[(s * (times.size() - 1)) / 15]);
                times = std::move(sub);
            }
            if (times.empty()) continue;
            const ReviewPoses poses = loadReviewPoses(targetGlb, int(ai), times, false);
            for (size_t pi = 0; pi < poses.positions.size(); ++pi) {
                ++totalPosesSampled;
                const auto& pos = poses.positions[pi];
                // Body in this pose as a bounding-volume tree: each ray and nearest-point query touches O(log n)
                // triangles (the old y-bucket scan cast every non-horizontal ray against all body triangles: hours
                // on a 1.9M-triangle body).
                double yLo = 1e9, yHi = -1e9;
                for (const auto& bt : bodyTris)
                    for (uint32_t vi : bt) yLo = std::min(yLo, pos[vi].y), yHi = std::max(yHi, pos[vi].y);
                const detail::RayTriBVH bvh(pos, bodyTris);
                auto rayParityInside = [&](Vec3 orig, Vec3 dir) { return (bvh.countHits(orig, dir, 1e-5, 5.0) % 2) == 1; };
                for (int mId : clothMeshIds) {
                    const auto& verts = clothVerts[mId];
                    auto& vec = confirmedDepthsMm[mId];
                    const size_t base = vec.size();
                    vec.resize(base + verts.size(), 0.0);
                    parallelFor(verts.size(), [&](size_t k) {
                        const Vec3 pt = pos[verts[k]];
                        if (pt.y < yLo - 0.02 || pt.y > yHi + 0.02) return;
                        if (!rayParityInside(pt, dirs[0])) return;
                        int votes = 1;
                        for (size_t di = 1; di < dirs.size(); ++di)
                            if (rayParityInside(pt, dirs[di])) ++votes;
                        if (votes >= 3) vec[base + k] = bvh.nearest(pt) * 1000.0;
                    });
                }
            }
        }

        J partsOut = J::object();
        for (int mId : clothMeshIds) {
            const auto& vals = confirmedDepthsMm[mId];
            if (vals.empty()) continue;
            size_t over3 = 0;
            double maxMm = 0.0;
            for (double d : vals) {
                if (d > 3.0) ++over3;
                maxMm = std::max(maxMm, d);
            }
            partsOut[baseSc.meshNames[size_t(mId)]] = {
                {"samples", vals.size()},
                {"confirmed_over_3mm", over3},
                {"confirmed_over_3mm_share", round3(double(over3) / double(vals.size()) * 1000.0) / 1000.0},
                {"max_mm", round3(maxMm)},
                {"p99_mm", round3(percentileOf(vals, 0.99))}};
        }
        return {{"poses_sampled", totalPosesSampled}, {"parts", partsOut}};
    };

    J clothCheck = measureClothClipping(glbPath);
    if (!baselineGlbPath.empty() && std::filesystem::exists(baselineGlbPath) && clothCheck.contains("parts")) {
        const J baseCloth = measureClothClipping(baselineGlbPath);
        if (baseCloth.contains("parts")) {
            J deltas = J::object();
            for (auto it = clothCheck["parts"].begin(); it != clothCheck["parts"].end(); ++it) {
                const std::string cname = it.key();
                if (!baseCloth["parts"].contains(cname)) continue;
                const int dCount = int(it.value()["confirmed_over_3mm"].get<size_t>()) -
                                   int(baseCloth["parts"][cname]["confirmed_over_3mm"].get<size_t>());
                const double dMax = round3(it.value()["max_mm"].get<double>() - baseCloth["parts"][cname]["max_mm"].get<double>());
                deltas[cname] = {{"baseline_over_3mm", baseCloth["parts"][cname]["confirmed_over_3mm"]},
                                 {"current_over_3mm", it.value()["confirmed_over_3mm"]},
                                 {"delta_over_3mm", dCount},
                                 {"baseline_max_mm", baseCloth["parts"][cname]["max_mm"]},
                                 {"current_max_mm", it.value()["max_mm"]},
                                 {"delta_max_mm", dMax}};
            }
            clothCheck["vs_baseline"] = std::move(deltas);
        }
    }

    size_t worstViewSeamEdgePx = 0, worstViewInvertedClosurePx = 0;
    for (const auto& vf : viewFindings) {
        worstViewSeamEdgePx = std::max(worstViewSeamEdgePx, vf["projection_seam_edge_pixels"].get<size_t>());
        worstViewInvertedClosurePx = std::max(worstViewInvertedClosurePx, vf["inverted_closure_pixels"].get<size_t>());
    }
    const bool seamOk = (worstViewSeamEdgePx <= 45);
    const bool closureOk = (worstViewInvertedClosurePx <= 150);
    J out = {{"schema", "forge.seam-and-closure-check/1"},
             {"ok", seamOk && closureOk},
             {"projection_seams_ok", seamOk},
             {"joint_closures_ok", closureOk},
             {"total_projection_seam_edge_pixels", totalProjectionSeamEdgePx},
             {"worst_unlit_seam_drop_8bit", round3(worstUnlitSeamDrop)},
             {"total_exposed_inverted_closure_pixels", totalExposedInvertedClosurePx},
             {"views", viewFindings},
             {"joint_closures", armPoseCheck},
             {"cloth_clipping", clothCheck}};
    if (!outDir.empty()) {
        std::ofstream(std::filesystem::path(outDir) / "seam-and-closure-check.json") << out.dump(2) << "\n";
    }
    return out;
}

// ---------------------------------------------------------------------------
// 5. Manifold Cloth Panel Cleanup & Rest-Standoff Fitting (`fitAndCleanClothPanels`)
// ---------------------------------------------------------------------------
nlohmann::json fitAndCleanClothPanels(const std::string& inputGlb, const std::string& outputGlb,
                                      const nlohmann::json& spec) {
    Editor ed(inputGlb);
    auto& g = ed.json;
    const std::string bodyName = spec.is_object() ? spec.value("support", std::string("body")) : std::string("body");
    const double maxFreeGapM = (spec.is_object() ? spec.value("max_free_gap_mm", 10.0) : 10.0) * 0.001;
    const double minClearanceM = (spec.is_object() ? spec.value("rest_clearance_mm", 2.8) : 2.8) * 0.001;

    struct ProjTri {
        std::array<double, 3> a, u, v;
        double det, loX, hiX, loY, hiY;
        ProjTri(std::array<double, 3> p, std::array<double, 3> q, std::array<double, 3> r)
            : a(p),
              u{q[0] - p[0], q[1] - p[1], q[2] - p[2]},
              v{r[0] - p[0], r[1] - p[1], r[2] - p[2]},
              det(u[0] * v[1] - u[1] * v[0]),
              loX(std::min({p[0], q[0], r[0]}) - 1e-7),
              hiX(std::max({p[0], q[0], r[0]}) + 1e-7),
              loY(std::min({p[1], q[1], r[1]}) - 1e-7),
              hiY(std::max({p[1], q[1], r[1]}) + 1e-7) {}
        double hitZ(double x, double y, double dirSign, double fallbackInf) const {
            if (x < loX || x > hiX || y < loY || y > hiY || std::abs(det) < 1e-14) return fallbackInf;
            const double dx = x - a[0], dy = y - a[1];
            const double s = (dx * v[1] - dy * v[0]) / det;
            const double t = (u[0] * dy - u[1] * dx) / det;
            if (s < -1e-5 || t < -1e-5 || s + t > 1.00001) return fallbackInf;
            return (a[2] + u[2] * s + v[2] * t) * dirSign;
        }
    };

    auto buildSurface = [](const glbedit::Stream& pS, const glbedit::Stream& iS) {
        std::vector<ProjTri> out;
        out.reserve(iS.count / 3);
        auto rd = [&](size_t v) -> std::array<double, 3> { return {pS.at(v, 0), pS.at(v, 1), pS.at(v, 2)}; };
        for (size_t f = 0; f + 2 < iS.count; f += 3)
            out.emplace_back(rd(size_t(iS.at(f, 0))), rd(size_t(iS.at(f + 1, 0))), rd(size_t(iS.at(f + 2, 0))));
        return out;
    };

    std::vector<ProjTri> bodyTris;
    double bodyMinY = 1e9, bodyMaxY = -1e9;
    for (const auto& m : g.value("meshes", J::array())) {
        if (m.value("name", std::string()) != bodyName || m.at("primitives").empty()) continue;
        const auto& pr = m.at("primitives")[0];
        if (!pr["attributes"].contains("POSITION") || !pr.contains("indices")) continue;
        const auto pS = ed.read(pr["attributes"]["POSITION"]);
        const auto iS = ed.read(pr["indices"]);
        for (size_t i = 0; i < pS.count; ++i) {
            bodyMinY = std::min(bodyMinY, pS.at(i, 1));
            bodyMaxY = std::max(bodyMaxY, pS.at(i, 1));
        }
        bodyTris = buildSurface(pS, iS);
        break;
    }
    if (bodyTris.empty()) {
        ed.write(outputGlb);
        return {{"schema", "forge.cloth-panel-fit/1"}, {"ok", true}, {"skipped", "no_body_mesh"}};
    }
    const double bodyH = std::max(0.25, bodyMaxY - bodyMinY);

    std::set<int> clothMeshIds;
    for (const auto& n : g.value("nodes", J::array())) {
        if (n.value("mesh", -1) >= 0 && n.contains("extras") && n["extras"].is_object() && n["extras"].value("forge_cloth", false))
            clothMeshIds.insert(n.at("mesh").get<int>());
    }

    using Key3 = std::array<long long, 3>;
    auto keyOf = [](std::array<double, 3> p) -> Key3 {
        return {std::llround(p[0] * 1e6), std::llround(p[1] * 1e6), std::llround(p[2] * 1e6)};
    };
    auto rd3 = [](const glbedit::Stream& s, size_t i) -> std::array<double, 3> { return {s.at(i, 0), s.at(i, 1), s.at(i, 2)}; };
    auto wr3 = [](glbedit::Stream& s, size_t i, std::array<double, 3> v) {
        for (int k = 0; k < 3; ++k) s.at(i, size_t(k)) = v[size_t(k)];
    };
    auto unit3 = [](std::array<double, 3> a) {
        const double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return l > 1e-12 ? std::array<double, 3>{a[0] / l, a[1] / l, a[2] / l} : a;
    };

    J panelsReport = J::object();
    for (int mId : clothMeshIds) {
        auto& mesh = g["meshes"][size_t(mId)];
        if (mesh.contains("extras") && mesh["extras"].is_object() && mesh["extras"].value("forge_bounded_skirt", false)) continue;
        if (mesh.at("primitives").size() != 1) continue;
        auto& prim = mesh["primitives"][0];
        auto& attrs = prim["attributes"];
        if (!attrs.contains("POSITION") || !attrs.contains("NORMAL") || !prim.contains("indices")) continue;

        auto pos = ed.read(attrs["POSITION"]);
        auto nrm = ed.read(attrs["NORMAL"]);
        auto ids = ed.read(prim["indices"]);
        const bool hasTan = attrs.contains("TANGENT");
        glbedit::Stream tan;
        if (hasTan) tan = ed.read(attrs["TANGENT"]);

        // 1. Remove coincident opposite-facing zero-volume triangle pairs created during thin-hem decimation,
        // verifying that every remaining welded edge keeps its two-manifold incidence.
        using Face3 = std::array<size_t, 3>;
        std::map<std::array<Key3, 3>, std::vector<size_t>> identical;
        std::vector<Face3> faces;
        double minPanelY = 1e9, maxPanelY = -1e9, sumPanelZ = 0.0;
        for (size_t i = 0; i < pos.count; ++i) {
            minPanelY = std::min(minPanelY, pos.at(i, 1));
            maxPanelY = std::max(maxPanelY, pos.at(i, 1));
            sumPanelZ += pos.at(i, 2);
        }
        for (size_t i = 0; i + 2 < ids.count; i += 3) {
            Face3 f{size_t(ids.at(i, 0)), size_t(ids.at(i + 1, 0)), size_t(ids.at(i + 2, 0))};
            std::array<Key3, 3> ks{keyOf(rd3(pos, f[0])), keyOf(rd3(pos, f[1])), keyOf(rd3(pos, f[2]))};
            std::sort(ks.begin(), ks.end());
            identical[ks].push_back(faces.size());
            faces.push_back(f);
        }
        std::set<size_t> drop;
        for (const auto& [ptsKey, grp] : identical) {
            if (grp.size() != 2) continue;
            const auto first = faces[grp[0]], second = faces[grp[1]];
            bool opposite = false;
            for (size_t k = 0; k < 3; ++k)
                if (keyOf(rd3(pos, first[0])) == keyOf(rd3(pos, second[k])) &&
                    keyOf(rd3(pos, first[1])) == keyOf(rd3(pos, second[(k + 2) % 3])))
                    opposite = true;
            if (opposite) {
                drop.insert(grp[0]);
                drop.insert(grp[1]);
            }
        }

        glbedit::Stream kept = ids;
        if (!drop.empty()) {
            std::map<std::array<Key3, 2>, size_t> edgeCounts;
            glbedit::Stream cand = ids;
            cand.values.clear();
            for (size_t ti = 0; ti < faces.size(); ++ti) {
                if (drop.count(ti)) continue;
                const auto& f = faces[ti];
                for (int k = 0; k < 3; ++k) {
                    const size_t a = f[size_t(k)], b = f[size_t((k + 1) % 3)];
                    std::array<Key3, 2> e{keyOf(rd3(pos, a)), keyOf(rd3(pos, b))};
                    std::sort(e.begin(), e.end());
                    edgeCounts[e]++;
                    cand.values.push_back(double(a));
                }
            }
            bool twoManifold = !cand.values.empty();
            for (const auto& [e, cnt] : edgeCounts)
                if (cnt != 2) { twoManifold = false; break; }
            if (twoManifold) {
                cand.count = cand.values.size();
                kept = std::move(cand);
            } else {
                drop.clear();
            }
        }

        // 2. Fit excessive frontal/rearward thigh standoff on lower hanging skirt/apron panels (leave shoulder cowls at authored drape).
        const std::string mName = mesh.value("name", std::string());
        const bool isLowerSkirt = (maxPanelY <= bodyMinY + 0.66 * bodyH) &&
                                  (mName.find("Cowl") == std::string::npos && mName.find("cowl") == std::string::npos);
        double maxPullbackMm = 0.0;
        if (isLowerSkirt && pos.count > 0) {
            const double dirSign = (sumPanelZ / double(pos.count) >= 0.0) ? 1.0 : -1.0;
            const auto outerTris = buildSurface(pos, kept);
            auto frontZ = [&](const std::vector<ProjTri>& surf, double x, double y) {
                double z = -std::numeric_limits<double>::infinity();
                for (const auto& t : surf) z = std::max(z, t.hitZ(x, y, dirSign, -std::numeric_limits<double>::infinity()));
                return z;
            };

            std::vector<std::vector<size_t>> neighbors(pos.count);
            for (size_t ti = 0; ti + 2 < kept.count; ti += 3) {
                const size_t f[3] = {size_t(kept.at(ti, 0)), size_t(kept.at(ti + 1, 0)), size_t(kept.at(ti + 2, 0))};
                for (int k = 0; k < 3; ++k) {
                    neighbors[f[k]].push_back(f[(k + 1) % 3]);
                    neighbors[f[k]].push_back(f[(k + 2) % 3]);
                }
            }

            std::vector<double> shifts(pos.count, 0.0); // signed along world +Z
            for (size_t i = 0; i < pos.count; ++i) {
                const auto p = rd3(pos, i);
                const double a = frontZ(outerTris, p[0], p[1]);
                const double b = frontZ(bodyTris, p[0], p[1]);
                if (std::isfinite(a) && std::isfinite(b)) {
                    const double gap = a - b;
                    double deltaAlong = 0.0;
                    if (gap > maxFreeGapM) {
                        deltaAlong = maxFreeGapM + 0.010 * std::tanh((gap - maxFreeGapM) / 0.010) - gap;
                    } else if (gap < minClearanceM && gap > -0.025) {
                        deltaAlong = minClearanceM - gap;
                    }
                    shifts[i] = dirSign * deltaAlong;
                    maxPullbackMm = std::max(maxPullbackMm, -deltaAlong * 1000.0);
                }
            }

            bool anyMoved = false;
            for (double s : shifts) if (std::abs(s) > 1e-6) { anyMoved = true; break; }
            if (anyMoved) {
                for (size_t i = 0; i < pos.count; ++i) {
                    const auto p = rd3(pos, i);
                    double xx = 0.0, yy = 0.0, xy = 0.0, gx = 0.0, gy = 0.0;
                    for (size_t j : neighbors[i]) {
                        const auto q = rd3(pos, j);
                        const double dx = q[0] - p[0], dy = q[1] - p[1];
                        const double ds = shifts[j] - shifts[i];
                        const double w = 1.0 / std::max(1e-7, dx * dx + dy * dy);
                        xx += w * dx * dx;
                        yy += w * dy * dy;
                        xy += w * dx * dy;
                        gx += w * dx * ds;
                        gy += w * dy * ds;
                    }
                    const double det = (xx + 0.01) * (yy + 0.01) - xy * xy;
                    const double sx = (gx * (yy + 0.01) - gy * xy) / det;
                    const double sy = (gy * (xx + 0.01) - gx * xy) / det;
                    auto N = rd3(nrm, i);
                    N = unit3({N[0] - sx * N[2], N[1] - sy * N[2], N[2]});
                    wr3(nrm, i, N);
                    if (hasTan) {
                        auto T = rd3(tan, i);
                        T[2] += sx * T[0] + sy * T[1];
                        const double d = T[0] * N[0] + T[1] * N[1] + T[2] * N[2];
                        T = unit3({T[0] - N[0] * d, T[1] - N[1] * d, T[2] - N[2] * d});
                        wr3(tan, i, T);
                    }
                }
                for (size_t i = 0; i < pos.count; ++i) pos.at(i, 2) += shifts[i];
                attrs["POSITION"] = ed.add(pos, 34962, true);
                attrs["NORMAL"] = ed.add(nrm, 34962);
                if (hasTan) attrs["TANGENT"] = ed.add(tan, 34962);
            }
        }
        if (!drop.empty()) {
            prim["indices"] = ed.add(kept, 34963);
        }
        mesh["extras"]["forge_bounded_skirt"] = true;
        panelsReport[mName] = {{"doubled_zero_volume_triangles_removed", drop.size()},
                               {"remaining_faces", kept.count / 3},
                               {"max_pullback_mm", round3(maxPullbackMm)}};
    }

    ed.write(outputGlb);
    return {{"schema", "forge.cloth-panel-fit/1"}, {"ok", true}, {"panels", panelsReport}};
}

// ---------------------------------------------------------------------------
// 6. All-Keyed-Poses LBS Evaluator & Guarded Per-Side Cloth Binding Optimizer
// ---------------------------------------------------------------------------
namespace {

using Mat4 = std::array<double, 16>; // row-major 4x4

Mat4 mat4Identity() {
    return {1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1};
}

Mat4 mat4Mul(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            C[size_t(r * 4 + c)] = A[size_t(r * 4)] * B[size_t(c)] + A[size_t(r * 4 + 1)] * B[size_t(4 + c)] +
                                   A[size_t(r * 4 + 2)] * B[size_t(8 + c)] + A[size_t(r * 4 + 3)] * B[size_t(12 + c)];
    return C;
}

Mat4 mat4FromTRS(const std::array<double, 3>& T, std::array<double, 4> Q, const std::array<double, 3>& S) {
    const double qn = std::sqrt(Q[0] * Q[0] + Q[1] * Q[1] + Q[2] * Q[2] + Q[3] * Q[3]);
    if (qn > 1e-12) for (double& v : Q) v /= qn;
    else Q = {0, 0, 0, 1};
    const double x = Q[0], y = Q[1], z = Q[2], w = Q[3];
    return {(1.0 - 2.0 * (y * y + z * z)) * S[0], 2.0 * (x * y - z * w) * S[1],       2.0 * (x * z + y * w) * S[2],       T[0],
            2.0 * (x * y + z * w) * S[0],       (1.0 - 2.0 * (x * x + z * z)) * S[1], 2.0 * (y * z - x * w) * S[2],       T[1],
            2.0 * (x * z - y * w) * S[0],       2.0 * (y * z + x * w) * S[1],       (1.0 - 2.0 * (x * x + y * y)) * S[2], T[2],
            0.0,                                0.0,                                  0.0,                                1.0};
}

struct CachedSampler {
    std::vector<double> times;
    glbedit::Stream output;
    bool step{false};
};

struct CachedRigEval {
    const Editor& ed;
    size_t jointCount{0};
    std::vector<int> jointNodes;
    std::vector<int> parentNode;
    std::vector<Mat4> invBind;

    explicit CachedRigEval(const Editor& e) : ed(e) {
        const auto& g = ed.json;
        const size_t nNodes = g.value("nodes", J::array()).size();
        parentNode.assign(nNodes, -1);
        for (size_t i = 0; i < nNodes; ++i)
            for (const auto& ch : g["nodes"][i].value("children", J::array()))
                if (ch.get<size_t>() < nNodes) parentNode[ch.get<size_t>()] = int(i);
        if (g.contains("skins") && !g["skins"].empty()) {
            const auto& sk = g["skins"][0];
            for (const auto& jn : sk.at("joints")) jointNodes.push_back(jn.get<int>());
            jointCount = jointNodes.size();
            invBind.assign(jointCount, mat4Identity());
            if (sk.contains("inverseBindMatrices")) {
                const auto ibm = ed.read(sk.at("inverseBindMatrices"));
                for (size_t j = 0; j < std::min(jointCount, ibm.count); ++j) {
                    // glTF stores MAT4 column-major; convert to row-major!
                    Mat4 M{};
                    for (int col = 0; col < 4; ++col)
                        for (int row = 0; row < 4; ++row)
                            M[size_t(row * 4 + col)] = ibm.at(j, size_t(col * 4 + row));
                    invBind[j] = M;
                }
            }
        }
    }

    std::vector<Mat4> evalClipSkin(const J& anim, const std::vector<CachedSampler>& samplers, double t) const {
        const auto& nodes = ed.json.at("nodes");
        std::map<int, std::array<double, 3>> animT, animS;
        std::map<int, std::array<double, 4>> animR;

        for (const auto& ch : anim.value("channels", J::array())) {
            if (!ch.contains("target") || !ch["target"].contains("node")) continue;
            const int nodeIdx = ch["target"]["node"].get<int>();
            const std::string path = ch["target"].at("path").get<std::string>();
            const auto& samp = samplers.at(ch.at("sampler").get<size_t>());
            if (samp.times.empty()) continue;
            const double ti = std::clamp(t, samp.times.front(), samp.times.back());
            const auto it = std::lower_bound(samp.times.begin(), samp.times.end(), ti);
            const size_t hi = std::min(samp.times.size() - 1, size_t(it - samp.times.begin()));
            const size_t lo = hi > 0 ? hi - 1 : 0;
            const double frac = (hi == lo || samp.step || samp.times[hi] <= samp.times[lo])
                                    ? 0.0
                                    : (ti - samp.times[lo]) / (samp.times[hi] - samp.times[lo]);
            if (path == "rotation") {
                std::array<double, 4> q0{}, q1{};
                for (size_t k = 0; k < 4; ++k) {
                    q0[k] = samp.output.at(lo, k);
                    q1[k] = samp.output.at(hi, k);
                }
                double d = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
                if (d < 0.0) { for (double& v : q1) v = -v; d = -d; }
                std::array<double, 4> qOut{};
                if (d > 0.9995 || frac == 0.0) {
                    for (size_t k = 0; k < 4; ++k) qOut[k] = q0[k] * (1.0 - frac) + q1[k] * frac;
                } else {
                    const double ang = std::acos(std::clamp(d, -1.0, 1.0));
                    const double s0 = std::sin((1.0 - frac) * ang) / std::sin(ang);
                    const double s1 = std::sin(frac * ang) / std::sin(ang);
                    for (size_t k = 0; k < 4; ++k) qOut[k] = s0 * q0[k] + s1 * q1[k];
                }
                animR[nodeIdx] = qOut;
            } else if (path == "translation" || path == "scale") {
                std::array<double, 3> vOut{};
                for (size_t k = 0; k < 3; ++k)
                    vOut[k] = samp.output.at(lo, k) * (1.0 - frac) + samp.output.at(hi, k) * frac;
                if (path == "translation") animT[nodeIdx] = vOut;
                else animS[nodeIdx] = vOut;
            }
        }

        std::vector<uint8_t> done(nodes.size(), 0);
        std::vector<Mat4> worldM(nodes.size(), mat4Identity());
        auto getWorld = [&](auto&& self, int idx) -> const Mat4& {
            if (done[size_t(idx)]) return worldM[size_t(idx)];
            const auto& n = nodes[size_t(idx)];
            Mat4 local = mat4Identity();
            if (n.contains("matrix") && n["matrix"].size() == 16) {
                for (int col = 0; col < 4; ++col)
                    for (int row = 0; row < 4; ++row)
                        local[size_t(row * 4 + col)] = n["matrix"][size_t(col * 4 + row)].get<double>();
            } else {
                const auto T = animT.count(idx) ? animT[idx] : n.value("translation", std::array<double, 3>{0, 0, 0});
                const auto R = animR.count(idx) ? animR[idx] : n.value("rotation", std::array<double, 4>{0, 0, 0, 1});
                const auto S = animS.count(idx) ? animS[idx] : n.value("scale", std::array<double, 3>{1, 1, 1});
                local = mat4FromTRS(T, R, S);
            }
            const int p = parentNode[size_t(idx)];
            worldM[size_t(idx)] = (p >= 0) ? mat4Mul(self(self, p), local) : local;
            done[size_t(idx)] = 1;
            return worldM[size_t(idx)];
        };

        std::vector<Mat4> skinM(jointCount);
        for (size_t j = 0; j < jointCount; ++j)
            skinM[j] = mat4Mul(getWorld(getWorld, jointNodes[j]), invBind[j]);
        return skinM;
    }
};

inline Vec3 skinVertex(const std::vector<Mat4>& skinM, const Vec3& p, const std::array<uint16_t, 4>& j4, const std::array<float, 4>& w4) {
    double ox = 0.0, oy = 0.0, oz = 0.0;
    for (size_t k = 0; k < 4; ++k) {
        const double w = w4[k];
        if (w <= 0.0) continue;
        const Mat4& M = skinM[j4[k]];
        ox += w * (M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3]);
        oy += w * (M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7]);
        oz += w * (M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11]);
    }
    return {ox, oy, oz};
}

} // namespace

nlohmann::json evaluateRigPoseAndStretch(const std::string& glbPath) {
    Editor ed(glbPath);
    const auto& g = ed.json;
    CachedRigEval rig(ed);

    struct SkinnedMeshPart {
        std::string name;
        std::vector<Vec3> restPos;
        std::vector<std::array<uint16_t, 4>> joints;
        std::vector<std::array<float, 4>> weights;
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        std::vector<double> restLengths;
    };

    std::vector<SkinnedMeshPart> parts;
    J meshSkinReport = J::object();
    bool rigDataValid = (rig.jointCount > 0);

    for (const auto& mesh : g.value("meshes", J::array())) {
        const std::string mName = mesh.value("name", std::string());
        size_t badEntries = 0, triCount = 0;
        double worstSumErr = 0.0;
        for (const auto& prim : mesh.value("primitives", J::array())) {
            const auto& a = prim.at("attributes");
            const auto pS = ed.read(a.at("POSITION"));
            const auto iS = ed.read(prim.at("indices"));
            triCount += iS.count / 3;
            if (!a.contains("JOINTS_0") || !a.contains("WEIGHTS_0")) continue;
            const auto jS = ed.read(a.at("JOINTS_0"));
            const auto wS = ed.read(a.at("WEIGHTS_0"));

            SkinnedMeshPart smp;
            smp.name = mName;
            smp.restPos.resize(pS.count);
            smp.joints.resize(pS.count);
            smp.weights.resize(pS.count);
            for (size_t v = 0; v < pS.count; ++v) {
                smp.restPos[v] = {pS.at(v, 0), pS.at(v, 1), pS.at(v, 2)};
                double wSum = 0.0;
                for (size_t k = 0; k < 4; ++k) {
                    const int jIdx = int(std::lround(jS.at(v, k)));
                    const double wv = wS.at(v, k);
                    if (!std::isfinite(wv) || wv < 0.0 || jIdx < 0 || size_t(jIdx) >= rig.jointCount) ++badEntries;
                    smp.joints[v][k] = uint16_t(std::clamp<int>(jIdx, 0, std::max(0, int(rig.jointCount) - 1)));
                    smp.weights[v][k] = float(std::max(0.0, wv));
                    wSum += wv;
                }
                worstSumErr = std::max(worstSumErr, std::abs(wSum - 1.0));
            }
            std::vector<std::pair<uint32_t, uint32_t>> rawEdges;
            rawEdges.reserve(iS.count);
            for (size_t f = 0; f + 2 < iS.count; f += 3) {
                const uint32_t v0 = uint32_t(iS.at(f, 0)), v1 = uint32_t(iS.at(f + 1, 0)), v2 = uint32_t(iS.at(f + 2, 0));
                rawEdges.push_back(std::minmax(v0, v1));
                rawEdges.push_back(std::minmax(v1, v2));
                rawEdges.push_back(std::minmax(v2, v0));
            }
            std::sort(rawEdges.begin(), rawEdges.end());
            rawEdges.erase(std::unique(rawEdges.begin(), rawEdges.end()), rawEdges.end());
            smp.edges = std::move(rawEdges);
            smp.restLengths.resize(smp.edges.size());
            for (size_t ei = 0; ei < smp.edges.size(); ++ei) {
                const Vec3& pa = smp.restPos[smp.edges[ei].first];
                const Vec3& pb = smp.restPos[smp.edges[ei].second];
                smp.restLengths[ei] = std::hypot(pa.x - pb.x, std::hypot(pa.y - pb.y, pa.z - pb.z));
            }
            parts.push_back(std::move(smp));
        }
        if (badEntries > 0 || worstSumErr > 1e-5) rigDataValid = false;
        meshSkinReport[mName] = {{"triangles", triCount},
                                 {"invalid_skin_entries", badEntries},
                                 {"max_weight_sum_error", worstSumErr}};
    }

    J clipsOut = J::object();
    J clipsKeys = J::object();
    J peakByClip = J::object();
    size_t totalKeyTimes = 0;

    for (const auto& anim : g.value("animations", J::array())) {
        const std::string cName = anim.value("name", std::string("clip"));
        std::vector<CachedSampler> samplers;
        std::set<double> keySet;
        for (const auto& s : anim.value("samplers", J::array())) {
            CachedSampler cs;
            const auto inS = ed.read(s.at("input"));
            cs.output = ed.read(s.at("output"));
            cs.step = (s.value("interpolation", std::string("LINEAR")) == "STEP");
            cs.times.reserve(inS.count);
            for (size_t i = 0; i < inS.count; ++i) {
                const double tv = double(float(inS.at(i, 0)));
                cs.times.push_back(tv);
                keySet.insert(tv);
            }
            samplers.push_back(std::move(cs));
        }
        const std::vector<double> times(keySet.begin(), keySet.end());
        totalKeyTimes += times.size();
        clipsKeys[cName] = times.size();

        struct Stat { double maxGrowthMm{0.0}; size_t mostBeyond65{0}; double peakTime{0.0}; };
        std::map<std::string, Stat> rows;
        std::vector<Vec3> posed;
        for (double t : times) {
            const auto skinM = rig.evalClipSkin(anim, samplers, t);
            for (const auto& p : parts) {
                posed.resize(p.restPos.size());
                for (size_t v = 0; v < p.restPos.size(); ++v)
                    posed[v] = skinVertex(skinM, p.restPos[v], p.joints[v], p.weights[v]);
                double peakM = 0.0;
                size_t over65 = 0;
                for (size_t ei = 0; ei < p.edges.size(); ++ei) {
                    const Vec3& a = posed[p.edges[ei].first];
                    const Vec3& b = posed[p.edges[ei].second];
                    const double gM = std::hypot(a.x - b.x, std::hypot(a.y - b.y, a.z - b.z)) - p.restLengths[ei];
                    if (gM > peakM) peakM = gM;
                    if (gM > 0.065) ++over65;
                }
                const double peakMm = std::round(peakM * 100000.0) / 100.0;
                auto& st = rows[p.name];
                if (peakMm > st.maxGrowthMm) {
                    st.maxGrowthMm = peakMm;
                    st.peakTime = std::round(t * 10000.0) / 10000.0;
                }
                st.mostBeyond65 = std::max(st.mostBeyond65, over65);
            }
        }
        J partsJson = J::object();
        double clipWorstMm = 0.0;
        for (const auto& [pn, st] : rows) {
            clipWorstMm = std::max(clipWorstMm, st.maxGrowthMm);
            partsJson[pn] = {{"max_edge_growth_mm", st.maxGrowthMm},
                             {"most_edges_beyond_65mm", st.mostBeyond65},
                             {"peak_time_s", st.peakTime}};
        }
        clipsOut[cName] = {{"key_times", times.size()}, {"parts", std::move(partsJson)}};
        peakByClip[cName] = clipWorstMm;
    }

    return {{"schema", "forge.pose-stretch-audit/1"},
            {"ok", rigDataValid && totalKeyTimes > 0},
            {"rig_data_valid", rigDataValid},
            {"joint_count", rig.jointCount},
            {"total_key_times", totalKeyTimes},
            {"clips_keys", clipsKeys},
            {"peak_stretch_mm_by_clip", peakByClip},
            {"meshes", meshSkinReport},
            {"clips", clipsOut}};
}

nlohmann::json optimizePosedClothBindings(const std::string& inputGlb, const std::string& outputGlb,
                                          const nlohmann::json& spec) {
    Editor ed(inputGlb);
    auto& g = ed.json;
    CachedRigEval rig(ed);
    if (rig.jointCount == 0 || !g.contains("animations") || g["animations"].empty()) {
        ed.write(outputGlb);
        return {{"schema", "forge.posed-cloth-binding/1"}, {"ok", true}, {"skipped", "no_rig_or_animations"}};
    }

    // Locate `body` mesh and all `forge_cloth` / skirt / tabard / cowl meshes.
    const std::string bodyName = spec.is_object() ? spec.value("support", std::string("body")) : std::string("body");
    int bodyMeshIdx = -1;
    std::vector<int> clothMeshIds;
    std::set<int> flaggedCloth;
    for (const auto& n : g.value("nodes", J::array()))
        if (n.value("mesh", -1) >= 0 && n.contains("extras") && n["extras"].is_object() && n["extras"].value("forge_cloth", false))
            flaggedCloth.insert(n.at("mesh").get<int>());

    for (size_t mi = 0; mi < g.value("meshes", J::array()).size(); ++mi) {
        const std::string nm = g["meshes"][mi].value("name", std::string());
        if (nm == bodyName) bodyMeshIdx = int(mi);
        else if (flaggedCloth.count(int(mi)) || nm.find("skirt") != std::string::npos || nm.find("Skirt") != std::string::npos ||
                 nm.find("tabard") != std::string::npos || nm.find("Tabard") != std::string::npos ||
                 nm.find("Cowl") != std::string::npos || nm.find("cowl") != std::string::npos) {
            const auto& pr = g["meshes"][mi].at("primitives");
            if (pr.size() == 1 && pr[0]["attributes"].contains("JOINTS_0") && pr[0]["attributes"].contains("WEIGHTS_0"))
                clothMeshIds.push_back(int(mi));
        }
    }
    if (bodyMeshIdx < 0 || clothMeshIds.empty()) {
        ed.write(outputGlb);
        return {{"schema", "forge.posed-cloth-binding/1"}, {"ok", true}, {"skipped", "no_cloth_panels"}};
    }

    // Compute rest bounding band of all cloth panels so we only skin & index nearby `body` support triangles
    // (skipping 100k+ subdivided forearm/shin wrap triangles far from the cloth panels!).
    double clothYLo = 1e9, clothYHi = -1e9, clothMaxAbsX = 0.20;
    for (int mi : clothMeshIds) {
        const auto cpS = ed.read(g["meshes"][size_t(mi)]["primitives"][0]["attributes"]["POSITION"]);
        for (size_t v = 0; v < cpS.count; ++v) {
            clothYLo = std::min(clothYLo, cpS.at(v, 1));
            clothYHi = std::max(clothYHi, cpS.at(v, 1));
            clothMaxAbsX = std::max(clothMaxAbsX, std::abs(cpS.at(v, 0)));
        }
    }

    // Load `body` rest vertices, triangles, and skin weights (remapping only support-band vertices & triangles).
    const auto& bodyPrim = g["meshes"][size_t(bodyMeshIdx)]["primitives"][0];
    const auto bPosS = ed.read(bodyPrim["attributes"]["POSITION"]);
    const auto bIndS = ed.read(bodyPrim["indices"]);
    const auto bJntS = ed.read(bodyPrim["attributes"]["JOINTS_0"]);
    const auto bWgtS = ed.read(bodyPrim["attributes"]["WEIGHTS_0"]);
    std::vector<int32_t> oldToNew(bPosS.count, -1);
    std::vector<Vec3> bodyRest;
    std::vector<std::array<uint16_t, 4>> bodyJ;
    std::vector<std::array<float, 4>> bodyW;
    auto ensureBodyVert = [&](uint32_t ov) -> uint32_t {
        if (oldToNew[ov] >= 0) return uint32_t(oldToNew[ov]);
        const uint32_t nv = uint32_t(bodyRest.size());
        oldToNew[ov] = int32_t(nv);
        bodyRest.push_back({bPosS.at(ov, 0), bPosS.at(ov, 1), bPosS.at(ov, 2)});
        std::array<uint16_t, 4> jv{};
        std::array<float, 4> wv{};
        for (size_t k = 0; k < 4; ++k) {
            jv[k] = uint16_t(std::clamp<int>(int(std::lround(bJntS.at(ov, k))), 0, int(rig.jointCount) - 1));
            wv[k] = float(std::max(0.0, bWgtS.at(ov, k)));
        }
        bodyJ.push_back(jv);
        bodyW.push_back(wv);
        return nv;
    };
    std::vector<std::array<uint32_t, 3>> bodyTris;
    bodyTris.reserve(bIndS.count / 6);
    for (size_t f = 0; f + 2 < bIndS.count; f += 3) {
        const uint32_t i0 = uint32_t(bIndS.at(f, 0)), i1 = uint32_t(bIndS.at(f + 1, 0)), i2 = uint32_t(bIndS.at(f + 2, 0));
        const double minY = std::min({bPosS.at(i0, 1), bPosS.at(i1, 1), bPosS.at(i2, 1)});
        const double maxY = std::max({bPosS.at(i0, 1), bPosS.at(i1, 1), bPosS.at(i2, 1)});
        const double minAbsX = std::min({std::abs(bPosS.at(i0, 0)), std::abs(bPosS.at(i1, 0)), std::abs(bPosS.at(i2, 0))});
        if (maxY < clothYLo - 0.28 || minY > clothYHi + 0.28 || minAbsX > clothMaxAbsX + 0.18) continue;
        bodyTris.push_back({ensureBodyVert(i0), ensureBodyVert(i1), ensureBodyVert(i2)});
    }
    if (bodyTris.empty()) {
        for (size_t f = 0; f + 2 < bIndS.count; f += 3)
            bodyTris.push_back({ensureBodyVert(uint32_t(bIndS.at(f, 0))),
                                ensureBodyVert(uint32_t(bIndS.at(f + 1, 0))),
                                ensureBodyVert(uint32_t(bIndS.at(f + 2, 0)))});
    }

    // A very dense body (subdivision-level models, 700k+ triangles) makes every penetration ray test tens of thousands
    // of triangles; millimetre checks need far fewer. Reduce the support triangles (original points are kept, so their
    // skin weights carry over).
    size_t supportTrianglesFull = bodyTris.size();
    if (bodyTris.size() > 120000) {
        std::vector<uint32_t> idx;
        idx.reserve(bodyTris.size() * 3);
        for (const auto& t : bodyTris) idx.insert(idx.end(), {t[0], t[1], t[2]});
        std::vector<float> pos(bodyRest.size() * 3);
        for (size_t i = 0; i < bodyRest.size(); ++i) pos[i * 3] = float(bodyRest[i].x), pos[i * 3 + 1] = float(bodyRest[i].y), pos[i * 3 + 2] = float(bodyRest[i].z);
        std::vector<uint32_t> out(idx.size());
        const size_t n = meshopt_simplify(out.data(), idx.data(), idx.size(), pos.data(), bodyRest.size(), 12, 100000 * 3, 0.01f);
        if (n >= 3 && n < idx.size()) {
            bodyTris.clear();
            for (size_t i = 0; i + 2 < n; i += 3) bodyTris.push_back({out[i], out[i + 1], out[i + 2]});
        }
    }

    // Precompute all distinct clip/key skinning matrices (`363` keys on standard 3-clip rig).
    struct ClipMatrices {
        std::string name;
        std::vector<double> times;
        std::vector<std::vector<Mat4>> skinMats;
    };
    std::vector<ClipMatrices> allClips;
    size_t totalPoses = 0;
    for (const auto& anim : g["animations"]) {
        ClipMatrices cm;
        cm.name = anim.value("name", std::string("clip"));
        std::vector<CachedSampler> samplers;
        std::set<double> keySet;
        for (const auto& s : anim.value("samplers", J::array())) {
            CachedSampler cs;
            const auto inS = ed.read(s.at("input"));
            cs.output = ed.read(s.at("output"));
            cs.step = (s.value("interpolation", std::string("LINEAR")) == "STEP");
            for (size_t i = 0; i < inS.count; ++i) {
                const double tv = double(float(inS.at(i, 0)));
                cs.times.push_back(tv);
                keySet.insert(tv);
            }
            samplers.push_back(std::move(cs));
        }
        cm.times.assign(keySet.begin(), keySet.end());
        cm.skinMats.reserve(cm.times.size());
        for (double t : cm.times) cm.skinMats.push_back(rig.evalClipSkin(anim, samplers, t));
        totalPoses += cm.times.size();
        allClips.push_back(std::move(cm));
    }

    // Precompute posed `body` vertex positions + 32-bucket Y spatial index across representative clip poses (`<= 24` per clip),
    // while keeping ALL `allClips` (`363` keys) for the exact per-edge stretch guard!
    struct BodyPoseAccel {
        std::vector<Vec3> pos;
        double yLo{1e9}, yHi{-1e9}, invSpan{1.0};
        std::array<std::vector<uint32_t>, 32> yBuckets;
        std::vector<std::array<Vec3, 2>> triBbox;
    };
    std::vector<BodyPoseAccel> posedBody;
    // Bodies are posed at a sample of each clip's keys (at most about 24 per clip); a key uses the sampled body at or
    // before it. Keep where each clip's bodies start and the sampling step, so no counter can run past the list.
    std::vector<size_t> clipPoseStart, clipPoseStep, clipPoseCount;
    auto poseIndexOf = [&](size_t ci, size_t ti) {
        return clipPoseStart[ci] + std::min(ti / clipPoseStep[ci], clipPoseCount[ci] - 1);
    };
    for (const auto& cm : allClips) {
        const size_t nK = cm.skinMats.size();
        const size_t stepK = std::max<size_t>(1, (nK + 23) / 24);
        clipPoseStart.push_back(posedBody.size());
        clipPoseStep.push_back(stepK);
        clipPoseCount.push_back(std::max<size_t>(1, (nK + stepK - 1) / stepK));
        for (size_t ki = 0; ki < nK; ki += stepK) {
            const auto& sm = cm.skinMats[ki];
            BodyPoseAccel bp;
            bp.pos.resize(bodyRest.size());
            for (size_t v = 0; v < bodyRest.size(); ++v) {
                bp.pos[v] = skinVertex(sm, bodyRest[v], bodyJ[v], bodyW[v]);
                bp.yLo = std::min(bp.yLo, bp.pos[v].y);
                bp.yHi = std::max(bp.yHi, bp.pos[v].y);
            }
            bp.invSpan = 32.0 / std::max(0.1, bp.yHi - bp.yLo + 1e-4);
            bp.triBbox.resize(bodyTris.size());
            for (size_t ti = 0; ti < bodyTris.size(); ++ti) {
                const Vec3& a = bp.pos[bodyTris[ti][0]];
                const Vec3& b = bp.pos[bodyTris[ti][1]];
                const Vec3& c = bp.pos[bodyTris[ti][2]];
                bp.triBbox[ti][0] = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
                bp.triBbox[ti][1] = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
                const int b0 = std::clamp(int((bp.triBbox[ti][0].y - bp.yLo) * bp.invSpan), 0, 31);
                const int b1 = std::clamp(int((bp.triBbox[ti][1].y - bp.yLo) * bp.invSpan), 0, 31);
                for (int bk = b0; bk <= b1; ++bk) bp.yBuckets[size_t(bk)].push_back(uint32_t(ti));
            }
            posedBody.push_back(std::move(bp));
        }
    }

    // 5 nearly-horizontal azimuth rays (`|dir.y| <= 0.032`, max ray distance `0.90 m` -> `|dy| <= 0.03 m`)
    // so every ray query stays inside 2 Y-buckets with zero heap allocations!
    const std::array<Vec3, 5> kParityDirs = {{{0.119604, 0.028859, 0.992401},
                                              {0.979828, -0.024112, 0.198386},
                                              {-0.601142, 0.031215, 0.798532},
                                              {0.268112, -0.029418, -0.962936},
                                              {-0.881214, 0.021904, -0.472211}}};
    // Each thread passes its own visited-stamp scratch, so the per-point loops below run in parallel.
    struct Scratch {
        std::vector<uint32_t> visStamp;
        uint32_t curStamp{0};
    };
    auto evalPenetrationMmS = [&](const BodyPoseAccel& bp, Vec3 pt, Scratch& scr) -> double {
        std::vector<uint32_t>& visStamp = scr.visStamp;
        uint32_t& curStamp = scr.curStamp;
        if (visStamp.size() != bodyTris.size()) visStamp.assign(bodyTris.size(), 0), curStamp = 0;
        if (pt.y < bp.yLo - 0.02 || pt.y > bp.yHi + 0.02) return 0.0;
        auto rayInside = [&](Vec3 dir) -> bool {
            int hits = 0;
            if (++curStamp == 0) {
                std::fill(visStamp.begin(), visStamp.end(), 0);
                curStamp = 1;
            }
            auto testTri = [&](uint32_t ti) {
                const auto& bb = bp.triBbox[ti];
                double tmin = 1e-5, tmax = 0.90;
                for (int ax = 0; ax < 3; ++ax) {
                    const double o = ax == 0 ? pt.x : (ax == 1 ? pt.y : pt.z);
                    const double d = ax == 0 ? dir.x : (ax == 1 ? dir.y : dir.z);
                    const double mn = ax == 0 ? bb[0].x : (ax == 1 ? bb[0].y : bb[0].z);
                    const double mx = ax == 0 ? bb[1].x : (ax == 1 ? bb[1].y : bb[1].z);
                    if (std::abs(d) < 1e-9) {
                        if (o < mn || o > mx) return;
                    } else {
                        double t1 = (mn - o) / d, t2 = (mx - o) / d;
                        if (t1 > t2) std::swap(t1, t2);
                        tmin = std::max(tmin, t1);
                        tmax = std::min(tmax, t2);
                        if (tmin > tmax) return;
                    }
                }
                const Vec3& a = bp.pos[bodyTris[ti][0]];
                const Vec3& b = bp.pos[bodyTris[ti][1]];
                const Vec3& c = bp.pos[bodyTris[ti][2]];
                const Vec3 e1{b.x - a.x, b.y - a.y, b.z - a.z}, e2{c.x - a.x, c.y - a.y, c.z - a.z};
                const Vec3 h{dir.y * e2.z - dir.z * e2.y, dir.z * e2.x - dir.x * e2.z, dir.x * e2.y - dir.y * e2.x};
                const double det = e1.x * h.x + e1.y * h.y + e1.z * h.z;
                if (std::abs(det) < 1e-11) return;
                const double invDet = 1.0 / det;
                const Vec3 s{pt.x - a.x, pt.y - a.y, pt.z - a.z};
                const double u = invDet * (s.x * h.x + s.y * h.y + s.z * h.z);
                if (u < 0.0 || u > 1.0) return;
                const Vec3 q{s.y * e1.z - s.z * e1.y, s.z * e1.x - s.x * e1.z, s.x * e1.y - s.y * e1.x};
                const double v = invDet * (dir.x * q.x + dir.y * q.y + dir.z * q.z);
                if (v < 0.0 || u + v > 1.0) return;
                const double tRay = invDet * (e2.x * q.x + e2.y * q.y + e2.z * q.z);
                if (tRay > 1e-5 && tRay < 0.90) ++hits;
            };
            const int b0 = std::clamp(int((pt.y - 0.04 - bp.yLo) * bp.invSpan), 0, 31);
            const int b1 = std::clamp(int((pt.y + 0.04 - bp.yLo) * bp.invSpan), 0, 31);
            for (int bk = b0; bk <= b1; ++bk)
                for (uint32_t ti : bp.yBuckets[size_t(bk)])
                    if (visStamp[ti] != curStamp) { visStamp[ti] = curStamp; testTri(ti); }
            return (hits % 2) == 1;
        };

        if (!rayInside(kParityDirs[0])) return 0.0;
        int votes = 1;
        for (size_t di = 1; di < kParityDirs.size(); ++di)
            if (rayInside(kParityDirs[di])) ++votes;
        if (votes < 3) return 0.0;

        double best2 = 1e9;
        const int b0 = std::clamp(int((pt.y - 0.07 - bp.yLo) * bp.invSpan), 0, 31);
        const int b1 = std::clamp(int((pt.y + 0.07 - bp.yLo) * bp.invSpan), 0, 31);
        for (int bk = b0; bk <= b1; ++bk) {
            for (uint32_t ti : bp.yBuckets[size_t(bk)]) {
                const auto& bb = bp.triBbox[ti];
                const double dx = std::max({0.0, bb[0].x - pt.x, pt.x - bb[1].x});
                const double dy = std::max({0.0, bb[0].y - pt.y, pt.y - bb[1].y});
                const double dz = std::max({0.0, bb[0].z - pt.z, pt.z - bb[1].z});
                if (dx * dx + dy * dy + dz * dz >= best2) continue;
                const Vec3& a = bp.pos[bodyTris[ti][0]];
                const Vec3& b = bp.pos[bodyTris[ti][1]];
                const Vec3& c = bp.pos[bodyTris[ti][2]];
                const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z}, ap{pt.x - a.x, pt.y - a.y, pt.z - a.z};
                const double d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
                const double d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
                Vec3 cl = a;
                if (!(d1 <= 0.0 && d2 <= 0.0)) {
                    const Vec3 bpv{pt.x - b.x, pt.y - b.y, pt.z - b.z};
                    const double d3 = ab.x * bpv.x + ab.y * bpv.y + ab.z * bpv.z;
                    const double d4 = ac.x * bpv.x + ac.y * bpv.y + ac.z * bpv.z;
                    if (d3 >= 0.0 && d4 <= d3) cl = b;
                    else {
                        const double vc = d1 * d4 - d3 * d2;
                        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                            const double v = d1 / (d1 - d3);
                            cl = {a.x + v * ab.x, a.y + v * ab.y, a.z + v * ab.z};
                        } else {
                            const Vec3 cp{pt.x - c.x, pt.y - c.y, pt.z - c.z};
                            const double d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
                            const double d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
                            if (d6 >= 0.0 && d5 <= d6) cl = c;
                            else {
                                const double vb = d5 * d2 - d1 * d6;
                                if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                                    const double w = d2 / (d2 - d6);
                                    cl = {a.x + w * ac.x, a.y + w * ac.y, a.z + w * ac.z};
                                } else {
                                    const double va = d3 * d6 - d5 * d4;
                                    const double den = std::max(1e-15, va + vb + vc);
                                    const double v = vb / den, w = vc / den;
                                    cl = {a.x + ab.x * v + ac.x * w, a.y + ab.y * v + ac.y * w, a.z + ab.z * v + ac.z * w};
                                }
                            }
                        }
                    }
                }
                const double d2v = (pt.x - cl.x) * (pt.x - cl.x) + (pt.y - cl.y) * (pt.y - cl.y) + (pt.z - cl.z) * (pt.z - cl.z);
                best2 = std::min(best2, d2v);
            }
        }
        return std::sqrt(best2) * 1000.0;
    };

    auto nearestRestBodyBary = [&](Vec3 pt, uint32_t& outTri, std::array<double, 3>& outBary) {
        double best2 = 1e30;
        outTri = 0;
        outBary = {1.0, 0.0, 0.0};
        for (size_t ti = 0; ti < bodyTris.size(); ++ti) {
            const Vec3& a = bodyRest[bodyTris[ti][0]];
            const Vec3& b = bodyRest[bodyTris[ti][1]];
            const Vec3& c = bodyRest[bodyTris[ti][2]];
            const double dx = std::max({0.0, std::min({a.x, b.x, c.x}) - pt.x, pt.x - std::max({a.x, b.x, c.x})});
            const double dy = std::max({0.0, std::min({a.y, b.y, c.y}) - pt.y, pt.y - std::max({a.y, b.y, c.y})});
            const double dz = std::max({0.0, std::min({a.z, b.z, c.z}) - pt.z, pt.z - std::max({a.z, b.z, c.z})});
            if (dx * dx + dy * dy + dz * dz >= best2) continue;
            const Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z}, ap{pt.x - a.x, pt.y - a.y, pt.z - a.z};
            const double d1 = ab.x * ap.x + ab.y * ap.y + ab.z * ap.z;
            const double d2 = ac.x * ap.x + ac.y * ap.y + ac.z * ap.z;
            std::array<double, 3> bary{1, 0, 0};
            if (!(d1 <= 0.0 && d2 <= 0.0)) {
                const Vec3 bpv{pt.x - b.x, pt.y - b.y, pt.z - b.z};
                const double d3 = ab.x * bpv.x + ab.y * bpv.y + ab.z * bpv.z;
                const double d4 = ac.x * bpv.x + ac.y * bpv.y + ac.z * bpv.z;
                if (d3 >= 0.0 && d4 <= d3) bary = {0, 1, 0};
                else {
                    const double vc = d1 * d4 - d3 * d2;
                    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                        const double v = d1 / (d1 - d3);
                        bary = {1.0 - v, v, 0.0};
                    } else {
                        const Vec3 cp{pt.x - c.x, pt.y - c.y, pt.z - c.z};
                        const double d5 = ab.x * cp.x + ab.y * cp.y + ab.z * cp.z;
                        const double d6 = ac.x * cp.x + ac.y * cp.y + ac.z * cp.z;
                        if (d6 >= 0.0 && d5 <= d6) bary = {0, 0, 1};
                        else {
                            const double vb = d5 * d2 - d1 * d6;
                            if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                                const double w = d2 / (d2 - d6);
                                bary = {1.0 - w, 0.0, w};
                            } else {
                                const double va = d3 * d6 - d5 * d4;
                                const double den = std::max(1e-15, va + vb + vc);
                                bary = {va / den, vb / den, vc / den};
                            }
                        }
                    }
                }
            }
            const Vec3 cl{a.x * bary[0] + b.x * bary[1] + c.x * bary[2],
                          a.y * bary[0] + b.y * bary[1] + c.y * bary[2],
                          a.z * bary[0] + b.z * bary[1] + c.z * bary[2]};
            const double d2v = (pt.x - cl.x) * (pt.x - cl.x) + (pt.y - cl.y) * (pt.y - cl.y) + (pt.z - cl.z) * (pt.z - cl.z);
            if (d2v < best2) {
                best2 = d2v;
                outTri = uint32_t(ti);
                outBary = bary;
            }
        }
    };

    J panelsOut = J::object();
    J trialsLog = J::array();
    size_t modifiedPanels = 0;

    for (int mId : clothMeshIds) {
        auto& mesh = g["meshes"][size_t(mId)];
        const std::string mName = mesh.value("name", std::string());
        auto& prim = mesh["primitives"][0];
        auto& attrs = prim["attributes"];
        const auto pS = ed.read(attrs.at("POSITION"));
        const auto iS = ed.read(prim.at("indices"));
        auto jS = ed.read(attrs.at("JOINTS_0"));
        auto wS = ed.read(attrs.at("WEIGHTS_0"));

        std::vector<Vec3> restP(pS.count);
        std::vector<std::array<uint16_t, 4>> origJ(pS.count);
        std::vector<std::array<float, 4>> origW(pS.count);
        // Deduplicate welded rest positions (`1e-6 m`) so UV-seam twins receive identical weight decisions!
        std::map<std::array<long long, 3>, size_t> keyToRep;
        std::vector<size_t> vertToRep(pS.count);
        std::vector<size_t> repVerts;
        for (size_t v = 0; v < pS.count; ++v) {
            restP[v] = {pS.at(v, 0), pS.at(v, 1), pS.at(v, 2)};
            for (size_t k = 0; k < 4; ++k) {
                origJ[v][k] = uint16_t(std::clamp<int>(int(std::lround(jS.at(v, k))), 0, int(rig.jointCount) - 1));
                origW[v][k] = float(std::max(0.0, wS.at(v, k)));
            }
            const std::array<long long, 3> key{std::llround(restP[v].x * 1e6), std::llround(restP[v].y * 1e6), std::llround(restP[v].z * 1e6)};
            auto [it, added] = keyToRep.emplace(key, repVerts.size());
            if (added) repVerts.push_back(v);
            vertToRep[v] = it->second;
        }
        const size_t nRep = repVerts.size();

        std::vector<std::pair<uint32_t, uint32_t>> edges;
        for (size_t f = 0; f + 2 < iS.count; f += 3) {
            const uint32_t a = uint32_t(iS.at(f, 0)), b = uint32_t(iS.at(f + 1, 0)), c = uint32_t(iS.at(f + 2, 0));
            edges.push_back(std::minmax(a, b));
            edges.push_back(std::minmax(b, c));
            edges.push_back(std::minmax(c, a));
        }
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        std::vector<double> restEdgeLen(edges.size());
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const Vec3& a = restP[edges[ei].first];
            const Vec3& b = restP[edges[ei].second];
            restEdgeLen[ei] = std::hypot(a.x - b.x, std::hypot(a.y - b.y, a.z - b.z));
        }

        // Sweep baseline across all `totalPoses` (`363` keys)!
        std::vector<double> origVertMaxMm(nRep, 0.0);
        std::vector<size_t> origVertOver3(nRep, 0);
        size_t baseOver3Total = 0;
        double baseMaxMm = 0.0;
        std::vector<double> allDepthsBefore;
        allDepthsBefore.reserve(nRep * totalPoses);

        std::vector<double> clipBasePeakM(allClips.size(), 0.0);
        size_t poseCursor = 0;
        for (size_t ci = 0; ci < allClips.size(); ++ci) {
            const auto& cm = allClips[ci];
            std::vector<Vec3> posedV(pS.count);
            for (size_t ti = 0; ti < cm.skinMats.size(); ++ti, ++poseCursor) {
                const auto& sm = cm.skinMats[ti];
                for (size_t v = 0; v < pS.count; ++v)
                    posedV[v] = skinVertex(sm, restP[v], origJ[v], origW[v]);
                for (size_t ei = 0; ei < edges.size(); ++ei) {
                    const Vec3& a = posedV[edges[ei].first];
                    const Vec3& b = posedV[edges[ei].second];
                    const double gM = std::hypot(a.x - b.x, std::hypot(a.y - b.y, a.z - b.z)) - restEdgeLen[ei];
                    clipBasePeakM[ci] = std::max(clipBasePeakM[ci], gM);
                }
                const auto& bp = posedBody[poseIndexOf(ci, ti)];
                std::vector<double> depth(nRep);
                parallelForRange(nRep, [&](size_t lo, size_t hi) {
                    Scratch scr;
                    for (size_t ri = lo; ri < hi; ++ri) depth[ri] = evalPenetrationMmS(bp, posedV[repVerts[ri]], scr);
                });
                for (size_t ri = 0; ri < nRep; ++ri) {
                    const double dMm = depth[ri];
                    allDepthsBefore.push_back(dMm);
                    origVertMaxMm[ri] = std::max(origVertMaxMm[ri], dMm);
                    if (dMm > 3.0) { ++origVertOver3[ri]; ++baseOver3Total; }
                    baseMaxMm = std::max(baseMaxMm, dMm);
                }
            }
        }

        // If zero confirmed penetrations > 2 mm, keep baseline untouched!
        std::vector<Vec3> contactSites;
        while (contactSites.size() < 2) {
            size_t bestRi = nRep;
            double bestD = 2.0;
            for (size_t ri = 0; ri < nRep; ++ri) {
                if (origVertMaxMm[ri] <= bestD) continue;
                const Vec3 candP = restP[repVerts[ri]];
                bool nearExisting = false;
                for (const Vec3& ex : contactSites)
                    if (std::hypot(candP.x - ex.x, std::hypot(candP.y - ex.y, candP.z - ex.z)) < 0.085) nearExisting = true;
                if (!nearExisting) { bestD = origVertMaxMm[ri]; bestRi = ri; }
            }
            if (bestRi == nRep) break;
            contactSites.push_back(restP[repVerts[bestRi]]);
        }

        size_t finalOver3 = baseOver3Total;
        double finalMaxMm = baseMaxMm;
        double finalP99Mm = percentileOf(allDepthsBefore, 0.99);
        size_t changedVerticesCount = 0;
        std::string selectedReason = "baseline_clean";

        if (!contactSites.empty() && baseOver3Total > 0) {
            // Precompute nearest body barycentric support weights for each unique cloth vertex.
            std::vector<uint32_t> supTri(nRep);
            std::vector<std::array<double, 3>> supBary(nRep);
            for (size_t ri = 0; ri < nRep; ++ri)
                nearestRestBodyBary(restP[repVerts[ri]], supTri[ri], supBary[ri]);

            const bool isOuterFlap = (mName.find("outer") != std::string::npos || mName.find("Outer") != std::string::npos);
            struct TrialCfg { double strength; bool uniformPanel; const char* label; };
            std::vector<TrialCfg> trials = {{0.72, false, "local_taper_0.72"}, {0.88, false, "local_taper_0.88"}};
            if (isOuterFlap) trials.push_back({0.88, true, "uniform_panel_0.88"});

            std::vector<std::array<uint16_t, 4>> bestJ = origJ;
            std::vector<std::array<float, 4>> bestW = origW;
            size_t bestOver3 = baseOver3Total;
            double bestMaxMm = baseMaxMm;
            bool foundImprovement = false;

            for (const auto& tr : trials) {
                std::vector<std::array<uint16_t, 4>> candJ = origJ;
                std::vector<std::array<float, 4>> candW = origW;
                std::vector<uint8_t> repModified(nRep, 0);

                for (size_t ri = 0; ri < nRep; ++ri) {
                    const Vec3 pt = restP[repVerts[ri]];
                    double blend = 0.0;
                    if (tr.uniformPanel) {
                        blend = tr.strength;
                    } else {
                        double minR = 1e9;
                        for (const Vec3& s : contactSites)
                            minR = std::min(minR, std::hypot(pt.x - s.x, std::hypot(pt.y - s.y, pt.z - s.z)));
                        const double u = std::clamp(1.0 - minR / 0.135, 0.0, 1.0);
                        blend = tr.strength * (u * u * (3.0 - 2.0 * u));
                    }
                    if (blend < 0.01) continue;

                    std::map<uint16_t, double> combined;
                    const size_t v0 = repVerts[ri];
                    for (size_t k = 0; k < 4; ++k)
                        if (origW[v0][k] > 0.0f) combined[origJ[v0][k]] += (1.0 - blend) * double(origW[v0][k]);
                    const auto& bt = bodyTris[supTri[ri]];
                    for (size_t c = 0; c < 3; ++c) {
                        const double bw = std::max(0.0, supBary[ri][c]);
                        for (size_t k = 0; k < 4; ++k)
                            if (bodyW[bt[c]][k] > 0.0f) combined[bodyJ[bt[c]][k]] += blend * bw * double(bodyW[bt[c]][k]);
                    }
                    std::vector<std::pair<uint16_t, double>> terms(combined.begin(), combined.end());
                    std::stable_sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                    double norm = 0.0;
                    for (size_t k = 0; k < std::min<size_t>(4, terms.size()); ++k) norm += terms[k].second;
                    if (norm <= 1e-8) continue;
                    std::array<uint16_t, 4> nj{0, 0, 0, 0};
                    std::array<float, 4> nw{0, 0, 0, 0};
                    for (size_t k = 0; k < std::min<size_t>(4, terms.size()); ++k) {
                        nj[k] = terms[k].first;
                        nw[k] = float(terms[k].second / norm);
                    }
                    // Normalize exact float32 sum to 1.0f (`max_weight_sum_error <= 1e-7`)!
                    const float fSum = nw[0] + nw[1] + nw[2] + nw[3];
                    if (fSum > 0.0f) for (float& wv : nw) wv /= fSum;
                    for (size_t v = 0; v < pS.count; ++v)
                        if (vertToRep[v] == ri) { candJ[v] = nj; candW[v] = nw; }
                    repModified[ri] = 1;
                }

                // Evaluate candidate penetration AND 4-combination per-edge elongation across all `totalPoses`!
                std::vector<double> newVertMaxMm(nRep, 0.0);
                std::vector<size_t> newVertOver3(nRep, 0);
                // `forbid01[e]` = (orig[a], new[b]) exceeds budget; `forbid10[e]` = (new[a], orig[b]); `forbid11[e]` = (new[a], new[b]).
                std::vector<uint8_t> forbid01(edges.size(), 0), forbid10(edges.size(), 0), forbid11(edges.size(), 0);

                size_t pIdx = 0;
                for (size_t ci = 0; ci < allClips.size(); ++ci) {
                    const auto& cm = allClips[ci];
                    // Allow up to max(baseline_peak + 0.02 mm, 64.5 mm) only when baseline is already below 65 mm,
                    // NEVER allowing a panel's worst edge extension to exceed its baseline peak (`guard_cloth.py` invariant)!
                    const double allowedM = clipBasePeakM[ci] + 2e-5;
                    std::vector<Vec3> posOrig(pS.count), posCand(pS.count);
                    for (size_t ti = 0; ti < cm.skinMats.size(); ++ti, ++pIdx) {
                        const auto& sm = cm.skinMats[ti];
                        for (size_t v = 0; v < pS.count; ++v) {
                            posOrig[v] = skinVertex(sm, restP[v], origJ[v], origW[v]);
                            posCand[v] = repModified[vertToRep[v]] ? skinVertex(sm, restP[v], candJ[v], candW[v]) : posOrig[v];
                        }
                        for (size_t ei = 0; ei < edges.size(); ++ei) {
                            const uint32_t a = edges[ei].first, b = edges[ei].second;
                            if (!repModified[vertToRep[a]] && !repModified[vertToRep[b]]) continue;
                            const double rL = restEdgeLen[ei];
                            auto gLen = [&](const Vec3& p, const Vec3& q) {
                                return std::hypot(p.x - q.x, std::hypot(p.y - q.y, p.z - q.z)) - rL;
                            };
                            if (gLen(posOrig[a], posCand[b]) > allowedM) forbid01[ei] = 1;
                            if (gLen(posCand[a], posOrig[b]) > allowedM) forbid10[ei] = 1;
                            if (gLen(posCand[a], posCand[b]) > allowedM) forbid11[ei] = 1;
                        }
                        const auto& bp = posedBody[poseIndexOf(ci, ti)];
                        parallelForRange(nRep, [&](size_t lo, size_t hi) {
                            Scratch scr;
                            for (size_t ri = lo; ri < hi; ++ri) {
                                if (!repModified[ri]) {
                                    newVertMaxMm[ri] = origVertMaxMm[ri];
                                    newVertOver3[ri] = origVertOver3[ri];
                                    continue;
                                }
                                const double dMm = evalPenetrationMmS(bp, posCand[repVerts[ri]], scr);
                                newVertMaxMm[ri] = std::max(newVertMaxMm[ri], dMm);
                                if (dMm > 3.0) ++newVertOver3[ri];
                            }
                        });
                    }
                }

                // Solve binary `keep[ri] in {0, 1}` satisfying ALL 4-endpoint edge-stretch constraints!
                std::vector<uint8_t> keep = repModified;
                for (size_t ri = 0; ri < nRep; ++ri) {
                    if (keep[ri] && newVertMaxMm[ri] > baseMaxMm + 2.0) keep[ri] = 0;
                }
                bool changedKeep = true;
                while (changedKeep) {
                    changedKeep = false;
                    for (size_t ei = 0; ei < edges.size(); ++ei) {
                        const size_t ra = vertToRep[edges[ei].first], rb = vertToRep[edges[ei].second];
                        if (keep[ra] && keep[rb] && forbid11[ei]) {
                            // Drop whichever endpoint gains less collision reduction!
                            const double benA = 150.0 * (double(origVertOver3[ra]) - double(newVertOver3[ra])) + (origVertMaxMm[ra] - newVertMaxMm[ra]);
                            const double benB = 150.0 * (double(origVertOver3[rb]) - double(newVertOver3[rb])) + (origVertMaxMm[rb] - newVertMaxMm[rb]);
                            if (benA < benB) keep[ra] = 0;
                            else keep[rb] = 0;
                            changedKeep = true;
                        }
                        if (!keep[ra] && keep[rb] && forbid01[ei]) { keep[rb] = 0; changedKeep = true; }
                        if (keep[ra] && !keep[rb] && forbid10[ei]) { keep[ra] = 0; changedKeep = true; }
                    }
                }

                size_t trialOver3 = 0, keptCount = 0;
                double trialMaxMm = 0.0;
                for (size_t ri = 0; ri < nRep; ++ri) {
                    if (keep[ri]) {
                        ++keptCount;
                        trialOver3 += newVertOver3[ri];
                        trialMaxMm = std::max(trialMaxMm, newVertMaxMm[ri]);
                    } else {
                        trialOver3 += origVertOver3[ri];
                        trialMaxMm = std::max(trialMaxMm, origVertMaxMm[ri]);
                    }
                }

                const bool improves = (trialOver3 < bestOver3) || (trialOver3 == bestOver3 && trialMaxMm < bestMaxMm - 0.25);
                trialsLog.push_back({{"panel", mName},
                                     {"trial", tr.label},
                                     {"kept_vertices", keptCount},
                                     {"over_3mm_before", baseOver3Total},
                                     {"over_3mm_after", trialOver3},
                                     {"max_mm_before", round3(baseMaxMm)},
                                     {"max_mm_after", round3(trialMaxMm)},
                                     {"accepted", improves},
                                     {"reason", improves ? "reduced_confirmed_penetration_within_stretch_budget"
                                                         : (keptCount == 0 ? "rejected_by_edge_stretch_guard"
                                                                           : "no_net_penetration_reduction_across_all_keys")}});
                if (improves) {
                    bestOver3 = trialOver3;
                    bestMaxMm = trialMaxMm;
                    foundImprovement = true;
                    selectedReason = tr.label;
                    bestJ = origJ;
                    bestW = origW;
                    for (size_t v = 0; v < pS.count; ++v) {
                        if (keep[vertToRep[v]]) {
                            bestJ[v] = candJ[v];
                            bestW[v] = candW[v];
                        }
                    }
                }
            }

            if (foundImprovement) {
                for (size_t v = 0; v < pS.count; ++v) {
                    bool diff = false;
                    for (size_t k = 0; k < 4; ++k) {
                        if (bestJ[v][k] != origJ[v][k] || std::abs(bestW[v][k] - origW[v][k]) > 1e-6f) diff = true;
                        jS.at(v, k) = double(bestJ[v][k]);
                        wS.at(v, k) = double(bestW[v][k]);
                    }
                    if (diff) ++changedVerticesCount;
                }
                attrs["JOINTS_0"] = ed.add(jS, 34962);
                attrs["WEIGHTS_0"] = ed.add(wS, 34962);
                finalOver3 = bestOver3;
                finalMaxMm = bestMaxMm;
                ++modifiedPanels;
            } else {
                selectedReason = "retained_original_weights_after_all_key_sweep";
            }
        }

        panelsOut[mName] = {{"unique_vertices", nRep},
                            {"poses_tested", totalPoses},
                            {"point_times_tested", nRep * totalPoses},
                            {"before_over_3mm", baseOver3Total},
                            {"after_over_3mm", finalOver3},
                            {"before_max_mm", round3(baseMaxMm)},
                            {"after_max_mm", round3(finalMaxMm)},
                            {"before_p99_mm", round3(finalP99Mm)},
                            {"modified_vertex_records", changedVerticesCount},
                            {"selected", selectedReason}};
    }

    ed.write(outputGlb);
    return {{"schema", "forge.posed-cloth-binding/1"}, {"support_triangles", bodyTris.size()}, {"support_triangles_full", supportTrianglesFull},
            {"ok", true},
            {"poses_sampled", totalPoses},
            {"modified_panels", modifiedPanels},
            {"panels", panelsOut},
            {"trials", trialsLog}};
}

} // namespace forge
