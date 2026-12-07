#include "forge/Portable.hpp"
#include "forge/MotionMatch.hpp"
#include "RigMath.hpp"
#include "forge/FBX.hpp"
#include "forge/PoseLimits.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace forge {
using namespace rigmath;
namespace fs = std::filesystem;
using J = nlohmann::json;
namespace {
constexpr size_t W = kMotionRowWidth;
constexpr double kFps = kMotionIndexFps;

struct Ground { // the root: a point on the floor under the hips, and a facing
    std::vector<Vec3> pos;
    std::vector<double> yaw;
};
Vec3 toLocal(Vec3 v, double yaw) { // x becomes side (left), z becomes ahead
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {v.x * c - v.z * s, v.y, v.x * s + v.z * c};
}
Vec3 toWorld(Vec3 v, double yaw) {
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {v.x * c + v.z * s, v.y, -v.x * s + v.z * c};
}
double wrapAngle(double a) {
    while (a > kPi)
        a -= 2 * kPi;
    while (a < -kPi)
        a += 2 * kPi;
    return a;
}

// `at(frame, joint)` gives a joint's world position.
template <class At> Ground groundTrack(const HumanoidJoints& j, size_t frames, size_t nodes, At&& at, double handed) {
    Ground raw;
    raw.pos.resize(frames);
    raw.yaw.resize(frames);
    std::vector<Vec3> p(nodes);
    double last = 0;
    bool have = false;
    for (size_t f = 0; f < frames; ++f) {
        for (int k : {j.hips, j.spine, j.chest, j.head, j.upperLeg[0], j.upperLeg[1]})
            if (k >= 0)
                p[size_t(k)] = at(f, size_t(k));
        const Vec3 hips = p[size_t(j.hips)];
        raw.pos[f] = {hips.x, 0, hips.z};
        const BodyAxes axes = pelvisAxes(j, p, handed);
        Vec3 ahead = axes.forward;
        ahead.y = 0;
        double yaw = last;
        // A pelvis lying on its back or front has no heading; keep the last one.
        if (axes.known && length(ahead) > 0.35) {
            yaw = std::atan2(ahead.x, ahead.z);
            if (have)
                yaw = last + wrapAngle(yaw - last);
            have = true;
        }
        raw.yaw[f] = last = yaw;
    }
    // The pelvis sways and twists with every step; the root should not.
    Ground out = raw;
    const int reach = 4;
    for (size_t f = 0; f < frames; ++f) {
        double yaw = 0, n = 0;
        Vec3 pos{};
        for (int d = -reach; d <= reach; ++d) {
            const size_t g = size_t(std::clamp<long>(long(f) + d, 0, long(frames) - 1));
            // Past either end, continue the motion instead of piling up on the end frame.
            const long over = long(f) + d - long(g);
            const size_t inner = g == 0 ? std::min<size_t>(1, frames - 1) : g - 1;
            const double sign = g == 0 ? -1.0 : 1.0;
            pos = pos + raw.pos[g] + (raw.pos[g] - raw.pos[inner]) * (sign * double(over));
            yaw += raw.yaw[g];
            n += 1;
        }
        out.pos[f] = pos * (1.0 / n);
        out.yaw[f] = yaw / n;
    }
    return out;
}

struct RootSample {
    Vec3 pos;
    double yaw;
};
// The root at any frame number, before the start or past the end included.
RootSample rootAt(const Ground& g, bool loop, double frame) {
    const long n = long(g.pos.size());
    auto inside = [&](double f) {
        const long a = std::clamp<long>(long(std::floor(f)), 0, n - 1), b = std::min(a + 1, n - 1);
        const double t = std::clamp(f - double(a), 0.0, 1.0);
        return RootSample{g.pos[size_t(a)] + (g.pos[size_t(b)] - g.pos[size_t(a)]) * t,
                          g.yaw[size_t(a)] + (g.yaw[size_t(b)] - g.yaw[size_t(a)]) * t};
    };
    if (frame >= 0 && frame <= double(n - 1))
        return inside(frame);
    if (!loop || n < 3) {
        if (frame < 0)
            return {g.pos[0] + (g.pos[1] - g.pos[0]) * frame, g.yaw[0]};
        return {g.pos[size_t(n - 1)] + (g.pos[size_t(n - 1)] - g.pos[size_t(n - 2)]) * (frame - double(n - 1)),
                g.yaw[size_t(n - 1)]};
    }
    const double cycle = double(n - 1);
    const long laps = long(std::floor(frame / cycle));
    RootSample s = inside(frame - double(laps) * cycle);
    const double turn = g.yaw[size_t(n - 1)] - g.yaw[0];
    for (long k = 0; k < std::abs(laps) && k < 64; ++k) {
        if (laps > 0) {
            const Vec3 d = s.pos - g.pos[0];
            s.pos = g.pos[size_t(n - 1)] + Vec3{d.x * std::cos(turn) + d.z * std::sin(turn), 0,
                                                -d.x * std::sin(turn) + d.z * std::cos(turn)};
            s.yaw += turn;
        } else {
            const Vec3 d = s.pos - g.pos[size_t(n - 1)];
            s.pos = g.pos[0] + Vec3{d.x * std::cos(-turn) + d.z * std::sin(-turn), 0,
                                    -d.x * std::sin(-turn) + d.z * std::cos(-turn)};
            s.yaw -= turn;
        }
    }
    return s;
}

struct Weights {
    size_t begin, count;
    double weight;
};
// Sub-channels and weights follow the trajectory-heavy defaults of Unreal's pose search;
// the hip height channels are Forge's addition for libraries that mix stances.
const Weights kGroups[] = {{0, 2, 0.4 * 7}, {2, 2, 0.7 * 7}, {4, 2, 0.5 * 7}, {6, 2, 2.0 * 7}, {8, 2, 0.5 * 7},
                           {10, 2, 0.7 * 7}, {12, 2, 0.5 * 7}, {14, 3, 1}, {17, 3, 1}, {20, 3, 1},
                           {23, 3, 1},       {26, 1, 1},       {27, 1, 1}};
constexpr size_t kTrajectoryNumbers = 14;

bool contains(const std::string& text, const std::string& part) {
    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return s;
    };
    return lower(text).find(lower(part)) != std::string::npos;
}
} // namespace

bool appendMotionClip(MotionIndex& index, MotionIndexClip meta, const std::vector<std::string>& names,
                      size_t frames, const std::vector<Vec3>& positions, std::string* why) {
    auto fail = [&](const char* reason) {
        if (why)
            *why = reason;
        return false;
    };
    const size_t nodes = names.size();
    if (frames < 4 || positions.size() != frames * nodes)
        return fail("too short");
    RiggedModel named;
    named.joints.resize(nodes);
    for (size_t n = 0; n < nodes; ++n) {
        named.joints[n].name = names[n];
        named.joints[n].restWorldPos = positions[n];
    }
    const HumanoidJoints j = findHumanoidJoints(named);
    for (int k : {j.hips, j.upperLeg[0], j.upperLeg[1], j.lowerLeg[0], j.lowerLeg[1], j.foot[0], j.foot[1]})
        if (k < 0)
            return fail("no humanoid hips and legs");
    auto at = [&](size_t f, size_t n) { return positions[f * nodes + n]; };
    double leg = 0;
    for (int side = 0; side < 2; ++side)
        leg += 0.5 * (length(at(0, size_t(j.lowerLeg[side])) - at(0, size_t(j.upperLeg[side]))) +
                      length(at(0, size_t(j.foot[side])) - at(0, size_t(j.lowerLeg[side]))));
    if (!(leg > 0.05) || !std::isfinite(leg))
        return fail("legs have no length");
    std::vector<Vec3> first(positions.begin(), positions.begin() + long(nodes));
    const double handed = humanoidHandedness(j, first);
    const Ground g = groundTrack(j, frames, nodes, at, handed);

    auto pose = [&](size_t f, float* out) { // feet and hip height in the root's frame
        for (int side = 0; side < 2; ++side) {
            const Vec3 foot = at(f, size_t(j.foot[side]));
            const Vec3 local = toLocal(Vec3{foot.x - g.pos[f].x, foot.y, foot.z - g.pos[f].z}, g.yaw[f]) * (1.0 / leg);
            out[14 + side * 3] = float(local.x), out[15 + side * 3] = float(local.y), out[16 + side * 3] = float(local.z);
        }
        out[26] = float(at(f, size_t(j.hips)).y / leg);
    };
    // A loop ends in the pose and at the speed it began.
    {
        float a[W] = {}, b[W] = {};
        pose(0, a);
        pose(frames - 1, b);
        double apart = 0;
        for (size_t k = 14; k < 27; ++k)
            apart = std::max(apart, double(std::abs(a[k] - b[k])));
        const double v0 = length(g.pos[1] - g.pos[0]) * kFps / leg,
                     v1 = length(g.pos[frames - 1] - g.pos[frames - 2]) * kFps / leg;
        meta.loop = apart < 0.12 && std::abs(v0 - v1) < 0.25 + 0.25 * std::max(v0, v1);
    }
    // Feet that step while planted on the floor mean the clip walks on the spot.
    {
        double floor = 1e30, slide = 0, planted = 0, travel = 0;
        for (size_t f = 0; f < frames; ++f)
            for (int side = 0; side < 2; ++side)
                floor = std::min(floor, at(f, size_t(j.foot[side])).y);
        for (size_t f = 1; f < frames; ++f) {
            travel += length(g.pos[f] - g.pos[f - 1]);
            for (int side = 0; side < 2; ++side) {
                const Vec3 now = at(f, size_t(j.foot[side])), before = at(f - 1, size_t(j.foot[side]));
                if (now.y < floor + 0.06 * leg && before.y < floor + 0.06 * leg) {
                    slide += std::hypot(now.x - before.x, now.z - before.z);
                    planted += 1;
                }
            }
        }
        const double seconds = double(frames - 1) / kFps;
        meta.meanSpeed = travel / seconds / leg;
        const double slideSpeed = planted > 0 ? slide / planted * kFps / leg : 0;
        meta.inPlace = slideSpeed > 0.35 && meta.meanSpeed < 0.3 * slideSpeed;
        // Packs name their on-the-spot versions; trust the name once the feet show any stepping.
        for (const char* mark : {"inplace", "in_place", "_ipc", "_ip"}) {
            std::string id = meta.id;
            std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            const size_t found = id.rfind(mark);
            const bool whole = found != std::string::npos &&
                               (std::string(mark).find("place") != std::string::npos || found + std::strlen(mark) == id.size() ||
                                id[found + std::strlen(mark)] == '_');
            if (whole && slideSpeed > 0.12)
                meta.inPlace = true;
        }
    }
    meta.legLengthM = leg;
    meta.rowStart = index.rows.size() / W;
    meta.rows = frames;
    index.rows.resize(index.rows.size() + frames * W);
    float* rows = index.rows.data() + meta.rowStart * W;
    auto velocity = [&](double frame) {
        const RootSample a = rootAt(g, meta.loop, frame - 1), b = rootAt(g, meta.loop, frame);
        return (b.pos - a.pos) * kFps;
    };
    for (size_t f = 0; f < frames; ++f) {
        float* r = rows + f * W;
        const double yaw = g.yaw[f];
        const Vec3 here = g.pos[f];
        auto place = [&](size_t k, Vec3 world) {
            const Vec3 local = toLocal(world, yaw) * (1.0 / leg);
            r[k] = float(local.x), r[k + 1] = float(local.z);
        };
        const RootSample past = rootAt(g, meta.loop, double(f) - 0.4 * kFps),
                         soon = rootAt(g, meta.loop, double(f) + 0.35 * kFps),
                         later = rootAt(g, meta.loop, double(f) + 0.7 * kFps);
        place(0, past.pos - here);
        place(2, soon.pos - here);
        place(4, later.pos - here);
        place(6, velocity(double(f)));
        place(8, velocity(double(f) + 0.7 * kFps));
        r[10] = float(std::sin(soon.yaw - yaw)), r[11] = float(std::cos(soon.yaw - yaw));
        r[12] = float(std::sin(later.yaw - yaw)), r[13] = float(std::cos(later.yaw - yaw));
        pose(f, r);
        const size_t before = f > 0 ? f - 1 : 0, after = f > 0 ? f : 1;
        for (int side = 0; side < 2; ++side) {
            const Vec3 v = toLocal(at(after, size_t(j.foot[side])) - at(before, size_t(j.foot[side])), yaw) * (kFps / leg);
            r[20 + side * 3] = float(v.x), r[21 + side * 3] = float(v.y), r[22 + side * 3] = float(v.z);
        }
        r[27] = float((at(after, size_t(j.hips)).y - at(before, size_t(j.hips)).y) * kFps / leg);
        for (size_t k = 0; k < W; ++k)
            if (!std::isfinite(r[k])) {
                index.rows.resize(meta.rowStart * W);
                return fail("nonfinite motion");
            }
    }
    index.clips.push_back(std::move(meta));
    return true;
}

void saveMotionIndex(const MotionIndex& index, const std::string& path) {
    J clips = J::array();
    for (const auto& c : index.clips)
        clips.push_back({c.id, c.file, c.pack, c.kind, c.seconds, c.loop, c.inPlace, c.legLengthM, c.meanSpeed,
                         c.rowStart, c.rows});
    const std::string header =
        J{{"format", "forge motion index"}, {"version", 1}, {"row_width", W}, {"fps", kFps},
          {"library_root", index.libraryRoot},
          {"clip_fields", {"id", "file", "pack", "kind", "seconds", "loop", "in_place", "leg_length_m",
                           "mean_speed_legs_per_s", "row_start", "rows"}},
          {"clips", clips}}
            .dump();
    fs::path destination(path), staging = destination;
    staging += ".partial";
    if (destination.has_parent_path())
        fs::create_directories(destination.parent_path());
    {
        std::ofstream out(staging, std::ios::binary | std::ios::trunc);
        const uint64_t bytes = header.size(), count = index.rows.size();
        out.write("FMMI0001", 8);
        out.write(reinterpret_cast<const char*>(&bytes), 8);
        out.write(header.data(), std::streamsize(bytes));
        out.write(reinterpret_cast<const char*>(&count), 8);
        out.write(reinterpret_cast<const char*>(index.rows.data()), std::streamsize(count * 4));
        if (!out)
            throw std::runtime_error("cannot write motion index '" + path + "'");
    }
    forge::renameReplacing(staging, destination);
}

MotionIndex loadMotionIndex(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    uint64_t bytes = 0, count = 0;
    if (!in || !in.read(magic, 8) || std::memcmp(magic, "FMMI0001", 8) != 0 ||
        !in.read(reinterpret_cast<char*>(&bytes), 8) || bytes > (1u << 28))
        throw std::invalid_argument("'" + path + "' is not a Forge motion index; build one with motion-index");
    std::string header(bytes, ' ');
    in.read(header.data(), std::streamsize(bytes));
    in.read(reinterpret_cast<char*>(&count), 8);
    MotionIndex index;
    if (!in || count % W != 0 || count > (uint64_t(1) << 31))
        throw std::invalid_argument("motion index '" + path + "' is damaged");
    index.rows.resize(count);
    in.read(reinterpret_cast<char*>(index.rows.data()), std::streamsize(count * 4));
    if (!in)
        throw std::invalid_argument("motion index '" + path + "' is cut short");
    const J j = J::parse(header);
    if (j.value("row_width", size_t(0)) != W)
        throw std::invalid_argument("motion index '" + path + "' was built by another Forge version; rebuild it");
    index.libraryRoot = j.value("library_root", "");
    for (const auto& c : j.at("clips")) {
        MotionIndexClip clip{c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]};
        if (clip.rowStart + clip.rows > count / W)
            throw std::invalid_argument("motion index '" + path + "' is damaged");
        index.clips.push_back(std::move(clip));
    }
    return index;
}

J buildMotionIndex(const std::string& catalogPath, const std::string& outPath, unsigned threads) {
    std::ifstream in(catalogPath);
    if (!in)
        throw std::invalid_argument("cannot open catalog '" + catalogPath + "'");
    const J catalog = J::parse(in);
    const fs::path root = fs::absolute(fs::path(catalogPath)).parent_path();
    struct Job {
        MotionIndexClip meta;
        MotionIndex part;
        std::string skipped;
    };
    std::vector<Job> jobs;
    size_t passedOver = 0;
    for (const auto& c : catalog.at("clips")) {
        if (!c.value("humanoid", false) || c.value("additive", false)) {
            ++passedOver;
            continue;
        }
        Job job;
        job.meta.id = c.at("id");
        job.meta.file = c.at("file");
        job.meta.pack = c.value("pack", "");
        job.meta.kind = c.value("kind", "");
        job.meta.seconds = c.value("seconds", 0.0);
        jobs.push_back(std::move(job));
    }
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
            Job& job = jobs[i];
            try {
                const FBXMotionSamples motion = sampleFBXMotion((root / job.meta.file).string(), kFps);
                job.meta.seconds = motion.durationSeconds;
                if (motion.frames > size_t(120 * kFps))
                    job.skipped = "longer than two minutes";
                else
                    appendMotionClip(job.part, job.meta, motion.names, motion.frames, motion.positions, &job.skipped);
            } catch (const std::exception& e) {
                job.skipped = e.what();
            }
        }
    };
    if (threads == 0)
        threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back(work);
    for (auto& t : pool)
        t.join();
    MotionIndex index;
    index.libraryRoot = root.string();
    J skipped = J::array();
    size_t loops = 0, inPlace = 0;
    for (auto& job : jobs) {
        if (job.part.clips.empty()) {
            skipped.push_back({{"id", job.meta.id}, {"why", job.skipped}});
            continue;
        }
        MotionIndexClip clip = job.part.clips.front();
        clip.rowStart = index.rows.size() / W;
        index.rows.insert(index.rows.end(), job.part.rows.begin(), job.part.rows.end());
        loops += clip.loop;
        inPlace += clip.inPlace;
        index.clips.push_back(std::move(clip));
    }
    saveMotionIndex(index, outPath);
    return {{"index", fs::absolute(outPath).string()},
            {"clips", index.clips.size()},
            {"rows", index.rows.size() / W},
            {"seconds", double(index.rows.size() / W) / kFps},
            {"megabytes", double(index.rows.size()) * 4.0 / 1e6},
            {"looping", loops},
            {"in_place", inPlace},
            {"not_humanoid_or_additive", passedOver},
            {"skipped", skipped}};
}

namespace {
// A source clip on the character, split into where its root goes and the pose around it.
struct Prepared {
    RigAnimationClip clip;
    Ground ground;
    bool usable{false};
};
struct Pose {
    Vec3 root; // the rig root relative to the travelling root, in its frame
    std::vector<Rot> rotations;
};
} // namespace

ClipResult matchMotion(const RiggedModel& rig, const MotionIndex& index, const MotionMatchOptions& o,
                       const MotionClipLoader& loader) {
    if (o.route.empty())
        throw std::invalid_argument("motion_match needs a route of at least one point");
    if (!(o.speedMps > 0.05) || o.speedMps > 12 || !std::isfinite(o.speedMps))
        throw std::invalid_argument("motion_match speed must be between 0.05 and 12 m/s");
    if (!(o.blendSeconds >= 0) || o.blendSeconds > 2 || !(o.follow >= 0) || o.follow > 1 ||
        !(o.stickiness >= 0) || o.stickiness > 0.95)
        throw std::invalid_argument("motion_match blend, follow or stickiness is out of range");
    if (!(o.maxSeconds > 0.2) || o.maxSeconds > 300 || o.durationSeconds < 0 || o.durationSeconds > 300)
        throw std::invalid_argument("motion_match duration must be at most 300 seconds");
    const HumanoidJoints hj = findHumanoidJoints(rig);
    for (int k : {hj.hips, hj.upperLeg[0], hj.upperLeg[1], hj.lowerLeg[0], hj.lowerLeg[1], hj.foot[0], hj.foot[1]})
        if (k < 0)
            throw std::invalid_argument("motion_match needs a humanoid rig with named hips and legs");
    const size_t nj = rig.joints.size(), rootJoint = rigMotionRoot(rig);
    std::vector<std::array<float, 4>> restRotations;
    for (const auto& joint : rig.joints)
        restRotations.push_back(joint.localRotation);
    std::vector<Vec3> rest(nj);
    {
        auto world = computeRigWorldMatrices(rig, restRotations, rig.joints[rootJoint].localTranslation);
        for (size_t k = 0; k < nj; ++k)
            rest[k] = {world[k][12], world[k][13], world[k][14]};
    }
    double leg = 0;
    for (int side = 0; side < 2; ++side)
        leg += 0.5 * (length(rest[size_t(hj.lowerLeg[side])] - rest[size_t(hj.upperLeg[side])]) +
                      length(rest[size_t(hj.foot[side])] - rest[size_t(hj.lowerLeg[side])]));
    const double handed = humanoidHandedness(hj, rest);

    // Which clips may be used.
    std::vector<size_t> allowed;
    std::map<std::string, size_t> perKind;
    for (size_t c = 0; c < index.clips.size(); ++c) {
        const auto& clip = index.clips[c];
        if (clip.inPlace || clip.rows < 12)
            continue;
        auto any = [&](const std::vector<std::string>& parts, const std::string& text) {
            return std::any_of(parts.begin(), parts.end(), [&](const std::string& p) { return contains(text, p); });
        };
        if (!o.kinds.empty() && !any(o.kinds, clip.kind))
            continue;
        if (!o.packs.empty() && !any(o.packs, clip.pack))
            continue;
        if (!std::all_of(o.words.begin(), o.words.end(), [&](const std::string& w) { return contains(clip.id, w); }))
            continue;
        if (any(o.exclude, clip.id))
            continue;
        allowed.push_back(c);
        ++perKind[clip.kind];
    }
    if (allowed.empty())
        throw std::invalid_argument("motion_match found no clips for these kinds, packs and words; "
                                    "loosen them or check the index");
    // Scale every group by how much it varies across the allowed clips.
    double multiplier[W];
    size_t candidateRows = 0;
    {
        double mean[W] = {}, weightSum = 0;
        for (size_t c : allowed) {
            const float* r = index.rows.data() + index.clips[c].rowStart * W;
            for (size_t i = 0; i < index.clips[c].rows * W; ++i)
                mean[i % W] += r[i];
            candidateRows += index.clips[c].rows;
        }
        for (double& m : mean)
            m /= double(candidateRows);
        for (const auto& g : kGroups)
            weightSum += g.weight;
        for (const auto& g : kGroups) {
            double spread = 0;
            for (size_t c : allowed) {
                const float* r = index.rows.data() + index.clips[c].rowStart * W;
                for (size_t row = 0; row < index.clips[c].rows; ++row) {
                    double d = 0;
                    for (size_t k = g.begin; k < g.begin + g.count; ++k)
                        d += (r[row * W + k] - mean[k]) * (r[row * W + k] - mean[k]);
                    spread += std::sqrt(d);
                }
            }
            spread = std::max(0.05, spread / double(candidateRows));
            for (size_t k = g.begin; k < g.begin + g.count; ++k)
                multiplier[k] = std::sqrt(g.weight / weightSum) / spread;
        }
    }

    // The route as a point that moves the way a person would be asked to: it speeds up,
    // rounds corners and slows into the last point.
    std::vector<Vec3> route;
    for (Vec3 p : o.route)
        route.push_back({p.x, 0, p.z});
    const size_t maxFrames = size_t(std::llround((o.durationSeconds > 0 ? o.durationSeconds : o.maxSeconds) * kFps)) + 1;
    const size_t lookahead = size_t(kFps) + 2;
    std::vector<Vec3> goal(maxFrames + lookahead), goalVelocity(maxFrames + lookahead);
    std::vector<double> goalYaw(maxFrames + lookahead);
    size_t arrival = 0;
    {
        Vec3 c = route[0], v{};
        double yaw = 0;
        if (route.size() > 1)
            yaw = std::atan2(route[1].x - route[0].x, route[1].z - route[0].z);
        if (o.facingDeg)
            yaw = *o.facingDeg * kPi / 180.0;
        size_t target = std::min<size_t>(1, route.size() - 1);
        const double dt = 1.0 / kFps;
        for (size_t f = 0; f < goal.size(); ++f) {
            goal[f] = c, goalVelocity[f] = v, goalYaw[f] = yaw;
            Vec3 to = route[target] - c;
            const double far = length(to);
            double want = o.speedMps;
            if (target + 1 == route.size())
                want = std::min(want, far / 0.45);
            else if (far < std::max(0.3, o.speedMps * 0.35))
                ++target;
            const Vec3 desired = far > 1e-6 ? to * (want / far) : Vec3{};
            v = v + (desired - v) * (1.0 - std::exp(-dt / 0.25));
            c = c + v * dt;
            if (length(v) > 0.15 * o.speedMps) {
                const double turn = wrapAngle(std::atan2(v.x, v.z) - yaw), most = 270.0 * kPi / 180.0 * dt;
                yaw += std::clamp(turn, -most, most);
            }
            if (arrival == 0 && target + 1 == route.size() && length(route.back() - c) < 0.03 && length(v) < 0.08)
                arrival = f;
        }
    }
    size_t total = maxFrames;
    if (o.durationSeconds <= 0 && arrival > 0)
        total = std::min(maxFrames, arrival + size_t(std::llround(o.settleSeconds * kFps)) + 1);
    if (route.size() == 1 && o.durationSeconds <= 0)
        total = std::min(maxFrames, size_t(std::llround(3.0 * kFps)) + 1);

    std::map<size_t, Prepared> prepared;
    J rejected = J::array();
    auto prepare = [&](size_t c) -> Prepared& {
        auto found = prepared.find(c);
        if (found != prepared.end())
            return found->second;
        Prepared p;
        try {
            p.clip = loader(index.clips[c]);
            if (p.clip.frames.size() >= 4 && p.clip.frames.front().localRotations.size() == nj) {
                std::vector<std::vector<Vec3>> points(p.clip.frames.size());
                for (size_t f = 0; f < points.size(); ++f) {
                    auto world = computeRigWorldMatrices(rig, p.clip.frames[f].localRotations, p.clip.frames[f].rootTranslation);
                    points[f].resize(nj);
                    for (size_t k = 0; k < nj; ++k)
                        points[f][k] = {world[k][12], world[k][13], world[k][14]};
                }
                p.ground = groundTrack(hj, points.size(), nj, [&](size_t f, size_t k) { return points[f][k]; }, handed);
                p.usable = true;
            } else
                rejected.push_back({{"clip", index.clips[c].id}, {"why", "the retargeted clip does not fit the rig"}});
        } catch (const std::exception& e) {
            rejected.push_back({{"clip", index.clips[c].id}, {"why", e.what()}});
        }
        return prepared.emplace(c, std::move(p)).first->second;
    };
    auto poseOf = [&](const Prepared& p, size_t f) {
        const auto& frame = p.clip.frames[f];
        Pose pose;
        const double yaw = p.ground.yaw[f];
        pose.root = toLocal(Vec3{frame.rootTranslation.x - p.ground.pos[f].x, frame.rootTranslation.y,
                                 frame.rootTranslation.z - p.ground.pos[f].z}, yaw);
        pose.rotations.resize(nj);
        for (size_t k = 0; k < nj; ++k)
            pose.rotations[k] = fromQuat(frame.localRotations[k]);
        // Turn the rig root back so the pose faces along the root's own frame.
        pose.rotations[rootJoint] = Rot{0, std::sin(-yaw / 2), 0, std::cos(-yaw / 2)} * pose.rotations[rootJoint];
        return pose;
    };

    std::set<size_t> banned;
    struct Segment {
        size_t clip, fromFrame, outFrame;
        double cost, trajectoryCost, poseCost;
        std::string why;
    };
    std::vector<Segment> segments;
    RigAnimationClip out;
    out.name = o.clipName;
    Vec3 P = route[0];
    double yawNow = goalYaw[0];
    std::vector<Vec3> history;
    long current = -1; // clip
    size_t at = 0;     // frame in the current clip
    Pose offset;       // what is left of the pose before the last jump
    bool haveOffset = false;
    size_t sinceJump = 1000;
    double worstLag = 0, worstOff = 0, bentMost = 0, bentSum = 0, moved = 0;
    const size_t blendFrames = size_t(std::llround(o.blendSeconds * kFps));
    std::vector<char> hinge(nj, 0);
    for (int side = 0; side < 2; ++side)
        for (int k : {hj.lowerLeg[side], hj.lowerArm[side]})
            if (k >= 0)
                hinge[size_t(k)] = 1;
    auto fade = [&](size_t since) {
        return blendFrames == 0 ? 0.0 : 1.0 - smoothstep(double(since) / double(blendFrames));
    };
    auto blended = [&](const Pose& source, size_t since) {
        Pose result = source;
        const double u = haveOffset ? fade(since) : 0.0;
        if (u <= 0)
            return result;
        result.root = source.root + offset.root * u;
        for (size_t k = 0; k < nj; ++k)
            // Knees and elbows fade between two real bends, so a fading leftover can never
            // push one past straight; every other joint carries a shrinking difference.
            result.rotations[k] = hinge[k] ? slerp(source.rotations[k], offset.rotations[k], u)
                                           : fromRotVec(toRotVec(offset.rotations[k]) * u) * source.rotations[k];
        return result;
    };

    for (size_t n = 0; n < total; ++n) {
        const bool atEnd = current >= 0 && !index.clips[size_t(current)].loop &&
                           at + 2 >= prepared.at(size_t(current)).clip.frames.size();
        const bool due = current < 0 || atEnd || (n % 3 == 0 && sinceJump >= std::max<size_t>(9, blendFrames));
        if (due) {
            // What is being asked for, in the character's own frame and in leg lengths.
            float q[W] = {};
            const float* continuing = nullptr;
            if (current >= 0 && !atEnd)
                continuing = index.rows.data() + (index.clips[size_t(current)].rowStart +
                                                  std::min(at, index.clips[size_t(current)].rows - 1)) * W;
            if (continuing)
                std::copy(continuing, continuing + W, q);
            auto place = [&](size_t k, Vec3 world) {
                const Vec3 local = toLocal(world, yawNow) * (1.0 / leg);
                q[k] = float(local.x), q[k + 1] = float(local.z);
            };
            const size_t soon = n + size_t(std::llround(0.35 * kFps)), later = n + size_t(std::llround(0.7 * kFps));
            if (history.size() >= 12)
                place(0, history[history.size() - 12] - P);
            else
                place(0, goalVelocity[n] * -0.4);
            place(2, goal[soon] - P);
            place(4, goal[later] - P);
            place(6, goalVelocity[n]);
            place(8, goalVelocity[later]);
            q[10] = float(std::sin(goalYaw[soon] - yawNow)), q[11] = float(std::cos(goalYaw[soon] - yawNow));
            q[12] = float(std::sin(goalYaw[later] - yawNow)), q[13] = float(std::cos(goalYaw[later] - yawNow));
            const size_t numbers = current >= 0 ? W : kTrajectoryNumbers;
            if (current >= 0 && !continuing) { // the clip ran out: compare against its last pose
                const float* last = index.rows.data() + (index.clips[size_t(current)].rowStart +
                                                         std::min(at, index.clips[size_t(current)].rows - 1)) * W;
                std::copy(last + kTrajectoryNumbers, last + W, q + kTrajectoryNumbers);
            }
            auto cost = [&](const float* r, size_t count, double* trajectory = nullptr) {
                double sum = 0, traj = 0;
                for (size_t k = 0; k < count; ++k) {
                    const double d = (double(q[k]) - double(r[k])) * multiplier[k];
                    sum += d * d;
                    if (k + 1 == kTrajectoryNumbers)
                        traj = sum;
                }
                if (trajectory)
                    *trajectory = traj;
                return sum;
            };
            double stayCost = 1e30;
            if (continuing)
                stayCost = cost(continuing, W);
            for (int attempt = 0; attempt < 8; ++attempt) {
                double best = 1e30, bestTrajectory = 0;
                size_t bestClip = 0, bestFrame = 0;
                for (size_t c : allowed) {
                    if (banned.count(c))
                        continue;
                    const auto& clip = index.clips[c];
                    const float* r = index.rows.data() + clip.rowStart * W;
                    const size_t usable = clip.loop ? clip.rows - 1 : clip.rows - std::min<size_t>(clip.rows - 1, 12);
                    for (size_t f = 0; f < usable; ++f) {
                        if (long(c) == current && f + 9 >= at && f <= at + 9)
                            continue; // no hopping around inside the moment being played
                        double trajectory = 0;
                        // A small preference for clips that can keep going, as Unreal gives its loops.
                        const double value = cost(r + f * W, numbers, &trajectory) - (clip.loop ? 0.01 : 0.0);
                        if (value < best)
                            best = value, bestClip = c, bestFrame = f, bestTrajectory = trajectory;
                    }
                }
                if (best >= 1e29)
                    throw std::runtime_error("motion_match ran out of usable clips; see the rejected list: " +
                                             rejected.dump());
                if (continuing && best >= stayCost * (1.0 - o.stickiness) - 0.01)
                    break; // carrying on is good enough
                Prepared& next = prepare(bestClip);
                if (!next.usable || bestFrame + 2 >= next.clip.frames.size()) {
                    banned.insert(bestClip);
                    continue;
                }
                const Pose arriving = poseOf(next, bestFrame);
                if (current >= 0) {
                    const Prepared& now = prepared.at(size_t(current));
                    const Pose leaving = blended(poseOf(now, std::min(at, now.clip.frames.size() - 1)), sinceJump);
                    offset.root = leaving.root - arriving.root;
                    offset.rotations.resize(nj);
                    for (size_t k = 0; k < nj; ++k) {
                        Rot d = leaving.rotations[k] * conj(arriving.rotations[k]);
                        offset.rotations[k] = hinge[k] ? leaving.rotations[k] : d.w < 0 ? Rot{-d.x, -d.y, -d.z, -d.w} : d;
                    }
                    haveOffset = true;
                }
                segments.push_back({bestClip, bestFrame, n, best, bestTrajectory, best - bestTrajectory,
                                    current < 0 ? "start" : atEnd ? "clip ended" : "better match"});
                current = long(bestClip);
                at = bestFrame;
                sinceJump = 0;
                break;
            }
            if (current < 0)
                throw std::runtime_error("motion_match could not load any matching clip: " + rejected.dump());
        }
        Prepared& now = prepared.at(size_t(current));
        const size_t frames = now.clip.frames.size();
        const size_t here = std::min(at, frames - 1);
        const Pose pose = blended(poseOf(now, here), sinceJump);
        RigAnimationFrame frame;
        frame.timeSeconds = double(n) / kFps;
        const Vec3 rootWorld = toWorld(pose.root, yawNow);
        frame.rootTranslation = {P.x + rootWorld.x, pose.root.y, P.z + rootWorld.z};
        frame.localRotations.resize(nj);
        for (size_t k = 0; k < nj; ++k)
            frame.localRotations[k] = toQuat(normalized(pose.rotations[k]));
        frame.localRotations[rootJoint] =
            toQuat(normalized(Rot{0, std::sin(yawNow / 2), 0, std::cos(yawNow / 2)} * pose.rotations[rootJoint]));
        out.frames.push_back(std::move(frame));
        history.push_back(P);
        worstLag = std::max(worstLag, length(goal[n] - P));
        {
            double nearest = route.size() == 1 ? length(P - route[0]) : 1e30;
            for (size_t k = 0; k + 1 < route.size(); ++k) {
                const Vec3 a = route[k], ab = route[k + 1] - a;
                const double t = dot(ab, ab) > 1e-12 ? std::clamp(dot(P - a, ab) / dot(ab, ab), 0.0, 1.0) : 0.0;
                nearest = std::min(nearest, length(P - (a + ab * t)));
            }
            worstOff = std::max(worstOff, nearest);
        }
        // Step the root the way the clip steps, bent a little toward the route.
        size_t next = here + 1;
        const bool loops = index.clips[size_t(current)].loop;
        size_t from = here;
        if (next >= frames) {
            if (loops)
                from = 0, next = 1;
            else
                from = frames - 2, next = frames - 1; // hold the last step's pose; a search follows
        }
        Vec3 step = toLocal(now.ground.pos[next] - now.ground.pos[from], now.ground.yaw[from]);
        double turn = now.ground.yaw[next] - now.ground.yaw[from];
        if (here + 1 >= frames && !loops)
            step = {}, turn = 0;
        const double stride = length(step);
        Vec3 stepWorld = toWorld(step, yawNow);
        const Vec3 pull = (goal[std::min(n + 1, goal.size() - 1)] - (P + stepWorld)) * (1.0 / (0.6 * kFps));
        const double most = o.follow * stride, pulled = length(pull);
        const Vec3 bend = pulled > most && pulled > 1e-9 ? pull * (most / pulled) : pull;
        const double mostTurn = o.follow * (stride * kFps / leg) * (100.0 * kPi / 180.0) / kFps;
        const double steer = std::clamp(wrapAngle(goalYaw[std::min(n + 1, goalYaw.size() - 1)] - (yawNow + turn)) / (0.4 * kFps),
                                        -mostTurn, mostTurn);
        if (stride > 1e-6) {
            bentMost = std::max(bentMost, length(bend) / stride);
            bentSum += length(bend);
            moved += stride;
        }
        P = P + stepWorld + bend;
        yawNow += turn + steer;
        at = (here + 1 >= frames && loops) ? 1 : here + 1;
        ++sinceJump;
    }
    out.durationSeconds = double(out.frames.size() - 1) / kFps;

    AnimationReport report;
    report.kind = "motion_match";
    const Vec3 finish = route.back();
    const Vec3 ended = history.back();
    const double goalError = length(finish - ended);
    report.value = goalError;
    J parts = J::array();
    std::set<std::string> files;
    for (size_t s = 0; s < segments.size(); ++s) {
        const auto& clip = index.clips[segments[s].clip];
        const size_t until = s + 1 < segments.size() ? segments[s + 1].outFrame : out.frames.size();
        files.insert(clip.file);
        parts.push_back({{"at_s", double(segments[s].outFrame) / kFps},
                         {"plays_s", double(until - segments[s].outFrame) / kFps},
                         {"speed_mps", until > segments[s].outFrame + 1
                                           ? length(history[until - 1] - history[segments[s].outFrame]) * kFps /
                                                 double(until - 1 - segments[s].outFrame)
                                           : 0.0},
                         {"clip_speed_mps", clip.meanSpeed * leg},
                         {"clip", clip.id},
                         {"kind", clip.kind},
                         {"clip_time_s", double(segments[s].fromFrame) / kFps},
                         {"loop", clip.loop},
                         {"why", segments[s].why},
                         {"cost", segments[s].cost},
                         {"trajectory_cost", segments[s].trajectoryCost},
                         {"pose_cost", segments[s].poseCost}});
    }
    const double seconds = out.durationSeconds;
    double travelled = 0;
    for (size_t f = 1; f < history.size(); ++f)
        travelled += length(history[f] - history[f - 1]);
    report.valid = goalError <= std::max(0.25, 0.25 * leg) && rejected.size() < segments.size() + 3;
    report.details = {{"kind", "motion_match"},
                      {"duration_s", seconds},
                      {"frames", out.frames.size()},
                      {"segments", parts},
                      {"jumps", segments.size() - 1},
                      {"goal_error_m", goalError},
                      {"finished_route", arrival > 0 && out.frames.size() > arrival},
                      {"max_route_deviation_m", worstOff},
                      {"max_lag_m", worstLag},
                      {"asked_speed_mps", o.speedMps},
                      {"leg_length_m", leg},
                      {"travelled_m", travelled},
                      {"mean_bend", moved > 0 ? bentSum / moved : 0.0},
                      {"max_bend", bentMost},
                      {"candidate_clips", allowed.size()},
                      {"candidate_rows", candidateRows},
                      {"candidates_by_kind", perKind},
                      {"source_files", files},
                      {"rejected", rejected},
                      {"valid", report.valid}};
    if (!report.valid)
        report.details["hint"] = "The character ended " + std::to_string(goalError).substr(0, 4) +
                                 " m from the last route point. Allow more kinds or packs, lower the speed to "
                                 "one the library has, or raise follow.";
    else
        report.details["hint"] = "Read `segments` for the clips used. `mean_bend` is how much the clips' own steps "
                                 "were stretched to stay on the route; run foot_fix on the result to pin the feet.";
    const size_t sample = std::min(out.frames.size() - 1, size_t(std::llround(std::max(0.0, o.sampleTimeSeconds) * kFps)));
    Asset posed = evaluateRigPose(rig, out.frames[sample].localRotations, out.frames[sample].rootTranslation);
    return {rig, std::move(out), std::move(posed), std::move(report)};
}
} // namespace forge
