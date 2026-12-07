#if FORGE_REFERENCE_REVIEW
#include "forge/Portable.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/ForgeMeshFile.hpp"
#include "forge/blender/SculptEnginesCLI.hpp"
#endif
#include "forge/Bundle.hpp"
#include "forge/AnimationExport.hpp"
#include "forge/Core.hpp"
#include "forge/ClothLayer.hpp"
#include "forge/ClothFray.hpp"
#ifdef FORGE_WITH_DOJO
#include "forge/DojoAdapter.hpp"
#endif
#include "forge/DirectoryLock.hpp"
#include "forge/GLB.hpp"
#ifdef FORGE_WITH_GAME
#include "forge/game/Game.hpp"
#endif
#include "forge/FBX.hpp"
#include "forge/MotionMatch.hpp"
#include "forge/SkinRelax.hpp"
#include "forge/SurfaceAudit.hpp"
#ifdef FORGE_WITH_IMPACT
#include "forge/impact/Impact.hpp"
#endif
#include "forge/Language.hpp"
#include "forge/Materials.hpp"
#include "forge/McpServer.hpp"
#include "forge/Provider.hpp"
#include "forge/Recipe.hpp"
#include "forge/ReferenceGarment.hpp"
#include "forge/ReferenceMarkup.hpp"
#include "forge/ReferenceRelief.hpp"
#ifdef __APPLE__
#include "forge/ReferenceDecompose.hpp"
#include "forge/ReferenceLineReview.hpp"
#include "forge/ReferencePairs.hpp"
#include "forge/ReferenceDepth.hpp"
#include "forge/ReferenceTracer.hpp"
#endif
#include "forge/Registry.hpp"
#include "forge/Retarget.hpp"
#include "forge/Rigging.hpp"
#include "forge/SheetReconstruct.hpp"
#include "forge/UV.hpp"
#ifdef FORGE_ANATOMY
#include "forge/anatomy/AnatomyCLI.hpp"
#endif
#ifdef FORGE_PREVIEW
#ifdef FORGE_WITH_LAND
#include "Land.hpp"
#endif
#include "forge/Atmosphere.hpp"
#include "forge/Baker.hpp"
#include "forge/FrameCompare.hpp"
#include "forge/Preview.hpp"
#include "forge/ReferenceLightSweep.hpp"
#endif
#ifdef FORGE_VIDEO
#ifdef FORGE_WITH_IMPACT
#include "ImpactReel.hpp"
#endif
#include "forge/Video.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <chrono>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <stdexcept>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif
using J = nlohmann::json;
namespace fs = std::filesystem;
#ifndef FORGE_SOURCE_DIR
#define FORGE_SOURCE_DIR "."
#endif

static forge::Vec3 vector(const J& a) {
    if (!a.is_array() || a.size() != 3) {
        throw std::invalid_argument("expected vector of three numbers");
    }
    return {a[0].get<double>(), a[1].get<double>(), a[2].get<double>()};
}

static J metrics(const forge::Mesh& mesh) {
    auto s = forge::inspect(mesh);
    return {{"watertight", s.watertight},
            {"volume_m3", s.volume},
            {"surface_area_m2", s.surfaceArea},
            {"vertices", s.vertices},
            {"triangles", s.triangles},
            {"components", s.components},
            {"bounds_m",
             {{s.minimum.x, s.minimum.y, s.minimum.z}, {s.maximum.x, s.maximum.y, s.maximum.z}}}};
}

struct SessionMesh {
    forge::Mesh mesh;
    J measurements;
};

static std::string validateIdString(const std::string& v) {
    constexpr char allowed[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-";
    if (v.empty() || v.size() > 80 || v == "." || v == ".." ||
        v.find_first_not_of(allowed) != std::string::npos) {
        throw std::invalid_argument(
            "id must be 1-80 letters, numbers, underscores, dots or hyphens");
    }
    return v;
}

static std::string id(const J& request) { return validateIdString(request.at("id")); }

static J load(const fs::path& p) {
    std::ifstream in(p);
    if (!in) {
        throw std::runtime_error("cannot read " + p.string());
    }
    return J::parse(in);
}

static void save(const fs::path& p, const J& value) {
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    auto tmp = p;
    tmp += ".pending";
    std::ofstream out(tmp);
    out << value.dump(2) << '\n';
    out.close();
    if (!out) {
        throw std::runtime_error("cannot save manifest");
    }
    forge::renameReplacing(tmp, p);
}

static std::map<std::string, std::string> extractOverrides(const J& q) {
    std::map<std::string, std::string> ov;
    if (q.contains("params")) {
        if (!q.at("params").is_object())
            throw std::invalid_argument("params must be an object of parameter names and values");
        for (auto& [k, v] : q["params"].items()) {
            ov[k] = v.is_string() ? v.get<std::string>() : v.dump();
        }
    }
    if (q.contains("variant")) {
        ov["state"] = J(q.at("variant").get<std::string>()).dump();
    }
    return ov;
}

static J explainRecipe(const J& request) {
    std::string path = request.at("recipe");
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot open source");
    }
    std::string source((std::istreambuf_iterator<char>(file)), {});
    return forge::compileForge(source, path, extractOverrides(request));
}

static std::vector<J::json_pointer> responseFields(const J& fields) {
    if (!fields.is_array()) {
        throw std::invalid_argument("fields must be an array of JSON Pointer strings");
    }
    std::vector<J::json_pointer> pointers;
    for (const auto& field : fields) {
        pointers.emplace_back(field.get<std::string>());
    }
    return pointers;
}

static J selectedResponse(const J& response, const std::vector<J::json_pointer>& pointers) {
    J fields = J::object();
    for (const auto& pointer : pointers) {
        try {
            const auto& value = response.at(pointer);
            fields[pointer.to_string()] = value;
        } catch (const J::out_of_range&) {
            // The path is absent in this command's report.
        } catch (const J::parse_error&) {
            // A valid pointer token can still be an invalid index for this array.
        }
    }
    return {{"ok", true}, {"fields", std::move(fields)}};
}

static J process(const std::vector<std::string>& argv, int timeout = 600) {
    if (argv.empty()) {
        throw std::invalid_argument("empty process request");
    }
#if defined(_WIN32)
    // Windows: CreateProcess with stdout on a pipe; same timeout and output cap as the POSIX path.
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE readEnd = nullptr, writeEnd = nullptr;
    if (!CreatePipe(&readEnd, &writeEnd, &sa, 0)) throw std::runtime_error("pipe failed");
    SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0);
    std::wstring cmdline;
    for (const auto& arg : argv) {
        const std::wstring w = std::filesystem::path(arg).wstring();
        cmdline += L"\"";
        for (wchar_t c : w) {
            if (c == L'"') cmdline += L'\\';
            cmdline += c;
        }
        cmdline += L"\" ";
    }
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = writeEnd;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const BOOL started = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    CloseHandle(writeEnd);
    if (!started) {
        CloseHandle(readEnd);
        throw std::runtime_error("cannot launch process");
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
    std::string output;
    bool exited = false, closed = false;
    DWORD exitCode = DWORD(-1);
    while (!exited || !closed) {
        if (std::chrono::steady_clock::now() > deadline) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
            CloseHandle(readEnd);
            throw std::runtime_error("stage timed out; inspect its dispatch record before retrying a paid stage");
        }
        if (!closed) {
            DWORD avail = 0;
            if (!PeekNamedPipe(readEnd, nullptr, 0, nullptr, &avail, nullptr)) {
                closed = true;
            } else if (avail > 0) {
                char buffer[8192];
                DWORD n = 0;
                if (!ReadFile(readEnd, buffer, std::min<DWORD>(avail, DWORD(sizeof(buffer))), &n, nullptr) || n == 0) closed = true;
                else if (output.size() < 4 * 1024 * 1024) output.append(buffer, size_t(n));
                continue;
            }
        }
        if (!exited && WaitForSingleObject(pi.hProcess, 50) == WAIT_OBJECT_0) {
            exited = true;
            GetExitCodeProcess(pi.hProcess, &exitCode);
        }
    }
    CloseHandle(readEnd);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    J result = {{"exit_code", int(exitCode)}, {"stdout", output}};
#else
    int fd[2];
    if (pipe(fd)) {
        throw std::runtime_error("pipe failed");
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, fd[0]);
    posix_spawn_file_actions_addclose(&actions, fd[1]);
    std::vector<char*> args;
    for (auto& s : argv) {
        args.push_back(const_cast<char*>(s.c_str()));
    }
    args.push_back(nullptr);
    pid_t pid{};
    int error = posix_spawnp(&pid, args[0], &actions, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fd[1]);
    if (error) {
        close(fd[0]);
        throw std::runtime_error("cannot launch process");
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
    std::string output;
    int status = 0;
    bool exited = false, closed = false;
    while (!exited || !closed) {
        if (std::chrono::steady_clock::now() > deadline) {
            kill(pid, SIGTERM);
            for (int w = 0; w < 10; w++) {
                if (waitpid(pid, &status, WNOHANG) == pid) {
                    exited = true;
                    break;
                }
                usleep(20000);
            }
            if (!exited) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
            }
            close(fd[0]);
            throw std::runtime_error(
                "stage timed out; inspect its dispatch record before retrying a paid stage");
        }
        pollfd pfd{fd[0], POLLIN | POLLHUP, 0};
        if (!closed && poll(&pfd, 1, 50) > 0) {
            char buffer[8192];
            ssize_t n = read(fd[0], buffer, sizeof(buffer));
            if (n <= 0) {
                closed = true;
            } else if (output.size() < 4 * 1024 * 1024) {
                output.append(buffer, size_t(n));
            }
        }
        if (!exited) {
            pid_t wp = waitpid(pid, &status, WNOHANG);
            if (wp == pid || wp < 0) {
                exited = true;
            }
        }
    }
    close(fd[0]);
    J result = {{"exit_code", WIFEXITED(status) ? WEXITSTATUS(status) : -1}, {"stdout", output}};
#endif
    try {
        result["result"] = J::parse(output);
    } catch (...) {
        auto end = output.find_last_not_of("\r\n ");
        if (end != std::string::npos) {
            auto line = output.rfind('\n', end);
            try {
                result["result"] =
                    J::parse(output.substr(line == std::string::npos ? 0 : line + 1,
                                           end - (line == std::string::npos ? 0 : line + 1) + 1));
            } catch (...) {
            }
        }
    }
    return result;
}

static J glb(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    uint32_t header[5]{};
    in.read(reinterpret_cast<char*>(header), 20);
    if (!in || header[0] != 0x46546c67 || header[1] != 2 || header[3] > 64 * 1024 * 1024 ||
        header[4] != 0x4e4f534a) {
        throw std::invalid_argument("expected GLB 2.0 with bounded JSON chunk");
    }
    std::string body(header[3], ' ');
    in.read(body.data(), body.size());
    J root = J::parse(body);
    J clips = J::array(), bones = J::array();
    for (auto& a : root.value("animations", J::array())) {
        clips.push_back(
            {{"name", a.value("name", "")}, {"channels", a.value("channels", J::array()).size()}});
    }
    for (auto& skin : root.value("skins", J::array())) {
        for (auto& bone : skin.value("joints", J::array())) {
            auto i = bone.get<size_t>();
            bones.push_back(root.at("nodes").at(i).value("name", std::to_string(i)));
        }
    }
    return {{"path", fs::absolute(path).string()},
            {"bytes", fs::file_size(path)},
            {"meshes", root.value("meshes", J::array()).size()},
            {"materials", root.value("materials", J::array()).size()},
            {"skins", root.value("skins", J::array()).size()},
            {"bones", bones},
            {"animations", clips}};
}

static fs::path nextTake(fs::path path) {
    if (!fs::exists(path)) {
        return path;
    }
    for (int i = 2; i < 10000; i++) {
        auto candidate = path.parent_path() / (path.stem().string() + "-" + std::to_string(i) +
                                               path.extension().string());
        if (!fs::exists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("too many saved preview takes");
}

static int integerArgument(const std::string& value, const std::string& option) {
    int parsed;
    const char* first = value.data();
    const char* end = first + value.size();
    if (first != end && *first == '+' && first + 1 != end && first[1] >= '0' && first[1] <= '9') ++first;
    auto result = std::from_chars(first, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument(option + " requires an integer");
    return parsed;
}

static double finiteArgument(const std::string& value, const std::string& option) {
    const auto error = option + " requires a finite number";
    size_t used = 0;
    double number;
    try {
        number = std::stod(value, &used);
    } catch (const std::logic_error&) {
        throw std::invalid_argument(error);
    }
    if (used != value.size() || !std::isfinite(number)) throw std::invalid_argument(error);
    return number;
}

static uint32_t requestedBakeResolution(const J& value) {
    // Preserve the accepted atlas range. The native texture baker fits it to 128–4096.
    if (!value.is_number_integer() || value < 0 || value > 8192 || (value > 0 && value < 64))
        throw std::invalid_argument("bake resolution must be 0 (automatic) or an integer from 64 to 8192");
    return value.get<uint32_t>();
}

static J runBundleFull(const J& q) {
    std::string source = q.at("recipe");
    fs::path out = q.value(
        "out",
        (fs::absolute(source).parent_path() / "forge-bundle" / fs::path(source).stem()).string());
    bool buildVariants = q.value("all_variants", true);
    uint32_t requestedRes = requestedBakeResolution(q.value("bake_resolution", J(0)));
    auto [manifest, baseResult] = forge::exportBundleWithBase(
        source, out.string(), q.value("cache_directory", ""), buildVariants, extractOverrides(q));
#ifdef FORGE_PREVIEW
    manifest["impostor"] = forge::renderImpostorAtlas(baseResult, (out / "impostor").string());
    std::vector<forge::Mesh> mergedParts;
    const forge::SourceTexturedMesh* reprojPtr = nullptr;
    for (const auto& outName : baseResult.outputs) {
        const auto& outAsset = baseResult.assets.at(outName);
        mergedParts.push_back(outAsset.mesh);
        if (!reprojPtr && outAsset.reprojectSource && outAsset.reprojectSource->hasTexture()) {
            reprojPtr = outAsset.reprojectSource.get();
        }
    }
    forge::Mesh merged = forge::combineDisjointMeshes(mergedParts);
    std::map<std::string, forge::LayeredMaterialDef> customMats;
    if (baseResult.recipe.contains("materials") && baseResult.recipe["materials"].is_object()) {
        for (auto& [mName, mJson] : baseResult.recipe["materials"].items()) {
            customMats[mName] = forge::layeredMaterialFromJSON(mJson);
        }
    }
    double texelDensity = 512.0;
    if (baseResult.report.contains("style_lint") &&
        baseResult.report["style_lint"].contains("texel_density_target_px_per_m")) {
        texelDensity =
            baseResult.report["style_lint"]["texel_density_target_px_per_m"].get<double>();
    }
    uint32_t bakeRes = forge::effectiveBakeResolution(merged, requestedRes, texelDensity);
    auto unwrapped = forge::unwrapMeshUV(merged, bakeRes, 6);
    auto baked = forge::bakeRaytracedPBR(unwrapped, merged, (out / "textures").string(),
                                         requestedRes, 48,
                                         customMats, reprojPtr, texelDensity);
    fs::path pbrGlb = out / "baked_pbr.glb";
    forge::writeBakedPBRGLB(unwrapped, baked.baseColorPNG, baked.normalPNG, baked.ormPNG,
                            pbrGlb.string(), true, baked.emissivePNG);
    manifest["pbr_bake"] = baked.report;
    manifest["pbr_bake"]["baked_glb"] = pbrGlb.string();
    save(out / "bundle.json", manifest);
#endif
    return manifest;
}

static double wristLimitArgument(const std::string& argument) {
    size_t used = 0;
    double value = std::stod(argument, &used);
    if (used != argument.size() || !std::isfinite(value) || value <= 0 || value > 180)
        throw std::invalid_argument(
            "max wrist bend must be greater than 0 and at most 180 degrees");
    return value;
}

static J runRetargetCLI(const std::string& targetPath, const std::string& sourcePath,
                        const std::string& outGlbPath, const std::string& clipName, bool lockFeet,
                        double wristLimit) {
    auto targetRig = forge::loadRiggedGLB(targetPath);
    forge::RetargetOptions opts;
    opts.clipName = clipName;
    opts.lockFeet = lockFeet;
    opts.maxWristBendDeg = wristLimit;
    auto ret = forge::retargetAnimation(targetRig, sourcePath, opts);
    J publication = forge::publishRetargetGLB(targetPath, forge::motionSourceAsGLB(sourcePath), ret,
                                              outGlbPath);
    return {{"schema", "forge.retarget/1"},
            {"target_glb", fs::absolute(targetPath).string()},
            {"source_glb", fs::absolute(sourcePath).string()},
            {"output_glb", fs::absolute(outGlbPath).string()},
            {"clip", publication.at("clip")},
            {"animation_export", publication},
            {"ok", publication.at("published")},
            {"duration_seconds", ret.clip.durationSeconds},
            {"frames", ret.clip.frames.size()},
            {"quality",
             {{"mapped_humanoid_bones", ret.quality.mappedHumanoidBones},
              {"mapped_joints", ret.quality.mappedJoints},
              {"max_foot_skate_m", ret.quality.maxFootSkateM},
              {"max_floor_penetration_m", ret.quality.maxFloorPenetrationM},
              {"max_angular_jump_deg", ret.quality.maxAngularJumpDeg},
              {"max_grip_error_m", ret.quality.maxGripErrorM},
              {"wrist_bend", ret.quality.wristBend},
              {"valid", ret.quality.valid},
              {"hint", ret.quality.hint}}}};
}

static J runDiffCommand(const std::string& fileA, const std::string& fileB,
                        const std::string& outDir, const std::string& cacheDir = "") {
    auto before = forge::buildRecipe(fileA, cacheDir);
    auto after = forge::buildRecipe(fileB, cacheDir);
#ifdef FORGE_PREVIEW
    if (!outDir.empty()) {
        return forge::diffVisual(before, after, outDir);
    }
#endif
    J rep = forge::diffRecipes(before, after);
    if (!outDir.empty()) {
        save(fs::absolute(outDir) / "diff.json", rep);
    }
    return rep;
}

static J runRegistryAdd(const std::string& recipePath, const std::string& registryDir) {
    fs::path regDir =
        registryDir.empty() ? fs::current_path() / ".forge-registry" : fs::absolute(registryDir);
    auto built = forge::buildRecipe(recipePath);
#ifdef FORGE_PREVIEW
    if (!built.report.value("spatial_pass", true))
        throw std::runtime_error("cannot register asset failing spatial assertions: " + recipePath);
    // Check the existing format before changing its previews. Upsert rechecks under the writer lock.
    forge::validateRegistry(regDir.string());
    std::string assetName = built.recipe.value("asset", fs::path(recipePath).stem().string());
    fs::path thumbDir = regDir / "thumbnails" / assetName;
    fs::create_directories(thumbDir);
    forge::DirectoryLock thumbnailLock(thumbDir);
    forge::inspectVisual(built, thumbDir.string(), {"clay"});
    return forge::indexAssetInRegistry(built, recipePath, regDir.string(),
                                       (thumbDir / "clay_three_quarter.png").string());
#else
    return forge::indexAssetInRegistry(built, recipePath, regDir.string(), "");
#endif
}

static J runRecipe(const J& q) {
    std::string source = q.at("recipe");
    auto overrides = extractOverrides(q);
    auto result = forge::buildRecipe(source, q.value("cache_directory", ""), {}, overrides, false);
    fs::path out = q.value(
        "out",
        (fs::absolute(source).parent_path() / "forge-output" / fs::path(source).stem()).string());
    forge::exportRecipe(result, out.string());
    J report = result.report;
    report["output_directory"] = fs::absolute(out).string();
    report["execution"] = J::array();
#ifdef FORGE_PREVIEW
    for (auto& action : result.recipe.value("actions", J::array())) {
        if (action.at("kind") == "inspect") {
            auto modes = action.value("modes", std::vector<std::string>{});
            report["execution"].push_back(
                forge::inspectVisual(result, nextTake(out / "inspection").string(), modes));
        } else if (action.at("kind") == "capture") {
            std::string mode = action.at("mode");
            int fps = action.value("fps", 30);
            double duration = action.value("duration", 3.0);
            bool loopClip = action.value("loop", false);
            if (!std::isfinite(duration) || duration <= 0 || duration > 120 || fps < 1 ||
                fps > 120) {
                throw std::invalid_argument("capture needs duration 0-120s and fps 1-120");
            }
            int frames = int(std::round(duration * fps));
            std::function<forge::RecipeResult(double)> sample;
            if (mode == "animation") {
                if (result.report.at("animated_outputs").empty()) {
                    throw std::invalid_argument("animation capture requires a shown output driven "
                                                "by an animated clip, gait, secondary_motion or bio_entity");
                }
                std::string cacheDir = q.value("cache_directory", "");
                sample = [source, cacheDir, overrides, loopClip](double t) {
                    return forge::buildRecipe(source, cacheDir, t, overrides, loopClip);
                };
            }
            report["execution"].push_back(forge::capturePreview(
                result, nextTake(out / (mode + ".mp4")).string(), frames, fps, mode, sample,
                action.value("follow", false)));
        }
    }
#else
    if (!result.recipe.value("actions", J::array()).empty()) {
        throw std::runtime_error("native GPU preview requires the Mac build");
    }
#endif
    save(out / "run.json", report);
    return report;
}

static J buildGame(const fs::path& source, const fs::path& output) {
#ifdef FORGE_WITH_GAME
    const auto program = forge::game::compilePackage(source, output);
    return {{"ok", true}, {"game", program.name}, {"output", output.string()}};
#else
    (void)source; (void)output;
    throw std::invalid_argument("game module is not enabled in this build");
#endif
}

static J impactTimeline(const J& request, bool compare) {
#ifdef FORGE_WITH_IMPACT
    const auto after = forge::impact::load(request.at("recipe").get<std::string>());
    if (!compare) {
        auto description = forge::impact::describe(after);
        description["ok"] = true;
        return description;
    }

    const auto fpsValue = request.value("fps", J(60));
    if (!fpsValue.is_number_integer() || fpsValue < 1 || fpsValue > 240)
        throw std::invalid_argument("impact comparison fps must be an integer from 1 to 240");
    const int fps = fpsValue.get<int>();
    std::optional<forge::impact::Recipe> before;
    double end = after.beats.back().atSeconds;
    if (request.contains("before")) {
        before = forge::impact::load(request.at("before").get<std::string>());
        end = std::max(end, before->beats.back().atSeconds);
    }
    const double endFrame = std::ceil(end * fps);
    if (endFrame > 10000)
        throw std::invalid_argument("impact comparison exceeds 10000 frames; use a lower fps");

    std::set<std::string> channels;
    auto collectChannels = [&](const forge::impact::Recipe& recipe) {
        for (const auto& beat : recipe.beats)
            for (const auto& channel : beat.channels)
                channels.insert(channel.first);
    };
    collectChannels(after);
    if (before) collectChannels(*before);

    auto frameState = [&](const forge::impact::Recipe* recipe, double previous, double now) {
        const auto state = recipe ? forge::impact::sample(*recipe, now)
                                  : forge::impact::Sample{now, 0, 0};
        J cues = J::array();
        if (recipe) {
            for (const auto& beat : forge::impact::crossedBeats(*recipe, previous, now)) {
                if (!beat.cue.empty())
                    cues.push_back({{"name", beat.cue}, {"at_s", beat.atSeconds}});
            }
        }
        J values = J::object();
        for (const auto& name : channels)
            values[name] = recipe ? forge::impact::sampleChannel(*recipe, name, now) : 0.;
        return J{{"motion_s", state.motionSeconds}, {"material", state.material},
                 {"debris", state.debris}, {"channels", std::move(values)}, {"cues", std::move(cues)}};
    };

    J frames = J::array();
    for (int frame = -1; frame <= static_cast<int>(endFrame) + 1; ++frame) {
        const double now = double(frame) / fps;
        const double previous = double(frame - 1) / fps;
        frames.push_back({{"frame", frame}, {"elapsed_s", now},
                          {"before", frameState(before ? &*before : nullptr, previous, now)},
                          {"after", frameState(&after, previous, now)}});
    }
    return {{"ok", true}, {"schema", "forge.impact.compare/1"}, {"fps", fps},
            {"before", before ? J(before->name) : J(nullptr)}, {"after", after.name},
            {"frames", std::move(frames)}};
#else
    (void)request; (void)compare;
    throw std::invalid_argument("impact module is not enabled in this build");
#endif
}

#ifdef __APPLE__
static J referenceDecompose(const J& request) {
    forge::ReferenceDecomposeOptions opts;
    opts.depthModel = request.value("depth_model", "");
    opts.lineModel = request.value("line_model", "");
    opts.writeFinisherPasses = request.value("finisher", true);
    const bool hasImage = request.contains("image");
    const bool hasBoard = request.contains("board_path") || request.contains("path");
    if (hasImage == hasBoard)
        throw std::invalid_argument("reference_decompose expects either image or board_path/path");
    if (hasImage) {
        opts.outDirectory = request.at("out_dir").get<std::string>();
        opts.prefix = request.value("prefix", "");
        return forge::decomposeReferenceImage(request.at("image").get<std::string>(), opts);
    }
    const std::string boardPath =
        request.contains("board_path") ? request.at("board_path").get<std::string>()
                                       : request.at("path").get<std::string>();
    return forge::decomposeReferenceBoard(boardPath, request.value("out", ""),
                                          request.value("passes_dir", ""), opts);
}

static J referenceTraceV2(const J& request) {
    const std::string boardPath = request.at("path").get<std::string>();
    J board = load(boardPath);
    forge::ReferenceTraceV2Options opts;
    opts.radiusPx = request.value("radius_px", 10.0);
    opts.markId = request.value("mark", "");
    return forge::reviewReferenceBoardV2(board, boardPath, opts, request.value("out", ""));
}

static J referenceProps3D(const J& request) {
    const bool inlineSpec = request.contains("spec");
    if (inlineSpec == request.contains("path"))
        throw std::invalid_argument("reference_props expects either spec or path");
    const J spec = inlineSpec ? request.at("spec") : load(request.at("path").get<std::string>());
    const std::string baseDir =
        request.contains("base_dir")
            ? request.at("base_dir").get<std::string>()
            : (inlineSpec ? fs::current_path().string()
                          : fs::absolute(request.at("path").get<std::string>())
                                .parent_path()
                                .string());
    return forge::reconstructReferenceProps3D(spec, baseDir, request.at("out").get<std::string>(),
                                              request.value("report", ""));
}

static J referenceLines(const J& request) {
    auto path = request.at("path").get<std::string>();
    J board = load(path);
    if (request.contains("checkpoints")) {
        auto checks = load(request.at("checkpoints").get<std::string>());
        board["line_checkpoints"] = checks.is_array() ? checks : checks.at("features");
    }
    if (request.contains("landmarks"))
        board["landmarks"] = load(request.at("landmarks").get<std::string>());
    return forge::reviewReferenceLines(board, path, request.value("mark", ""),
                                       request.value("radius_px", 8.0));
}
#endif

// Stage in the destination directory so readers always see a complete document.
static void writeReferenceJSON(const fs::path& dest, const J& data, bool replace) {
    if (dest.empty())
        throw std::invalid_argument("choose a path for the reference output");
    fs::create_directories(fs::absolute(dest).parent_path());
    auto staging = dest.string() + ".XXXXXX";
    if (!forge::makeUniqueFile(staging))
        throw std::runtime_error("cannot stage reference output beside " + dest.string());
    try {
        std::ofstream out(staging);
        out << data.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("cannot write reference output");
        if (replace) {
            forge::renameReplacing(staging, dest);
        } else {
            // Publish once. A second agent cannot replace a board with active corrections.
            fs::create_hard_link(staging, dest);
            fs::remove(staging);
        }
    } catch (...) {
        std::error_code ignored;
        fs::remove(staging, ignored);
        throw;
    }
}

static J referencePropose(const J& request) {
    const fs::path path = fs::absolute(request.at("path").get<std::string>()).lexically_normal();
    J board = load(path);
    forge::compileReferenceMarkup(board);
    if (request.contains("edges") == request.contains("edges_path"))
        throw std::invalid_argument("reference_propose expects edges or edges_path");
    const auto edges = request.contains("edges") ? request.at("edges")
                                                 : load(request.at("edges_path").get<std::string>());
    if (!edges.is_array())
        throw std::invalid_argument("edges must be an array of proposed owned edge marks");
    std::map<std::string, size_t> existing;
    for (size_t i = 0; i < board.at("marks").size(); ++i)
        existing.emplace(board.at("marks")[i].at("id").get<std::string>(), i);
    std::set<std::string> submitted;
    J added = J::array(), preserved = J::array();
    for (auto edge : edges) {
        const auto key = edge.at("id").get<std::string>();
        if (!submitted.insert(key).second)
            throw std::invalid_argument("duplicate submitted edge id: " + key);
        if (edge.value("kind", std::string("owned_edge")) != "owned_edge")
            throw std::invalid_argument("expected an owned_edge on " + key);
        if (auto it = existing.find(key); it != existing.end()) {
            const auto& mark = board.at("marks")[it->second];
            if (mark.at("kind") != "owned_edge" || mark.at("view") != edge.at("view"))
                throw std::invalid_argument("edge id already used by a different mark: " + key);
            preserved.push_back(key);
            continue;
        }
        edge["kind"] = "owned_edge";
        edge["status"] = "suggested";
        edge["proposed_points"] = edge.at("points");
        board["marks"].push_back(std::move(edge));
        added.push_back(key);
    }
    forge::compileReferenceMarkup(board);
    J response = {{"ok", true}, {"added", added}, {"preserved", preserved}};
    if (request.contains("out")) {
        const fs::path dest = request.at("out").get<std::string>();
        if (dest.empty())
            throw std::invalid_argument("choose an unused filename for the proposed board");
        const fs::path directory = fs::absolute(dest).parent_path().lexically_normal();
        auto rebase = [&](J& row, const char* field) {
            if (!row.contains(field) || directory == path.parent_path())
                return;
            const fs::path asset = row.at(field).get<std::string>();
            row[field] = (path.parent_path() / asset).lexically_normal().lexically_relative(directory).generic_string();
        };
        for (auto& view : board.at("views")) {
            for (auto field : {"image", "line_image", "render"})
                rebase(view, field);
            if (view.contains("passes"))
                for (auto& pass : view["passes"])
                    rebase(pass, "image");
        }
        for (auto field : {"model", "turnaround"})
            rebase(board, field);
        writeReferenceJSON(dest, board, false);
        response["path"] = fs::absolute(dest).lexically_normal().string();
    } else {
        response["source_board"] = path.string();
        response["board"] = std::move(board);
    }
    return response;
}

static J referencePlan(const J& request) {
    const bool inlineBoard = request.contains("board");
    if (inlineBoard == request.contains("path"))
        throw std::invalid_argument("reference_plan expects exactly one of board or path");
    J plan = forge::compileReferenceMarkup(
        inlineBoard ? request.at("board") : load(request.at("path").get<std::string>()));
    if (!inlineBoard)
        plan["source_board"] =
            fs::absolute(request.at("path").get<std::string>()).lexically_normal().string();
    const bool surface = request.contains("surface_contract_out");
    if (surface && request.contains("out"))
        throw std::invalid_argument("choose a plan output or a surface-contract output");
    if (surface || request.contains("out")) {
        const auto& data = surface ? plan.at("surface_contract") : plan;
        if (data.is_null())
            throw std::invalid_argument(
                "no accepted mark currently defines a calibrated surface check");
        const fs::path dest =
            request.at(surface ? "surface_contract_out" : "out").get<std::string>();
        if (dest.empty() ||
            (!inlineBoard && fs::weakly_canonical(dest) ==
                                 fs::weakly_canonical(request.at("path").get<std::string>())))
            throw std::invalid_argument("choose an output path separate from the reference board");
        writeReferenceJSON(dest, data, true);
    }
    return plan;
}

static int cli(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
        std::cout << J({{"language", "forge/0.8"},
                        {"implementation", "native C++20, Jolt Physics, meshoptimizer and Metal"},
                        {"commands",
                         {
#ifdef FORGE_PREVIEW
                          "reconstruct TURNAROUND.jpg [--details DETAILS.jpg] [--height M] "
                          "[--res N] [--out DIR]",
                          "land inspect|check|locate|capture|bundle FILE.forge [options]",
                          "compare-frames BEFORE.png AFTER.png [--region X Y W H] [--threshold 0-255] [--max-changed-fraction 0-1] [--out OVERLAY.png]",
                          "rebake INPUT.glb [--out OUT.glb] [--res N]",
#ifdef FORGE_ANATOMY
                          "anatomy parse-registry|audit-coverage|run|diff [options]",
#endif
#endif
                          "game build FILE.forge --out GAME.json",
                          "impact inspect FILE.forge",
                          "impact compare FILE.forge [--before FILE.forge] [--fps N]",
#ifdef FORGE_VIDEO
                          "impact reel BEFORE.mp4 AFTER.mp4 --out COMPARISON.mp4",
#endif
                          "cloth-cut MODEL.glb --mesh NAME --guide GUIDE.json --out EDITED.glb [--integrity CONTRACT.json]",
                          "cloth-fray MODEL.glb --mesh NAME --guide GUIDE.json --out EDITED.glb [--integrity CONTRACT.json]",
#ifdef __APPLE__
                          "reference-trace BOARD.json [--out UPDATED_BOARD.json] [--mark ID] [--radius PIXELS]",
                          "reference-props SPEC.json --out PROPS.glb [--report REPORT.json]",
                          "reference-relief MODEL.glb [--mesh NAME|auto] (--guide GUIDE.json | --auto-from IMAGE.png) --out EDITED.glb [--preset P] [--view V] [--depth-mm MM] [--integrity CONTRACT.json] [--report REPORT.json]",
                          "reference-relief-auto IMAGE.png --out GUIDE.json [--view V] [--preset P] [--width-m M] [--depth-mm MM]",
                          "reference-light-sweep MODEL.glb [--out-video SWEEP.mp4] [--out-strip STRIP.png] [--report REPORT.json] [--center X Y Z] [--ortho-width M] [--frames N] [--probe-roi X0 Y0 X1 Y1]",
                          "reference-decompose SOURCE_IMAGE --out-dir DIR [--prefix NAME] [--depth-model PATH|none] [--line-model builtin|PATH] [--no-finisher]",
                          "reference-decompose BOARD.json [--out NEW_BOARD.json] [--passes-dir DIR] [--depth-model PATH|none] [--line-model builtin|PATH] [--no-finisher]",
                          "reference-depth SOURCE_IMAGE --out RELATIVE_DEPTH.png [--model PATH]",
                          "reference-pair SOURCE_IMAGE --out LINES.png [--model builtin|PATH]",
                          "reference-lines BOARD.json [--mark ID] [--radius PIXELS] [--checkpoints FILE] [--landmarks FILE]",
#endif
                          "reference-propose BOARD.json EDGES.json [--out NEW_BOARD.json]",
                          "reference-plan BOARD.json [--out PLAN.json | --surface-contract CHECKS.json]",
                          "surface-audit MODEL.glb [--contract FILE.json] [--json]",
                          "motion-check MODEL.glb --clip NAME [--max-wrist-bend DEG]",
                          "fbx-to-glb MOTION.fbx OUT.glb [--clip NAME]",
                          "motion-index CATALOG.json OUT.fmm [--threads N]",
                          "skin-relax MODEL.glb OUT.glb [--cliff 0.45] [--rings 2] [--iterations 8] [--rounds 3]",
                          "retarget TARGET.glb SOURCE.glb [--out OUT.glb] [--clip NAME]",
                          "check FILE.forge [--param K=V] [--variant NAME]",
                          "build FILE.forge [--out DIR] [--param K=V] [--variant NAME]",
                          "run FILE.forge [--out DIR] [--param K=V] [--variant NAME]",
                          "bundle FILE.forge [--out DIR] [--no-variants]",
                          "diff BEFORE.forge AFTER.forge [--out DIR]",
                          "registry add FILE.forge [--registry DIR]",
                          "registry query [--role R] [--style S] [--tag T] [--socket SK] "
                          "[--max-tris N] [--registry DIR]",
                          "mcp [--list-tools] [--gltf-validator PATH]",
                          "explain FILE.forge"}},
                        {"reference", std::string(FORGE_SOURCE_DIR) + "/LANGUAGE.md"},
                        {"transport", "JSON lines when called without arguments"}})
                         .dump(2)
                  << std::endl;
        return 0;
    }

    std::string command = argv[1];
    if (command == "reference-relief-auto") {
        if (argc < 5)
            throw std::invalid_argument(
                "Usage: reference-relief-auto IMAGE.png --out GUIDE.json [--view V] [--preset P] "
                "[--width-m M] [--depth-mm MM]");
        const std::string imgPath = argv[2];
        std::string outPath, viewId = "front", preset = "ashlar_masonry";
        double widthM = 2.0, depthMm = 14.0;
        for (int i = 3; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--out")
                outPath = argv[i + 1];
            else if (flag == "--view")
                viewId = argv[i + 1];
            else if (flag == "--preset")
                preset = argv[i + 1];
            else if (flag == "--width-m")
                widthM = finiteArgument(argv[i + 1], flag);
            else if (flag == "--depth-mm")
                depthMm = finiteArgument(argv[i + 1], flag);
            else
                throw std::invalid_argument("Unknown reference-relief-auto option " + flag);
        }
        if (outPath.empty())
            throw std::invalid_argument("reference-relief-auto requires --out GUIDE.json");
        const J guide = forge::discoverReferenceReliefGuide(
            imgPath, {{"width_m", widthM}},
            {{"view", viewId}, {"preset", preset}, {"depth_mm", depthMm}});
        save(outPath, guide);
        std::cout << J{{"ok", true},
                       {"out", fs::absolute(outPath).string()},
                       {"discovered_cells", guide.at("discovered_cells")}}
                         .dump(2)
                  << '\n';
        return 0;
    }
    if (command == "reference-relief") {
        if (argc < 7)
            throw std::invalid_argument(
                "Usage: reference-relief MODEL.glb [--mesh NAME|auto] (--guide GUIDE.json | "
                "--auto-from IMAGE.png) --out EDITED.glb [--preset P] [--view V] [--depth-mm MM] "
                "[--integrity CONTRACT.json] [--report REPORT.json]");
        const std::string modelPath = argv[2];
        std::string meshName = "auto", guidePath, autoFromImg, outPath, integrityPath, reportPath;
        std::string viewId = "front", preset = "ashlar_masonry";
        double depthMm = 14.0;
        for (int i = 3; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--mesh")
                meshName = argv[i + 1];
            else if (flag == "--guide")
                guidePath = argv[i + 1];
            else if (flag == "--auto-from")
                autoFromImg = argv[i + 1];
            else if (flag == "--out")
                outPath = argv[i + 1];
            else if (flag == "--view")
                viewId = argv[i + 1];
            else if (flag == "--preset")
                preset = argv[i + 1];
            else if (flag == "--depth-mm")
                depthMm = finiteArgument(argv[i + 1], flag);
            else if (flag == "--integrity")
                integrityPath = argv[i + 1];
            else if (flag == "--report")
                reportPath = argv[i + 1];
            else
                throw std::invalid_argument("Unknown reference-relief option " + flag);
        }
        if ((guidePath.empty() == autoFromImg.empty()) || outPath.empty())
            throw std::invalid_argument(
                "reference-relief requires (--guide GUIDE.json | --auto-from IMAGE.png) and --out");
        J guide;
        std::string baseDir;
        if (!guidePath.empty()) {
            guide = load(guidePath);
            baseDir = fs::absolute(guidePath).parent_path().string();
        } else {
            const auto b = forge::restBoundsGLB(modelPath);
            const double wM = std::max(0.1, b.maximum.x - b.minimum.x);
            const J bounds = {{"width_m", wM},
                              {"center_m", {0.5 * (b.minimum.x + b.maximum.x),
                                            0.5 * (b.minimum.y + b.maximum.y),
                                            0.5 * (b.minimum.z + b.maximum.z)}}};
            guide = forge::discoverReferenceReliefGuide(
                autoFromImg, bounds,
                {{"view", viewId}, {"preset", preset}, {"depth_mm", depthMm}});
            baseDir = fs::absolute(autoFromImg).parent_path().string();
        }
        const J res = forge::applyReferenceReliefGLB(modelPath, meshName, guide, outPath, baseDir,
                                                     integrityPath, reportPath);
        std::cout << res.dump(2) << '\n';
        return res.value("ok", false) ? 0 : 2;
    }
    if (command == "reference-garment") {
        if (argc < 7)
            throw std::invalid_argument(
                "Usage: reference-garment MODEL.glb --guide GUIDE.json --out EDITED.glb "
                "[--integrity CONTRACT.json] [--report REPORT.json]");
        const std::string modelPath = argv[2];
        std::string guidePath, outPath, integrityPath, reportPath;
        for (int i = 3; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--guide")
                guidePath = argv[i + 1];
            else if (flag == "--out")
                outPath = argv[i + 1];
            else if (flag == "--integrity")
                integrityPath = argv[i + 1];
            else if (flag == "--report")
                reportPath = argv[i + 1];
            else
                throw std::invalid_argument("Unknown reference-garment option " + flag);
        }
        if (guidePath.empty() || outPath.empty())
            throw std::invalid_argument("reference-garment requires --guide GUIDE.json and --out");
        const J guide = load(guidePath);
        const std::string baseDir = fs::absolute(guidePath).parent_path().string();
        const J res = forge::applyReferenceGarmentGLB(modelPath, guide, outPath, baseDir,
                                                      integrityPath, reportPath);
        std::cout << res.dump(2) << '\n';
        return res.value("ok", false) ? 0 : 2;
    }
#ifdef FORGE_PREVIEW
    if (command == "reference-garment-check") {
        if (argc < 3)
            throw std::invalid_argument(
                "Usage: reference-garment-check MODEL.glb [--before BEFORE.glb] [--out-video "
                "CHECK.mp4] [--out-strip STRIP.png] [--out-posed POSED.glb] [--report REPORT.json] "
                "[--lift-side left|right] [--lift-angle DEG] [--center X Y Z] [--ortho-width M] "
                "[--width W] [--height H] [--frames N] [--fps FPS]");
        forge::GarmentCheckOptions opts;
        opts.glbPath = argv[2];
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            auto need = [&](int k) {
                if (i + k >= argc)
                    throw std::invalid_argument("Missing value(s) for " + flag);
            };
            if (flag == "--before") {
                need(1);
                opts.beforeGlbPath = argv[++i];
            } else if (flag == "--out-video" || flag == "--out") {
                need(1);
                opts.outVideoPath = argv[++i];
            } else if (flag == "--out-strip") {
                need(1);
                opts.outStripPath = argv[++i];
            } else if (flag == "--out-posed") {
                need(1);
                opts.outPosedGlbPath = argv[++i];
            } else if (flag == "--report") {
                need(1);
                opts.outReportPath = argv[++i];
            } else if (flag == "--lift-side") {
                need(1);
                opts.liftSide = argv[++i];
            } else if (flag == "--lift-angle") {
                need(1);
                opts.liftAngleDeg = finiteArgument(argv[++i], flag);
            } else if (flag == "--center") {
                need(3);
                opts.centerM = {finiteArgument(argv[i + 1], flag),
                                finiteArgument(argv[i + 2], flag),
                                finiteArgument(argv[i + 3], flag)};
                i += 3;
            } else if (flag == "--ortho-width") {
                need(1);
                opts.orthoWidthM = finiteArgument(argv[++i], flag);
            } else if (flag == "--width") {
                need(1);
                opts.width = int(integerArgument(argv[++i], flag));
            } else if (flag == "--height") {
                need(1);
                opts.height = int(integerArgument(argv[++i], flag));
            } else if (flag == "--frames") {
                need(1);
                opts.frames = int(integerArgument(argv[++i], flag));
            } else if (flag == "--fps") {
                need(1);
                opts.fps = int(integerArgument(argv[++i], flag));
            } else {
                throw std::invalid_argument("Unknown reference-garment-check option " + flag);
            }
        }
        const J res = forge::renderGarmentArticulationCheck(opts);
        std::cout << res.dump(2) << '\n';
        return res.value("ok", false) ? 0 : 2;
    }
    if (command == "reference-light-sweep") {
        if (argc < 3)
            throw std::invalid_argument(
                "Usage: reference-light-sweep MODEL.glb [--out-video SWEEP.mp4] [--out-strip "
                "STRIP.png] [--report REPORT.json] [--center X Y Z] [--toward X Y Z] "
                "[--ortho-width M] [--width W] [--height H] [--frames N] [--fps FPS] "
                "[--probe-roi X0 Y0 X1 Y1]");
        forge::RakingLightSweepOptions opts;
        opts.glbPath = argv[2];
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            auto need = [&](int k) {
                if (i + k >= argc)
                    throw std::invalid_argument("Missing value(s) for " + flag);
            };
            if (flag == "--out-video" || flag == "--out") {
                need(1);
                opts.outVideoPath = argv[++i];
            } else if (flag == "--out-strip") {
                need(1);
                opts.outStripPath = argv[++i];
            } else if (flag == "--report") {
                need(1);
                opts.outReportPath = argv[++i];
            } else if (flag == "--center") {
                need(3);
                opts.centerM = {finiteArgument(argv[i + 1], flag),
                                finiteArgument(argv[i + 2], flag),
                                finiteArgument(argv[i + 3], flag)};
                i += 3;
            } else if (flag == "--toward") {
                need(3);
                opts.towardCamera = {finiteArgument(argv[i + 1], flag),
                                     finiteArgument(argv[i + 2], flag),
                                     finiteArgument(argv[i + 3], flag)};
                i += 3;
            } else if (flag == "--ortho-width") {
                need(1);
                opts.orthoWidthM = finiteArgument(argv[++i], flag);
            } else if (flag == "--width") {
                need(1);
                opts.width = int(integerArgument(argv[++i], flag));
            } else if (flag == "--height") {
                need(1);
                opts.height = int(integerArgument(argv[++i], flag));
            } else if (flag == "--frames") {
                need(1);
                opts.frames = int(integerArgument(argv[++i], flag));
            } else if (flag == "--fps") {
                need(1);
                opts.fps = int(integerArgument(argv[++i], flag));
            } else if (flag == "--probe-roi") {
                need(4);
                opts.hasProbeROI = true;
                opts.probeROIPx = {int(integerArgument(argv[i + 1], flag)),
                                   int(integerArgument(argv[i + 2], flag)),
                                   int(integerArgument(argv[i + 3], flag)),
                                   int(integerArgument(argv[i + 4], flag))};
                i += 4;
            } else {
                throw std::invalid_argument("Unknown reference-light-sweep option " + flag);
            }
        }
        const J res = forge::renderRakingLightClaySweep(opts);
        std::cout << res.dump(2) << '\n';
        return res.value("ok", false) ? 0 : 2;
    }
#endif
#ifdef __APPLE__
    if (command == "reference-trace") {
        if (argc < 3)
            throw std::invalid_argument("Usage: reference-trace BOARD.json [--out "
                                        "UPDATED_BOARD.json] [--mark ID] [--radius PIXELS]");
        J request = {{"path", argv[2]}};
        for (int i = 3; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--out")
                request["out"] = argv[i + 1];
            else if (flag == "--mark")
                request["mark"] = argv[i + 1];
            else if (flag == "--radius")
                request["radius_px"] = finiteArgument(argv[i + 1], flag);
            else
                throw std::invalid_argument("Unknown reference-trace option " + flag);
        }
        std::cout << referenceTraceV2(request).dump(2) << '\n';
        return 0;
    }
    if (command == "reference-props") {
        if (argc < 5)
            throw std::invalid_argument(
                "Usage: reference-props SPEC.json --out PROPS.glb [--report REPORT.json]");
        J request = {{"path", argv[2]}};
        for (int i = 3; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--out")
                request["out"] = argv[i + 1];
            else if (flag == "--report")
                request["report"] = argv[i + 1];
            else
                throw std::invalid_argument("Unknown reference-props option " + flag);
        }
        if (!request.contains("out"))
            throw std::invalid_argument("reference-props requires --out PROPS.glb");
        const J res = referenceProps3D(request);
        std::cout << res.dump(2) << '\n';
        return res.value("ok", false) ? 0 : 2;
    }
    if (command == "reference-decompose") {
        if (argc < 3)
            throw std::invalid_argument(
                "Usage: reference-decompose (SOURCE_IMAGE --out-dir DIR | BOARD.json [--out "
                "NEW_BOARD.json] [--passes-dir DIR]) [--prefix NAME] [--depth-model PATH|none] "
                "[--line-model builtin|PATH] [--no-finisher]");
        const fs::path primary = argv[2];
        const bool isBoard = primary.extension() == ".json";
        J request = isBoard ? J{{"board_path", primary.string()}} : J{{"image", primary.string()}};
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--no-finisher") {
                request["finisher"] = false;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            const std::string val = argv[++i];
            if (flag == "--out-dir")
                request["out_dir"] = val;
            else if (flag == "--out")
                request["out"] = val;
            else if (flag == "--passes-dir")
                request["passes_dir"] = val;
            else if (flag == "--prefix")
                request["prefix"] = val;
            else if (flag == "--depth-model")
                request["depth_model"] = val;
            else if (flag == "--line-model")
                request["line_model"] = val;
            else
                throw std::invalid_argument("Unknown reference-decompose option " + flag);
        }
        if (!isBoard && !request.contains("out_dir"))
            throw std::invalid_argument("Single-image reference-decompose requires --out-dir DIR");
        std::cout << referenceDecompose(request).dump(2) << '\n';
        return 0;
    }
    if (command == "reference-pair" || command == "reference-depth") {
        if ((argc != 5 && argc != 7) || std::string(argv[3]) != "--out" ||
            (argc == 7 && std::string(argv[5]) != "--model"))
            throw std::invalid_argument("Usage: " + command + " SOURCE_IMAGE --out OUTPUT.png [--model MODEL]");
        const auto generate = command == "reference-depth" ? forge::generateReferenceDepth
                                                           : forge::generateReferencePair;
        std::cout << generate(argv[2], argv[4], argc == 7 ? argv[6] : "").dump() << '\n';
        return 0;
    }
    if (command == "reference-lines") {
        if (argc < 3)
            throw std::invalid_argument("Usage: reference-lines BOARD.json [--mark ID] [--radius "
                                        "PIXELS] [--checkpoints FILE] [--landmarks FILE]");
        J request = {{"path", argv[2]}};
        for (int i = 3; i < argc; i += 2) {
            std::string flag = argv[i];
            if (i + 1 == argc)
                throw std::invalid_argument("Missing value for " + flag);
            if (flag == "--mark")
                request["mark"] = argv[i + 1];
            else if (flag == "--checkpoints" || flag == "--landmarks")
                request[flag.substr(2)] = argv[i + 1];
            else if (flag == "--radius")
                request["radius_px"] = J::parse(argv[i + 1]).get<double>();
            else
                throw std::invalid_argument("Unknown reference-lines option " + flag);
        }
        std::cout << referenceLines(request).dump() << '\n';
        return 0;
    }
#endif
    if (command == "reference-propose") {
        if ((argc != 4 && argc != 6) || (argc == 6 && std::string(argv[4]) != "--out"))
            throw std::invalid_argument("Usage: reference-propose BOARD.json EDGES.json [--out NEW_BOARD.json]");
        J request = {{"path", argv[2]}, {"edges_path", argv[3]}};
        if (argc == 6)
            request["out"] = argv[5];
        std::cout << referencePropose(request).dump() << '\n';
        return 0;
    }
    if (command == "reference-plan") {
        if (argc != 3 && argc != 5)
            throw std::invalid_argument("Usage: forge-ultimate reference-plan BOARD.json [--out "
                                        "PLAN.json | --surface-contract CHECKS.json]");
        J request = {{"path", argv[2]}};
        if (argc == 5) {
            const std::string option = argv[3];
            if (option != "--out" && option != "--surface-contract")
                throw std::invalid_argument("unknown reference-plan output option");
            request[option == "--out" ? "out" : "surface_contract_out"] = argv[4];
        }
        std::cout << referencePlan(request).dump(2) << '\n';
        return 0;
    }
    if (command == "impact") {
        const std::string op = argc > 2 ? argv[2] : "";
#ifdef FORGE_VIDEO
        if (op == "reel") {
            if (argc != 7 || std::string(argv[5]) != "--out")
                throw std::invalid_argument("Usage: forge impact reel BEFORE.mp4 AFTER.mp4 --out COMPARISON.mp4");
            #ifdef FORGE_WITH_IMPACT
            std::cout << forge::impact::makeReel(argv[3], argv[4], argv[6]).dump(2) << '\n';
#else
            throw std::invalid_argument("impact module not enabled");
#endif
            return 0;
        }
#endif
        if (argc < 4 || (op != "inspect" && op != "compare"))
            throw std::invalid_argument("Use impact inspect FILE.forge or impact compare FILE.forge [--before FILE.forge] [--fps N]");
        J request = {{"recipe", argv[3]}};
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (op == "compare" && flag == "--before" && i + 1 < argc)
                request["before"] = argv[++i];
            else if (op == "compare" && flag == "--fps" && i + 1 < argc)
                request["fps"] = integerArgument(argv[++i], flag);
            else
                throw std::invalid_argument("unknown or incomplete impact option: " + flag);
        }
        std::cout << impactTimeline(request, op == "compare").dump(2) << '\n';
        return 0;
    }
#ifdef FORGE_PREVIEW
    if (command == "compare-frames") {
        if (argc < 4) throw std::invalid_argument("compare-frames requires two PNG paths");
        J request = {{"before", argv[2]}, {"after", argv[3]}};
        for (int i = 4; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--region" && i + 4 < argc) {
                J region = J::array();
                for (int j = 0; j < 4; ++j) region.push_back(J::parse(argv[++i]));
                request["region"] = std::move(region);
            } else if (flag == "--out" && i + 1 < argc) {
                request["out"] = argv[++i];
            } else if ((flag == "--threshold" || flag == "--max-changed-fraction") && i + 1 < argc) {
                request[flag == "--threshold" ? "threshold" : "max_changed_fraction"] = J::parse(argv[++i]);
            } else {
                throw std::invalid_argument("unknown or incomplete compare-frames option: " + flag);
            }
        }
        const auto result = forge::compareFrames(request);
        std::cout << result.dump(2) << std::endl;
        return result.at("ok").get<bool>() ? 0 : 2;
    }
    if (command == "land")
        #ifdef FORGE_WITH_LAND
        return forge::land::runLand(argc - 2, argv + 2);
#else
        throw std::invalid_argument("land module not enabled");
#endif
#endif
    if (command == "game") {
        if (argc != 6 || std::string(argv[2]) != "build" || std::string(argv[4]) != "--out") {
            throw std::invalid_argument("Usage: forge game build FILE.forge --out GAME.json");
        }
        std::cout << buildGame(argv[3], argv[5]).dump(2) << '\n';
        return 0;
    }
    if (command == "registry") {
        if (argc < 3) {
            throw std::invalid_argument("Usage: forge registry add|query ...");
        }
        std::string sub = argv[2];
        if (sub == "add") {
            if (argc < 4) {
                throw std::invalid_argument(
                    "Usage: forge registry add FILE.forge [--registry DIR]");
            }
            std::string file = argv[3], regDir;
            for (int i = 4; i < argc; i++) {
                if (std::string(argv[i]) == "--registry" && i + 1 < argc) {
                    regDir = argv[++i];
                } else {
                    throw std::invalid_argument(std::string("unknown option: ") + argv[i]);
                }
            }
            J res = runRegistryAdd(file, regDir);
            res["ok"] = true;
            std::cout << res.dump(2) << std::endl;
            return 0;
        }
        if (sub == "query" || sub == "list") {
            forge::RegistryQuery q;
            std::string regDir;
            for (int i = 3; i < argc; i++) {
                std::string flag = argv[i];
                if (flag == "--registry" && i + 1 < argc) {
                    regDir = argv[++i];
                } else if (flag == "--role" && i + 1 < argc) {
                    q.role = argv[++i];
                } else if (flag == "--style" && i + 1 < argc) {
                    q.style = argv[++i];
                } else if (flag == "--tag" && i + 1 < argc) {
                    q.tag = argv[++i];
                } else if (flag == "--socket" && i + 1 < argc) {
                    q.socket = argv[++i];
                } else if (flag == "--text" && i + 1 < argc) {
                    q.text = argv[++i];
                } else if (flag == "--max-tris" && i + 1 < argc) {
                    q.maxTriangles = size_t(std::stoull(argv[++i]));
                } else {
                    throw std::invalid_argument("unknown registry query option: " + flag);
                }
            }
            J res = forge::queryRegistry(regDir, q);
            res["ok"] = true;
            std::cout << res.dump(2) << std::endl;
            return 0;
        }
        throw std::invalid_argument("unknown registry subcommand: " + sub);
    }

#ifdef FORGE_PREVIEW
    if (command == "reconstruct") {
        if (argc < 3) {
            throw std::invalid_argument(
                "Usage: forge reconstruct TURNAROUND.jpg [--details DETAILS.jpg] [--height 0.42] "
                "[--res 184] [--out DIR]");
        }
        forge::SheetReconstructOptions sopts;
        sopts.turnaroundSheetPath = fs::absolute(argv[2]).string();
        sopts.gridResolution = 184;
        fs::path outDir = fs::current_path() / "forge-output" / "reconstructed_sculpt";
        for (int i = 3; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--details" && i + 1 < argc) {
                sopts.detailSheetPath = fs::absolute(argv[++i]).string();
            } else if (flag == "--height" && i + 1 < argc) {
                sopts.targetHeightM = finiteArgument(argv[++i], flag);
            } else if (flag == "--res" && i + 1 < argc) {
                sopts.gridResolution = integerArgument(argv[++i], flag);
            } else if (flag == "--relief" && i + 1 < argc) {
                sopts.reliefStrength = finiteArgument(argv[++i], flag);
            } else if (flag == "--no-pedestal") {
                sopts.keepPedestal = false;
            } else if (flag == "--out" && i + 1 < argc) {
                outDir = fs::absolute(argv[++i]);
            } else {
                throw std::invalid_argument("unknown reconstruct option: " + flag);
            }
        }
        auto sr = forge::reconstructFromReferenceSheets(sopts);
        fs::create_directories(outDir);
        sr.asset.sheetReport = std::make_shared<forge::SheetFidelityReport>(sr.report);
        sr.asset.sheetTurnaroundPath = sopts.turnaroundSheetPath;
        sr.asset.sheetDetailPath = sopts.detailSheetPath;

        fs::path objPath = outDir / "sculpt.obj";
        fs::path glbPath = outDir / "sculpt.glb";
        forge::writeOBJ(sr.asset.mesh, objPath.string(), true);
        forge::writeMeshGLB(sr.asset.mesh, glbPath.string(), true);

        forge::RecipeResult tmpScene;
        tmpScene.outputs = {"sculpt"};
        tmpScene.assets["sculpt"] = std::move(sr.asset);
        auto cmp = forge::renderSheetCompareSuite(tmpScene, outDir.string());
        J rep = {{"schema", "forge.reconstruct/1"},
                 {"ok", sr.report.valid},
                 {"output_directory", outDir.string()},
                 {"obj", objPath.string()},
                 {"glb", glbPath.string()},
                 {"fidelity", forge::sheetFidelityToJSON(sr.report)},
                 {"comparison", cmp}};
        save(outDir / "reconstruct.json", rep);
        std::cout << rep.dump(2) << std::endl;
        return sr.report.valid ? 0 : 2;
    }

#ifdef FORGE_ANATOMY
    if (command == "anatomy" || command == "fana") {
        std::vector<std::string> subArgs;
        for (int i = 2; i < argc; i++) {
            subArgs.emplace_back(argv[i]);
        }
        J rep = forge::anatomy::runAnatomyCLICommand(subArgs);
        std::cout << rep.dump(2) << std::endl;
        return rep.value("ok", true) ? 0 : 2;
    }
#endif

    if (command == "rebake") {
        if (argc < 3) {
            throw std::invalid_argument("Usage: forge rebake INPUT.glb [--out OUT.glb] [--res N]");
        }
        std::string inGlb = argv[2], outGlb;
        uint32_t res = 0;
        for (int i = 3; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--out" && i + 1 < argc) {
                outGlb = argv[++i];
            } else if (flag == "--res" && i + 1 < argc) {
                res = requestedBakeResolution(integerArgument(argv[++i], flag));
            } else {
                throw std::invalid_argument("unknown rebake option: " + flag);
            }
        }
        if (outGlb.empty()) {
            outGlb = (fs::absolute(inGlb).parent_path() /
                      (fs::path(inGlb).stem().string() + "_rebaked.glb"))
                         .string();
        }
        if (fs::exists(outGlb) && fs::exists(inGlb) && fs::equivalent(outGlb, inGlb))
            throw std::invalid_argument("rebake output must be separate from the source GLB");
        auto imported = forge::importGLB(inGlb, "", 0, false, true);
        uint32_t targetRes = forge::effectiveBakeResolution(imported.mesh, res, 512.0);
        auto unwrapped = forge::unwrapMeshUV(imported.mesh, targetRes, 6);
        auto baked =
            forge::bakeRaytracedPBR(unwrapped, imported.mesh, "", res, 48, {},
                                    imported.reprojectSource.get(), 512.0);
        forge::writeBakedPBRGLB(unwrapped, baked.baseColorPNG, baked.normalPNG, baked.ormPNG,
                                outGlb, true, baked.emissivePNG);
        J rep = baked.report;
        rep["source_glb"] = fs::absolute(inGlb).string();
        rep["output_glb"] = fs::absolute(outGlb).string();
        rep["ok"] = true;
        std::cout << rep.dump(2) << std::endl;
        return 0;
    }
#endif

    if (command == "cloth-cut" || command == "cloth-fray") {
        try {
            std::map<std::string, std::string> options;
            for (int i = 3; i < argc; i += 2) {
                const std::string flag = argv[i];
                if ((flag != "--mesh" && flag != "--guide" && flag != "--out" &&
                     flag != "--integrity") ||
                    i + 1 == argc || !*argv[i + 1] || !options.emplace(flag, argv[i + 1]).second)
                    throw std::invalid_argument("invalid or repeated " + command + " option " + flag);
            }
            if (argc < 3 || !options.contains("--mesh") || !options.contains("--guide") ||
                !options.contains("--out"))
                throw std::invalid_argument(
                    "usage: " + command + " MODEL.glb --mesh NAME --guide GUIDE.json --out EDITED.glb "
                    "[--integrity CONTRACT.json]");
            auto edit = command == "cloth-fray" ? forge::applyClothFrayGLB : forge::applyClothReferenceGLB;
            auto report = edit(
                argv[2], options.at("--mesh"), load(options.at("--guide")), options.at("--out"),
                options["--integrity"]);
            std::cout << report.dump(2) << '\n';
            return report.at("ok").get<bool>() ? 0 : 2;
        } catch (const std::exception& error) {
            std::cout << J({{"schema", "forge." + command + "/1"},
                            {"ok", false},
                            {"error", error.what()}})
                             .dump()
                      << '\n';
            return 2;
        }
    }
    if (command == "surface-audit") {
        if (argc < 3)
            throw std::invalid_argument("Usage: forge surface-audit MODEL.glb [--contract FILE.json] [--json]");
        std::string contract;
        for (int i = 3; i < argc; ++i) {
            std::string flag = argv[i];
            if (flag == "--contract" && i + 1 < argc && contract.empty())
                contract = argv[++i];
            else if (flag != "--json")
                throw std::invalid_argument("unknown or incomplete surface-audit option: " + flag);
        }
        try {
            auto report = forge::auditSurface(argv[2], contract);
            std::cout << report.dump(2) << '\n';
            return report.at("ok").get<bool>() ? 0 : 2;
        } catch (const std::exception& e) {
            std::cout << J({{"schema","forge.surface-audit/1"},{"ok",false},{"verdict","error"},
                            {"error",e.what()}}).dump() << '\n';
            return 2;
        }
    }
    if (command == "motion-check") {
        if ((argc != 5 && argc != 7) || std::string(argv[3]) != "--clip" ||
            (argc == 7 && std::string(argv[5]) != "--max-wrist-bend"))
            throw std::invalid_argument(
                "Usage: forge motion-check MODEL.glb --clip NAME [--max-wrist-bend DEG]");
        double limit =
            argc == 7 ? wristLimitArgument(argv[6]) : forge::RetargetOptions{}.maxWristBendDeg;
        J report = forge::auditGLBMotion(argv[2], argv[4], limit);
        std::cout << report.dump(2) << std::endl;
        return report.at("valid").get<bool>() ? 0 : 2;
    }

    if (command == "skin-relax") {
        const char* usage = "Usage: forge skin-relax MODEL.glb OUT.glb [--cliff 0.45] [--rings 2] [--iterations 8] [--rounds 3]";
        if (argc < 4 || (argc - 4) % 2)
            throw std::invalid_argument(usage);
        forge::SkinRelaxOptions options;
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string flag = argv[i];
            if (flag == "--cliff")
                options.cliff = std::stod(argv[i + 1]);
            else if (flag == "--rings")
                options.rings = std::stoi(argv[i + 1]);
            else if (flag == "--iterations")
                options.iterations = std::stoi(argv[i + 1]);
            else if (flag == "--rounds")
                options.rounds = std::stoi(argv[i + 1]);
            else
                throw std::invalid_argument(usage);
        }
        std::cout << forge::relaxSkinWeightsGLB(argv[2], argv[3], options).dump(2) << std::endl;
        return 0;
    }

    if (command == "motion-index") {
        if (argc != 4 && argc != 6)
            throw std::invalid_argument("Usage: forge motion-index CATALOG.json OUT.fmm [--threads N]");
        unsigned threads = 0;
        if (argc == 6) {
            if (std::string(argv[4]) != "--threads")
                throw std::invalid_argument("Usage: forge motion-index CATALOG.json OUT.fmm [--threads N]");
            threads = unsigned(std::clamp(std::atoi(argv[5]), 1, 64));
        }
        auto report = forge::buildMotionIndex(argv[2], argv[3], threads);
        const size_t skipped = report["skipped"].size();
        if (skipped > 40) { // keep the answer short; the full list goes beside the index
            std::ofstream(std::string(argv[3]) + ".skipped.json") << report["skipped"].dump(1);
            report["skipped"] = {{"count", skipped}, {"list", std::string(argv[3]) + ".skipped.json"}};
        }
        std::cout << report.dump(2) << std::endl;
        return 0;
    }

    if (command == "fbx-to-glb") {
        if (argc != 4 && argc != 6)
            throw std::invalid_argument("Usage: forge fbx-to-glb MOTION.fbx OUT.glb [--clip NAME]");
        if (argc == 6 && std::string(argv[4]) != "--clip")
            throw std::invalid_argument("Usage: forge fbx-to-glb MOTION.fbx OUT.glb [--clip NAME]");
        std::cout << forge::convertFBXMotionToGLB(argv[2], argv[3], argc == 6 ? argv[5] : "").dump(2)
                  << std::endl;
        return 0;
    }

    if (command == "retarget") {
        if (argc < 4) {
            throw std::invalid_argument(
                "Usage: forge retarget TARGET.glb SOURCE.glb [--out OUT.glb] [--clip NAME] "
                "[--no-lock-feet] [--max-wrist-bend DEG]");
        }
        std::string targetGlb = argv[2], sourceGlb = argv[3], outGlb, clipName;
        bool lockFeet = true;
        double wristLimit = forge::RetargetOptions{}.maxWristBendDeg;
        for (int i = 4; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--out" && i + 1 < argc) {
                outGlb = argv[++i];
            } else if (flag == "--clip" && i + 1 < argc) {
                clipName = argv[++i];
            } else if (flag == "--max-wrist-bend" && i + 1 < argc) {
                wristLimit = wristLimitArgument(argv[++i]);
            } else if (flag == "--no-lock-feet") {
                lockFeet = false;
            } else {
                throw std::invalid_argument("unknown retarget option: " + flag);
            }
        }
        if (outGlb.empty()) {
            outGlb = (fs::absolute(targetGlb).parent_path() /
                      (fs::path(targetGlb).stem().string() + "_retargeted.glb"))
                         .string();
        }
        J res = runRetargetCLI(targetGlb, sourceGlb, outGlb, clipName, lockFeet, wristLimit);
        std::cout << res.dump(2) << std::endl;
        return res["ok"].get<bool>() ? 0 : 2;
    }

    if (command == "diff") {
        if (argc < 4) {
            throw std::invalid_argument(
                "Usage: forge diff BEFORE.forge AFTER.forge [--out DIRECTORY] [--cache DIRECTORY]");
        }
        std::string fileA = argv[2], fileB = argv[3], outDir, cacheDir;
        for (int i = 4; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--out" && i + 1 < argc) {
                outDir = argv[++i];
            } else if (flag == "--cache" && i + 1 < argc) {
                cacheDir = argv[++i];
            } else {
                throw std::invalid_argument("unknown diff option: " + flag);
            }
        }
        if (outDir.empty()) {
            outDir = (fs::absolute(fileB).parent_path() / "forge-diff" /
                      (fs::path(fileA).stem().string() + "_vs_" + fs::path(fileB).stem().string()))
                         .string();
        }
        J res = runDiffCommand(fileA, fileB, outDir, cacheDir);
        res["ok"] = true;
        std::cout << res.dump(2) << std::endl;
        return 0;
    }

    if (argc < 3) {
        throw std::invalid_argument("Usage: forge check|build|run|bundle|explain FILE.forge [--out "
                                    "DIRECTORY] [--cache DIRECTORY]");
    }
    std::string file = argv[2];
    J request = {{"recipe", file}, {"params", J::object()}};
    for (int i = 3; i < argc; i++) {
        std::string flag = argv[i];
        if ((flag == "--out" || flag == "--cache") && i + 1 < argc) {
            request[flag == "--out" ? "out" : "cache_directory"] = argv[++i];
        } else if (flag == "--variant" && i + 1 < argc) {
            request["variant"] = argv[++i];
        } else if (flag == "--param" && i + 1 < argc) {
            std::string kv = argv[++i];
            auto eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                throw std::invalid_argument("--param expects KEY=VALUE");
            }
            request["params"][kv.substr(0, eq)] = kv.substr(eq + 1);
        } else if (flag == "--no-variants") {
            request["all_variants"] = false;
        } else {
            throw std::invalid_argument("unknown or incomplete option: " + flag);
        }
    }
    J response;
    if (command == "explain") {
        response = explainRecipe(request);
    } else if (command == "run") {
        response = runRecipe(request);
    } else if (command == "bundle") {
        response = runBundleFull(request);
    } else if (command == "build" || command == "check") {
        auto result = forge::buildRecipe(file, request.value("cache_directory", ""), {},
                                         extractOverrides(request), false);
        if (command == "build") {
            forge::exportRecipe(result,
                                request.value("out", (fs::absolute(file).parent_path() /
                                                      "forge-output" / fs::path(file).stem())
                                                         .string()));
        }
        response = result.report;
    } else {
        throw std::invalid_argument("unknown Forge command: " + command);
    }
    bool passed = response.value("spatial_pass", true);
    response["ok"] = passed;
    std::cout << response.dump(2) << std::endl;
    return passed ? 0 : 2;
}

int main(int argc, char** argv) {
#if FORGE_REFERENCE_REVIEW
    forge::blender::ensureBlenderRecipeHooksRegistered();
    forge::blender::registerSculptLevelsHook();
#endif
    if (argc > 1) {
        if (std::string_view(argv[1]) == "mcp") {
            return forge::runMcpServer(argc, argv);
        }
        try {
#if FORGE_REFERENCE_REVIEW
            if (auto handled = forge::blender::blenderCliCommand(argc, argv)) return *handled;
            if (auto handled = forge::blender::forgeMeshFileCommand(argc, argv)) return *handled;
            if (auto handled = forge::blender::sculptEnginesCommand(argc, argv)) return *handled;
            if (auto handled = forge::referenceReviewCommand(argc, argv)) return *handled;
#endif
            return cli(argc, argv);
        } catch (const forge::LanguageError& e) {
            std::cout
                << J({{"ok", false}, {"error", e.what()}, {"line", e.line}, {"column", e.column}})
                       .dump()
                << std::endl;
            return 2;
        } catch (const std::exception& e) {
            std::cout << J({{"ok", false}, {"error", e.what()}}).dump() << std::endl;
            return 2;
        }
    }
    std::map<std::string, SessionMesh> meshes;
    std::string line;
    while (std::getline(std::cin, line)) {
        J response;
        std::optional<J> reqId;
        bool quit = false;
        try {
            if (line.size() > 4 * 1024 * 1024) {
                throw std::invalid_argument("request exceeds 4 MiB");
            }
            J q = J::parse(line);
            if (q.contains("request_id")) {
                reqId = q["request_id"];
            }
            std::string command = q.at("cmd");
            std::optional<std::vector<J::json_pointer>> fields;
            if (q.contains("fields")) {
                fields = responseFields(q.at("fields"));
            }
            if (command == "quit") {
                response = {{"ok", true}};
                quit = true;
            } else if (command == "explain") {
                response = explainRecipe(q);
            } else if (command == "run") {
                response = runRecipe(q);
            } else if (command == "game_build") {
                response = buildGame(q.at("recipe").get<std::string>(), q.at("out").get<std::string>());
            } else if (command == "impact_inspect" || command == "impact_compare") {
                response = impactTimeline(q, command == "impact_compare");
#ifdef FORGE_VIDEO
            } else if (command == "impact_reel") {
                #ifdef FORGE_WITH_IMPACT
                response = forge::impact::makeReel(q.at("before").get<std::string>(),
                                                   q.at("after").get<std::string>(),
                                                   q.at("out").get<std::string>());
#else
                throw std::invalid_argument("impact module not enabled");
#endif
#endif
            } else if (command == "bundle") {
                response = runBundleFull(q);
            } else if (command == "diff") {
                response = runDiffCommand(q.at("before"), q.at("after"), q.value("out", ""),
                                          q.value("cache_directory", ""));
#ifdef __APPLE__
            } else if (command == "reference_trace") {
                response = referenceTraceV2(q);
            } else if (command == "reference_props") {
                response = referenceProps3D(q);
            } else if (command == "reference_decompose") {
                response = referenceDecompose(q);
            } else if (command == "reference_rim_thickness") {
                response = forge::measureReferenceRimThicknessUpperBound(q.at("camera"),
                                                                         q.at("evidence"));
            } else if (command == "reference_depth") {
                response = forge::generateReferenceDepth(q.at("image"), q.at("out"), q.value("model", ""));
            } else if (command == "reference_pair") {
                response = forge::generateReferencePair(q.at("image"), q.at("out"), q.value("model", ""));
            } else if (command == "reference_lines") {
                response=referenceLines(q);
#endif
            } else if (command == "reference_propose") {
                response = referencePropose(q);
            } else if (command == "reference_plan") {
                response = referencePlan(q);
            } else if (command == "cloth_fray") {
                response = forge::applyClothFrayGLB(q.at("path"), q.at("mesh"), q.at("guide"),
                                                    q.at("out"), q.value("integrity", ""));
            } else if (command == "cloth_cut") {
                response = forge::applyClothReferenceGLB(q.at("path"), q.at("mesh"),
                                                         q.at("guide"), q.at("out"), q.value("integrity", ""));
            } else if (command == "reference_relief") {
                const bool hasInline = q.contains("guide") && q.at("guide").is_object();
                const J guide = hasInline ? q.at("guide") : load(q.at("guide_path").get<std::string>());
                const std::string baseDir =
                    hasInline ? fs::absolute(q.at("path").get<std::string>()).parent_path().string()
                              : fs::absolute(q.at("guide_path").get<std::string>()).parent_path().string();
                response = forge::applyReferenceReliefGLB(
                    q.at("path"), q.value("mesh", "auto"), guide, q.at("out"), baseDir,
                    q.value("integrity", ""), q.value("report", ""));
            } else if (command == "reference_relief_auto") {
                response = forge::discoverReferenceReliefGuide(
                    q.at("image").get<std::string>(), q.value("camera", J::object()), q);
                if (q.contains("out"))
                    save(q.at("out").get<std::string>(), response);
            } else if (command == "reference_garment") {
                const bool hasInline = q.contains("guide") && q.at("guide").is_object();
                const J guide =
                    hasInline ? q.at("guide") : load(q.at("guide_path").get<std::string>());
                const std::string baseDir =
                    hasInline ? fs::absolute(q.at("path").get<std::string>()).parent_path().string()
                              : fs::absolute(q.at("guide_path").get<std::string>()).parent_path().string();
                response = forge::applyReferenceGarmentGLB(
                    q.at("path"), guide, q.at("out"), baseDir, q.value("integrity", ""),
                    q.value("report", ""));
            } else if (command == "surface_audit") {
                response = forge::auditSurface(q.at("path"), q.value("contract", ""));
            } else if (command == "motion_check") {
                response = forge::auditGLBMotion(
                    q.at("path"), q.at("clip"),
                    q.value("max_wrist_bend_deg", forge::RetargetOptions{}.maxWristBendDeg));
                response["ok"] = response.at("valid");
            } else if (command == "retarget") {
                response = runRetargetCLI(
                    q.at("target"), q.at("source"), q.at("out"), q.value("clip", ""),
                    q.value("lock_feet", true),
                    q.value("max_wrist_bend_deg", forge::RetargetOptions{}.maxWristBendDeg));
            } else if (command == "registry_add") {
                response = runRegistryAdd(q.at("recipe"), q.value("registry", ""));
            } else if (command == "registry_query") {
                forge::RegistryQuery rq;
                rq.role = q.value("role", "");
                rq.style = q.value("style", "");
                rq.tag = q.value("tag", "");
                rq.socket = q.value("socket", "");
                rq.text = q.value("text", "");
                rq.maxTriangles = q.value("max_triangles", size_t(0));
                response = forge::queryRegistry(q.value("registry", ""), rq);
            }
#ifdef FORGE_PREVIEW
            else if (command == "compare_frames") {
                response = forge::compareFrames(q);
            }
            else if (command == "reference_light_sweep") {
                response = forge::renderRakingLightClaySweepJSON(q);
            }
            else if (command == "reference_garment_check") {
                response = forge::renderGarmentArticulationCheckJSON(q);
            }
            else if (command == "inspect_visual") {
                auto result = forge::buildRecipe(q.at("recipe"), q.value("cache_directory", ""),
                                                 {}, extractOverrides(q), false);
                response = forge::inspectVisual(result, q.at("out"),
                                                q.value("modes", std::vector<std::string>{}));
            }
#endif
            else if (command == "hello") {
                response = {{"product", "forge-ultimate"},
                            {"protocol", "forge/1"},
                            {"authoring_language", "forge/0.8"},
                            {"language", "C++20"},
                            {"units", "metres"},
                            {"commands", {"hello", "explain", "check", "build", "run", "bundle",
                                          "diff", "registry_add", "registry_query", "create", "cloth_layer",
                                          "inspect", "cut", "carve", "export", "assemble", "asset",
                                          "status", "annotate", "adopt_model", "probe_glb", "stage",
                                          "compile", "capture", "game_build", "motion_check", "surface_audit", "cloth_cut", "cloth_fray", "reference_relief", "reference_relief_auto", "reference_garment", "reference_garment_check", "reference_plan", "reference_propose", "retarget",
                                          "impact_inspect", "impact_compare",
#ifdef __APPLE__
                                          "reference_trace", "reference_props",
                                          "reference_decompose", "reference_rim_thickness",
                                          "reference_lines", "reference_pair", "reference_depth",
#endif
#ifdef FORGE_PREVIEW
                                          "inspect_visual", "compare_frames", "reference_light_sweep",
#endif
#ifdef FORGE_VIDEO
                                          "video_test", "impact_reel",
#endif
#if FORGE_REFERENCE_REVIEW
                                          "mesh_roundtrip", "mesh_select", "mesh_ops",
                                          "mesh_clean", "mesh_analyze", "remesh",
                                          "subdivide", "bevel", "solidify",
                                          "shrinkwrap", "weld", "smooth",
                                          "corrective_smooth", "deform", "skin_mesh",
#endif
                                          "quit"}},
                            {"response_fields",
                             "optional fields array of JSON Pointers on successful replies"},
#ifdef __APPLE__
                            {"reference_depth", {{"command", "reference_depth"}, {"required", {"image", "out"}},
                                                 {"optional", {"model"}}, {"result", "Estimated view-local relative depth PNG, bright near"}}},
                            {"reference_pair", {{"command", "reference_pair"}, {"required", {"image", "out"}},
                                                {"optional", {"model"}}, {"result", "Registered source-size line PNG"}}},
                            {"reference_lines", {{"command", "reference_lines"}, {"required", {"path"}},
                                                 {"optional", {"mark", "radius_px", "checkpoints", "landmarks"}},
                                                 {"result", "Source-pixel proposals and held-out landmark measurements"}}},
#endif
                            {"reference_propose", {{"command", "reference_propose"}, {"required", {"path"}},
                                                   {"proposals", "edges array or edges_path"}, {"optional", {"out"}},
                                                   {"result", "New edge suggestions with original baselines; existing review decisions preserved"}}},
                            {"reference_markup", {{"command", "reference_plan"}, {"version", 1},
                                                  {"input", "board object or path"},
                                                  {"optional_outputs", {"out", "surface_contract_out"}},
                                                  {"coordinates", "source image pixels; top-left origin"}}},
                            {"cloth_cut", {{"expression", "cloth_cut(fabric, guides: \"cut.json\")"},
                                           {"guide_version", 1}, {"coordinates", "selected mesh local metres"},
                                           {"operations", {"fit", "cut", "body_clearance"}},
                                           {"reference", std::string(FORGE_SOURCE_DIR) + "/LANGUAGE.md#reference-guided-cloth-cuts"},
                                           {"example", std::string(FORGE_SOURCE_DIR) + "/examples/cloth/reference-cut.forge"},
                                           {"session", {{"required", {"path", "mesh", "guide", "out"}}, {"optional", {"integrity"}}}}}},
                            {"cloth_fray", {{"expression", "cloth_fray(garment, guides: \"fray.json\")"},
                                            {"guide_version", 1}, {"coordinates", "garment-local metres"},
                                            {"reference", std::string(FORGE_SOURCE_DIR) + "/LANGUAGE.md#frayed-cloth-and-arm-clearance"},
                                            {"example", std::string(FORGE_SOURCE_DIR) + "/examples/cloth/fray.forge"},
                                            {"session", {{"required", {"path", "mesh", "guide", "out"}}, {"optional", {"integrity"}}}}}},
                            {"surface_integrity", {{"command", "surface_audit"}, {"checks", {"mesh_integrity", "visible_path", "visible_edge", "body_distance"}},
                                                   {"reference", std::string(FORGE_SOURCE_DIR) + "/VALIDATION.md#surface-integrity"}}},
                            {"cloth_layer",
                             {{"expression", "cloth_layer(\"guide.json\", material: \"cloth\")"},
                              {"reference", std::string(FORGE_SOURCE_DIR) + "/LANGUAGE.md#cloth-layers"},
                              {"example", std::string(FORGE_SOURCE_DIR) + "/examples/cloth/fold.forge"},
                              {"guide_version", 1}, {"units", "metres"},
                              {"surface_audit", std::string(FORGE_SOURCE_DIR) +
                                                    "/VALIDATION.md#textured-surface-audit"},
                              {"session", {{"required", {"id", "guide"}}, {"optional", {"material"}}}}}},
                            {"impact_frames",
                             {{"language", "impact v1"},
                              {"reference", std::string(FORGE_SOURCE_DIR) + "/LANGUAGE.md#impact-frames"},
                              {"example", std::string(FORGE_SOURCE_DIR) + "/examples/impact/cedar.forge"},
                              {"clock", "seconds relative to first contact"},
                              {"operations",
                               {{"impact_inspect", {{"required", {"recipe"}}}},
                                {"impact_compare", {{"required", {"recipe"}}, {"optional", {"before", "fps"}}}},
#ifdef FORGE_VIDEO
                                {"impact_reel", {{"required", {"before", "after", "out"}}}},
#endif
                               }}}},
                            {"video",
                             {{"exact_frame_times", true},
                              {"preview_codec", "H.264 MP4"},
                              {"master_codec", "ProRes 422 HQ MOV"},
                              {"renderer_adapter", true}}},
                            {"paid_requests_default", 0}};
            } else if (command == "build" || command == "check") {
                auto result = forge::buildRecipe(q.at("recipe"), q.value("cache_directory", ""), {},
                                                 extractOverrides(q), false);
                if (command == "build" && q.contains("out")) {
                    forge::exportRecipe(result, q.at("out"));
                }
                response = result.report;
            } else if (command == "create" || command == "cloth_layer") {
                auto name = id(q);
                if (meshes.contains(name)) {
                    throw std::invalid_argument("asset id already exists");
                }
                forge::Mesh m;
                if (command == "cloth_layer") {
                    m = forge::makeClothLayer(q.at("guide"));
                    if (q.contains("material"))
                        m = forge::painted(std::move(m), q.at("material").get<std::string>());
                } else {
                    auto dim = vector(q.at("dimensions"));
                    m = forge::box(dim, q.value("bevel", 0.006));
                    if (q.value("mortise", false))
                        m = forge::subtractBox(m, {dim.x * .38, dim.y * .11, dim.z * 1.2},
                                               {0, dim.y * .32, 0});
                    m = forge::painted(std::move(m), q.value("material", "unassigned"));
                }
                response = metrics(m);
                meshes.emplace(name, SessionMesh{std::move(m), response});
                response["id"] = name;
            } else if (command == "inspect") {
                response = meshes.at(id(q)).measurements;
            } else if (command == "cut") {
                auto name = id(q);
                std::string a = validateIdString(q.at("outputs").at(0));
                std::string b = validateIdString(q.at("outputs").at(1));
                if (a == b || meshes.contains(a) || meshes.contains(b)) {
                    throw std::invalid_argument("cut outputs must be distinct new IDs");
                }
                const auto& source = meshes.at(name);
                auto [left, right] =
                    forge::split(source.mesh, vector(q.at("normal")), q.value("offset", 0.0));
                J lm = metrics(left), rm = metrics(right);
                meshes.emplace(a, SessionMesh{std::move(left), lm});
                meshes.emplace(b, SessionMesh{std::move(right), rm});
                response = {
                    {"source", name},
                    {"outputs", {{"id", a}, {"metrics", lm}}},
                    {"other", {{"id", b}, {"metrics", rm}}},
                    {"volume_conserved",
                     std::abs(lm["volume_m3"].get<double>() + rm["volume_m3"].get<double>() -
                              source.measurements.at("volume_m3").get<double>()) < 1e-6}};
            } else if (command == "carve") {
                auto name = id(q);
                auto& entry = meshes.at(name);
                auto result = forge::subtractBox(entry.mesh, vector(q.at("dimensions")),
                                                 vector(q.at("center")));
                response = metrics(result);
                entry = SessionMesh{std::move(result), response};
            } else if (command == "export") {
                auto name = id(q);
                std::string path = q.at("path"), format = q.value("format", "scene");
                if (format == "obj") {
                    forge::writeOBJ(meshes.at(name).mesh, path, q.value("replace", false));
                } else if (format == "scene") {
#ifdef FORGE_WITH_DOJO
                    forge::writeDojoScene(meshes.at(name).mesh, path,
                                          vector(q.value("position", J::array({0, 1.9, 0}))),
                                          q.value("replace", false));
#else
                    throw std::invalid_argument("scene format requires dojo adapter");
#endif
                } else {
                    throw std::invalid_argument("format must be obj or scene");
                }
                response = {{"path", fs::absolute(path).string()},
                            {"metrics", meshes.at(name).measurements}};
            } else if (command == "assemble") {
#ifdef FORGE_WITH_DOJO
                std::vector<forge::ScenePart> parts;
                J named = J::array();
                for (const auto& item : q.at("parts")) {
                    std::string source = item.at("mesh");
                    parts.push_back({meshes.at(source).mesh, vector(item.at("position")),
                                     item.value("material", uint32_t(0)), item.value("root", true),
                                     item.value("supports", std::vector<int32_t>{})});
                    named.push_back({{"name", item.at("name")},
                                     {"mesh", source},
                                     {"position", item.at("position")},
                                     {"supports", parts.back().supports}});
                }
                std::string path = q.at("path");
                forge::writeDojoAssembly(parts, path, q.value("replace", false));
                save(path + ".json", {{"schema", "forge.assembly/1"}, {"parts", named}});
                response = {{"scene", fs::absolute(path).string()}, {"named_parts", named}};
#else
                throw std::invalid_argument("assemble command requires dojo adapter");
#endif
            } else if (command == "asset") {
                auto name = id(q);
                fs::path image = q.at("reference"), workspace = q.at("workspace");
                if (!fs::is_regular_file(image)) {
                    throw std::invalid_argument("reference file not found");
                }
                auto manifest = fs::absolute(workspace) / ".forge" / name / "asset.json";
                fs::create_directories(manifest.parent_path());
                forge::DirectoryLock lock(manifest.parent_path());
                if (fs::exists(manifest)) {
                    throw std::invalid_argument("asset manifest already exists; reuse its path");
                }
                J record = {{"schema", "forge.asset/1"},
                            {"id", name},
                            {"role", q.value("role", "prop")},
                            {"reference", fs::absolute(image).string()},
                            {"prompt", q.value("prompt", "")},
                            {"target_height_m", q.value("target_height_m", 1.78)},
                            {"stages", J::object()},
                            {"validation", {{"visual_approval", false}, {"warnings", J::array()}}}};
                save(manifest, record);
                response = {
                    {"manifest", manifest.string()},
                    {"next_actions",
                     {"adopt an existing GLB or explicitly authorize one generation request",
                      "rig/animate characters; compile named pieces for worlds",
                      "capture in the native renderer and inspect frames before approval"}}};
            } else if (command == "status") {
                fs::path manifest = q.at("manifest");
                auto record = load(manifest);
                J next = J::array();
                auto stages = record.at("stages");
                bool hasSource = false;
                for (auto name : {"model", "rig", "animate"})
                    if (stages.contains(name) && !stages.at(name).value("path", "").empty())
                        hasSource = true;
                if (!stages.contains("model")) {
                    next.push_back("adopt_model or plan stage:model");
                } else if (!hasSource) {
                    next.push_back("check stage:model for its provider status and task report");
                } else if (record.at("role") == "character" && !stages.contains("rig")) {
                    next.push_back(
                        "inspect existing skeleton; use rig_check before a new rig request");
                }
                if (hasSource && !stages.contains("compile")) {
                    next.push_back("compile to normalize scale and preserve rig/materials/actions");
                }
                if (!record.value("validation", J::object()).value("visual_approval", false)) {
                    next.push_back(
                        "inspect native-engine stills and video; record defects with annotate");
                }
                response = {{"manifest", fs::absolute(manifest).string()},
                            {"asset", record},
                            {"next_actions", next}};
            } else if (command == "annotate") {
                fs::path manifest = q.at("manifest");
                forge::DirectoryLock lock(fs::absolute(manifest).parent_path());
                auto record = load(manifest);
                std::string note = q.at("note");
                if (note.empty() || note.size() > 8192) {
                    throw std::invalid_argument("review note must be 1-8192 characters");
                }
                if (!record["validation"].contains("reviews")) {
                    record["validation"]["reviews"] = J::array();
                }
                J review = {{"note", note},
                            {"evidence", q.value("evidence", std::vector<std::string>{})},
                            {"status", q.value("status", "needs_attention")}};
                record["validation"]["reviews"].push_back(review);
                record["validation"]["visual_approval"] = false;
                save(manifest, record);
                response = {{"manifest", manifest.string()}, {"review", review}};
            } else if (command == "probe_glb") {
                response = glb(q.at("path").get<std::string>());
            } else if (command == "adopt_model") {
                fs::path manifest = q.at("manifest"), source = q.at("path");
                forge::DirectoryLock lock(fs::absolute(manifest).parent_path());
                auto record = load(manifest);
                auto probe = glb(source);
                record["stages"]["model"] = {{"status", "adopted"},
                                             {"path", fs::absolute(source).string()},
                                             {"probe", probe}};
                if (q.contains("task_id")) {
                    record["stages"]["model"]["task_id"] = q.at("task_id");
                }
                save(manifest, record);
                response = {{"manifest", manifest.string()}, {"model", probe}};
            } else if (command == "stage") {
                response = forge::tripoStage(
                    q,
                    (fs::path(FORGE_SOURCE_DIR).parent_path().parent_path() / "api.env").string());
            } else if (command == "compile") {
                fs::path manifest = q.at("manifest");
                forge::DirectoryLock lock(fs::absolute(manifest).parent_path());
                auto record = load(manifest);
                fs::path source;
                for (auto name : {"animate", "rig", "model"}) {
                    if (record["stages"].contains(name) &&
                        record["stages"][name].contains("path")) {
                        source = record["stages"][name]["path"].get<std::string>();
                        break;
                    }
                }
                if (source.empty()) {
                    throw std::runtime_error("manifest has no model");
                }
                auto path = manifest.parent_path() / "compiled" / "prepared.glb";
                response = forge::prepareGLB(source.string(), path.string(),
                                             record.value("role", "") == "character"
                                                 ? record.value("target_height_m", 1.78)
                                                 : 0);
                record["stages"]["compile"] = {
                    {"status", "prepared"}, {"path", path.string()}, {"report", response}};
                save(manifest, record);
                save(path.parent_path() / "report.json", response);
            } else if (command == "capture") {
                std::string renderer = q.at("renderer"), output = q.at("path");
                int frames = q.value("frames", 180), fps = q.value("fps", 60);
                if (frames < 1 || frames > 36000 || fps < 1 || fps > 240) {
                    throw std::invalid_argument("invalid bounded capture range");
                }
                if (fs::exists(output)) {
                    throw std::invalid_argument("capture destination already exists");
                }
                std::vector<std::string> args{renderer};
                for (auto& value : q.value("args", std::vector<std::string>{})) {
                    args.push_back(value);
                }
                args.insert(args.end(), {"--movie", output, "--frames", std::to_string(frames),
                                         "--fps", std::to_string(fps)});
                if (q.contains("shot")) {
                    args.insert(args.end(), {"--shot", q.at("shot")});
                }
                response = process(args, 1800);
                if (response["exit_code"] != 0 || !fs::exists(output)) {
                    throw std::runtime_error("native renderer capture failed");
                }
                response["video"] = fs::absolute(output).string();
                response["timeline"] = output + ".json";
            }
#ifdef FORGE_VIDEO
            else if (command == "video_test") {
                int width = 320, height = 180, fps = q.value("fps", 24),
                    frames = q.value("frames", 24);
                if (frames < 1 || frames > 240) {
                    throw std::invalid_argument("video test is bounded to 240 frames");
                }
                std::string output = q.at("path");
                forge::VideoRecorder video(
                    {output, width, height, fps, fs::path(output).extension() == ".mov"});
                if (!video.error().empty()) {
                    throw std::runtime_error(video.error());
                }
                std::vector<uint8_t> pixels(width * height * 4);
                for (int frame = 0; frame < frames; frame++) {
                    for (int y = 0; y < height; y++) {
                        for (int x = 0; x < width; x++) {
                            size_t i = (y * width + x) * 4;
                            pixels[i] = uint8_t(x * 255 / width);
                            pixels[i + 1] = uint8_t(y * 255 / height);
                            pixels[i + 2] = uint8_t(frame * 255 / std::max(1, frames - 1));
                            pixels[i + 3] = 255;
                        }
                    }
                    if (!video.pushBGRA(pixels.data(), width * 4)) {
                        throw std::runtime_error(video.error());
                    }
                }
                if (!video.finish()) {
                    throw std::runtime_error(video.error());
                }
                response = {{"path", output},
                            {"frames", video.frames()},
                            {"fps", fps},
                            {"duration_seconds", double(frames) / fps},
                            {"source", "synthetic encoder verification"}};
            }
#endif
#if FORGE_REFERENCE_REVIEW
            else if (auto bResp = forge::blender::blenderSessionCommand(q)) {
                response = std::move(*bResp);
            }
#endif
            else {
                throw std::invalid_argument("unknown command");
            }
            response["ok"] = response.value("ok", response.value("spatial_pass", true));
            if (fields && response.at("ok").get<bool>()) {
                response = selectedResponse(response, *fields);
            }
        } catch (const forge::LanguageError& error) {
            response = {{"ok", false}, {"error", error.what()},
                        {"line", error.line}, {"column", error.column}};
        } catch (const std::exception& error) {
            response = {{"ok", false}, {"error", error.what()}};
        }
        if (reqId.has_value()) {
            response["request_id"] = *reqId;
        }
        std::cout << response.dump() << std::endl;
        if (quit) {
            break;
        }
    }
    return 0;
}
