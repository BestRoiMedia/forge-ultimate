#include "forge/McpServer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace forge {
namespace {

using J = nlohmann::json;
namespace fs = std::filesystem;

struct ProcessResult {
    int exitCode = -1;
    bool spawnFailed = false;
    std::string stdoutText;
    std::string stderrText;
};

#ifdef _WIN32
std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring out(needed, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), needed);
    return out;
}

std::wstring quoteWindowsArg(const std::string& arg) {
    std::wstring w = utf8ToWide(arg);
    if (!w.empty() && w.find_first_of(L" \t\n\v\"") == std::wstring::npos) return w;
    std::wstring q = L"\"";
    for (auto it = w.begin();; ++it) {
        size_t backslashes = 0;
        while (it != w.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == w.end()) {
            q.append(backslashes * 2, L'\\');
            break;
        } else if (*it == L'"') {
            q.append(backslashes * 2 + 1, L'\\');
            q.push_back(L'"');
        } else {
            q.append(backslashes, L'\\');
            q.push_back(*it);
        }
    }
    q.push_back(L'"');
    return q;
}

std::string readPipeAll(HANDLE h) {
    std::string out;
    char buf[4096];
    DWORD n = 0;
    while (ReadFile(h, buf, sizeof(buf), &n, nullptr) && n > 0) {
        out.append(buf, n);
    }
    return out;
}

ProcessResult runSubprocessDirect(const std::string& exe,
                                  const std::vector<std::string>& args,
                                  bool /*searchPath*/) {
    ProcessResult res;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE outRead = nullptr, outWrite = nullptr;
    HANDLE errRead = nullptr, errWrite = nullptr;
    if (!CreatePipe(&outRead, &outWrite, &sa, 0) || !CreatePipe(&errRead, &errWrite, &sa, 0)) {
        res.spawnFailed = true;
        res.stderrText = "CreatePipe failed";
        return res;
    }
    SetHandleInformation(outRead, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(errRead, HANDLE_FLAG_INHERIT, 0);

    std::wstring cmdLine = quoteWindowsArg(exe);
    for (const auto& a : args) {
        cmdLine.push_back(L' ');
        cmdLine += quoteWindowsArg(a);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = outWrite;
    si.hStdError = errWrite;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> cmdBuf(cmdLine.begin(), cmdLine.end());
    cmdBuf.push_back(L'\0');

    BOOL ok = CreateProcessW(nullptr, cmdBuf.data(), nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(outWrite);
    CloseHandle(errWrite);
    if (!ok) {
        CloseHandle(outRead);
        CloseHandle(errRead);
        res.spawnFailed = true;
        res.stderrText = "Failed to spawn executable: " + exe;
        return res;
    }

    res.stdoutText = readPipeAll(outRead);
    res.stderrText = readPipeAll(errRead);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    res.exitCode = int(code);
    CloseHandle(outRead);
    CloseHandle(errRead);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return res;
}
#else
ProcessResult runSubprocessDirect(const std::string& exe,
                                  const std::vector<std::string>& args,
                                  bool searchPath) {
    ProcessResult res;
    int outPipe[2] = {-1, -1};
    int errPipe[2] = {-1, -1};
    if (pipe(outPipe) != 0) {
        res.spawnFailed = true;
        res.stderrText = "pipe(stdout) failed";
        return res;
    }
    if (pipe(errPipe) != 0) {
        close(outPipe[0]);
        close(outPipe[1]);
        res.spawnFailed = true;
        res.stderrText = "pipe(stderr) failed";
        return res;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(outPipe[0]);
        close(outPipe[1]);
        close(errPipe[0]);
        close(errPipe[1]);
        res.spawnFailed = true;
        res.stderrText = "fork failed";
        return res;
    }

    if (pid == 0) {
        // Child: redirect stdin to /dev/null and stdout/stderr to capture pipes
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        dup2(outPipe[1], STDOUT_FILENO);
        dup2(errPipe[1], STDERR_FILENO);
        close(outPipe[0]);
        close(outPipe[1]);
        close(errPipe[0]);
        close(errPipe[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);

        if (searchPath) {
            execvp(exe.c_str(), argv.data());
        } else {
            execv(exe.c_str(), argv.data());
        }
        _exit(127);
    }

    close(outPipe[1]);
    close(errPipe[1]);

    // Read both pipes using select() to avoid deadlock when child writes lots to stderr
    bool outOpen = true;
    bool errOpen = true;
    std::array<char, 4096> buf{};
    while (outOpen || errOpen) {
        fd_set rfds;
        FD_ZERO(&rfds);
        int maxFd = -1;
        if (outOpen) {
            FD_SET(outPipe[0], &rfds);
            maxFd = std::max(maxFd, outPipe[0]);
        }
        if (errOpen) {
            FD_SET(errPipe[0], &rfds);
            maxFd = std::max(maxFd, errPipe[0]);
        }
        int sel = select(maxFd + 1, &rfds, nullptr, nullptr, nullptr);
        if (sel < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (outOpen && FD_ISSET(outPipe[0], &rfds)) {
            ssize_t n = read(outPipe[0], buf.data(), buf.size());
            if (n > 0) {
                res.stdoutText.append(buf.data(), size_t(n));
            } else {
                outOpen = false;
            }
        }
        if (errOpen && FD_ISSET(errPipe[0], &rfds)) {
            ssize_t n = read(errPipe[0], buf.data(), buf.size());
            if (n > 0) {
                res.stderrText.append(buf.data(), size_t(n));
            } else {
                errOpen = false;
            }
        }
    }
    close(outPipe[0]);
    close(errPipe[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status)) {
        res.exitCode = WEXITSTATUS(status);
        if (res.exitCode == 127) {
            res.spawnFailed = true;
        }
    } else if (WIFSIGNALED(status)) {
        res.exitCode = 128 + WTERMSIG(status);
    }
    return res;
}
#endif

std::string trimCopy(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::string findDefaultNedoWeights(const std::string& exePath) {
    std::vector<fs::path> candidates;
    if (!exePath.empty()) {
        fs::path p = fs::path(exePath).parent_path();
        candidates.push_back(p / "models" / "forge_nedo_cloth_v1.safetensors");
        candidates.push_back(p.parent_path() / "models" / "forge_nedo_cloth_v1.safetensors");
        candidates.push_back(p.parent_path().parent_path() / "models" / "forge_nedo_cloth_v1.safetensors");
    }
#ifdef FORGE_SOURCE_DIR
    candidates.push_back(fs::path(FORGE_SOURCE_DIR) / "models" / "forge_nedo_cloth_v1.safetensors");
#endif
    candidates.push_back(fs::current_path() / "models" / "forge_nedo_cloth_v1.safetensors");
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
            return fs::absolute(c, ec).string();
        }
    }
    return "";
}

std::string requireString(const J& args, const char* key) {
    if (!args.contains(key) || !args.at(key).is_string() || args.at(key).get<std::string>().empty()) {
        throw std::invalid_argument(std::string("Missing required non-empty string argument: ") + key);
    }
    return args.at(key).get<std::string>();
}

std::string optionalString(const J& args, const char* key, const std::string& def = "") {
    if (!args.contains(key) || args.at(key).is_null()) return def;
    if (!args.at(key).is_string()) {
        throw std::invalid_argument(std::string("Argument must be a string: ") + key);
    }
    return args.at(key).get<std::string>();
}

bool optionalBool(const J& args, const char* key, bool def = false) {
    if (!args.contains(key) || args.at(key).is_null()) return def;
    if (!args.at(key).is_boolean()) {
        throw std::invalid_argument(std::string("Argument must be a boolean: ") + key);
    }
    return args.at(key).get<bool>();
}

int optionalInt(const J& args, const char* key, int def) {
    if (!args.contains(key) || args.at(key).is_null()) return def;
    if (!args.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string("Argument must be an integer: ") + key);
    }
    return args.at(key).get<int>();
}

double optionalDouble(const J& args, const char* key, double def) {
    if (!args.contains(key) || args.at(key).is_null()) return def;
    if (!args.at(key).is_number()) {
        throw std::invalid_argument(std::string("Argument must be a number: ") + key);
    }
    return args.at(key).get<double>();
}

J makeToolResult(const std::string& text, bool isError, const std::optional<J>& structured = std::nullopt) {
    J res = {
        {"content", J::array({{{"type", "text"}, {"text", text}}})},
        {"isError", isError},
    };
    if (structured.has_value() && structured->is_object()) {
        res["structuredContent"] = *structured;
    }
    return res;
}

J executeForgeCliTool(const std::string& forgeExe, const std::vector<std::string>& cliArgs) {
    if (forgeExe.empty()) {
        return makeToolResult("Unable to locate forge-ultimate executable for tool execution.", true);
    }
    const ProcessResult pr = runSubprocessDirect(forgeExe, cliArgs, false);
    if (pr.spawnFailed) {
        return makeToolResult(
            "Failed to launch forge-ultimate executable at '" + forgeExe + "': " + pr.stderrText, true);
    }

    const std::string trimmed = trimCopy(pr.stdoutText);
    std::optional<J> parsed;
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        try {
            parsed = J::parse(trimmed);
        } catch (...) {
            parsed = std::nullopt;
        }
    }

    const bool isErr = pr.exitCode != 0;
    if (parsed.has_value() && parsed->is_object()) {
        J obj = *parsed;
        obj["exit_code"] = pr.exitCode;
        if (!pr.stderrText.empty() && isErr) {
            obj["stderr"] = trimCopy(pr.stderrText);
        }
        return makeToolResult(obj.dump(2), isErr, obj);
    }

    std::string combined = trimmed;
    if (!pr.stderrText.empty()) {
        if (!combined.empty()) combined += "\n";
        combined += "[stderr]\n" + trimCopy(pr.stderrText);
    }
    if (combined.empty()) {
        combined = isErr ? ("forge-ultimate exited with code " + std::to_string(pr.exitCode)) : "ok";
    }
    return makeToolResult(combined, isErr);
}

J executeGltfValidatorTool(const std::string& validatorExe, const J& args) {
    const std::string inputPath = requireString(args, "input_path");
    const bool validateResources = optionalBool(args, "validate_resources", true);

    std::vector<std::string> vargs;
    vargs.push_back("-o");
    if (!validateResources) {
        vargs.push_back("--no-validate-resources");
    }
    vargs.push_back(inputPath);

    const std::string exe = validatorExe.empty() ? "gltf_validator" : validatorExe;
    const bool usePath = validatorExe.empty();
    const ProcessResult pr = runSubprocessDirect(exe, vargs, usePath);
    if (pr.spawnFailed) {
        J err = {
            {"ok", false},
            {"validator_found", false},
            {"error", "Khronos gltf_validator binary not found on PATH."},
            {"install_hint", "Download from https://github.com/KhronosGroup/glTF-Validator/releases and place `gltf_validator` on PATH."},
        };
        return makeToolResult(err.dump(2), true, err);
    }

    const std::string trimmed = trimCopy(pr.stdoutText);
    try {
        J report = J::parse(trimmed);
        const J issues = report.value("issues", J::object());
        const int numErrors = issues.value("numErrors", 0);
        const int numWarnings = issues.value("numWarnings", 0);
        const int numInfos = issues.value("numInfos", 0);
        const int numHints = issues.value("numHints", 0);
        const bool valid = (pr.exitCode == 0 && numErrors == 0);

        J summary = {
            {"ok", valid},
            {"valid", valid},
            {"validator_version", report.value("validatorVersion", "")},
            {"input_path", inputPath},
            {"num_errors", numErrors},
            {"num_warnings", numWarnings},
            {"num_infos", numInfos},
            {"num_hints", numHints},
            {"info", report.value("info", J::object())},
            {"messages", issues.value("messages", J::array())},
        };
        return makeToolResult(summary.dump(2), !valid, summary);
    } catch (...) {
        std::string msg = trimmed.empty() ? trimCopy(pr.stderrText) : trimmed;
        if (msg.empty()) msg = "gltf_validator exited with code " + std::to_string(pr.exitCode);
        return makeToolResult(msg, true);
    }
}

J dispatchToolCall(const std::string& name, const J& args, const McpServerConfig& cfg) {
    const std::string forgeExe = cfg.forgeExecutable.empty() ? resolveCurrentExecutablePath() : cfg.forgeExecutable;

    if (name == "forge_inspect_mesh") {
        const std::string inGlb = requireString(args, "input_glb");
        const std::string outGlb = optionalString(args, "output_glb");
        const bool doFix = optionalBool(args, "fix", false);
        const std::string meshLayer = optionalString(args, "mesh_layer");

        if (!doFix && outGlb.empty()) {
            std::vector<std::string> a = {"mesh-analyze", inGlb};
            if (!meshLayer.empty()) {
                a.push_back("--mesh");
                a.push_back(meshLayer);
            }
            return executeForgeCliTool(forgeExe, a);
        }

        std::string resolvedOut = outGlb;
        if (resolvedOut.empty()) {
            fs::path p(inGlb);
            resolvedOut = (p.parent_path() / (p.stem().string() + "_repaired.glb")).string();
        }
        std::vector<std::string> a = {"inspect", inGlb, resolvedOut};
        if (doFix) a.push_back("--fix");
        if (optionalBool(args, "write_mask", false)) a.push_back("--write-mask");
        if (args.contains("max_passes")) {
            a.push_back("--max-passes");
            a.push_back(std::to_string(optionalInt(args, "max_passes", 2)));
        }
        if (!meshLayer.empty()) {
            a.push_back("--mesh");
            a.push_back(meshLayer);
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_segment_mesh") {
        std::vector<std::string> a = {
            "segment-mesh",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        if (optionalBool(args, "visualize_colors", false)) a.push_back("--visualize-colors");
        if (optionalBool(args, "split_regions", false)) a.push_back("--split-regions");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_auto_rig_refine") {
        std::vector<std::string> a = {
            "auto-rig-refine",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        const std::string arch = optionalString(args, "archetype", "auto");
        if (!arch.empty() && arch != "auto") {
            a.push_back("--archetype");
            a.push_back(arch);
        }
        if (args.contains("digits") && !args.at("digits").is_null()) {
            if (args.at("digits").is_number_integer()) {
                a.push_back("--digits");
                a.push_back(std::to_string(args.at("digits").get<int>()));
            } else if (args.at("digits").is_string()) {
                a.push_back("--digits");
                a.push_back(args.at("digits").get<std::string>());
            }
        }
        if (!optionalBool(args, "include_fingers", true)) a.push_back("--no-fingers");
        if (!optionalBool(args, "include_twist", true)) a.push_back("--no-twist");
        if (!optionalBool(args, "include_jaw", true)) a.push_back("--no-jaw");
        if (!optionalBool(args, "enable_joint_loops", true)) a.push_back("--no-joint-loops");
        if (!optionalBool(args, "run_anim_audit", true)) a.push_back("--no-anim-audit");
        if (args.contains("loop_rings")) {
            a.push_back("--loop-rings");
            a.push_back(std::to_string(optionalInt(args, "loop_rings", 3)));
        }
        const std::string clips = optionalString(args, "clips");
        if (!clips.empty()) {
            a.push_back("--clips");
            a.push_back(clips);
        }
        if (args.contains("frames")) {
            a.push_back("--frames");
            a.push_back(std::to_string(optionalInt(args, "frames", 24)));
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_articulation_refine") {
        std::vector<std::string> a = {
            "articulation-refine",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        const std::string mode = optionalString(args, "mode", "both");
        if (mode == "topology-only") a.push_back("--topo-only");
        else if (mode == "skin-only") a.push_back("--skin-only");
        else if (mode != "both") {
            throw std::invalid_argument("mode must be one of: both, topology-only, skin-only");
        }
        if (!optionalBool(args, "enable_joint_loops", true)) a.push_back("--no-joint-loops");
        if (args.contains("loop_rings")) {
            a.push_back("--loop-rings");
            a.push_back(std::to_string(optionalInt(args, "loop_rings", 3)));
        }
        if (optionalBool(args, "require_improvement", false)) a.push_back("--require-improvement");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_integrity_gate") {
        std::vector<std::string> a = {
            "integrity-gate",
            requireString(args, "before_glb"),
            requireString(args, "after_glb"),
        };
        if (optionalBool(args, "require_improvement", false)) a.push_back("--require-improvement");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_nedo_cloth") {
        std::vector<std::string> a = {
            "nedo-cloth",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        const std::string solver = optionalString(args, "solver", "nedo");
        a.push_back("--solver");
        a.push_back(solver);
        std::string weights = optionalString(args, "weights_path");
        if (weights.empty() && solver == "nedo") {
            weights = findDefaultNedoWeights(forgeExe);
        }
        if (!weights.empty()) {
            a.push_back("--weights");
            a.push_back(weights);
        }
        const std::string clip = optionalString(args, "clip", "combat");
        if (!clip.empty()) {
            a.push_back("--clip");
            a.push_back(clip);
        }
        if (args.contains("frames")) {
            a.push_back("--frames");
            a.push_back(std::to_string(optionalInt(args, "frames", 24)));
        }
        if (args.contains("iters")) {
            a.push_back("--iters");
            a.push_back(std::to_string(optionalInt(args, "iters", 8)));
        }
        if (args.contains("margin_mm")) {
            a.push_back("--margin-mm");
            a.push_back(std::to_string(optionalDouble(args, "margin_mm", 6.5)));
        }
        if (!optionalBool(args, "compare_baseline", true)) a.push_back("--no-baseline");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_animation_audit") {
        std::vector<std::string> a = {
            "animation-audit",
            requireString(args, "input_glb"),
        };
        const std::string clips = optionalString(args, "clips");
        if (!clips.empty()) {
            a.push_back("--clips");
            a.push_back(clips);
        }
        if (args.contains("frames")) {
            a.push_back("--frames");
            a.push_back(std::to_string(optionalInt(args, "frames", 24)));
        }
        const std::string kfDir = optionalString(args, "export_keyframes_dir");
        if (!kfDir.empty()) {
            a.push_back("--export-keyframes");
            a.push_back(kfDir);
        }
        if (optionalBool(args, "clay", false)) a.push_back("--clay");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_engine_export") {
        std::vector<std::string> a = {
            "engine-export",
            requireString(args, "input_glb"),
            requireString(args, "output_dir"),
            "--target",
            optionalString(args, "target", "both"),
        };
        if (!optionalBool(args, "bake_psd_morphs", true)) a.push_back("--no-psd-morphs");
        if (!optionalBool(args, "embed_animations", true)) a.push_back("--no-animations");
        if (!optionalBool(args, "write_shaders", true)) a.push_back("--no-shaders");
        if (args.contains("frames")) {
            a.push_back("--frames");
            a.push_back(std::to_string(optionalInt(args, "frames", 24)));
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_remesh_retopo") {
        const std::string method = optionalString(args, "engine", "tessimate");
        if (method != "tessimate" && method != "density-remesh" && method != "stage3-refine" &&
            method != "flex-dual-remesh") {
            throw std::invalid_argument(
                "engine must be one of: tessimate, density-remesh, stage3-refine, flex-dual-remesh");
        }
        std::vector<std::string> a = {
            method,
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        if (args.contains("target_quads")) {
            a.push_back("--quads");
            a.push_back(std::to_string(optionalInt(args, "target_quads", 3000)));
        }
        if (args.contains("edge_mm")) {
            a.push_back("--edge-mm");
            a.push_back(std::to_string(optionalDouble(args, "edge_mm", 10.0)));
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_voxel_ops") {
        const std::string op = requireString(args, "operation");
        if (op != "vox-import" && op != "vox-export" && op != "vox-sculpt" && op != "vox-render") {
            throw std::invalid_argument("operation must be one of: vox-import, vox-export, vox-sculpt, vox-render");
        }
        std::vector<std::string> a = {
            op,
            requireString(args, "input_path"),
            requireString(args, "output_path"),
        };
        if (args.contains("extra_args") && args.at("extra_args").is_array()) {
            for (const auto& item : args.at("extra_args")) {
                if (!item.is_string()) throw std::invalid_argument("extra_args items must be strings");
                a.push_back(item.get<std::string>());
            }
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_validate_gltf") {
        return executeGltfValidatorTool(cfg.gltfValidatorExecutable, args);
    }

    if (name == "forge_normals_fit") {
        std::vector<std::string> a = {
            "normals-fit",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
            "--mesh",
            requireString(args, "mesh_layer"),
            "--views",
            requireString(args, "views_json"),
            "--normals",
            requireString(args, "normals_dir"),
        };
        if (args.contains("iterations")) {
            a.push_back("--iterations");
            a.push_back(std::to_string(optionalInt(args, "iterations", 120)));
        }
        if (args.contains("strength")) {
            a.push_back("--strength");
            a.push_back(std::to_string(optionalDouble(args, "strength", 1.0)));
        }
        if (args.contains("depth_weight")) {
            a.push_back("--depth-weight");
            a.push_back(std::to_string(optionalDouble(args, "depth_weight", 1.0)));
        }
        if (optionalBool(args, "flip_normal_y", false)) a.push_back("--flip-normal-y");
        if (optionalBool(args, "depth_dark_near", false)) a.push_back("--depth-dark-near");
        if (optionalBool(args, "protect_extremities", false)) a.push_back("--protect-extremities");
        if (optionalBool(args, "dominant_view_blend", false)) a.push_back("--dominant-view-blend");
        if (args.contains("silhouette_erode_px")) {
            a.push_back("--silhouette-erode-px");
            a.push_back(std::to_string(optionalInt(args, "silhouette_erode_px", 0)));
        }
        if (args.contains("hands_feet_weight")) {
            a.push_back("--hands-feet-weight");
            a.push_back(std::to_string(optionalDouble(args, "hands_feet_weight", 1.0)));
        }
        if (args.contains("face_weight")) {
            a.push_back("--face-weight");
            a.push_back(std::to_string(optionalDouble(args, "face_weight", 1.0)));
        }
        if (args.contains("inner_limb_weight")) {
            a.push_back("--inner-limb-weight");
            a.push_back(std::to_string(optionalDouble(args, "inner_limb_weight", 1.0)));
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_anatomy_graft") {
        std::vector<std::string> a = {
            "anatomy-graft",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
        };
        const std::string meshLayer = optionalString(args, "mesh_layer");
        if (!meshLayer.empty()) {
            a.push_back("--mesh");
            a.push_back(meshLayer);
        }
        if (!optionalBool(args, "graft_hands", true)) a.push_back("--no-hands");
        if (!optionalBool(args, "graft_feet", true)) a.push_back("--no-feet");
        if (args.contains("digits")) {
            a.push_back("--digits");
            a.push_back(std::to_string(optionalInt(args, "digits", 5)));
        }
        const std::string footStyle = optionalString(args, "foot_style");
        if (!footStyle.empty()) {
            a.push_back("--foot-style");
            a.push_back(footStyle);
        }
        if (args.contains("finger_curl_deg")) {
            a.push_back("--finger-curl-deg");
            a.push_back(std::to_string(optionalDouble(args, "finger_curl_deg", 14.0)));
        }
        if (args.contains("finger_spread_deg")) {
            a.push_back("--finger-spread-deg");
            a.push_back(std::to_string(optionalDouble(args, "finger_spread_deg", 5.5)));
        }
        if (args.contains("hand_scale")) {
            a.push_back("--hand-scale");
            a.push_back(std::to_string(optionalDouble(args, "hand_scale", 1.0)));
        }
        if (args.contains("foot_scale")) {
            a.push_back("--foot-scale");
            a.push_back(std::to_string(optionalDouble(args, "foot_scale", 1.0)));
        }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_depth_hull") {
        std::vector<std::string> a = {
            "depth-hull",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
            "--views", requireString(args, "views_json"),
        };
        const std::string mapsDir = optionalString(args, "maps_dir");
        if (!mapsDir.empty()) { a.push_back("--maps"); a.push_back(mapsDir); }
        const std::string meshLayer = optionalString(args, "mesh_layer");
        if (!meshLayer.empty()) { a.push_back("--mesh"); a.push_back(meshLayer); }
        if (optionalBool(args, "depth_dark_near", false)) a.push_back("--depth-dark-near");
        if (!optionalBool(args, "deslab_arms", true)) a.push_back("--no-deslab-arms");
        if (!optionalBool(args, "round_corners", true)) a.push_back("--no-round-corners");
        if (!optionalBool(args, "depth_carve", true)) a.push_back("--no-depth-carve");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_face_project") {
        std::vector<std::string> a = {
            "face-project",
            requireString(args, "input_glb"),
            requireString(args, "output_glb"),
            "--face", requireString(args, "face_image"),
        };
        if (args.contains("y_min_frac")) { a.push_back("--y-min-frac"); a.push_back(std::to_string(optionalDouble(args, "y_min_frac", 0.822))); }
        if (args.contains("y_max_frac")) { a.push_back("--y-max-frac"); a.push_back(std::to_string(optionalDouble(args, "y_max_frac", 0.935))); }
        if (args.contains("half_w_frac")) { a.push_back("--half-w-frac"); a.push_back(std::to_string(optionalDouble(args, "half_w_frac", 0.056))); }
        if (args.contains("feather")) { a.push_back("--feather"); a.push_back(std::to_string(optionalDouble(args, "feather", 0.26))); }
        if (args.contains("min_tex_size")) { a.push_back("--min-tex-size"); a.push_back(std::to_string(optionalInt(args, "min_tex_size", 2048))); }
        if (!optionalBool(args, "match_skin_tone", true)) a.push_back("--no-match-skin");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_anatomy_base") {
        std::vector<std::string> a = {
            "anatomy-base",
            requireString(args, "views_json"),
            requireString(args, "output_glb"),
        };
        const std::string style = optionalString(args, "style");
        if (!style.empty()) { a.push_back("--style"); a.push_back(style); }
        const std::string footStyle = optionalString(args, "foot_style");
        if (!footStyle.empty()) { a.push_back("--foot-style"); a.push_back(footStyle); }
        if (args.contains("digits")) { a.push_back("--digits"); a.push_back(std::to_string(optionalInt(args, "digits", 5))); }
        if (!optionalBool(args, "include_hair_shell", true)) a.push_back("--no-hair");
        if (!optionalBool(args, "hollow_skirt", true)) a.push_back("--no-hollow-skirt");
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_trellis_shape") {
        std::vector<std::string> a = {
            "trellis-shape",
            requireString(args, "front_image"),
            requireString(args, "output_glb"),
        };
        const std::string rear = optionalString(args, "rear_image");
        if (!rear.empty()) { a.push_back("--rear"); a.push_back(rear); }
        const std::string views = optionalString(args, "views_json");
        if (!views.empty()) { a.push_back("--views"); a.push_back(views); }
        const std::string weights = optionalString(args, "weights_dir", "auto");
        a.push_back("--weights"); a.push_back(weights);
        const std::string dinov3 = optionalString(args, "dinov3_path", "auto");
        a.push_back("--dinov3"); a.push_back(dinov3);
        if (args.contains("height_m")) { a.push_back("--height-m"); a.push_back(std::to_string(optionalDouble(args, "height_m", 1.66))); }
        if (!optionalBool(args, "paint", false)) { a.push_back("--paint"); a.push_back("off"); }
        return executeForgeCliTool(forgeExe, a);
    }

    if (name == "forge_run_cli") {
        if (!args.contains("args") || !args.at("args").is_array() || args.at("args").empty()) {
            throw std::invalid_argument("args must be a non-empty array of CLI argument strings");
        }
        std::vector<std::string> a;
        a.reserve(args.at("args").size());
        for (const auto& item : args.at("args")) {
            if (!item.is_string()) throw std::invalid_argument("Every entry in args must be a string");
            a.push_back(item.get<std::string>());
        }
        if (a.front() == "mcp") {
            throw std::invalid_argument("Recursive invocation of 'mcp' subcommand is forbidden");
        }
        return executeForgeCliTool(forgeExe, a);
    }

    return makeToolResult("Unknown Forge Ultimate MCP tool: " + name, true);
}

enum class Framing { Unknown, Ndjson, ContentLength };

bool readMcpFrame(std::istream& in, std::string& payload, Framing& framing) {
    payload.clear();
    while (true) {
        int c = in.peek();
        if (c == EOF) return false;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            in.get();
            continue;
        }
        break;
    }

    int first = in.peek();
    if (first == EOF) return false;

    if (first == '{' || first == '[') {
        if (framing == Framing::Unknown) framing = Framing::Ndjson;
        return static_cast<bool>(std::getline(in, payload));
    }

    // LSP / Content-Length header framing
    framing = Framing::ContentLength;
    size_t contentLength = 0;
    std::string headerLine;
    while (std::getline(in, headerLine)) {
        if (!headerLine.empty() && headerLine.back() == '\r') headerLine.pop_back();
        if (headerLine.empty()) break;
        const size_t colon = headerLine.find(':');
        if (colon != std::string::npos) {
            std::string key = headerLine.substr(0, colon);
            std::transform(key.begin(), key.end(), key.begin(),
                           [](unsigned char ch) { return char(std::tolower(ch)); });
            if (trimCopy(key) == "content-length") {
                contentLength = size_t(std::stoull(trimCopy(headerLine.substr(colon + 1))));
            }
        }
    }
    if (contentLength == 0 || contentLength > 16 * 1024 * 1024) return false;
    payload.resize(contentLength);
    in.read(payload.data(), std::streamsize(contentLength));
    return in.gcount() == std::streamsize(contentLength);
}

void writeMcpFrame(std::ostream& out, const J& msg, Framing framing) {
    const std::string body = msg.dump();
    if (framing == Framing::ContentLength) {
        out << "Content-Length: " << body.size() << "\r\n\r\n" << body;
    } else {
        out << body << '\n';
    }
    out.flush();
}

} // namespace

std::string resolveCurrentExecutablePath(const char* argv0) {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string buf(size, '\0');
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            std::error_code ec;
            auto canon = fs::weakly_canonical(fs::path(buf.c_str()), ec);
            return ec ? std::string(buf.c_str()) : canon.string();
        }
    }
#elif defined(_WIN32)
    std::wstring buf(32768, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
    if (len > 0 && len < buf.size()) {
        buf.resize(len);
        int utf8Len = WideCharToMultiByte(CP_UTF8, 0, buf.data(), int(buf.size()), nullptr, 0, nullptr, nullptr);
        std::string out(utf8Len, '\0');
        WideCharToMultiByte(CP_UTF8, 0, buf.data(), int(buf.size()), out.data(), utf8Len, nullptr, nullptr);
        return out;
    }
#else
    std::error_code ec;
    auto p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !p.empty()) return p.string();
#endif
    if (argv0 && argv0[0] != '\0') {
        std::error_code ec;
        auto abs = fs::absolute(fs::path(argv0), ec);
        return ec ? std::string(argv0) : abs.string();
    }
    return "";
}

J mcpToolDefinitions() {
    return J::array({
        {
            {"name", "forge_inspect_mesh"},
            {"description", "Inspect a 3D GLB mesh for non-manifold edges, holes, spikes/spurs, UVs, and surface defects; optionally apply automatic repair (--fix)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to the input .glb mesh file."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Optional path for repaired .glb output (implies repair)."}}},
                    {"fix", {{"type", "boolean"}, {"description", "Enable automatic mesh repair (default: false)."}}},
                    {"write_mask", {{"type", "boolean"}, {"description", "Write vertex defect mask attribute to output GLB."}}},
                    {"max_passes", {{"type", "integer"}, {"description", "Maximum repair passes (default: 2)."}}},
                    {"mesh_layer", {{"type", "string"}, {"description", "Optional named mesh layer to target."}}},
                }},
                {"required", J::array({"input_glb"})},
            }},
        },
        {
            {"name", "forge_segment_mesh"},
            {"description", "Run automatic 7-class semantic mesh segmentation (Body, Cloth, Rigid, Armor, Hair, Tail, Soft) writing the _FORGE_SEMANTIC vertex attribute to a GLB."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to input character .glb file."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to output segmented .glb file."}}},
                    {"visualize_colors", {{"type", "boolean"}, {"description", "Bake semantic debug palette colors into vertex colors."}}},
                    {"split_regions", {{"type", "boolean"}, {"description", "Split output primitives by semantic class."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_auto_rig_refine"},
            {"description", "Automatically detect anatomy (0/3/4/5 digits per hand, optional Tail1..4), generate a skeleton with geodesic heat skinning, apply 7-gate conservative articulation refinement with automatic rollback, and run multi-clip animation audit."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to unrigged or rigged input character .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to rigged & refined output .glb."}}},
                    {"archetype", {{"type", "string"}, {"description", "Rig template: auto, humanoid, quadruped, biped (default: auto)."}}},
                    {"digits", {{"type", "string"}, {"description", "Digits per hand override: 'auto', '0', '3', '4', or '5' (default: 'auto')."}}},
                    {"include_fingers", {{"type", "boolean"}, {"description", "Generate articulated finger joints (default: true)."}}},
                    {"include_twist", {{"type", "boolean"}, {"description", "Generate forearm/upper-arm twist bones (default: true)."}}},
                    {"include_jaw", {{"type", "boolean"}, {"description", "Generate jaw bone (default: true)."}}},
                    {"enable_joint_loops", {{"type", "boolean"}, {"description", "Insert deformation-aware edge loops around shoulders/elbows/hips/knees (default: true)."}}},
                    {"loop_rings", {{"type", "integer"}, {"description", "Edge-loop rings per major joint (default: 3)."}}},
                    {"run_anim_audit", {{"type", "boolean"}, {"description", "Run 4-clip deformation audit after rigging (default: true)."}}},
                    {"clips", {{"type", "string"}, {"description", "Comma-separated animation audit clips (default: 'walk,run,combat,finger_grip')."}}},
                    {"frames", {{"type", "integer"}, {"description", "Frames per animation audit clip (default: 24)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_articulation_refine"},
            {"description", "Run conservative joint-region topology and/or skin refinement on an already-rigged GLB under strict 7-gate surface integrity with automatic rollback."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to rigged input .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to refined output .glb."}}},
                    {"mode", {{"type", "string"}, {"enum", J::array({"both", "topology-only", "skin-only"})}, {"description", "Refinement mode (default: both)."}}},
                    {"enable_joint_loops", {{"type", "boolean"}, {"description", "Enable deformation-aware joint edge loops (default: true)."}}},
                    {"loop_rings", {{"type", "integer"}, {"description", "Joint loop rings (default: 3)."}}},
                    {"require_improvement", {{"type", "boolean"}, {"description", "Require measurable deformation improvement to commit."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_integrity_gate"},
            {"description", "Audit before/after character GLBs against Forge Ultimate's 7 hard surface & deformation integrity gates (0 new holes, 0 new fragments, seam preservation, skin preservation)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"before_glb", {{"type", "string"}, {"description", "Path to source baseline .glb."}}},
                    {"after_glb", {{"type", "string"}, {"description", "Path to refined candidate .glb."}}},
                    {"require_improvement", {{"type", "boolean"}, {"description", "Fail gate unless deformation strictly improves."}}},
                }},
                {"required", J::array({"before_glb", "after_glb"})},
            }},
        },
        {
            {"name", "forge_nedo_cloth"},
            {"description", "Run Forge Ultimate's zero-Python C++20 ForgeNeDO 101K-param neural cloth solver (or XPBD baseline) on a segmented rigged character GLB with animated body-BVH penetration truncation."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to rigged/segmented input .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to cloth-simulated output .glb."}}},
                    {"solver", {{"type", "string"}, {"enum", J::array({"nedo", "xpbd"})}, {"description", "Cloth solver backend (default: nedo)."}}},
                    {"weights_path", {{"type", "string"}, {"description", "Optional path to .safetensors weights (auto-discovers models/forge_nedo_cloth_v1.safetensors when omitted)."}}},
                    {"clip", {{"type", "string"}, {"description", "Motion clip to simulate (default: combat)."}}},
                    {"frames", {{"type", "integer"}, {"description", "Number of animation frames (default: 24)."}}},
                    {"iters", {{"type", "integer"}, {"description", "Solver iterations per substep (default: 8)."}}},
                    {"margin_mm", {{"type", "number"}, {"description", "Body collision clearance margin in millimeters (default: 6.5)."}}},
                    {"compare_baseline", {{"type", "boolean"}, {"description", "Include DQS skin-only baseline metrics in report (default: true)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_animation_audit"},
            {"description", "Audit skeletal deformation across walk, run, combat, and finger_grip animation sequences, reporting surface area drift, volume preservation, and flipped faces."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to rigged .glb character."}}},
                    {"clips", {{"type", "string"}, {"description", "Comma-separated clip names (default: 'walk,run,combat,finger_grip')."}}},
                    {"frames", {{"type", "integer"}, {"description", "Frames per clip (default: 24)."}}},
                    {"export_keyframes_dir", {{"type", "string"}, {"description", "Optional directory to write keyframe GLBs."}}},
                    {"clay", {{"type", "boolean"}, {"description", "Strip PBR textures during export (default: false)."}}},
                }},
                {"required", J::array({"input_glb"})},
            }},
        },
        {
            {"name", "forge_engine_export"},
            {"description", "Export engine-ready Unreal Engine 5.8 and/or Unity 6 packages with grounded root skeleton, baked PSD DQS-corrective morph targets, binary FBX 7500, and SM6.0-verified HLSL/USF shaders."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to rigged character .glb."}}},
                    {"output_dir", {{"type", "string"}, {"description", "Output directory for engine packages."}}},
                    {"target", {{"type", "string"}, {"enum", J::array({"both", "unreal", "unity"})}, {"description", "Target game engine(s) (default: both)."}}},
                    {"bake_psd_morphs", {{"type", "boolean"}, {"description", "Bake pose-space DQS corrective morph targets (default: true)."}}},
                    {"embed_animations", {{"type", "boolean"}, {"description", "Embed animation clips into exported assets (default: true)."}}},
                    {"write_shaders", {{"type", "boolean"}, {"description", "Emit Unity HLSL and Unreal USF DQS shader modules (default: true)."}}},
                    {"frames", {{"type", "integer"}, {"description", "Animation frames per clip (default: 24)."}}},
                }},
                {"required", J::array({"input_glb", "output_dir"})},
            }},
        },
        {
            {"name", "forge_remesh_retopo"},
            {"description", "Run headless topology optimization or remeshing (tessimate, density-remesh, stage3-refine, or flex-dual-remesh) on a GLB mesh."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"engine", {{"type", "string"}, {"enum", J::array({"tessimate", "density-remesh", "stage3-refine", "flex-dual-remesh"})}, {"description", "Remeshing engine (default: tessimate)."}}},
                    {"input_glb", {{"type", "string"}, {"description", "Path to input .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to output .glb."}}},
                    {"target_quads", {{"type", "integer"}, {"description", "Target quad count (optional)."}}},
                    {"edge_mm", {{"type", "number"}, {"description", "Target edge length in millimeters (optional)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_voxel_ops"},
            {"description", "Run sparse-band ForgeVoxel operations (vox-import, vox-export, vox-sculpt, vox-render) for volumetric sculpting and rendering."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"operation", {{"type", "string"}, {"enum", J::array({"vox-import", "vox-export", "vox-sculpt", "vox-render"})}, {"description", "Voxel subcommand."}}},
                    {"input_path", {{"type", "string"}, {"description", "Input mesh or .fvox file."}}},
                    {"output_path", {{"type", "string"}, {"description", "Output .fvox, .glb, or image path."}}},
                    {"extra_args", {{"type", "array"}, {"items", {{"type", "string"}}}, {"description", "Optional extra CLI flags for the voxel command."}}},
                }},
                {"required", J::array({"operation", "input_path", "output_path"})},
            }},
        },
        {
            {"name", "forge_normals_fit"},
            {"description", "Sculpt a 3D mesh layer to match multi-view camera-space normal maps and optional depth maps (accepts binary .nrm/.dep or direct RGB normal PNGs & grayscale depth PNGs from Nano Banana 3, Blender, or Marigold)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to input base mesh .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to sculpted output .glb."}}},
                    {"mesh_layer", {{"type", "string"}, {"description", "Name of mesh layer inside the GLB to sculpt."}}},
                    {"views_json", {{"type", "string"}, {"description", "Path to calibrated views.json matching the map directory."}}},
                    {"normals_dir", {{"type", "string"}, {"description", "Directory containing <view>_normal.png (or .nrm) and optional <view>_depth.png (or .dep)."}}},
                    {"iterations", {{"type", "integer"}, {"description", "Conjugate-gradient iterations per outer pass (default: 120)."}}},
                    {"strength", {{"type", "number"}, {"description", "Normal-fitting strength 0..1 (default: 1.0)."}}},
                    {"depth_weight", {{"type", "number"}, {"description", "Weight for optional depth detail maps (default: 1.0)."}}},
                    {"flip_normal_y", {{"type", "boolean"}, {"description", "Flip green channel for DirectX Y-down normal PNGs (default: false, OpenGL +Y up)."}}},
                    {"depth_dark_near", {{"type", "boolean"}, {"description", "Set true if depth PNG encodes dark=near instead of bright=near (default: false)."}}},
                    {"protect_extremities", {{"type", "boolean"}, {"description", "Regional authority preset: keep full map detail on clothing/hair while protecting hands/feet (0.08), face oval (0.35), and inner limbs (0.25) with 2 px silhouette erosion and dominant-view blending."}}},
                    {"hands_feet_weight", {{"type", "number"}, {"description", "Regional map authority [0..1] on hands/wrists and feet/ankles."}}},
                    {"face_weight", {{"type", "number"}, {"description", "Regional map authority [0..1] on anterior face oval."}}},
                    {"inner_limb_weight", {{"type", "number"}, {"description", "Regional map authority [0..1] on occluded inner legs and inner arms."}}},
                    {"silhouette_erode_px", {{"type", "integer"}, {"description", "Erode normal/depth borders by N pixels to avoid rim artifacts."}}},
                    {"dominant_view_blend", {{"type", "boolean"}, {"description", "Use orthogonal-view priority + sharp facing^6 blending."}}},
                }},
                {"required", J::array({"input_glb", "output_glb", "mesh_layer", "views_json", "normals_dir"})},
            }},
        },
        {
            {"name", "forge_anatomy_graft"},
            {"description", "Replace blobby visual-hull hands and lumpy feet on a watertight humanoid base mesh with auto-fitted procedural Manifold separated N-fingered hands (3/4/5 digits) and flat-grounded feet/slippers/boots with wrist/ankle seam fairing."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Path to watertight humanoid input .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Path to grafted output .glb."}}},
                    {"mesh_layer", {{"type", "string"}, {"description", "Mesh layer name inside the GLB (default: 'character')."}}},
                    {"graft_hands", {{"type", "boolean"}, {"description", "Graft procedural separated-finger hands at measured wrists (default: true)."}}},
                    {"graft_feet", {{"type", "boolean"}, {"description", "Graft flat-grounded procedural feet/slippers at measured ankles (default: true)."}}},
                    {"digits", {{"type", "integer"}, {"description", "Separated digits per hand: 3, 4, or 5 (default: 5)."}}},
                    {"foot_style", {{"type", "string"}, {"enum", J::array({"slipper", "bare", "boot"})}, {"description", "Procedural footwear/foot style (default: slipper)."}}},
                    {"finger_curl_deg", {{"type", "number"}, {"description", "Natural phalanx curl angle in degrees (default: 14.0)."}}},
                    {"finger_spread_deg", {{"type", "number"}, {"description", "Subtle finger splay angle in degrees (default: 5.5)."}}},
                    {"hand_scale", {{"type", "number"}, {"description", "Optional hand scale multiplier (default: 1.0)."}}},
                    {"foot_scale", {{"type", "number"}, {"description", "Optional foot scale multiplier (default: 1.0)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb"})},
            }},
        },
        {
            {"name", "forge_depth_hull"},
            {"description", "Upgrade a 3-view silhouette visual hull using multi-view depth maps: de-slab torso-occluded A-pose arms into round cylinders, round 45-degree rectangular prism corners, and carve front/rear depth concavities (under-chin, waist)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Input visual-hull .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Output depth-carved .glb."}}},
                    {"views_json", {{"type", "string"}, {"description", "Path to calibrated views.json."}}},
                    {"maps_dir", {{"type", "string"}, {"description", "Directory containing <view>_depth.png maps."}}},
                    {"mesh_layer", {{"type", "string"}, {"description", "Layer name (default: character)."}}},
                    {"deslab_arms", {{"type", "boolean"}, {"description", "Convert profile-overlapped A-pose arms to clean cylinders (default: true)."}}},
                    {"round_corners", {{"type", "boolean"}, {"description", "Round 45-deg orthogonal visual-hull corners (default: true)."}}},
                    {"depth_carve", {{"type", "boolean"}, {"description", "Carve front/rear macroscopic depth concavities (default: true)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb", "views_json"})},
            }},
        },
        {
            {"name", "forge_face_project"},
            {"description", "Project a high-resolution (e.g. 1024x1024) front portrait onto the anterior face UV texels of a painted or rigged GLB with automatic skin-oval alignment, skin-tone harmonization, and C1 radial feathering."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_glb", {{"type", "string"}, {"description", "Input painted or rigged .glb."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Output .glb with high-res projected face texture."}}},
                    {"face_image", {{"type", "string"}, {"description", "Path to high-res front-facing portrait PNG/JPG."}}},
                    {"min_tex_size", {{"type", "integer"}, {"description", "Minimum UV texture resolution (default: 2048)."}}},
                    {"feather", {{"type", "number"}, {"description", "C1 elliptical edge feather width (default: 0.26)."}}},
                    {"match_skin_tone", {{"type", "boolean"}, {"description", "Harmonize portrait skin tint to match neck/body (default: true)."}}},
                }},
                {"required", J::array({"input_glb", "output_glb", "face_image"})},
            }},
        },
        {
            {"name", "forge_anatomy_base"},
            {"description", "Generate a clean, round-limbed parametric anime/humanoid watertight base mesh directly fitted to calibrated turnaround silhouettes (views.json), with cylindrical A-pose arms, clean oval head + separate hair shell, hollow skirt recess, and grafted 5-fingered hands & feet."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"views_json", {{"type", "string"}, {"description", "Path to calibrated views.json with turnaround images."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Output watertight parametric base .glb."}}},
                    {"style", {{"type", "string"}, {"enum", J::array({"anime", "realistic"})}, {"description", "Character proportion style (default: anime)."}}},
                    {"foot_style", {{"type", "string"}, {"enum", J::array({"slipper", "bare", "boot"})}, {"description", "Footwear style (default: slipper)."}}},
                    {"digits", {{"type", "integer"}, {"description", "Separated digits per hand (default: 5)."}}},
                    {"include_hair_shell", {{"type", "boolean"}, {"description", "Fit separate hair volume shell above/behind face oval (default: true)."}}},
                    {"hollow_skirt", {{"type", "boolean"}, {"description", "Carve hollow underside recess under flared garment hem (default: true)."}}},
                }},
                {"required", J::array({"views_json", "output_glb"})},
            }},
        },
        {
            {"name", "forge_trellis_shape"},
            {"description", "Run Forge Ultimate's native zero-Python C++20/Metal/CUDA TRELLIS.2-4B 3D foundation shape generator from front (+ optional rear) turnaround crops with automatic view registration, silhouette alignment, and Forge Inspector repair."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"front_image", {{"type", "string"}, {"description", "Front character image crop."}}},
                    {"rear_image", {{"type", "string"}, {"description", "Optional rear character image crop for dual-view 3D reconstruction."}}},
                    {"output_glb", {{"type", "string"}, {"description", "Output high-detail watertight sculpted .glb."}}},
                    {"views_json", {{"type", "string"}, {"description", "Optional views.json for automatic scale/pose registration."}}},
                    {"weights_dir", {{"type", "string"}, {"description", "TRELLIS.2 weights directory or 'auto' (default: auto)."}}},
                    {"dinov3_path", {{"type", "string"}, {"description", "DINOv3 safetensors path or 'auto' (default: auto)."}}},
                    {"height_m", {{"type", "number"}, {"description", "Target character height in meters (default: 1.66)."}}},
                    {"paint", {{"type", "boolean"}, {"description", "Also paint textures from views.json (default: false)."}}},
                }},
                {"required", J::array({"front_image", "output_glb"})},
            }},
        },
        {
            {"name", "forge_validate_gltf"},
            {"description", "Validate a .glb or .gltf asset against the official Khronos Group glTF 2.0 specification using `gltf_validator`, returning exact error, warning, and info diagnostics."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"input_path", {{"type", "string"}, {"description", "Path to the .glb or .gltf asset to validate."}}},
                    {"validate_resources", {{"type", "boolean"}, {"description", "Validate embedded/referenced buffers and images (default: true)."}}},
                }},
                {"required", J::array({"input_path"})},
            }},
        },
        {
            {"name", "forge_run_cli"},
            {"description", "Invoke any other Forge Ultimate native CLI subcommand (e.g., surface-audit, retarget, skin-relax, rebake, check, build) via explicit argument array without shell interpolation."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"args", {{"type", "array"}, {"items", {{"type", "string"}}}, {"description", "Exact argument vector passed directly to forge-ultimate (e.g. ['surface-audit', 'char.glb', '--json'])."}}},
                }},
                {"required", J::array({"args"})},
            }},
        },
    });
}

std::optional<J> handleMcpMessage(const J& msg, const McpServerConfig& cfg) {
    if (!msg.is_object()) {
        return J{
            {"jsonrpc", "2.0"},
            {"id", nullptr},
            {"error", {{"code", -32600}, {"message", "Invalid Request: expected JSON object"}}},
        };
    }

    const bool hasId = msg.contains("id") && !msg.at("id").is_null();
    const J id = hasId ? msg.at("id") : J(nullptr);

    if (!msg.contains("method") || !msg.at("method").is_string()) {
        if (!hasId) return std::nullopt;
        return J{
            {"jsonrpc", "2.0"},
            {"id", id},
            {"error", {{"code", -32600}, {"message", "Invalid Request: missing string 'method'"}}},
        };
    }

    const std::string method = msg.at("method").get<std::string>();
    const J params = msg.contains("params") && msg.at("params").is_object() ? msg.at("params") : J::object();

    // JSON-RPC notifications (no id) require no response
    if (method.rfind("notifications/", 0) == 0 || !hasId) {
        return std::nullopt;
    }

    if (method == "initialize") {
        std::string negotiated = "2024-11-05";
        const std::string requested = params.value("protocolVersion", "");
        if (requested == "2024-11-05" || requested == "2025-03-26" || requested == "2025-06-18") {
            negotiated = requested;
        }
        return J{
            {"jsonrpc", "2.0"},
            {"id", id},
            {"result", {
                {"protocolVersion", negotiated},
                {"capabilities", {
                    {"tools", {{"listChanged", false}}},
                }},
                {"serverInfo", {
                    {"name", "forge-ultimate"},
                    {"version", cfg.serverVersion},
                }},
                {"instructions",
                 "Forge Ultimate is a zero-Python native C++20/Metal/CUDA 3D character compiler (Apache-2.0). "
                 "Use forge_inspect_mesh -> forge_segment_mesh -> forge_auto_rig_refine -> forge_nedo_cloth -> "
                 "forge_engine_export -> forge_validate_gltf to build, rig, simulate, export, and Khronos-validate 3D characters."},
            }},
        };
    }

    if (method == "ping") {
        return J{{"jsonrpc", "2.0"}, {"id", id}, {"result", J::object()}};
    }

    if (method == "tools/list") {
        return J{
            {"jsonrpc", "2.0"},
            {"id", id},
            {"result", {{"tools", mcpToolDefinitions()}}},
        };
    }

    if (method == "tools/call") {
        if (!params.contains("name") || !params.at("name").is_string()) {
            return J{
                {"jsonrpc", "2.0"},
                {"id", id},
                {"error", {{"code", -32602}, {"message", "Invalid params: tools/call requires string 'name'"}}},
            };
        }
        const std::string toolName = params.at("name").get<std::string>();
        const J toolArgs = params.contains("arguments") && params.at("arguments").is_object()
                               ? params.at("arguments")
                               : J::object();
        try {
            const J result = dispatchToolCall(toolName, toolArgs, cfg);
            return J{{"jsonrpc", "2.0"}, {"id", id}, {"result", result}};
        } catch (const std::invalid_argument& e) {
            return J{
                {"jsonrpc", "2.0"},
                {"id", id},
                {"result", makeToolResult(std::string("Invalid tool arguments: ") + e.what(), true)},
            };
        } catch (const std::exception& e) {
            return J{
                {"jsonrpc", "2.0"},
                {"id", id},
                {"result", makeToolResult(std::string("Tool execution error: ") + e.what(), true)},
            };
        }
    }

    return J{
        {"jsonrpc", "2.0"},
        {"id", id},
        {"error", {{"code", -32601}, {"message", "Method not found: " + method}}},
    };
}

int runMcpServer(int argc, char** argv) {
    McpServerConfig cfg;
    cfg.forgeExecutable = resolveCurrentExecutablePath(argc > 0 ? argv[0] : nullptr);

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--list-tools") {
            std::cout << J({{"server", "forge-ultimate"},
                            {"version", cfg.serverVersion},
                            {"tools", mcpToolDefinitions()}})
                             .dump(2)
                      << '\n';
            return 0;
        }
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: forge-ultimate mcp [--list-tools] [--gltf-validator PATH]\n"
                      << "Runs a zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.\n";
            return 0;
        }
        if (arg == "--gltf-validator" && i + 1 < argc) {
            cfg.gltfValidatorExecutable = argv[++i];
        }
    }

    std::ios::sync_with_stdio(false);
    Framing framing = Framing::Unknown;
    std::string payload;
    while (readMcpFrame(std::cin, payload, framing)) {
        try {
            const J msg = J::parse(payload);
            if (auto reply = handleMcpMessage(msg, cfg)) {
                writeMcpFrame(std::cout, *reply, framing);
            }
        } catch (const J::parse_error& e) {
            writeMcpFrame(std::cout,
                          J{{"jsonrpc", "2.0"},
                            {"id", nullptr},
                            {"error", {{"code", -32700}, {"message", std::string("Parse error: ") + e.what()}}}},
                          framing);
        }
    }
    return 0;
}

} // namespace forge
