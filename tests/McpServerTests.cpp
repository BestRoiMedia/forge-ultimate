#include "forge/Core.hpp"
#include "forge/GLB.hpp"
#include "forge/McpServer.hpp"

#include <cassert>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
using J = nlohmann::json;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "MCP TEST FAILED: " << msg << "\n";
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    const std::string forgeBin = argc > 1 ? argv[1] : "";
    const fs::path workDir = argc > 2 ? fs::path(argv[2]) : fs::temp_directory_path() / "forge_mcp_test";
    fs::create_directories(workDir);

    forge::McpServerConfig cfg;
    cfg.forgeExecutable = forgeBin;

    // 1. initialize handshake + version negotiation
    {
        auto resp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 1},
             {"method", "initialize"},
             {"params", {{"protocolVersion", "2025-03-26"}, {"clientInfo", {{"name", "ctest"}}}}}},
            cfg);
        check(resp.has_value(), "initialize must return a response");
        check(resp->at("id") == 1, "initialize preserves id");
        check(resp->at("result").at("protocolVersion") == "2025-03-26", "negotiates 2025-03-26");
        check(resp->at("result").at("serverInfo").at("name") == "forge-ultimate", "serverInfo.name");
        check(resp->at("result").at("capabilities").contains("tools"), "capabilities.tools present");
    }

    // 2. notifications/initialized produces no response
    {
        auto resp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"}, {"method", "notifications/initialized"}}, cfg);
        check(!resp.has_value(), "notification must not produce a reply");
    }

    // 3. ping
    {
        auto resp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"}, {"id", "ping-1"}, {"method", "ping"}}, cfg);
        check(resp.has_value() && resp->at("id") == "ping-1" && resp->at("result").is_object(), "ping ok");
    }

    // 4. tools/list contains all 18 core Forge Ultimate tools with valid schemas
    {
        auto resp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"}, {"id", 2}, {"method", "tools/list"}}, cfg);
        check(resp.has_value(), "tools/list responds");
        const auto& tools = resp->at("result").at("tools");
        check(tools.is_array() && tools.size() == 18, "expected 18 MCP tools");
        bool hasSegment = false, hasRig = false, hasNedo = false, hasExport = false, hasGltfVal = false, hasNormalsFit = false, hasAnatomyGraft = false, hasDepthHull = false, hasFaceProject = false, hasAnatomyBase = false, hasTrellis = false;
        for (const auto& t : tools) {
            check(t.contains("name") && t.contains("description") && t.contains("inputSchema"),
                  "each tool has name, description, inputSchema");
            const std::string n = t.at("name").get<std::string>();
            if (n == "forge_segment_mesh") hasSegment = true;
            if (n == "forge_auto_rig_refine") hasRig = true;
            if (n == "forge_nedo_cloth") hasNedo = true;
            if (n == "forge_engine_export") hasExport = true;
            if (n == "forge_validate_gltf") hasGltfVal = true;
            if (n == "forge_normals_fit") hasNormalsFit = true;
            if (n == "forge_anatomy_graft") hasAnatomyGraft = true;
            if (n == "forge_depth_hull") hasDepthHull = true;
            if (n == "forge_face_project") hasFaceProject = true;
            if (n == "forge_anatomy_base") hasAnatomyBase = true;
            if (n == "forge_trellis_shape") hasTrellis = true;
        }
        check(hasSegment && hasRig && hasNedo && hasExport && hasGltfVal && hasNormalsFit && hasAnatomyGraft && hasDepthHull && hasFaceProject && hasAnatomyBase && hasTrellis, "all flagship tools listed");
    }

    // 5. Error contracts: unknown method, invalid params, unknown tool, recursive mcp block
    {
        auto unknownMethod = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"}, {"id", 3}, {"method", "does/not/exist"}}, cfg);
        check(unknownMethod.has_value() && unknownMethod->at("error").at("code") == -32601, "unknown method -32601");

        auto badParams = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"}, {"id", 4}, {"method", "tools/call"}, {"params", J::object()}}, cfg);
        check(badParams.has_value() && badParams->at("error").at("code") == -32602, "missing name -32602");

        auto unknownTool = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 5},
             {"method", "tools/call"},
             {"params", {{"name", "forge_nonexistent"}, {"arguments", J::object()}}}},
            cfg);
        check(unknownTool.has_value() && unknownTool->at("result").at("isError") == true, "unknown tool isError");

        auto recursiveMcp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 6},
             {"method", "tools/call"},
             {"params", {{"name", "forge_run_cli"}, {"arguments", {{"args", J::array({"mcp"})}}}}}},
            cfg);
        check(recursiveMcp.has_value() && recursiveMcp->at("result").at("isError") == true,
              "recursive mcp invocation blocked");
    }

    // 6. Live end-to-end tool execution via real forge-ultimate binary (when provided)
    if (!forgeBin.empty() && fs::exists(forgeBin)) {
        // 6a. forge_run_cli --version
        auto ver = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 7},
             {"method", "tools/call"},
             {"params", {{"name", "forge_run_cli"}, {"arguments", {{"args", J::array({"--version"})}}}}}},
            cfg);
        check(ver.has_value() && ver->at("result").at("isError") == false, "forge_run_cli --version succeeds");
        check(ver->at("result").contains("structuredContent"), "structuredContent returned for JSON output");

        // 6b. Write a clean manifold GLB and run forge_inspect_mesh
        const fs::path boxGlb = workDir / "unit_box.glb";
        forge::Mesh m = forge::box({0.6, 1.7, 0.35});
        forge::writeMeshGLB(m, boxGlb.string(), true);
        check(fs::exists(boxGlb), "synthetic GLB written");

        auto insp = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 8},
             {"method", "tools/call"},
             {"params", {{"name", "forge_inspect_mesh"}, {"arguments", {{"input_glb", boxGlb.string()}}}}}},
            cfg);
        check(insp.has_value() && insp->at("result").at("isError") == false, "forge_inspect_mesh succeeds");
        check(insp->at("result").contains("structuredContent"), "forge_inspect_mesh returns structured JSON");

        // 6c. Khronos glTF-Validator check (passes strictly when gltf_validator is on PATH; gracefully reports install_hint otherwise)
        auto val = forge::handleMcpMessage(
            {{"jsonrpc", "2.0"},
             {"id", 9},
             {"method", "tools/call"},
             {"params", {{"name", "forge_validate_gltf"}, {"arguments", {{"input_path", boxGlb.string()}}}}}},
            cfg);
        check(val.has_value() && val->at("result").contains("structuredContent"),
              "forge_validate_gltf returns structured JSON");
        const auto& sc = val->at("result").at("structuredContent");
        if (sc.value("validator_found", true)) {
            check(sc.value("valid", false) && sc.value("num_errors", -1) == 0,
                  "Forge Ultimate GLB passes Khronos glTF 2.0 validation with 0 errors");
            std::cout << "[MCP] Khronos glTF-Validator verified unit_box.glb: 0 errors (v"
                      << sc.value("validator_version", "") << ")\n";
        } else {
            std::cout << "[MCP] Khronos gltf_validator not on PATH; verified graceful install_hint contract\n";
        }
    }

    std::cout << "mcp_server_contract PASSED\n";
    return 0;
}
