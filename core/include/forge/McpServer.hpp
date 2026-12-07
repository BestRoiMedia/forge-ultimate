#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace forge {

struct McpServerConfig {
    /// Absolute path to the forge-ultimate binary used for isolated tool execution.
    /// If empty, resolved automatically from the current process executable path.
    std::string forgeExecutable;
    /// Optional explicit path to Khronos `gltf_validator` binary (defaults to searching PATH).
    std::string gltfValidatorExecutable;
    /// Server version advertised in MCP `initialize` result.
    std::string serverVersion = "1.0.0";
};

/// Returns the JSON array of MCP tool definitions (`name`, `description`, `inputSchema`).
nlohmann::json mcpToolDefinitions();

/// Resolves the absolute path of the running executable (macOS, Linux, Windows).
std::string resolveCurrentExecutablePath(const char* argv0 = nullptr);

/// Handles a single JSON-RPC 2.0 MCP message.
/// Returns `std::nullopt` for JSON-RPC notifications (messages without an `id`).
std::optional<nlohmann::json> handleMcpMessage(const nlohmann::json& message,
                                               const McpServerConfig& config = {});

/// Runs the stdio Model Context Protocol (MCP) server loop until EOF.
/// Supports `forge-ultimate mcp [--list-tools]`.
int runMcpServer(int argc, char** argv);

} // namespace forge
