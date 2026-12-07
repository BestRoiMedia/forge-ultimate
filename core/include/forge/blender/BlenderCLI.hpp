#pragma once
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace forge::blender {

// Ensure `.forge` recipe ops & `require` hooks are registered in this process.
void ensureBlenderRecipeHooksRegistered();

// CLI entry point for all Phase 0 & Phase 1 Blender-parity commands.
// Returns exit code (`0` on pass, `2` on failed gate / invalid args), or `std::nullopt` if `argv[1]` is not one of these commands.
std::optional<int> blenderCliCommand(int argc, char** argv);

// JSON-lines agent session dispatcher for Phase 0 & Phase 1 verbs.
// Returns JSON response if `q["cmd"]` is handled, or `std::nullopt` otherwise.
std::optional<nlohmann::json> blenderSessionCommand(const nlohmann::json& q);

// List of session command names advertised in `hello`.
std::vector<std::string> blenderSessionCommandNames();

} // namespace forge::blender
