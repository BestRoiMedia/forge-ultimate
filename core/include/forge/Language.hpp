#pragma once
#include "forge/LanguageError.hpp"
#include <map>
#include <nlohmann/json.hpp>
#include <string>
namespace forge {
nlohmann::json compileForge(const std::string& source, const std::string& filename = "<input>",
                            const std::map<std::string, std::string>& paramOverrides = {});
} // namespace forge
