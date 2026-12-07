#pragma once
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace forge {
// Compare board marks to pixels in the registered source art at its original scale.
nlohmann::json reviewReferenceLines(const nlohmann::json& board, const std::string& boardPath,
                                    const std::string& markId, double radiusPx);
} // namespace forge
