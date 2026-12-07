#pragma once
#include "forge/Retarget.hpp"
namespace forge {
// Append to the imported target and publish atomically after auditing the serialized clip.
nlohmann::json publishRetargetGLB(const std::string& target, const std::string& donor,
                                  const RetargetResult& motion, const std::string& output);
} // namespace forge
