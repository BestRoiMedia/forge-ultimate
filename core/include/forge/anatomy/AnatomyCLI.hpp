#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace forge::anatomy {

nlohmann::json runAnatomyCLICommand(const std::vector<std::string>& args);

} // namespace forge::anatomy
