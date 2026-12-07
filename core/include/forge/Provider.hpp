#pragma once
#include <nlohmann/json.hpp>
namespace forge {
nlohmann::json tripoStage(const nlohmann::json& request, const std::string& keyFile);
}
