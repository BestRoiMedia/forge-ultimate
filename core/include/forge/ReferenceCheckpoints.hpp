#pragma once
#include <nlohmann/json_fwd.hpp>
namespace forge {
// Independent source observations provide a semantic cross-check on a nearby image edge.
void checkReferenceLine(nlohmann::json& trace, const nlohmann::json& mark,
                        const nlohmann::json& features, int width, int height);
} // namespace forge
