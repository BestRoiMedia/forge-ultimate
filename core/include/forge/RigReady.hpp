#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace forge {

// The checks a model must pass before anyone rigs it, here or in another program: real size and
// no transform left on its parts, standing on the floor in the middle and facing front, every
// part named once and plainly, triangles only, and nothing in the file but the model.
// With `fixedPath`, what can be put right without judgement is (transforms baked into the points,
// feet put on the floor, names made plain and unique, cameras and lights dropped) and the fixed
// file is checked again; the report then describes the fixed file and says what was changed.
nlohmann::json checkRigReady(const std::string& modelGLB, const std::string& fixedPath = "");

} // namespace forge
