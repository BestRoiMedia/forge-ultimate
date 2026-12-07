#pragma once

#include "forge/Core.hpp"
#include <memory>
#include <vector>

struct cgltf_data;
struct cgltf_node;
struct cgltf_skin;

namespace forge::detail {
using SceneDocument = std::unique_ptr<cgltf_data, void (*)(cgltf_data*)>;
SceneDocument readSceneDocument(const std::string& path);
using SceneNodes = std::vector<const cgltf_node*>;
SceneNodes activeSceneNodes(const cgltf_data& data);
Mesh restSceneMesh(const SceneNodes& nodes);
const cgltf_skin& primarySceneSkin(const SceneNodes& nodes);
} // namespace forge::detail
