#pragma once
#include <set>

struct cgltf_animation;
namespace forge::detail {
// Returns the last key in seconds. Audits can also collect the distinct sample times.
double validateAnimationTimeline(const cgltf_animation& animation, std::set<double>* keys = nullptr);
} // namespace forge::detail
