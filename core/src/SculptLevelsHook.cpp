#include "forge/SculptLevelsHook.hpp"
namespace forge {
namespace {
SculptLevelsHookFn g_hook = nullptr;
}
void setSculptLevelsHook(SculptLevelsHookFn fn) { g_hook = fn; }
SculptLevelsHookFn getSculptLevelsHook() { return g_hook; }
} // namespace forge
