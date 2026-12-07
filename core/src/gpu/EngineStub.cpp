// Builds without a GPU inference back end: the models compile, but no device exists, so available() is false and
// every model reports that it cannot run.
#include "Device.hpp"

namespace forge::ai {
std::unique_ptr<Device> makeDevice() { return nullptr; }
} // namespace forge::ai
