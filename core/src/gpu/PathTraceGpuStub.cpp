// Path tracer GPU back end for builds without Metal or CUDA: the render reports that it needs a GPU back end.
#include "PathTraceBackend.hpp"
#include <stdexcept>

namespace forge::blender::pt {
std::string backendName() { return "none"; }
bool available() { return false; }
Outputs trace(const Inputs&) {
    throw std::runtime_error("path-traced render needs a GPU back end (Metal on macOS, CUDA with an NVIDIA GPU); this build has neither");
}
} // namespace forge::blender::pt
