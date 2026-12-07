#pragma once
// Launch parameters of the OptiX path tracer, shared by the host (PathTraceOptix.cpp) and the device programs
// (PathTraceOptixDevice.cu).
#include "PathTraceBackend.hpp"
#include <optix_types.h>
#include <vector_types.h>

namespace forge::blender::pt {
struct OptixParams {
    CamUniforms cam;
    OptixTraversableHandle handle;
    const float* vertices;
    const uint32_t* indices;
    const TriAttr* triAttrs;
    const MatData* mats;
    const TexMeta* texMetas;
    const uchar4* texPixels;
    float4* accumEven;
    float4* accumOdd;
    float4* outAlbedo;
    float4* outNormalDepth;
};
} // namespace forge::blender::pt
