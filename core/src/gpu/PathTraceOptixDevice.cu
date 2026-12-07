// OptiX device programs of the path tracer: the shared shading (PathTraceDevice.cuh) with ray hits found by the RT
// cores. Compiled to PTX at build time and embedded in Forge (see CMakeLists.txt, FORGE_OPTIX).
#include "PathTraceDevice.cuh"
#include "PathTraceOptixParams.h"
#include <optix_device.h>

using namespace forge::blender::pt;

extern "C" __constant__ OptixParams params;

namespace {
struct OptixTracer {
    __device__ int closest(float3 o, float3 d, float tMin, float tMax, float& t, float& u, float& v) const {
        unsigned p0 = 0xffffffffu, p1 = 0, p2 = 0, p3 = 0;
        optixTrace(params.handle, o, d, tMin, tMax, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2, p3);
        if (p0 == 0xffffffffu) return -1;
        t = __uint_as_float(p1), u = __uint_as_float(p2), v = __uint_as_float(p3);
        return int(p0);
    }
    __device__ bool occluded(float3 o, float3 d, float tMin, float tMax) const {
        unsigned p0 = 1, p1 = 0, p2 = 0, p3 = 0; // stays 1 unless the shadow miss program clears it
        optixTrace(params.handle, o, d, tMin, tMax, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 1, p0, p1, p2, p3);
        return p0 != 0;
    }
};
} // namespace

extern "C" __global__ void __raygen__pt() {
    const uint3 idx = optixGetLaunchIndex();
    const Geometry geo{params.vertices, params.indices};
    tracePixel(idx.x, idx.y, params.cam, geo, OptixTracer{}, params.triAttrs, params.mats, params.texMetas, params.texPixels, params.accumEven,
               params.accumOdd, params.outAlbedo, params.outNormalDepth);
}

extern "C" __global__ void __closesthit__pt() {
    const float2 b = optixGetTriangleBarycentrics(); // weights of vertices 1 and 2, as Metal's barycentric coord
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(__float_as_uint(b.x));
    optixSetPayload_3(__float_as_uint(b.y));
}

extern "C" __global__ void __miss__pt() { optixSetPayload_0(0xffffffffu); }

extern "C" __global__ void __miss__shadow() { optixSetPayload_0(0u); }
