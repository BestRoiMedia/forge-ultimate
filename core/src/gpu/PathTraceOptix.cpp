// OptiX host side of the CUDA path tracer: hardware ray tracing on NVIDIA RT cores. The OptiX runtime ships inside
// the NVIDIA driver; the headers are fetched at build time (FORGE_OPTIX) and are never part of Forge's own sources.
// Called by PathTraceCuda.cu's trace(), which falls back to the software BVH if anything here fails.
#include "PathTraceBackend.hpp"
#include "PathTraceOptixParams.h"
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" const char forge_pathtrace_optix_ptx[];      // embedded at build time
extern "C" const unsigned long long forge_pathtrace_optix_ptx_size;

namespace forge::blender::pt {
namespace {
void ok(OptixResult r, const char* what) {
    if (r != OPTIX_SUCCESS) throw std::runtime_error(std::string("OptiX ") + what + ": " + optixGetErrorName(r));
}
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("OptiX path tracer, CUDA ") + what + ": " + cudaGetErrorString(e));
}
template <class T>
CUdeviceptr upload(const std::vector<T>& v) {
    void* d = nullptr;
    ok(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)), "alloc");
    if (!v.empty()) ok(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return reinterpret_cast<CUdeviceptr>(d);
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};
struct Freer {
    std::vector<void*> ptrs;
    ~Freer() {
        for (void* p : ptrs) cudaFree(p);
    }
    template <class P>
    P keep(P p) {
        ptrs.push_back(reinterpret_cast<void*>(p));
        return p;
    }
};
} // namespace

Outputs traceOptix(const Inputs& in) {
    ok(cudaFree(nullptr), "init"); // make sure a context exists
    ok(optixInit(), "init (needs an NVIDIA driver with OptiX)");
    cudaDeviceProp prop{};
    ok(cudaGetDeviceProperties(&prop, 0), "device query");
    OptixDeviceContext ctx = nullptr;
    OptixDeviceContextOptions copts{};
    ok(optixDeviceContextCreate(nullptr, &copts, &ctx), "context");
    struct CtxGuard {
        OptixDeviceContext c;
        ~CtxGuard() { optixDeviceContextDestroy(c); }
    } ctxGuard{ctx};
    Freer mem;

    const auto t0 = std::chrono::steady_clock::now();
    // geometry and acceleration structure (built on the GPU)
    const CUdeviceptr dV = mem.keep(upload(in.vertices)), dI = mem.keep(upload(in.indices));
    const unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = 12;
    bi.triangleArray.numVertices = unsigned(in.vertices.size() / 3);
    bi.triangleArray.vertexBuffers = &dV;
    bi.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    bi.triangleArray.indexStrideInBytes = 12;
    bi.triangleArray.numIndexTriplets = unsigned(in.indices.size() / 3);
    bi.triangleArray.indexBuffer = dI;
    bi.triangleArray.flags = &flags;
    bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes{};
    ok(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sizes), "accel sizes");
    void *temp = nullptr, *gas = nullptr;
    ok(cudaMalloc(&temp, sizes.tempSizeInBytes), "accel temp");
    ok(cudaMalloc(&gas, sizes.outputSizeInBytes), "accel output");
    mem.keep(gas);
    OptixTraversableHandle handle = 0;
    ok(optixAccelBuild(ctx, nullptr, &ao, &bi, 1, reinterpret_cast<CUdeviceptr>(temp), sizes.tempSizeInBytes, reinterpret_cast<CUdeviceptr>(gas),
                       sizes.outputSizeInBytes, &handle, nullptr, 0),
       "accel build");
    ok(cudaDeviceSynchronize(), "accel build");
    cudaFree(temp);

    // module, programs, pipeline
    OptixModuleCompileOptions mco{};
    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 4;
    pco.numAttributeValues = 2;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    char log[4096];
    size_t logSize = sizeof(log);
    OptixModule module = nullptr;
    ok(optixModuleCreate(ctx, &mco, &pco, forge_pathtrace_optix_ptx, size_t(forge_pathtrace_optix_ptx_size), log, &logSize, &module), "module");
    OptixProgramGroupOptions pgo{};
    OptixProgramGroupDesc desc[4] = {};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN, desc[0].raygen.module = module, desc[0].raygen.entryFunctionName = "__raygen__pt";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS, desc[1].miss.module = module, desc[1].miss.entryFunctionName = "__miss__pt";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS, desc[2].miss.module = module, desc[2].miss.entryFunctionName = "__miss__shadow";
    desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP, desc[3].hitgroup.moduleCH = module, desc[3].hitgroup.entryFunctionNameCH = "__closesthit__pt";
    OptixProgramGroup groups[4] = {};
    logSize = sizeof(log);
    ok(optixProgramGroupCreate(ctx, desc, 4, &pgo, log, &logSize, groups), "program groups");
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1; // rays are cast from the raygen program only
    OptixPipeline pipeline = nullptr;
    logSize = sizeof(log);
    ok(optixPipelineCreate(ctx, &pco, &plo, groups, 4, log, &logSize, &pipeline), "pipeline");
    OptixStackSizes ss{};
    for (OptixProgramGroup g : groups) ok(optixUtilAccumulateStackSizes(g, &ss, pipeline), "stack sizes");
    unsigned dcTrav = 0, dcState = 0, cont = 0;
    ok(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dcTrav, &dcState, &cont), "stack sizes");
    ok(optixPipelineSetStackSize(pipeline, dcTrav, dcState, cont, 1), "stack size");

    // shader binding table: headers only (all data lives in the launch parameters)
    std::vector<Record> rg(1), ms(2), hg(1);
    ok(optixSbtRecordPackHeader(groups[0], &rg[0]), "sbt");
    ok(optixSbtRecordPackHeader(groups[1], &ms[0]), "sbt");
    ok(optixSbtRecordPackHeader(groups[2], &ms[1]), "sbt");
    ok(optixSbtRecordPackHeader(groups[3], &hg[0]), "sbt");
    OptixShaderBindingTable sbt{};
    sbt.raygenRecord = mem.keep(upload(rg));
    sbt.missRecordBase = mem.keep(upload(ms));
    sbt.missRecordStrideInBytes = sizeof(Record);
    sbt.missRecordCount = 2;
    sbt.hitgroupRecordBase = mem.keep(upload(hg));
    sbt.hitgroupRecordStrideInBytes = sizeof(Record);
    sbt.hitgroupRecordCount = 1;
    const auto t1 = std::chrono::steady_clock::now();

    // scene data and outputs
    OptixParams p{};
    p.cam = in.camera;
    p.handle = handle;
    p.vertices = reinterpret_cast<const float*>(dV);
    p.indices = reinterpret_cast<const uint32_t*>(dI);
    p.triAttrs = reinterpret_cast<const TriAttr*>(mem.keep(upload(in.triAttrs)));
    p.mats = reinterpret_cast<const MatData*>(mem.keep(upload(in.materials)));
    p.texMetas = reinterpret_cast<const TexMeta*>(mem.keep(upload(in.texMetas)));
    p.texPixels = reinterpret_cast<const uchar4*>(mem.keep(upload(in.atlasRGBA)));
    const int W = in.camera.width, H = in.camera.height;
    const size_t nPix = size_t(W) * size_t(H), bytes = nPix * sizeof(float4);
    float4* outs[4] = {};
    for (float4*& o : outs) {
        ok(cudaMalloc(&o, bytes), "outputs");
        ok(cudaMemset(o, 0, bytes), "outputs");
        mem.keep(o);
    }
    p.accumEven = outs[0], p.accumOdd = outs[1], p.outAlbedo = outs[2], p.outNormalDepth = outs[3];
    void* dParams = nullptr;
    ok(cudaMalloc(&dParams, sizeof(OptixParams)), "params");
    mem.keep(dParams);

    Outputs out;
    out.backend = "cuda-optix";
    out.device = prop.name;
    out.twoSppPreview.resize(nPix);
    std::vector<float4> ev(nPix), od(nPix);
    for (int s = 0; s < in.samples; ++s) {
        p.cam.sampleIndex = s;
        ok(cudaMemcpy(dParams, &p, sizeof(OptixParams), cudaMemcpyHostToDevice), "params");
        ok(optixLaunch(pipeline, nullptr, reinterpret_cast<CUdeviceptr>(dParams), sizeof(OptixParams), &sbt, unsigned(W), unsigned(H), 1), "launch");
        if (s == 1) {
            ok(cudaMemcpy(ev.data(), outs[0], bytes, cudaMemcpyDeviceToHost), "read back");
            ok(cudaMemcpy(od.data(), outs[1], bytes, cudaMemcpyDeviceToHost), "read back");
            for (size_t i = 0; i < nPix; ++i) out.twoSppPreview[i] = {0.5f * (ev[i].x + od[i].x), 0.5f * (ev[i].y + od[i].y), 0.5f * (ev[i].z + od[i].z)};
        }
    }
    ok(cudaDeviceSynchronize(), "render");
    out.buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    auto readBack = [&](float4* d, std::vector<std::array<float, 4>>& dst) {
        dst.resize(nPix);
        ok(cudaMemcpy(dst.data(), d, bytes, cudaMemcpyDeviceToHost), "read back");
    };
    readBack(outs[0], out.even);
    readBack(outs[1], out.odd);
    readBack(outs[2], out.albedo);
    readBack(outs[3], out.normalDepth);
    optixPipelineDestroy(pipeline);
    for (OptixProgramGroup g : groups) optixProgramGroupDestroy(g);
    optixModuleDestroy(module);
    return out;
}

} // namespace forge::blender::pt
