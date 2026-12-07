#pragma once
// The GPU half of `render --path-trace`: one function, two back ends (Metal on macOS: PathTraceMetal.mm with hardware
// ray tracing; CUDA elsewhere: PathTraceCuda.cu with a BVH built here and traversed in the kernel). Everything else
// (scene loading, packing, denoising, PNG/EXR) is shared C++ in PathTraceRender.cpp. Layouts are byte-identical on
// both back ends.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace forge::blender::pt {

struct TriAttr {
    float n0[3], n1[3], n2[3];
    float uv0[2], uv1[2], uv2[2];
    float c0[3], c1[3], c2[3];
    int32_t matIdx;
    int32_t isGround;
};
struct MatData {
    float baseFactor[4];
    float roughness;
    float metallic;
    int32_t baseTexIdx;
    int32_t normTexIdx;
    int32_t rmTexIdx;
    float emissive[3];  // linear emissive radiance (emissiveFactor * emissiveStrength)
    float transmission; // [0..1] dielectric glass/water transmission
    float ior;          // index of refraction (default 1.5)
    float pad0;
    float pad1;
};
struct TexMeta {
    int32_t offset; // texel offset into the atlas
    int32_t width;
    int32_t height;
    int32_t pad;
};
struct CamUniforms {
    float eye[3];
    float fovTanHalf;
    float fwd[3];
    float aspect;
    float right[3];
    int32_t width;
    float up[3];
    int32_t height;
    int32_t sampleIndex;
    int32_t maxBounces;
    float sceneDiag;
    int32_t numMats;
    float orthoHalfH;   // > 0: orthographic/isometric half-height; <= 0: perspective
    int32_t padCam[3];
};
static_assert(sizeof(TriAttr) == 104, "TriAttr layout");
static_assert(sizeof(MatData) == 64, "MatData layout");
static_assert(sizeof(CamUniforms) == 96, "CamUniforms layout");

struct Inputs {
    std::vector<float> vertices;     // xyz per vertex
    std::vector<uint32_t> indices;   // 3 per triangle
    std::vector<TriAttr> triAttrs;   // 1 per triangle
    std::vector<MatData> materials;  // at least 1
    std::vector<TexMeta> texMetas;   // at least 1
    std::vector<uint8_t> atlasRGBA;  // at least 1 texel
    CamUniforms camera{};            // sampleIndex is set per sample by the back end
    int samples{4};                  // even: half land in `even`, half in `odd`
};
struct Outputs {
    std::vector<std::array<float, 4>> even, odd, albedo, normalDepth; // per pixel
    std::vector<std::array<float, 3>> twoSppPreview;                  // after two samples, for the before/after pair
    std::string device;
    std::string backend; // "metal" or "cuda"
    double buildMs{0}, gpuMs{0}; // acceleration-structure build, sampling
};

// Renders on the GPU back end this build has; throws std::runtime_error if none is available.
Outputs trace(const Inputs& in);
// The back end's name ("metal", "cuda") and whether a usable GPU is present right now.
std::string backendName();
bool available();

} // namespace forge::blender::pt
