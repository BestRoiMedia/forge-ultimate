// CUDA back end of the path tracer: the Metal kernel (PathTraceMetal.mm) ported line for line, with a bounding-volume
// tree built on the host and walked in the kernel (no OptiX: nothing beyond the CUDA runtime, which is linked
// statically). See PathTraceBackend.hpp.
#include "PathTraceBackend.hpp"
#include "PathTraceDevice.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <string>

namespace forge::blender::pt {
namespace {

// ---- BVH (host build, device walk) ----------------------------------------------------------------------------
struct Node {
    float lo[3], hi[3];
    int leftOrFirst; // internal: index of left child (right = left + 1); leaf: first entry in triOrder
    int count;       // 0 for internal
};

struct HostBVH {
    std::vector<Node> nodes;
    std::vector<int> order;
};

HostBVH buildBVH(const std::vector<float>& v, const std::vector<uint32_t>& idx) {
    const size_t nt = idx.size() / 3;
    HostBVH b;
    b.order.resize(nt);
    std::iota(b.order.begin(), b.order.end(), 0);
    std::vector<float> cen(nt * 3), lo(nt * 3), hi(nt * 3);
    for (size_t t = 0; t < nt; ++t)
        for (int a = 0; a < 3; ++a) {
            const float p0 = v[idx[t * 3] * 3 + size_t(a)], p1 = v[idx[t * 3 + 1] * 3 + size_t(a)], p2 = v[idx[t * 3 + 2] * 3 + size_t(a)];
            lo[t * 3 + size_t(a)] = std::min({p0, p1, p2});
            hi[t * 3 + size_t(a)] = std::max({p0, p1, p2});
            cen[t * 3 + size_t(a)] = (p0 + p1 + p2) / 3.0f;
        }
    b.nodes.reserve(nt * 2 / 3 + 8);
    b.nodes.push_back(Node{});
    struct Job {
        int node, first, count;
    };
    std::vector<Job> jobs{{0, 0, int(nt)}};
    while (!jobs.empty()) {
        const Job j = jobs.back();
        jobs.pop_back();
        Node n{};
        float cl[3] = {1e30f, 1e30f, 1e30f}, ch[3] = {-1e30f, -1e30f, -1e30f};
        for (int a = 0; a < 3; ++a) n.lo[a] = 1e30f, n.hi[a] = -1e30f;
        for (int k = j.first; k < j.first + j.count; ++k) {
            const int t = b.order[size_t(k)];
            for (int a = 0; a < 3; ++a) {
                n.lo[a] = std::min(n.lo[a], lo[size_t(t) * 3 + size_t(a)]), n.hi[a] = std::max(n.hi[a], hi[size_t(t) * 3 + size_t(a)]);
                cl[a] = std::min(cl[a], cen[size_t(t) * 3 + size_t(a)]), ch[a] = std::max(ch[a], cen[size_t(t) * 3 + size_t(a)]);
            }
        }
        if (j.count <= 4) {
            n.leftOrFirst = j.first, n.count = j.count;
            b.nodes[size_t(j.node)] = n;
            continue;
        }
        // binned surface-area heuristic: 16 bins per axis on the centroid bounds, cheapest split wins
        constexpr int NB = 16;
        int bestAxis = -1, bestBin = -1;
        float bestCost = 1e30f;
        auto area = [](const float* l, const float* h) {
            const float dx = h[0] - l[0], dy = h[1] - l[1], dz = h[2] - l[2];
            return (dx < 0 || dy < 0 || dz < 0) ? 0.0f : 2.0f * (dx * dy + dy * dz + dz * dx);
        };
        for (int a = 0; a < 3; ++a) {
            if (ch[a] - cl[a] < 1e-9f) continue;
            float blo[NB][3], bhi[NB][3];
            int bcnt[NB] = {};
            for (int k = 0; k < NB; ++k)
                for (int c = 0; c < 3; ++c) blo[k][c] = 1e30f, bhi[k][c] = -1e30f;
            const float scale = float(NB) / (ch[a] - cl[a]);
            for (int k = j.first; k < j.first + j.count; ++k) {
                const int t = b.order[size_t(k)];
                const int bi = std::min(NB - 1, int((cen[size_t(t) * 3 + size_t(a)] - cl[a]) * scale));
                ++bcnt[bi];
                for (int c = 0; c < 3; ++c) blo[bi][c] = std::min(blo[bi][c], lo[size_t(t) * 3 + size_t(c)]), bhi[bi][c] = std::max(bhi[bi][c], hi[size_t(t) * 3 + size_t(c)]);
            }
            float rArea[NB];
            int rCnt[NB];
            float rl[3] = {1e30f, 1e30f, 1e30f}, rh[3] = {-1e30f, -1e30f, -1e30f};
            int rc = 0;
            for (int k = NB - 1; k > 0; --k) {
                rc += bcnt[k];
                for (int c = 0; c < 3; ++c) rl[c] = std::min(rl[c], blo[k][c]), rh[c] = std::max(rh[c], bhi[k][c]);
                rArea[k] = area(rl, rh), rCnt[k] = rc;
            }
            float ll[3] = {1e30f, 1e30f, 1e30f}, lh[3] = {-1e30f, -1e30f, -1e30f};
            int lc = 0;
            for (int k = 0; k < NB - 1; ++k) {
                lc += bcnt[k];
                for (int c = 0; c < 3; ++c) ll[c] = std::min(ll[c], blo[k][c]), lh[c] = std::max(lh[c], bhi[k][c]);
                if (lc == 0 || rCnt[k + 1] == 0) continue;
                const float cost = area(ll, lh) * float(lc) + rArea[k + 1] * float(rCnt[k + 1]);
                if (cost < bestCost) bestCost = cost, bestAxis = a, bestBin = k;
            }
        }
        int mid;
        if (bestAxis < 0) {
            mid = j.first + j.count / 2; // all centroids coincide: split in half
        } else {
            const float scale = float(NB) / (ch[bestAxis] - cl[bestAxis]);
            auto it = std::partition(b.order.begin() + j.first, b.order.begin() + j.first + j.count, [&](int t) {
                return std::min(NB - 1, int((cen[size_t(t) * 3 + size_t(bestAxis)] - cl[bestAxis]) * scale)) <= bestBin;
            });
            mid = int(it - b.order.begin());
            if (mid == j.first || mid == j.first + j.count) mid = j.first + j.count / 2;
        }
        n.leftOrFirst = int(b.nodes.size());
        n.count = 0;
        b.nodes.push_back(Node{});
        b.nodes.push_back(Node{});
        b.nodes[size_t(j.node)] = n;
        jobs.push_back({n.leftOrFirst, j.first, mid - j.first});
        jobs.push_back({n.leftOrFirst + 1, mid, j.first + j.count - mid});
    }
    return b;
}

struct Scene {
    const float* v;
    const uint32_t* idx;
    const Node* nodes;
    const int* order;
};

__device__ inline bool slab(const Node& n, float3 o, float3 inv, float tMin, float tMax) {
    float t1 = (n.lo[0] - o.x) * inv.x, t2 = (n.hi[0] - o.x) * inv.x;
    tMin = fmaxf(tMin, fminf(t1, t2)), tMax = fminf(tMax, fmaxf(t1, t2));
    t1 = (n.lo[1] - o.y) * inv.y, t2 = (n.hi[1] - o.y) * inv.y;
    tMin = fmaxf(tMin, fminf(t1, t2)), tMax = fminf(tMax, fmaxf(t1, t2));
    t1 = (n.lo[2] - o.z) * inv.z, t2 = (n.hi[2] - o.z) * inv.z;
    tMin = fmaxf(tMin, fminf(t1, t2)), tMax = fminf(tMax, fmaxf(t1, t2));
    return tMin <= tMax;
}

// Möller-Trumbore; u, v are the weights of vertices 1 and 2 (Metal's triangle_barycentric_coord)
__device__ inline bool hitTri(const Scene& s, int t, float3 o, float3 d, float tMin, float tMax, float& tOut, float& uOut, float& vOut) {
    const float3 a = ld3(s.v + size_t(s.idx[t * 3]) * 3), b = ld3(s.v + size_t(s.idx[t * 3 + 1]) * 3), c = ld3(s.v + size_t(s.idx[t * 3 + 2]) * 3);
    const float3 e1 = b - a, e2 = c - a, p = cross(d, e2);
    const float det = dot(e1, p);
    if (fabsf(det) < 1e-12f) return false;
    const float inv = 1.0f / det;
    const float3 tv = o - a;
    const float u = dot(tv, p) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    const float3 q = cross(tv, e1);
    const float w = dot(d, q) * inv;
    if (w < 0.0f || u + w > 1.0f) return false;
    const float tt = dot(e2, q) * inv;
    if (tt <= tMin || tt >= tMax) return false;
    tOut = tt, uOut = u, vOut = w;
    return true;
}

// closest hit (anyHit = false) or first hit (anyHit = true); returns triangle id or -1
__device__ int intersect(const Scene& s, float3 o, float3 d, float tMin, float tMax, bool anyHit, float& tHit, float& u, float& v) {
    const float3 inv = f3(fabsf(d.x) > 1e-12f ? 1.0f / d.x : 1e30f, fabsf(d.y) > 1e-12f ? 1.0f / d.y : 1e30f, fabsf(d.z) > 1e-12f ? 1.0f / d.z : 1e30f);
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    int best = -1;
    tHit = tMax;
    while (sp) {
        const Node n = s.nodes[stack[--sp]];
        if (!slab(n, o, inv, tMin, tHit)) continue;
        if (n.count) {
            for (int k = n.leftOrFirst; k < n.leftOrFirst + n.count; ++k) {
                float tt, uu, vv;
                const int t = s.order[k];
                if (hitTri(s, t, o, d, tMin, tHit, tt, uu, vv)) {
                    best = t, tHit = tt, u = uu, v = vv;
                    if (anyHit) return best;
                }
            }
        } else if (sp + 2 <= 64) {
            // visit the child nearer along the ray first (push it last)
            const Node& l = s.nodes[n.leftOrFirst];
            const Node& r = s.nodes[n.leftOrFirst + 1];
            const float lc = (l.lo[0] + l.hi[0]) * d.x + (l.lo[1] + l.hi[1]) * d.y + (l.lo[2] + l.hi[2]) * d.z;
            const float rcen = (r.lo[0] + r.hi[0]) * d.x + (r.lo[1] + r.hi[1]) * d.y + (r.lo[2] + r.hi[2]) * d.z;
            if (lc <= rcen) stack[sp++] = n.leftOrFirst + 1, stack[sp++] = n.leftOrFirst;
            else stack[sp++] = n.leftOrFirst, stack[sp++] = n.leftOrFirst + 1;
        }
    }
    return best;
}

struct SoftwareTracer {
    Scene s;
    __device__ int closest(float3 o, float3 d, float tMin, float tMax, float& t, float& u, float& v) const { return intersect(s, o, d, tMin, tMax, false, t, u, v); }
    __device__ bool occluded(float3 o, float3 d, float tMin, float tMax) const {
        float t, u, v;
        return intersect(s, o, d, tMin, tMax, true, t, u, v) >= 0;
    }
};

__global__ void ptKernel(CamUniforms cam, Scene scene, const TriAttr* triAttrs, const MatData* mats, const TexMeta* texMetas,
                         const uchar4* texPixels, float4* accumEven, float4* accumOdd, float4* outAlbedo, float4* outNormalDepth) {
    const unsigned gx = blockIdx.x * blockDim.x + threadIdx.x, gy = blockIdx.y * blockDim.y + threadIdx.y;
    const Geometry geo{scene.v, scene.idx};
    tracePixel(gx, gy, cam, geo, SoftwareTracer{scene}, triAttrs, mats, texMetas, texPixels, accumEven, accumOdd, outAlbedo, outNormalDepth);
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA path tracer: ") + what + ": " + cudaGetErrorString(e));
}
template <class T>
T* upload(const std::vector<T>& v, const char* what) {
    T* d = nullptr;
    check(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)), what);
    if (!v.empty()) check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), what);
    return d;
}

} // namespace

#if defined(FORGE_OPTIX)
Outputs traceOptix(const Inputs& in); // PathTraceOptix.cpp
#endif
Outputs traceSoftware(const Inputs& in);

std::string backendName() { return "cuda"; }

bool available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

Outputs trace(const Inputs& in) {
#if defined(FORGE_OPTIX)
    if (!std::getenv("FORGE_NO_OPTIX")) {
        try {
            return traceOptix(in);
        } catch (const std::exception&) {
            // no OptiX in this driver (or it failed): the software BVH below gives the same image
        }
    }
#endif
    return traceSoftware(in);
}

Outputs traceSoftware(const Inputs& in) {
    if (!available()) throw std::runtime_error("CUDA path tracer: no CUDA-capable GPU found");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "device query");
    const auto t0 = std::chrono::steady_clock::now();
    const HostBVH bvh = buildBVH(in.vertices, in.indices);
    const auto t1 = std::chrono::steady_clock::now();
    float* dV = upload(in.vertices, "vertices");
    uint32_t* dI = upload(in.indices, "indices");
    Node* dN = upload(bvh.nodes, "bvh nodes");
    int* dO = upload(bvh.order, "bvh order");
    TriAttr* dTA = upload(in.triAttrs, "triangle attributes");
    MatData* dM = upload(in.materials, "materials");
    TexMeta* dTM = upload(in.texMetas, "texture metas");
    uchar4* dTex = nullptr;
    check(cudaMalloc(&dTex, std::max<size_t>(4, in.atlasRGBA.size())), "atlas");
    check(cudaMemcpy(dTex, in.atlasRGBA.data(), in.atlasRGBA.size(), cudaMemcpyHostToDevice), "atlas");
    const int W = in.camera.width, H = in.camera.height;
    const size_t nPix = size_t(W) * size_t(H), bytes = nPix * sizeof(float4);
    float4 *dEven = nullptr, *dOdd = nullptr, *dAlb = nullptr, *dND = nullptr;
    check(cudaMalloc(&dEven, bytes), "even"), check(cudaMalloc(&dOdd, bytes), "odd");
    check(cudaMalloc(&dAlb, bytes), "albedo"), check(cudaMalloc(&dND, bytes), "normal");
    check(cudaMemset(dEven, 0, bytes), "clear"), check(cudaMemset(dOdd, 0, bytes), "clear");
    check(cudaMemset(dAlb, 0, bytes), "clear"), check(cudaMemset(dND, 0, bytes), "clear");

    Outputs out;
    out.backend = "cuda";
    out.device = prop.name;
    out.twoSppPreview.resize(nPix);
    const Scene scene{dV, dI, dN, dO};
    const dim3 block(16, 16), grid(unsigned((W + 15) / 16), unsigned((H + 15) / 16));
    std::vector<float4> ev(nPix), od(nPix);
    for (int s = 0; s < in.samples; ++s) {
        CamUniforms u = in.camera;
        u.sampleIndex = s;
        ptKernel<<<grid, block>>>(u, scene, dTA, dM, dTM, dTex, dEven, dOdd, dAlb, dND);
        check(cudaGetLastError(), "kernel launch");
        if (s == 1) {
            check(cudaMemcpy(ev.data(), dEven, bytes, cudaMemcpyDeviceToHost), "read back");
            check(cudaMemcpy(od.data(), dOdd, bytes, cudaMemcpyDeviceToHost), "read back");
            for (size_t i = 0; i < nPix; ++i) out.twoSppPreview[i] = {0.5f * (ev[i].x + od[i].x), 0.5f * (ev[i].y + od[i].y), 0.5f * (ev[i].z + od[i].z)};
        }
    }
    check(cudaDeviceSynchronize(), "render");
    out.buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    auto readBack = [&](float4* d, std::vector<std::array<float, 4>>& dst) {
        dst.resize(nPix);
        check(cudaMemcpy(dst.data(), d, bytes, cudaMemcpyDeviceToHost), "read back");
    };
    readBack(dEven, out.even);
    readBack(dOdd, out.odd);
    readBack(dAlb, out.albedo);
    readBack(dND, out.normalDepth);
    for (void* p : {static_cast<void*>(dV), static_cast<void*>(dI), static_cast<void*>(dN), static_cast<void*>(dO), static_cast<void*>(dTA),
                    static_cast<void*>(dM), static_cast<void*>(dTM), static_cast<void*>(dTex), static_cast<void*>(dEven), static_cast<void*>(dOdd),
                    static_cast<void*>(dAlb), static_cast<void*>(dND)})
        cudaFree(p);
    return out;
}

} // namespace forge::blender::pt
