// Forge inference engine, CUDA back end of the GPU layer (Device.hpp): fp16 tensor-core GEMMs through cuBLAS (ships
// with Forge, redistributable), fp32 softmax and norms. The models live in Models.cpp.
#include "Device.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace forge::ai {
struct DevBuffer {
    void* p{};
    size_t bytes{};
};
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("forge ai (CUDA) ") + what + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("forge ai (cuBLAS) ") + what + ": status " + std::to_string(int(s)));
}

// ---- kernels -------------------------------------------------------------------------------------------------
__global__ void kAddBias(__half* y, const __half* b, int rows, int cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * cols) return;
    y[i] = __float2half(__half2float(y[i]) + __half2float(b[i % cols]));
}
__global__ void kAddInPlace(__half* y, const __half* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(__half2float(y[i]) + __half2float(x[i]));
}
__global__ void kAddToFloat(float* y, const __half* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += __half2float(x[i]);
}
__global__ void kHalfToFloat(const __half* x, float* y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}
// LayerNorm of an fp32 row (two-pass mean/variance), fp16 out; one block per row
__global__ void kLayerNormF(const float* x, __half* y, const float* g, const float* b, int cols, float eps) {
    const float* row = x + size_t(blockIdx.x) * cols;
    __half* out = y + size_t(blockIdx.x) * cols;
    __shared__ float red[32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = (blockDim.x + 31) / 32;
    auto blockSum = [&](float v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        if (warp == 0) {
            v = lane < nw ? red[lane] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        const float r = red[0];
        __syncthreads();
        return r;
    };
    float s = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c];
    const float mean = blockSum(s) / cols;
    float q = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = row[c] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(blockSum(q) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = (row[c] - mean) * inv;
        if (g) v = v * g[c] + (b ? b[c] : 0.0f);
        out[c] = __float2half(v);
    }
}
// RMSNorm over rows of width `cols` (diffusers RMSNorm: x * rsqrt(mean(x^2) + eps) * w), fp16 in place
__global__ void kRmsNorm(__half* x, const float* w, int rows, int cols, float eps) {
    const int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    __half* row = x + size_t(r) * cols;
    float q = 0;
    for (int c = threadIdx.x; c < cols; c += 32) {
        const float v = __half2float(row[c]);
        q += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = rsqrtf(q / cols + eps);
    for (int c = threadIdx.x; c < cols; c += 32) row[c] = __float2half(__half2float(row[c]) * inv * w[c]);
}
// [skip | x] -> [n, 2D] fp16 (skip_concat_front)
__global__ void kConcatFront(const float* skip, const float* x, __half* out, int n, int D) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n) * 2 * D) return;
    const int c = int(i % (2 * D));
    const size_t t = i / (2 * D);
    out[i] = __float2half(c < D ? skip[t * D + c] : x[t * D + (c - D)]);
}
__global__ void kTimestep(float t, __half* out, int dim) { // diffusers Timesteps(flip_sin_to_cos=False, shift=0): [sin, cos]
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = dim / 2;
    if (i >= half) return;
    const float f = expf(-logf(10000.0f) * float(i) / float(half)) * t;
    out[i] = __float2half(sinf(f));
    out[half + i] = __float2half(cosf(f));
}
__global__ void kCfgStep(float* x, const float* vu, const float* vc, size_t n, float g, float dsigma) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += dsigma * (vu[i] + g * (vc[i] - vu[i]));
}
__global__ void kAddScaledToFloat(float* y, const __half* x, const float* scale, size_t n, int cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += __half2float(x[i]) * scale[i % cols];
}
__global__ void kGelu(__half* y, size_t n) { // exact (erf) GELU, as nn.GELU()
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = __half2float(y[i]);
    y[i] = __float2half(0.5f * x * (1.0f + erff(x * 0.70710678118f)));
}
// LayerNorm over the last dim (fp32 statistics), one block per row
__global__ void kLayerNorm(const __half* x, __half* y, const float* g, const float* b, int cols, float eps) {
    const __half* row = x + size_t(blockIdx.x) * cols;
    __half* out = y + size_t(blockIdx.x) * cols;
    __shared__ float sSum[32], sSq[32];
    float s = 0, q = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __half2float(row[c]);
        s += v, q += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o), q += __shfl_down_sync(0xffffffffu, q, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) sSum[warp] = s, sSq[warp] = q;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) / 32;
        s = lane < nw ? sSum[lane] : 0, q = lane < nw ? sSq[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o), q += __shfl_down_sync(0xffffffffu, q, o);
        if (lane == 0) sSum[0] = s, sSq[0] = q;
    }
    __syncthreads();
    const float mean = sSum[0] / cols, var = fmaxf(0.0f, sSq[0] / cols - mean * mean), inv = rsqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = (__half2float(row[c]) - mean) * inv;
        if (g) v = v * g[c] + (b ? b[c] : 0.0f);
        out[c] = __float2half(v);
    }
}
// Softmax over rows of length `cols` (fp32 in place, then fp16 out), with scale applied first
__global__ void kSoftmax(const float* s, __half* p, int cols, float scale) {
    const float* row = s + size_t(blockIdx.x) * cols;
    __half* out = p + size_t(blockIdx.x) * cols;
    __shared__ float red[32];
    float m = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c] * scale);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = (blockDim.x + 31) / 32;
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = lane < nw ? red[lane] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
        if (lane == 0) red[0] = m;
    }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float sum = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += __expf(row[c] * scale - m);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < nw ? red[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) red[0] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[c] = __float2half(__expf(row[c] * scale - m) * inv);
}
// TripoSG's head split: the projections are concatenated per token ([q|k|v] or [k|v], `parts` of width D), viewed as
// (heads, parts * hd) and split, so head h's part j is columns [h*parts*hd + j*hd, +hd) of the concatenation.
// Writes dst[part][head][token][d]. src[part] is the token-major [tokens, D] output of that projection.
__global__ void kGatherHeads(const __half* s0, const __half* s1, const __half* s2, __half* dst, int parts, int tokens, int heads, int hd) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D = heads * hd;
    const size_t total = size_t(parts) * heads * tokens * hd;
    if (i >= total) return;
    const int d = int(i % hd);
    const int t = int((i / hd) % tokens);
    const int h = int((i / (size_t(hd) * tokens)) % heads);
    const int j = int(i / (size_t(hd) * tokens * heads));
    const int col = h * parts * hd + j * hd + d; // column in the concatenation of `parts` tensors of width D
    const int part = col / D;
    const __half* src = part == 0 ? s0 : (part == 1 ? s1 : s2);
    dst[i] = src[size_t(t) * D + (col % D)];
}
// Standard split for a projection used on its own (cross-attention query): [tokens, D] -> [head][token][d]
__global__ void kSplitHeads(const __half* src, __half* dst, int tokens, int heads, int hd) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(heads) * tokens * hd;
    if (i >= total) return;
    const int d = int(i % hd), t = int((i / hd) % tokens), h = int(i / (size_t(hd) * tokens));
    dst[i] = src[size_t(t) * heads * hd + size_t(h) * hd + d];
}
// [head][token][d] -> [token][head * hd + d]
__global__ void kMergeHeads(const __half* src, __half* dst, int tokens, int heads, int hd) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(heads) * tokens * hd;
    if (i >= total) return;
    const int d = int(i % hd), h = int((i / hd) % heads), t = int(i / (size_t(hd) * heads));
    dst[i] = src[(size_t(h) * tokens + t) * hd + d];
}
// TripoSG's FrequencyPositionalEmbedding (8 log frequencies, no pi, input kept): [x, sin(x f), cos(x f)] -> 51
__global__ void kFreqEmbed(const float* xyz, __half* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half* o = out + size_t(i) * 51;
    const float x[3] = {xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]};
    for (int a = 0; a < 3; ++a) o[a] = __float2half(x[a]);
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 8; ++k) {
            const float v = x[a] * float(1 << k);
            o[3 + a * 8 + k] = __float2half(sinf(v));
            o[3 + 24 + a * 8 + k] = __float2half(cosf(v));
        }
}
__global__ void kToFloat(const __half* x, float* y, size_t n, float sign) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = sign * __half2float(x[i]);
}
__global__ void kToHalf(const float* x, __half* y, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void kCopyRows(const __half* x, __half* out, int rows, int cols, int srcStride, int dstStride) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * cols) return;
    const size_t r = i / cols, c = i % cols;
    out[r * dstStride + c] = x[r * srcStride + c];
}
__global__ void kRope(__half* x, const float* table, int heads, int tokens, int prefix, int hd) {
    const int np = tokens - prefix;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; // one thread per (head, patch, d < hd/2)
    const int half = hd / 2;
    if (i >= size_t(heads) * np * half) return;
    const int d = int(i % half), t = int((i / half) % np), h = int(i / (size_t(half) * np));
    __half* row = x + (size_t(h) * tokens + prefix + t) * hd;
    const float* c = table + size_t(t) * hd;
    const float* s = table + size_t(np) * hd + size_t(t) * hd;
    const float a = __half2float(row[d]), b = __half2float(row[d + half]);
    row[d] = __float2half(a * c[d] - b * s[d]);
    row[d + half] = __float2half(b * c[d + half] + a * s[d + half]);
}
__global__ void kSilu(__half* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { const float v = __half2float(x[i]); x[i] = __float2half(v / (1.0f + __expf(-v))); }
}
__global__ void kGeluTanh(__half* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { const float v = __half2float(x[i]); x[i] = __float2half(0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)))); }
}
__global__ void kModulate(__half* x, const float* scale, const float* shift, size_t n, int cols) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { const int c = int(i % cols); x[i] = __float2half(__half2float(x[i]) * (1.0f + scale[c]) + shift[c]); }
}
__global__ void kRmsHeads(__half* x, const float* gamma, int heads, int tokens, int hd) {
    const int r = blockIdx.x * blockDim.y + threadIdx.y; // row = head * tokens + token
    if (r >= heads * tokens) return;
    __half* row = x + size_t(r) * hd;
    const float* g = gamma + size_t(r / tokens) * hd;
    float q = 0;
    for (int c = threadIdx.x; c < hd; c += 32) { const float v = __half2float(row[c]); q += v * v; }
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = sqrtf(float(hd)) / fmaxf(sqrtf(q), 1e-12f);
    for (int c = threadIdx.x; c < hd; c += 32) row[c] = __float2half(__half2float(row[c]) * inv * g[c]);
}
__global__ void kRopePairs(__half* x, const float* table, int heads, int tokens, int hd) {
    const int half = hd / 2;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(heads) * tokens * half) return;
    const int p = int(i % half), t = int((i / half) % tokens), h = int(i / (size_t(half) * tokens));
    __half* row = x + (size_t(h) * tokens + t) * hd;
    const float c = table[size_t(t) * half + p], s = table[size_t(tokens) * half + size_t(t) * half + p];
    const float a = __half2float(row[2 * p]), b = __half2float(row[2 * p + 1]);
    row[2 * p] = __float2half(a * c - b * s), row[2 * p + 1] = __float2half(a * s + b * c);
}
__global__ void kIm2col3(const __half* x, __half* cols, int D, int C) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; // (voxel, c, k)
    const size_t total = size_t(D) * D * D * C * 27;
    if (i >= total) return;
    const int k = int(i % 27), c = int((i / 27) % C);
    const size_t v = i / (27 * size_t(C));
    const int z = int(v % D), y = int((v / D) % D), xx = int(v / (size_t(D) * D));
    const int ax = xx + k / 9 - 1, ay = y + (k / 3) % 3 - 1, az = z + k % 3 - 1;
    cols[i] = (ax < 0 || ay < 0 || az < 0 || ax >= D || ay >= D || az >= D) ? __float2half(0.0f) : x[((size_t(ax) * D + ay) * D + az) * C + c];
}
__global__ void kPixelShuffle3(const __half* x, __half* out, int D, int C) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; // output (X, Y, Z, c)
    const int E = 2 * D;
    if (i >= size_t(E) * E * E * C) return;
    const int c = int(i % C);
    const size_t v = i / C;
    const int Z = int(v % E), Y = int((v / E) % E), X = int(v / (size_t(E) * E));
    const int sub = (X & 1) * 4 + (Y & 1) * 2 + (Z & 1);
    out[i] = x[((size_t(X >> 1) * D + (Y >> 1)) * D + (Z >> 1)) * (size_t(C) * 8) + size_t(c) * 8 + sub];
}
__global__ void kSparseIm2col(const __half* x, const int* nb, __half* cols, int rows, int C) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * 27 * C;
    if (i >= total) return;
    const int c = int(i % C);
    const size_t rv = i / C; // r * 27 + v
    const int n = nb[rv];
    cols[i] = n < 0 ? __float2half(0.0f) : x[size_t(n) * C + c];
}
__global__ void kChannelToSpace(const __half* x, const int* parent, const int* sub, __half* out, int M, int Cg, int stride, int rep) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * Cg * rep;
    if (i >= total) return;
    const size_t j = i / (size_t(Cg) * rep);
    const int c = int((i % (size_t(Cg) * rep)) / rep);
    out[i] = x[size_t(parent[j]) * stride + size_t(sub[j]) * Cg + c];
}
__global__ void kAddH(__half* y, const __half* x, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = fminf(65500.0f, fmaxf(-65500.0f, __half2float(y[i]) + __half2float(x[i])));
        y[i] = __float2half(v);
    }
}
__global__ void kGroupNorm2d(const __half* x, __half* y, const float* g, const float* b, int hw, int C, int groups, float eps, int applySilu) {
    const int grp = int(blockIdx.x);
    const int cpg = C / groups, c0 = grp * cpg;
    const size_t total = size_t(hw) * cpg;
    __shared__ float red[32];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32, nw = (int(blockDim.x) + 31) / 32;
    auto blockSum = [&](float v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        if (warp == 0) {
            v = lane < nw ? red[lane] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        const float r = red[0];
        __syncthreads();
        return r;
    };
    float s = 0;
    for (size_t k = threadIdx.x; k < total; k += blockDim.x) s += __half2float(x[(k / cpg) * C + c0 + int(k % cpg)]);
    const float mean = blockSum(s) / float(total);
    float q = 0;
    for (size_t k = threadIdx.x; k < total; k += blockDim.x) {
        const float d = __half2float(x[(k / cpg) * C + c0 + int(k % cpg)]) - mean;
        q += d * d;
    }
    const float inv = rsqrtf(blockSum(q) / float(total) + eps);
    for (size_t k = threadIdx.x; k < total; k += blockDim.x) {
        const size_t px = k / cpg;
        const int cc = c0 + int(k % cpg);
        float v = (__half2float(x[px * C + cc]) - mean) * inv * g[cc] + b[cc];
        if (applySilu) v = v / (1.0f + expf(-v));
        y[px * C + cc] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, v)));
    }
}
__global__ void kIm2col2dStrip(const __half* x, __half* cols, int H, int W, int C, int stride, int padL, int padT, int outY0, int outRows, int outW) {
    const size_t total = size_t(outRows) * outW * 9 * C;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = int(i % C);
    const size_t tmp = i / C;
    const int k = int(tmp % 9);
    const size_t pix = tmp / 9;
    const int ox = int(pix % outW), oy = outY0 + int(pix / outW);
    const int iy = oy * stride + (k / 3) - padT;
    const int ix = ox * stride + (k % 3) - padL;
    cols[i] = (iy < 0 || iy >= H || ix < 0 || ix >= W) ? __float2half(0.0f) : x[(size_t(iy) * W + ix) * C + c];
}
__global__ void kUpsample2d(const __half* x, __half* y, int H, int W, int C) {
    const size_t total = size_t(H) * 2 * W * 2 * C;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = int(i % C);
    const size_t pix = i / C;
    const int W2 = W * 2, ox = int(pix % W2), oy = int(pix / W2);
    y[i] = x[(size_t(oy >> 1) * W + (ox >> 1)) * C + c];
}
__global__ void kGeglu(const __half* x, __half* y, int rows, int D) {
    const size_t total = size_t(rows) * D;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / D;
    const int d = int(i % D);
    const float v0 = __half2float(x[r * (2 * D) + d]);
    const float v1 = __half2float(x[r * (2 * D) + D + d]);
    const float g = 0.5f * v1 * (1.0f + erff(v1 * 0.70710678118f));
    y[i] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, v0 * g)));
}
__global__ void kSwiglu(const __half* x, __half* y, int rows, int D) {
    const size_t total = size_t(rows) * D;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / D;
    const int d = int(i % D);
    const float a = __half2float(x[r * (2 * D) + d]);
    const float b = __half2float(x[r * (2 * D) + D + d]);
    const float s = a / (1.0f + expf(-a));
    y[i] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, s * b)));
}
__global__ void kEdgeConvGather(const __half* h, const float* xyz, const int* knn, __half* out,
                                int N, int startV, int countV, int K, int D) {
    const int W = 2 * D + 4;
    const size_t total = size_t(countV) * K * W;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = int(idx % W);
    const size_t row = idx / W;
    const int vi = startV + int(row / K);
    const int k = int(row % K);
    int vj = knn[size_t(vi) * K + k];
    if (vj < 0) vj = 0;
    if (vj >= N) vj = N - 1;
    float val = 0.0f;
    if (c < D) {
        val = __half2float(h[size_t(vi) * D + c]);
    } else if (c < 2 * D) {
        const int d = c - D;
        val = __half2float(h[size_t(vj) * D + d]) - __half2float(h[size_t(vi) * D + d]);
    } else if (c < 2 * D + 3) {
        const int m = c - 2 * D;
        val = xyz[size_t(vj) * 3 + m] - xyz[size_t(vi) * 3 + m];
    } else {
        const float dx = xyz[size_t(vj) * 3 + 0] - xyz[size_t(vi) * 3 + 0];
        const float dy = xyz[size_t(vj) * 3 + 1] - xyz[size_t(vi) * 3 + 1];
        const float dz = xyz[size_t(vj) * 3 + 2] - xyz[size_t(vi) * 3 + 2];
        val = sqrtf(dx * dx + dy * dy + dz * dz);
    }
    out[idx] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, val)));
}
__global__ void kMaxPoolK(const __half* x, __half* out, int N, int K, int D) {
    const size_t total = size_t(N) * D;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t vi = idx / D;
    const int d = int(idx % D);
    float best = -65500.0f;
    const size_t base = vi * K * D + d;
    for (int k = 0; k < K; ++k) {
        best = fmaxf(best, __half2float(x[base + size_t(k) * D]));
    }
    out[idx] = __float2half(best);
}
__global__ void kGraphEdgeGather(const __half* h, const float* xyz, const int* src, const int* dst,
                                 __half* out, int E, int D, int diffH) {
    const int W = 2 * D + 4;
    const size_t total = size_t(E) * W;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = int(idx % W);
    const size_t e = idx / W;
    const int u = src[e], v = dst[e];
    float val = 0.0f;
    if (c < D) {
        val = __half2float(h[size_t(u) * D + c]);
    } else if (c < 2 * D) {
        const int d = c - D;
        val = diffH ? (__half2float(h[size_t(v) * D + d]) - __half2float(h[size_t(u) * D + d])) : __half2float(h[size_t(v) * D + d]);
    } else if (c < 2 * D + 3) {
        const int m = c - 2 * D;
        val = xyz[size_t(v) * 3 + m] - xyz[size_t(u) * 3 + m];
    } else {
        const float dx = xyz[size_t(v) * 3 + 0] - xyz[size_t(u) * 3 + 0];
        const float dy = xyz[size_t(v) * 3 + 1] - xyz[size_t(u) * 3 + 1];
        const float dz = xyz[size_t(v) * 3 + 2] - xyz[size_t(u) * 3 + 2];
        val = sqrtf(dx * dx + dy * dy + dz * dz);
    }
    out[idx] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, val)));
}
__global__ void kGraphEdgeMeanPool(const __half* msg, const int* csrOff, const int* csrIdx, float* outF, int N, int D) {
    const size_t total = size_t(N) * D;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v = int(idx / D), d = int(idx % D);
    const int s = csrOff[v], e = csrOff[v + 1];
    if (e <= s) return;
    float sum = 0.0f;
    for (int k = s; k < e; ++k) sum += __half2float(msg[size_t(csrIdx[k]) * D + d]);
    outF[idx] += sum / float(e - s);
}
__global__ void kModulateRow(__half* x, const __half* adaln6, int rows, int D, int shiftIdx, int scaleIdx) {
    const size_t total = size_t(rows) * D;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / D;
    const int c = int(idx % D);
    const size_t base = r * (6 * D);
    const float sh = __half2float(adaln6[base + size_t(shiftIdx) * D + c]);
    const float sc = __half2float(adaln6[base + size_t(scaleIdx) * D + c]);
    x[idx] = __float2half(fminf(65500.0f, fmaxf(-65500.0f, __half2float(x[idx]) * (1.0f + sc) + sh)));
}
__global__ void kAddGatedRowF(float* y, const __half* x, const __half* adaln6, int rows, int D, int gateIdx) {
    const size_t total = size_t(rows) * D;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / D;
    const int c = int(idx % D);
    const float g = __half2float(adaln6[r * (6 * D) + size_t(gateIdx) * D + c]);
    y[idx] += __half2float(x[idx]) * g;
}
__global__ void kConcatCh2d(const __half* A, const __half* B, __half* out, int rows, int Ca, int Cb) {
    const int C = Ca + Cb;
    const size_t total = size_t(rows) * C;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / C;
    const int c = int(i % C);
    out[i] = c < Ca ? A[r * Ca + c] : B[r * Cb + (c - Ca)];
}
__global__ void kSoftmaxCausal(const float* s, __half* p, int n, float scale) {
    const int row = int(blockIdx.x), q = row % n;
    const float* in = s + size_t(row) * n;
    __half* out = p + size_t(row) * n;
    __shared__ float red[32];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32, nw = (int(blockDim.x) + 31) / 32;
    float m = -1e30f;
    for (int c = int(threadIdx.x); c <= q; c += int(blockDim.x)) m = fmaxf(m, in[c] * scale);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = lane < nw ? red[lane] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
        if (lane == 0) red[0] = m;
    }
    __syncthreads();
    m = red[0];
    float sum = 0;
    for (int c = int(threadIdx.x); c <= q; c += int(blockDim.x)) sum += expf(in[c] * scale - m);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < nw ? red[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) red[0] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int c = int(threadIdx.x); c < n; c += int(blockDim.x)) out[c] = c <= q ? __float2half(expf(in[c] * scale - m) * inv) : __float2half(0.0f);
}
inline unsigned blocks(size_t n, unsigned t = 256) { return unsigned((n + t - 1) / t); }

template <class T>
T* P(View<T> v) {
    return v.buf ? reinterpret_cast<T*>(static_cast<char*>(v.buf->p) + v.off) : nullptr;
}
__half* H_(HV v) { return reinterpret_cast<__half*>(P(v)); }

class CudaDevice final : public Device {
  public:
    CudaDevice() {
        ck(cublasCreate(&blas), "create");
        ck(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        cudaDeviceProp p{};
        ck(cudaGetDeviceProperties(&p, 0), "device");
        devName = p.name;
    }
    ~CudaDevice() override {
        cudaFree(scores), cudaFree(probs);
        cublasDestroy(blas);
    }
    std::string name() const override { return devName; }
    std::string backend() const override { return "cuda"; }

    DevBuffer* alloc(size_t bytes) override {
        auto* b = new DevBuffer;
        b->bytes = bytes;
        ck(cudaMalloc(&b->p, bytes), "alloc");
        return b;
    }
    void release(DevBuffer* b) override {
        if (!b) return;
        cudaFree(b->p);
        delete b;
    }
    void upload(DevBuffer* b, size_t off, const void* src, size_t bytes) override {
        ck(cudaMemcpy(static_cast<char*>(b->p) + off, src, bytes, cudaMemcpyHostToDevice), "upload");
    }
    void download(void* dst, DevBuffer* b, size_t off, size_t bytes) override {
        ck(cudaMemcpy(dst, static_cast<char*>(b->p) + off, bytes, cudaMemcpyDeviceToHost), "download");
    }
    void copy(DevBuffer* dst, size_t dOff, DevBuffer* src, size_t sOff, size_t bytes) override {
        ck(cudaMemcpyAsync(static_cast<char*>(dst->p) + dOff, static_cast<char*>(src->p) + sOff, bytes, cudaMemcpyDeviceToDevice), "copy");
    }
    void zero(DevBuffer* b, size_t off, size_t bytes) override { ck(cudaMemsetAsync(static_cast<char*>(b->p) + off, 0, bytes), "zero"); }
    void sync() override { ck(cudaDeviceSynchronize(), "sync"); }
    void trimScratch() override {
        ck(cudaDeviceSynchronize(), "trimScratch");
        if (scores) cudaFree(scores), scores = nullptr;
        if (probs) cudaFree(probs), probs = nullptr;
        scoreCap = 0;
    }

    void linear(HV x, HV w, HV bias, HV y, int rows, int in, int out) override {
        const float one = 1.0f, zero = 0.0f;
        ck(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, H_(w), CUDA_R_16F, in, H_(x), CUDA_R_16F, in, &zero, H_(y), CUDA_R_16F, out,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
           "linear");
        if (bias) kAddBias<<<blocks(size_t(rows) * out), 256>>>(H_(y), H_(bias), rows, out);
    }
    void attention(HV qv, HV kv, HV vv, HV ov, int heads, int nq, int nk, int hd) override {
        const __half *q = H_(qv), *k = H_(kv), *v = H_(vv);
        __half* o = H_(ov);
        const int chunk = std::max(1, std::min(nq, int((size_t(1) << 26) / (size_t(nk) * heads)))); // ~256 MB of fp32 scores
        const size_t need = size_t(chunk) * nk * heads;
        if (need > scoreCap) {
            cudaFree(scores), cudaFree(probs);
            ck(cudaMalloc(&scores, need * sizeof(float)), "scores");
            ck(cudaMalloc(&probs, need * sizeof(__half)), "probs");
            scoreCap = need;
        }
        const float one = 1.0f, zero = 0.0f;
        for (int q0 = 0; q0 < nq; q0 += chunk) {
            const int nqc = std::min(chunk, nq - q0);
            ck(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, nk, nqc, hd, &one, k, CUDA_R_16F, hd, (long long)nk * hd, q + size_t(q0) * hd, CUDA_R_16F,
                                          hd, (long long)nq * hd, &zero, scores, CUDA_R_32F, nk, (long long)nqc * nk, heads, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "scores");
            kSoftmax<<<nqc * heads, 256>>>(scores, probs, nk, 1.0f / std::sqrt(float(hd)));
            ck(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, nqc, nk, &one, v, CUDA_R_16F, hd, (long long)nk * hd, probs, CUDA_R_16F, nk,
                                          (long long)nqc * nk, &zero, o + size_t(q0) * hd, CUDA_R_16F, hd, (long long)nq * hd, heads, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "attention output");
        }
    }
    void layerNormF(FV x, HV y, FV g, FV b, int rows, int cols, float eps) override { if (rows > 0) kLayerNormF<<<rows, 256>>>(P(x), H_(y), P(g), P(b), cols, eps); }
    void layerNormH(HV x, HV y, FV g, FV b, int rows, int cols, float eps) override { if (rows > 0) kLayerNorm<<<rows, 256>>>(H_(x), H_(y), P(g), P(b), cols, eps); }
    void rmsNorm(HV x, FV w, int rows, int cols, float eps) override {
        if (rows <= 0) return;
        const dim3 b(32, 8);
        kRmsNorm<<<unsigned((rows + 7) / 8), b>>>(H_(x), P(w), rows, cols, eps);
    }
    void gelu(HV x, size_t n) override { kGelu<<<blocks(n), 256>>>(H_(x), n); }
    void addToF(FV y, HV x, size_t n) override { kAddToFloat<<<blocks(n), 256>>>(P(y), H_(x), n); }
    void addScaledToF(FV y, HV x, FV s, size_t n, int cols) override { kAddScaledToFloat<<<blocks(n), 256>>>(P(y), H_(x), P(s), n, cols); }
    void toF(HV x, FV y, size_t n, float sign) override { kToFloat<<<blocks(n), 256>>>(H_(x), P(y), n, sign); }
    void toH(FV x, HV y, size_t n) override { kToHalf<<<blocks(n), 256>>>(P(x), H_(y), n); }
    void gatherHeads(HV a, HV b, HV c, HV dst, int parts, int tokens, int heads, int hd) override {
        const size_t n = size_t(parts) * tokens * heads * hd;
        kGatherHeads<<<blocks(n), 256>>>(H_(a), H_(b), H_(c), H_(dst), parts, tokens, heads, hd);
    }
    void splitHeads(HV s, HV d, int tokens, int heads, int hd) override { kSplitHeads<<<blocks(size_t(tokens) * heads * hd), 256>>>(H_(s), H_(d), tokens, heads, hd); }
    void mergeHeads(HV s, HV d, int tokens, int heads, int hd) override { kMergeHeads<<<blocks(size_t(tokens) * heads * hd), 256>>>(H_(s), H_(d), tokens, heads, hd); }
    void freqEmbed(FV xyz, HV out, int n) override { kFreqEmbed<<<blocks(size_t(n)), 256>>>(P(xyz), H_(out), n); }
    void timestep(float t, HV out, int dim) override { kTimestep<<<blocks(size_t(dim / 2)), 256>>>(t, H_(out), dim); }
    void concatFront(FV skip, FV x, HV out, int n, int D) override { kConcatFront<<<blocks(size_t(n) * 2 * D), 256>>>(P(skip), P(x), H_(out), n, D); }
    void cfgStep(FV x, FV vu, FV vc, size_t n, float g, float ds) override { kCfgStep<<<blocks(n), 256>>>(P(x), P(vu), P(vc), n, g, ds); }
    void rope(HV x, FV table, int heads, int tokens, int prefix, int hd) override {
        kRope<<<blocks(size_t(heads) * (tokens - prefix) * (hd / 2)), 256>>>(H_(x), P(table), heads, tokens, prefix, hd);
    }
    void silu(HV x, size_t n) override { kSilu<<<blocks(n), 256>>>(H_(x), n); }
    void geluTanh(HV x, size_t n) override { kGeluTanh<<<blocks(n), 256>>>(H_(x), n); }
    void modulate(HV x, FV scale, FV shift, int rows, int cols) override {
        kModulate<<<blocks(size_t(rows) * cols), 256>>>(H_(x), P(scale), P(shift), size_t(rows) * cols, cols);
    }
    void rmsNormHeads(HV x, FV gamma, int heads, int tokens, int hd) override {
        const dim3 b(32, 8);
        kRmsHeads<<<unsigned((heads * tokens + 7) / 8), b>>>(H_(x), P(gamma), heads, tokens, hd);
    }
    void ropePairs(HV x, FV table, int heads, int tokens, int hd) override {
        kRopePairs<<<blocks(size_t(heads) * tokens * (hd / 2)), 256>>>(H_(x), P(table), heads, tokens, hd);
    }
    void im2col3(HV x, HV cols, int D, int C) override { kIm2col3<<<blocks(size_t(D) * D * D * C * 27), 256>>>(H_(x), H_(cols), D, C); }
    void pixelShuffle3(HV x, HV out, int D, int C) override { kPixelShuffle3<<<blocks(size_t(8) * D * D * D * C), 256>>>(H_(x), H_(out), D, C); }
    void sparseIm2col(HV x, IV nb, HV cols, int rows, int C) override {
        kSparseIm2col<<<blocks(size_t(rows) * 27 * C), 256>>>(H_(x), P(nb), H_(cols), rows, C);
    }
    void channelToSpace(HV x, IV parent, IV sub, HV out, int M, int Cg, int stride, int rep) override {
        kChannelToSpace<<<blocks(size_t(M) * Cg * rep), 256>>>(H_(x), P(parent), P(sub), H_(out), M, Cg, stride, rep);
    }
    void addH(HV y, HV x, size_t n) override { kAddH<<<blocks(n), 256>>>(H_(y), H_(x), n); }
    void copyRowsH(HV x, HV out, int rows, int cols, int ss, int ds) override { kCopyRows<<<blocks(size_t(rows) * cols), 256>>>(H_(x), H_(out), rows, cols, ss, ds); }
    void groupNorm2d(HV x, HV y, FV gamma, FV beta, int hw, int C, int groups, float eps, bool applySilu) override {
        if (groups > 0 && hw > 0) kGroupNorm2d<<<unsigned(groups), 256>>>(H_(x), H_(y), P(gamma), P(beta), hw, C, groups, eps, applySilu ? 1 : 0);
    }
    void im2col2dStrip(HV x, HV cols, int H, int W, int C, int stride, int padL, int padT, int outY0, int outRows, int outW) override {
        const size_t n = size_t(outRows) * outW * 9 * C;
        if (n > 0) kIm2col2dStrip<<<blocks(n), 256>>>(H_(x), H_(cols), H, W, C, stride, padL, padT, outY0, outRows, outW);
    }
    void upsample2d(HV x, HV y, int H, int W, int C) override {
        const size_t n = size_t(H) * 2 * W * 2 * C;
        if (n > 0) kUpsample2d<<<blocks(n), 256>>>(H_(x), H_(y), H, W, C);
    }
    void geglu(HV x, HV y, int rows, int D) override {
        const size_t n = size_t(rows) * D;
        if (n > 0) kGeglu<<<blocks(n), 256>>>(H_(x), H_(y), rows, D);
    }
    void swiglu(HV x, HV y, int rows, int D) override {
        const size_t n = size_t(rows) * D;
        if (n > 0) kSwiglu<<<blocks(n), 256>>>(H_(x), H_(y), rows, D);
    }
    void edgeConvGather(HV h, FV xyz, IV knn, HV out, int N, int startV, int countV, int K, int D) override {
        const size_t n = size_t(countV) * K * (2 * D + 4);
        if (n > 0) kEdgeConvGather<<<blocks(n), 256>>>(H_(h), P(xyz), P(knn), H_(out), N, startV, countV, K, D);
    }
    void maxPoolK(HV x, HV out, int N, int K, int D) override {
        const size_t n = size_t(N) * D;
        if (n > 0) kMaxPoolK<<<blocks(n), 256>>>(H_(x), H_(out), N, K, D);
    }
    void graphEdgeGather(HV h, FV xyz, IV src, IV dst, HV out, int E, int D, bool diffH) override {
        const size_t n = size_t(E) * (2 * D + 4);
        if (n > 0) kGraphEdgeGather<<<blocks(n), 256>>>(H_(h), P(xyz), P(src), P(dst), H_(out), E, D, diffH ? 1 : 0);
    }
    void graphEdgeMeanPool(HV msg, IV csrOff, IV csrIdx, FV outF, int N, int D) override {
        const size_t n = size_t(N) * D;
        if (n > 0) kGraphEdgeMeanPool<<<blocks(n), 256>>>(H_(msg), P(csrOff), P(csrIdx), P(outF), N, D);
    }
    void modulateRow(HV x, HV adaln6, int rows, int D, int shiftIdx, int scaleIdx) override {
        const size_t n = size_t(rows) * D;
        if (n > 0) kModulateRow<<<blocks(n), 256>>>(H_(x), H_(adaln6), rows, D, shiftIdx, scaleIdx);
    }
    void addGatedRowF(FV y, HV x, HV adaln6, int rows, int D, int gateIdx) override {
        const size_t n = size_t(rows) * D;
        if (n > 0) kAddGatedRowF<<<blocks(n), 256>>>(P(y), H_(x), H_(adaln6), rows, D, gateIdx);
    }
    void concatCh2d(HV a, HV b, HV out, int rows, int Ca, int Cb) override {
        const size_t n = size_t(rows) * (Ca + Cb);
        if (n > 0) kConcatCh2d<<<blocks(n), 256>>>(H_(a), H_(b), H_(out), rows, Ca, Cb);
    }
    void addBroadcastH(HV y, HV b, int rows, int cols) override {
        const size_t n = size_t(rows) * cols;
        if (n > 0) kAddBias<<<blocks(n), 256>>>(H_(y), H_(b), rows, cols);
    }
    void causalAttention(HV qv, HV kv, HV vv, HV ov, int heads, int n, int hd) override {
        const size_t need = size_t(heads) * n * n;
        if (need > scoreCap) {
            cudaFree(scores), cudaFree(probs);
            ck(cudaMalloc(&scores, need * sizeof(float)), "scores");
            ck(cudaMalloc(&probs, need * sizeof(__half)), "probs");
            scoreCap = need;
        }
        const float one = 1.0f, zero = 0.0f;
        ck(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, hd, &one, H_(kv), CUDA_R_16F, hd, (long long)n * hd, H_(qv), CUDA_R_16F, hd,
                                      (long long)n * hd, &zero, scores, CUDA_R_32F, n, (long long)n * n, heads, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
           "causal scores");
        kSoftmaxCausal<<<heads * n, 256>>>(scores, probs, n, 1.0f / std::sqrt(float(hd)));
        ck(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, n, n, &one, H_(vv), CUDA_R_16F, hd, (long long)n * hd, probs, CUDA_R_16F, n,
                                      (long long)n * n, &zero, H_(ov), CUDA_R_16F, hd, (long long)n * hd, heads, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
           "causal attention output");
    }

  private:
    cublasHandle_t blas{};
    std::string devName;
    float* scores{};
    __half* probs{};
    size_t scoreCap{};
};

} // namespace

std::unique_ptr<Device> makeDevice() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return nullptr;
    try {
        return std::make_unique<CudaDevice>();
    } catch (const std::exception&) {
        return nullptr;
    }
}

} // namespace forge::ai
