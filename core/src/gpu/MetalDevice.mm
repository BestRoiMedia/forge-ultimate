// Forge inference engine, Metal back end of the GPU layer (Device.hpp): matrix products through Metal Performance
// Shaders (part of macOS), everything else in the Metal kernels below (compiled from source when the engine starts,
// so there is nothing extra to install). Attention scores are computed in fp32 like the CUDA back end.
#include "Device.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace forge::ai {
struct DevBuffer {
    id<MTLBuffer> b;
    size_t bytes{};
};

namespace {
const char* kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint rows; uint cols; uint a; uint b; uint c; uint d; uint e; uint f; float f0; float f1; float f2; };

static float erf_(float x) { // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
    const float s = sign(x); x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return s * y;
}

kernel void addBias(device half* y [[buffer(0)]], device const half* b [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    y[i] = half(float(y[i]) + float(b[i % p.cols]));
}
kernel void gelu(device half* y [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float x = float(y[i]);
    y[i] = half(0.5f * x * (1.0f + erf_(x * 0.70710678118f)));
}
kernel void addToF(device float* y [[buffer(0)]], device const half* x [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] += float(x[i]);
}
kernel void addScaledToF(device float* y [[buffer(0)]], device const half* x [[buffer(1)]], device const float* s [[buffer(2)]], constant P& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] += float(x[i]) * s[i % p.cols];
}
kernel void toF(device const half* x [[buffer(0)]], device float* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = p.f0 * float(x[i]);
}
kernel void toH(device const float* x [[buffer(0)]], device half* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = half(x[i]);
}
kernel void copy16(device const ushort* x [[buffer(0)]], device ushort* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = x[i];
}
kernel void zero16(device ushort* y [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = 0;
}
kernel void cfgStep(device float* x [[buffer(0)]], device const float* vu [[buffer(1)]], device const float* vc [[buffer(2)]], constant P& p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < p.n) x[i] += p.f1 * (vu[i] + p.f0 * (vc[i] - vu[i]));
}
// row reductions: one threadgroup (256) per row
static float tgSum(float v, threadgroup float* red, uint tid, uint lane, uint warp, uint simdWidth) {
    (void)tid;
    v = simd_sum(v);
    if (lane == 0) red[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nWarps = (256u + simdWidth - 1u) / max(1u, simdWidth);
    float r = 0;
    for (uint w = 0; w < nWarps; ++w) r += red[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
static float tgMax(float v, threadgroup float* red, uint lane, uint warp, uint simdWidth) {
    v = simd_max(v);
    if (lane == 0) red[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nWarps = (256u + simdWidth - 1u) / max(1u, simdWidth);
    float r = -1e30f;
    for (uint w = 0; w < nWarps; ++w) r = max(r, red[w]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
// a = has gain, b = has bias
kernel void layerNormF(device const float* x [[buffer(0)]], device half* y [[buffer(1)]], device const float* g [[buffer(2)]], device const float* bb [[buffer(3)]],
                       constant P& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], uint simdW [[threads_per_simdgroup]]) {
    threadgroup float red[32];
    device const float* r = x + size_t(row) * p.cols;
    device half* o = y + size_t(row) * p.cols;
    float s = 0;
    for (uint c = tid; c < p.cols; c += 256) s += r[c];
    const float mean = tgSum(s, red, tid, lane, warp, simdW) / p.cols;
    float q = 0;
    for (uint c = tid; c < p.cols; c += 256) { const float d = r[c] - mean; q += d * d; }
    const float inv = rsqrt(tgSum(q, red, tid, lane, warp, simdW) / p.cols + p.f0);
    for (uint c = tid; c < p.cols; c += 256) {
        float v = (r[c] - mean) * inv;
        if (p.a) v = v * g[c] + (p.b ? bb[c] : 0.0f);
        o[c] = half(clamp(v, -65500.0f, 65500.0f));
    }
}
kernel void layerNormH(device const half* x [[buffer(0)]], device half* y [[buffer(1)]], device const float* g [[buffer(2)]], device const float* bb [[buffer(3)]],
                       constant P& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], uint simdW [[threads_per_simdgroup]]) {
    threadgroup float red[32];
    device const half* r = x + size_t(row) * p.cols;
    device half* o = y + size_t(row) * p.cols;
    float s = 0;
    for (uint c = tid; c < p.cols; c += 256) s += float(r[c]);
    const float mean = tgSum(s, red, tid, lane, warp, simdW) / p.cols;
    float q = 0;
    for (uint c = tid; c < p.cols; c += 256) { const float d = float(r[c]) - mean; q += d * d; }
    const float inv = rsqrt(tgSum(q, red, tid, lane, warp, simdW) / p.cols + p.f0);
    for (uint c = tid; c < p.cols; c += 256) {
        float v = (float(r[c]) - mean) * inv;
        if (p.a) v = v * g[c] + (p.b ? bb[c] : 0.0f);
        o[c] = half(clamp(v, -65500.0f, 65500.0f));
    }
}
// one simdgroup per row
kernel void rmsNorm(device half* x [[buffer(0)]], device const float* w [[buffer(1)]], constant P& p [[buffer(2)]], uint gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32;
    if (row >= p.rows) return;
    device half* r = x + size_t(row) * p.cols;
    float q = 0;
    for (uint c = lane; c < p.cols; c += 32) { const float v = float(r[c]); q += v * v; }
    q = simd_sum(q);
    const float inv = rsqrt(q / p.cols + p.f0);
    for (uint c = lane; c < p.cols; c += 32) r[c] = half(clamp(float(r[c]) * inv * w[c], -65500.0f, 65500.0f));
}
kernel void softmax(device const float* s [[buffer(0)]], device half* pr [[buffer(1)]], constant P& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                    uint simdW [[threads_per_simdgroup]]) {
    threadgroup float red[32];
    device const float* r = s + size_t(row) * p.cols;
    device half* o = pr + size_t(row) * p.cols;
    float m = -1e30f;
    for (uint c = tid; c < p.cols; c += 256) m = max(m, r[c] * p.f0);
    m = tgMax(m, red, lane, warp, simdW);
    float sum = 0;
    for (uint c = tid; c < p.cols; c += 256) sum += exp(r[c] * p.f0 - m);
    const float inv = 1.0f / tgSum(sum, red, tid, lane, warp, simdW);
    for (uint c = tid; c < p.cols; c += 256) o[c] = half(exp(r[c] * p.f0 - m) * inv);
}
// a = parts, rows = tokens, b = heads, c = hd
kernel void gatherHeads(device const half* s0 [[buffer(0)]], device const half* s1 [[buffer(1)]], device const half* s2 [[buffer(2)]], device half* dst [[buffer(3)]],
                        constant P& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint hd = p.c, tokens = p.rows, heads = p.b, parts = p.a, D = heads * hd;
    const uint d = i % hd, t = (i / hd) % tokens, h = (i / (hd * tokens)) % heads, j = i / (hd * tokens * heads);
    const uint col = h * parts * hd + j * hd + d, part = col / D;
    device const half* src = part == 0 ? s0 : (part == 1 ? s1 : s2);
    dst[i] = src[size_t(t) * D + (col % D)];
}
kernel void splitHeads(device const half* s [[buffer(0)]], device half* d_ [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint hd = p.c, tokens = p.rows, heads = p.b;
    const uint d = i % hd, t = (i / hd) % tokens, h = i / (hd * tokens);
    d_[i] = s[size_t(t) * heads * hd + size_t(h) * hd + d];
}
kernel void mergeHeads(device const half* s [[buffer(0)]], device half* d_ [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint hd = p.c, tokens = p.rows, heads = p.b;
    const uint d = i % hd, h = (i / hd) % heads, t = i / (hd * heads);
    d_[i] = s[(size_t(h) * tokens + t) * hd + d];
}
kernel void freqEmbed(device const float* xyz [[buffer(0)]], device half* out [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    device half* o = out + size_t(i) * 51;
    const float x[3] = {xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]};
    for (int a = 0; a < 3; ++a) o[a] = half(x[a]);
    for (int a = 0; a < 3; ++a)
        for (int k = 0; k < 8; ++k) {
            const float v = x[a] * float(1 << k);
            o[3 + a * 8 + k] = half(precise::sin(v));
            o[3 + 24 + a * 8 + k] = half(precise::cos(v));
        }
}
kernel void timestepEmb(device half* out [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint half_ = p.cols / 2;
    if (i >= half_) return;
    const float f = exp(-log(10000.0f) * float(i) / float(half_)) * p.f0;
    out[i] = half(precise::sin(f));
    out[half_ + i] = half(precise::cos(f));
}
kernel void concatFront(device const float* skip [[buffer(0)]], device const float* x [[buffer(1)]], device half* out [[buffer(2)]], constant P& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint D = p.cols, c = i % (2 * D);
    const size_t t = i / (2 * D);
    out[i] = half(c < D ? skip[t * D + c] : x[t * D + (c - D)]);
}
// y[r, o] = sum_i x[r, i] w[o, i] (+ b[o]) for narrow inputs (MPS wants aligned rows); rows, cols = out, a = in, b = has bias
kernel void linearSmall(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], device const half* bias [[buffer(2)]], device half* y [[buffer(3)]],
                        constant P& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint r = i / p.cols, o = i % p.cols;
    float acc = 0;
    for (uint k = 0; k < p.a; ++k) acc += float(x[size_t(r) * p.a + k]) * float(w[size_t(o) * p.a + k]);
    if (p.b) acc += float(bias[o]);
    y[i] = half(acc);
}
// attention chunks: q rows [a, a + rows) of every head -> contiguous fp32 [head][rows][hd]; and the output back
// (b = heads, c = hd, d = total rows)
kernel void sliceQ(device const half* q [[buffer(0)]], device float* out [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint hd = p.c, d = i % hd, r = (i / hd) % p.rows, h = i / (hd * p.rows);
    out[i] = float(q[(size_t(h) * p.d + p.a + r) * hd + d]);
}
kernel void placeO(device const half* tmp [[buffer(0)]], device half* o [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint hd = p.c, d = i % hd, r = (i / hd) % p.rows, h = i / (hd * p.rows);
    o[(size_t(h) * p.d + p.a + r) * hd + d] = tmp[i];
}
// rows = tokens, a = prefix, b = heads, c = hd
kernel void rope(device half* x [[buffer(0)]], device const float* table [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint np = p.rows - p.a, half_ = p.c / 2;
    const uint d = i % half_, t = (i / half_) % np, h = i / (half_ * np);
    device half* row = x + (size_t(h) * p.rows + p.a + t) * p.c;
    device const float* c = table + size_t(t) * p.c;
    device const float* s = table + size_t(np) * p.c + size_t(t) * p.c;
    const float a = float(row[d]), b = float(row[d + half_]);
    row[d] = half(a * c[d] - b * s[d]);
    row[d + half_] = half(b * c[d + half_] + a * s[d + half_]);
}
kernel void siluK(device half* x [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) { const float v = float(x[i]); x[i] = half(v / (1.0f + exp(-v))); }
}
kernel void geluTanhK(device half* x [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) { const float v = float(x[i]); x[i] = half(0.5f * v * (1.0f + precise::tanh(0.7978845608f * (v + 0.044715f * v * v * v)))); }
}
kernel void modulateK(device half* x [[buffer(0)]], device const float* sc [[buffer(1)]], device const float* sh [[buffer(2)]], constant P& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p.n) { const uint c = i % p.cols; x[i] = half(float(x[i]) * (1.0f + sc[c]) + sh[c]); }
}
// one simdgroup per row; rows = heads * tokens, a = tokens, cols = hd
kernel void rmsHeadsK(device half* x [[buffer(0)]], device const float* g [[buffer(1)]], constant P& p [[buffer(2)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32;
    if (row >= p.rows) return;
    device half* r = x + size_t(row) * p.cols;
    device const float* gm = g + size_t(row / p.a) * p.cols;
    float q = 0;
    for (uint c = lane; c < p.cols; c += 32) { const float v = float(r[c]); q += v * v; }
    q = simd_sum(q);
    const float inv = sqrt(float(p.cols)) / max(sqrt(q), 1e-12f);
    for (uint c = lane; c < p.cols; c += 32) r[c] = half(float(r[c]) * inv * gm[c]);
}
// rows = tokens, b = heads, c = hd
kernel void ropePairsK(device half* x [[buffer(0)]], device const float* t [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint half_ = p.c / 2, q = i % half_, tk = (i / half_) % p.rows, h = i / (half_ * p.rows);
    device half* row = x + (size_t(h) * p.rows + tk) * p.c;
    const float c = t[size_t(tk) * half_ + q], s = t[size_t(p.rows) * half_ + size_t(tk) * half_ + q];
    const float a = float(row[2 * q]), b = float(row[2 * q + 1]);
    row[2 * q] = half(a * c - b * s);
    row[2 * q + 1] = half(a * s + b * c);
}
// a = D, cols = C
kernel void im2col3K(device const half* x [[buffer(0)]], device half* cols [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint D = p.a, C = p.cols, k = i % 27, c = (i / 27) % C, v = i / (27 * C);
    const int z = int(v % D), y = int((v / D) % D), xx = int(v / (D * D));
    const int ax = xx + int(k / 9) - 1, ay = y + int((k / 3) % 3) - 1, az = z + int(k % 3) - 1;
    cols[i] = (ax < 0 || ay < 0 || az < 0 || ax >= int(D) || ay >= int(D) || az >= int(D)) ? half(0.0f) : x[((size_t(ax) * D + ay) * D + az) * C + c];
}
kernel void pixelShuffle3K(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint D = p.a, C = p.cols, E = 2 * D, c = i % C, v = i / C;
    const uint Z = v % E, Y = (v / E) % E, X = v / (E * E);
    const uint sub = (X & 1) * 4 + (Y & 1) * 2 + (Z & 1);
    out[i] = x[((size_t(X >> 1) * D + (Y >> 1)) * D + (Z >> 1)) * (size_t(C) * 8) + size_t(c) * 8 + sub];
}
// rows, cols = C (n = rows * 27 * C)
kernel void sparseIm2colK(device const half* x [[buffer(0)]], device const int* nb [[buffer(1)]], device half* cols [[buffer(2)]], constant P& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint c = i % p.cols, rv = i / p.cols;
    const int n = nb[rv];
    cols[i] = n < 0 ? half(0.0f) : x[size_t(n) * p.cols + c];
}
// a = Cg, b = stride, c = rep
kernel void channelToSpaceK(device const half* x [[buffer(0)]], device const int* parent [[buffer(1)]], device const int* sub [[buffer(2)]],
                            device half* out [[buffer(3)]], constant P& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint per = p.a * p.c, j = i / per, c = (i % per) / p.c;
    out[i] = x[size_t(parent[j]) * p.b + size_t(sub[j]) * p.a + c];
}
kernel void addHK(device half* y [[buffer(0)]], device const half* x [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) y[i] = half(clamp(float(y[i]) + float(x[i]), -65500.0f, 65500.0f));
}
// rows, cols, a = src stride, b = dst stride
kernel void copyRows(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint r = i / p.cols, c = i % p.cols;
    out[size_t(r) * p.b + c] = x[size_t(r) * p.a + c];
}
// GroupNorm2d on pixel-major [hw, C]: one threadgroup (256) per group g in [0, groups)
// rows = hw, cols = C, a = groups, b = applySilu, f0 = eps
kernel void groupNorm2dK(device const half* x [[buffer(0)]], device half* y [[buffer(1)]], device const float* g [[buffer(2)]],
                         device const float* bb [[buffer(3)]], constant P& p [[buffer(4)]], uint grp [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint warp [[simdgroup_index_in_threadgroup]], uint simdW [[threads_per_simdgroup]]) {
    threadgroup float red[32];
    const uint C = p.cols, hw = p.rows, cpg = C / p.a, c0 = grp * cpg;
    const size_t total = size_t(hw) * cpg;
    float s = 0;
    for (size_t k = tid; k < total; k += 256) {
        const size_t px = k / cpg;
        const uint cc = c0 + uint(k % cpg);
        s += float(x[px * C + cc]);
    }
    const float mean = tgSum(s, red, tid, lane, warp, simdW) / float(total);
    float q = 0;
    for (size_t k = tid; k < total; k += 256) {
        const size_t px = k / cpg;
        const uint cc = c0 + uint(k % cpg);
        const float d = float(x[px * C + cc]) - mean;
        q += d * d;
    }
    const float inv = rsqrt(tgSum(q, red, tid, lane, warp, simdW) / float(total) + p.f0);
    for (size_t k = tid; k < total; k += 256) {
        const size_t px = k / cpg;
        const uint cc = c0 + uint(k % cpg);
        float v = (float(x[px * C + cc]) - mean) * inv * g[cc] + bb[cc];
        if (p.b) v = v / (1.0f + exp(-v));
        y[px * C + cc] = half(clamp(v, -65500.0f, 65500.0f));
    }
}
// 3x3 im2col strip for pixel-major [H, W, C] -> [outRows * outW, 9 * C], channel layout (ky*3 + kx)*C + c
// rows = H, cols = W, a = C, b = stride, c = padL, d = padT, e = outY0, f = outW
kernel void im2col2dStripK(device const half* x [[buffer(0)]], device half* cols [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint C = p.a;
    const uint c = i % C;
    const uint tmp = i / C;
    const uint k = tmp % 9;
    const uint pix = tmp / 9;
    const uint ox = pix % p.f, oy = p.e + (pix / p.f);
    const int iy = int(oy * p.b) + int(k / 3) - int(p.d);
    const int ix = int(ox * p.b) + int(k % 3) - int(p.c);
    cols[i] = (iy < 0 || iy >= int(p.rows) || ix < 0 || ix >= int(p.cols)) ? half(0.0f) : x[(size_t(iy) * p.cols + size_t(ix)) * C + c];
}
// 2x nearest upsample [H, W, C] -> [2H, 2W, C]; rows = H, cols = W, a = C
kernel void upsample2dK(device const half* x [[buffer(0)]], device half* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint C = p.a, c = i % C, pix = i / C;
    const uint W2 = p.cols * 2, ox = pix % W2, oy = pix / W2;
    y[i] = x[(size_t(oy >> 1) * p.cols + size_t(ox >> 1)) * C + c];
}
// GeGLU: x[rows, 2*D] -> y[rows, D], y = x0 * gelu(x1); cols = D
kernel void gegluK(device const half* x [[buffer(0)]], device half* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint D = p.cols, r = i / D, d = i % D;
    const float v0 = float(x[size_t(r) * (2 * D) + d]);
    const float v1 = float(x[size_t(r) * (2 * D) + D + d]);
    const float g = 0.5f * v1 * (1.0f + erf_(v1 * 0.70710678118f));
    y[i] = half(clamp(v0 * g, -65500.0f, 65500.0f));
}
// SwiGLU: x[rows, 2*D] -> y[rows, D], y = silu(x0) * x1; cols = D
kernel void swigluK(device const half* x [[buffer(0)]], device half* y [[buffer(1)]], constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint D = p.cols, r = i / D, d = i % D;
    const float a = float(x[size_t(r) * (2 * D) + d]);
    const float b = float(x[size_t(r) * (2 * D) + D + d]);
    const float s = a / (1.0f + exp(-a));
    y[i] = half(clamp(s * b, -65500.0f, 65500.0f));
}
// EdgeConv gather: h[N, D], xyz[N, 3], knn[N, K] -> out[countV * K, 2*D + 4]
// p.rows = startV, p.cols = D, p.a = K, p.b = N
kernel void edgeConvGatherK(device const half* h [[buffer(0)]], device const float* xyz [[buffer(1)]],
                            device const int* knn [[buffer(2)]], device half* out [[buffer(3)]],
                            constant P& p [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, K = p.a, W = 2 * D + 4;
    const uint c = idx % W;
    const uint row = idx / W;
    const uint vi = p.rows + (row / K);
    const uint k = row % K;
    const uint vj = uint(clamp(knn[size_t(vi) * K + k], 0, int(p.b) - 1));
    float val = 0.0f;
    if (c < D) {
        val = float(h[size_t(vi) * D + c]);
    } else if (c < 2 * D) {
        const uint d = c - D;
        val = float(h[size_t(vj) * D + d]) - float(h[size_t(vi) * D + d]);
    } else if (c < 2 * D + 3) {
        const uint m = c - 2 * D;
        val = xyz[size_t(vj) * 3 + m] - xyz[size_t(vi) * 3 + m];
    } else {
        const float dx = xyz[size_t(vj) * 3 + 0] - xyz[size_t(vi) * 3 + 0];
        const float dy = xyz[size_t(vj) * 3 + 1] - xyz[size_t(vi) * 3 + 1];
        const float dz = xyz[size_t(vj) * 3 + 2] - xyz[size_t(vi) * 3 + 2];
        val = sqrt(dx * dx + dy * dy + dz * dz);
    }
    out[idx] = half(clamp(val, -65500.0f, 65500.0f));
}
// Max-pool over K neighbors: x[N * K, D] -> out[N, D]; p.cols = D, p.a = K
kernel void maxPoolKK(device const half* x [[buffer(0)]], device half* out [[buffer(1)]],
                      constant P& p [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, K = p.a;
    const uint vi = idx / D, d = idx % D;
    float best = -65500.0f;
    const size_t base = size_t(vi) * K * D + d;
    for (uint k = 0; k < K; ++k) {
        best = max(best, float(x[base + size_t(k) * D]));
    }
    out[idx] = half(best);
}
// Stage 3 Kiln: Graph edge gather [E, 2*D+4]; p.cols = D, p.a = diffH (0/1)
kernel void graphEdgeGatherK(device const half* h [[buffer(0)]], device const float* xyz [[buffer(1)]],
                             device const int* src [[buffer(2)]], device const int* dst [[buffer(3)]],
                             device half* out [[buffer(4)]], constant P& p [[buffer(5)]],
                             uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, W = 2 * D + 4;
    const uint c = idx % W;
    const uint e = idx / W;
    const uint u = uint(src[e]), v = uint(dst[e]);
    float val = 0.0f;
    if (c < D) {
        val = float(h[size_t(u) * D + c]);
    } else if (c < 2 * D) {
        const uint d = c - D;
        val = p.a != 0 ? (float(h[size_t(v) * D + d]) - float(h[size_t(u) * D + d])) : float(h[size_t(v) * D + d]);
    } else if (c < 2 * D + 3) {
        const uint m = c - 2 * D;
        val = xyz[size_t(v) * 3 + m] - xyz[size_t(u) * 3 + m];
    } else {
        const float dx = xyz[size_t(v) * 3 + 0] - xyz[size_t(u) * 3 + 0];
        const float dy = xyz[size_t(v) * 3 + 1] - xyz[size_t(u) * 3 + 1];
        const float dz = xyz[size_t(v) * 3 + 2] - xyz[size_t(u) * 3 + 2];
        val = sqrt(dx * dx + dy * dy + dz * dz);
    }
    out[idx] = half(clamp(val, -65500.0f, 65500.0f));
}
// Stage 3 Kiln: CSR mean-pool residual into fp32 stream; p.cols = D
kernel void graphEdgeMeanPoolK(device const half* msg [[buffer(0)]], device const int* csrOff [[buffer(1)]],
                               device const int* csrIdx [[buffer(2)]], device float* outF [[buffer(3)]],
                               constant P& p [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, v = idx / D, d = idx % D;
    const int s = csrOff[v], e = csrOff[v + 1];
    if (e <= s) return;
    float sum = 0.0f;
    for (int k = s; k < e; ++k) sum += float(msg[size_t(csrIdx[k]) * D + d]);
    outF[idx] += sum / float(e - s);
}
// Stage 3 Kiln: Per-token AdaLN modulate from [rows, 6*D]; p.cols = D, p.a = shiftIdx, p.b = scaleIdx
kernel void modulateRowK(device half* x [[buffer(0)]], device const half* adaln6 [[buffer(1)]],
                         constant P& p [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, r = idx / D, c = idx % D;
    const size_t base = size_t(r) * (6 * D);
    const float sh = float(adaln6[base + size_t(p.a) * D + c]);
    const float sc = float(adaln6[base + size_t(p.b) * D + c]);
    x[idx] = half(clamp(float(x[idx]) * (1.0f + sc) + sh, -65500.0f, 65500.0f));
}
// Stage 3 Kiln: Per-token gated residual add into fp32 stream; p.cols = D, p.a = gateIdx
kernel void addGatedRowFK(device float* y [[buffer(0)]], device const half* x [[buffer(1)]],
                          device const half* adaln6 [[buffer(2)]], constant P& p [[buffer(3)]],
                          uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    const uint D = p.cols, r = idx / D, c = idx % D;
    const float g = float(adaln6[size_t(r) * (6 * D) + size_t(p.a) * D + c]);
    y[idx] += float(x[idx]) * g;
}
// Channel concat: [rows, Ca] + [rows, Cb] -> [rows, Ca + Cb]; a = Ca, b = Cb
kernel void concatCh2dK(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* out [[buffer(2)]],
                        constant P& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const uint C = p.a + p.b, r = i / C, c = i % C;
    out[i] = c < p.a ? A[size_t(r) * p.a + c] : B[size_t(r) * p.b + (c - p.a)];
}
// Causal softmax for square sequence [heads, n, n]: row = h * n + q, mask col > q
kernel void softmaxCausal(device const float* s [[buffer(0)]], device half* pr [[buffer(1)]], constant P& p [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]],
                          uint simdW [[threads_per_simdgroup]]) {
    threadgroup float red[32];
    const uint n = p.cols, q = row % n;
    device const float* r = s + size_t(row) * n;
    device half* o = pr + size_t(row) * n;
    float m = -1e30f;
    for (uint c = tid; c <= q; c += 256) m = max(m, r[c] * p.f0);
    m = tgMax(m, red, lane, warp, simdW);
    float sum = 0;
    for (uint c = tid; c <= q; c += 256) sum += exp(r[c] * p.f0 - m);
    const float inv = 1.0f / tgSum(sum, red, tid, lane, warp, simdW);
    for (uint c = tid; c < n; c += 256) o[c] = c <= q ? half(exp(r[c] * p.f0 - m) * inv) : half(0.0f);
}
)MSL";

struct Params {
    uint32_t n{}, rows{}, cols{}, a{}, b{}, c{}, d{}, e{}, f{};
    float f0{}, f1{}, f2{};
};

class MetalDevice final : public Device {
  public:
    MetalDevice() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("no Metal device");
        queue = [dev newCommandQueue];
        NSError* err = nil;
        MTLCompileOptions* opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:opt error:&err];
        if (!lib) throw std::runtime_error(std::string("Metal kernels: ") + (err ? err.localizedDescription.UTF8String : "compile failed"));
        dummy = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        devName = dev.name.UTF8String;
    }
    ~MetalDevice() override { flush(true); }
    std::string name() const override { return devName; }
    std::string backend() const override { return "metal"; }

    DevBuffer* alloc(size_t bytes) override {
        @autoreleasepool {
            // Reclaim any completed buffers before allocating large chunks so unified RAM never snowballs.
            if (pendingBytes >= (size_t(128) << 20) || pendingRelease.size() >= 16) flush(true);
            auto* b = new DevBuffer;
            b->bytes = bytes;
            b->b = [dev newBufferWithLength:std::max<size_t>(16, bytes) options:MTLResourceStorageModeShared];
            if (!b->b) {
                flush(true);
                b->b = [dev newBufferWithLength:std::max<size_t>(16, bytes) options:MTLResourceStorageModeShared];
            }
            if (!b->b) throw std::runtime_error("Metal: out of memory (" + std::to_string(bytes) + " bytes)");
            return b;
        }
    }
    void release(DevBuffer* b) override {
        if (!b) return;
        @autoreleasepool {
            pendingBytes += b->bytes;
            pendingRelease.push_back(b->b);
            delete b;
            if (pendingBytes >= (size_t(256) << 20) || pendingRelease.size() >= 24) flush(true);
        }
    }
    void upload(DevBuffer* b, size_t off, const void* src, size_t bytes) override {
        @autoreleasepool {
            flush(true); // queued work may still read the old contents
            std::memcpy(static_cast<char*>(b->b.contents) + off, src, bytes);
        }
    }
    void download(void* dst, DevBuffer* b, size_t off, size_t bytes) override {
        @autoreleasepool {
            flush(true);
            std::memcpy(dst, static_cast<const char*>(b->b.contents) + off, bytes);
        }
    }
    void copy(DevBuffer* dst, size_t dOff, DevBuffer* src, size_t sOff, size_t bytes) override {
        if (bytes == 0) return;
        @autoreleasepool {
            endEncoder();
            id<MTLBlitCommandEncoder> bl = [cmd() blitCommandEncoder];
            [bl copyFromBuffer:src->b sourceOffset:sOff toBuffer:dst->b destinationOffset:dOff size:bytes];
            [bl endEncoding];
            counted();
        }
    }
    void zero(DevBuffer* b, size_t off, size_t bytes) override {
        if (bytes == 0) return;
        @autoreleasepool {
            endEncoder();
            id<MTLBlitCommandEncoder> bl = [cmd() blitCommandEncoder];
            [bl fillBuffer:b->b range:NSMakeRange(off, bytes) value:0];
            [bl endEncoding];
            counted();
        }
    }
    void sync() override {
        @autoreleasepool { flush(true); }
    }
    void trimScratch() override {
        @autoreleasepool {
            flush(true);
            qF = nil;
            kF = nil;
            oTmp = nil;
            scores = nil;
            probs = nil;
            gemms.clear();
        }
    }

    void linear(HV x, HV w, HV bias, HV y, int rows, int in, int out) override {
        @autoreleasepool {
            if ((in * 2) % 16 != 0 || (out * 2) % 16 != 0) { // MPS needs 16-byte aligned rows on both input and output
                Params p;
                p.n = uint32_t(size_t(rows) * out), p.cols = uint32_t(out), p.a = uint32_t(in), p.b = bias ? 1 : 0;
                run("linearSmall", p.n, {B(x), B(w), orDummy(bias), B(y)}, p);
                return;
            }
            matmul(B(x), rows, in, false, B(w), out, in, true, B(y), rows, out, MPSDataTypeFloat16, MPSDataTypeFloat16, 1, 0, 0, 0);
            if (bias) {
                Params p;
                p.n = uint32_t(size_t(rows) * out), p.cols = uint32_t(out);
                run("addBias", p.n, {B(y), B(bias)}, p);
            }
        }
    }
    void attention(HV q, HV k, HV v, HV o, int heads, int nq, int nk, int hd) override {
        @autoreleasepool {
            // Keep attention score scratch tight (~256 MB default instead of 1 GB) so unified RAM stays cool.
            static const size_t budget = std::getenv("FORGE_AI_ATTN_SCORES") ? std::stoull(std::getenv("FORGE_AI_ATTN_SCORES")) : (size_t(1) << 26);
            const int chunk = std::max(1, std::min(nq, int(budget / (size_t(nk) * heads))));
            const size_t nkE = size_t(heads) * nk * hd;
            ensure(kF, nkE * 4);
            ensure(qF, size_t(heads) * chunk * hd * 4), ensure(oTmp, size_t(heads) * chunk * hd * 2);
            ensure(scores, size_t(chunk) * nk * heads * 4), ensure(probs, size_t(chunk) * nk * heads * 2);
            {
                Params p;
                p.n = uint32_t(nkE), p.f0 = 1.0f;
                run("toF", p.n, {B(k), {kF, 0}}, p);
            }
            for (int q0 = 0; q0 < nq; q0 += chunk) {
                @autoreleasepool {
                    const int nqc = std::min(chunk, nq - q0);
                    Params sp;
                    sp.n = uint32_t(size_t(heads) * nqc * hd), sp.rows = uint32_t(nqc), sp.a = uint32_t(q0), sp.c = uint32_t(hd), sp.d = uint32_t(nq);
                    run("sliceQ", sp.n, {B(q), {qF, 0}}, sp);
                    matmul({qF, 0}, nqc, hd, false, {kF, 0}, nk, hd, true, {scores, 0}, nqc, nk, MPSDataTypeFloat32, MPSDataTypeFloat32, heads, size_t(nqc) * hd * 4,
                           size_t(nk) * hd * 4, size_t(nqc) * nk * 4);
                    Params p;
                    p.cols = uint32_t(nk), p.f0 = 1.0f / std::sqrt(float(hd));
                    runRows("softmax", uint32_t(nqc * heads), {{scores, 0}, {probs, 0}}, p);
                    matmul({probs, 0}, nqc, nk, false, B(v), nk, hd, false, {oTmp, 0}, nqc, hd, MPSDataTypeFloat16, MPSDataTypeFloat16, heads, size_t(nqc) * nk * 2,
                           size_t(nk) * hd * 2, size_t(nqc) * hd * 2);
                    run("placeO", sp.n, {{oTmp, 0}, B(o)}, sp);
                }
            }
        }
    }
    void layerNormF(FV x, HV y, FV g, FV b, int rows, int cols, float eps) override {
        Params p;
        p.cols = uint32_t(cols), p.f0 = eps, p.a = g ? 1 : 0, p.b = b ? 1 : 0;
        runRows("layerNormF", uint32_t(rows), {B(x), B(y), orDummy(g), orDummy(b)}, p);
    }
    void layerNormH(HV x, HV y, FV g, FV b, int rows, int cols, float eps) override {
        Params p;
        p.cols = uint32_t(cols), p.f0 = eps, p.a = g ? 1 : 0, p.b = b ? 1 : 0;
        runRows("layerNormH", uint32_t(rows), {B(x), B(y), orDummy(g), orDummy(b)}, p);
    }
    void rmsNorm(HV x, FV w, int rows, int cols, float eps) override {
        Params p;
        p.rows = uint32_t(rows), p.cols = uint32_t(cols), p.f0 = eps;
        run("rmsNorm", uint32_t(rows) * 32, {B(x), B(w)}, p);
    }
    void gelu(HV x, size_t n) override { simple("gelu", n, {B(x)}); }
    void addToF(FV y, HV x, size_t n) override { simple("addToF", n, {B(y), B(x)}); }
    void addScaledToF(FV y, HV x, FV s, size_t n, int cols) override {
        Params p;
        p.n = uint32_t(n), p.cols = uint32_t(cols);
        run("addScaledToF", p.n, {B(y), B(x), B(s)}, p);
    }
    void toF(HV x, FV y, size_t n, float sign) override {
        Params p;
        p.n = uint32_t(n), p.f0 = sign;
        run("toF", p.n, {B(x), B(y)}, p);
    }
    void toH(FV x, HV y, size_t n) override { simple("toH", n, {B(x), B(y)}); }
    void gatherHeads(HV a, HV b, HV c, HV dst, int parts, int tokens, int heads, int hd) override {
        Params p;
        p.n = uint32_t(size_t(parts) * tokens * heads * hd), p.a = uint32_t(parts), p.rows = uint32_t(tokens), p.b = uint32_t(heads), p.c = uint32_t(hd);
        run("gatherHeads", p.n, {B(a), orDummy(b), orDummy(c), B(dst)}, p);
    }
    void splitHeads(HV s, HV d, int tokens, int heads, int hd) override {
        Params p;
        p.n = uint32_t(size_t(tokens) * heads * hd), p.rows = uint32_t(tokens), p.b = uint32_t(heads), p.c = uint32_t(hd);
        run("splitHeads", p.n, {B(s), B(d)}, p);
    }
    void mergeHeads(HV s, HV d, int tokens, int heads, int hd) override {
        Params p;
        p.n = uint32_t(size_t(tokens) * heads * hd), p.rows = uint32_t(tokens), p.b = uint32_t(heads), p.c = uint32_t(hd);
        run("mergeHeads", p.n, {B(s), B(d)}, p);
    }
    void freqEmbed(FV xyz, HV out, int n) override { simple("freqEmbed", size_t(n), {B(xyz), B(out)}); }
    void timestep(float t, HV out, int dim) override {
        Params p;
        p.cols = uint32_t(dim), p.f0 = t;
        run("timestepEmb", uint32_t(dim / 2), {B(out)}, p);
    }
    void concatFront(FV skip, FV x, HV out, int n, int D) override {
        Params p;
        p.n = uint32_t(size_t(n) * 2 * D), p.cols = uint32_t(D);
        run("concatFront", p.n, {B(skip), B(x), B(out)}, p);
    }
    void cfgStep(FV x, FV vu, FV vc, size_t n, float g, float ds) override {
        Params p;
        p.n = uint32_t(n), p.f0 = g, p.f1 = ds;
        run("cfgStep", p.n, {B(x), B(vu), B(vc)}, p);
    }
    void rope(HV x, FV table, int heads, int tokens, int prefix, int hd) override {
        Params p;
        p.n = uint32_t(size_t(heads) * (tokens - prefix) * (hd / 2)), p.rows = uint32_t(tokens), p.a = uint32_t(prefix), p.b = uint32_t(heads), p.c = uint32_t(hd);
        run("rope", p.n, {B(x), B(table)}, p);
    }
    void silu(HV x, size_t n) override { simple("siluK", n, {B(x)}); }
    void geluTanh(HV x, size_t n) override { simple("geluTanhK", n, {B(x)}); }
    void modulate(HV x, FV scale, FV shift, int rows, int cols) override {
        Params p;
        p.n = uint32_t(size_t(rows) * cols), p.cols = uint32_t(cols);
        run("modulateK", p.n, {B(x), B(scale), B(shift)}, p);
    }
    void rmsNormHeads(HV x, FV gamma, int heads, int tokens, int hd) override {
        Params p;
        p.rows = uint32_t(heads * tokens), p.a = uint32_t(tokens), p.cols = uint32_t(hd);
        run("rmsHeadsK", p.rows * 32, {B(x), B(gamma)}, p);
    }
    void ropePairs(HV x, FV table, int heads, int tokens, int hd) override {
        Params p;
        p.n = uint32_t(size_t(heads) * tokens * (hd / 2)), p.rows = uint32_t(tokens), p.b = uint32_t(heads), p.c = uint32_t(hd);
        run("ropePairsK", p.n, {B(x), B(table)}, p);
    }
    void im2col3(HV x, HV cols, int D, int C) override {
        Params p;
        p.n = uint32_t(size_t(D) * D * D * C * 27), p.a = uint32_t(D), p.cols = uint32_t(C);
        run("im2col3K", p.n, {B(x), B(cols)}, p);
    }
    void pixelShuffle3(HV x, HV out, int D, int C) override {
        Params p;
        p.n = uint32_t(size_t(8) * D * D * D * C), p.a = uint32_t(D), p.cols = uint32_t(C);
        run("pixelShuffle3K", p.n, {B(x), B(out)}, p);
    }
    void sparseIm2col(HV x, IV nb, HV cols, int rows, int C) override {
        Params p;
        p.n = uint32_t(size_t(rows) * 27 * C), p.cols = uint32_t(C);
        run("sparseIm2colK", p.n, {B(x), B(nb), B(cols)}, p);
    }
    void channelToSpace(HV x, IV parent, IV sub, HV out, int M, int Cg, int stride, int rep) override {
        Params p;
        p.n = uint32_t(size_t(M) * Cg * rep), p.a = uint32_t(Cg), p.b = uint32_t(stride), p.c = uint32_t(rep);
        run("channelToSpaceK", p.n, {B(x), B(parent), B(sub), B(out)}, p);
    }
    void addH(HV y, HV x, size_t n) override { simple("addHK", n, {B(y), B(x)}); }
    void copyRowsH(HV x, HV out, int rows, int cols, int ss, int ds) override {
        Params p;
        p.n = uint32_t(size_t(rows) * cols), p.cols = uint32_t(cols), p.a = uint32_t(ss), p.b = uint32_t(ds);
        run("copyRows", p.n, {B(x), B(out)}, p);
    }
    void groupNorm2d(HV x, HV y, FV gamma, FV beta, int hw, int C, int groups, float eps, bool applySilu) override {
        Params p;
        p.rows = uint32_t(hw), p.cols = uint32_t(C), p.a = uint32_t(groups), p.b = applySilu ? 1u : 0u, p.f0 = eps;
        runRows("groupNorm2dK", uint32_t(groups), {B(x), B(y), B(gamma), B(beta)}, p);
    }
    void im2col2dStrip(HV x, HV cols, int H, int W, int C, int stride, int padL, int padT, int outY0, int outRows, int outW) override {
        Params p;
        p.n = uint32_t(size_t(outRows) * outW * 9 * C);
        p.rows = uint32_t(H), p.cols = uint32_t(W), p.a = uint32_t(C), p.b = uint32_t(stride);
        p.c = uint32_t(padL), p.d = uint32_t(padT), p.e = uint32_t(outY0), p.f = uint32_t(outW);
        run("im2col2dStripK", p.n, {B(x), B(cols)}, p);
    }
    void upsample2d(HV x, HV y, int H, int W, int C) override {
        Params p;
        p.n = uint32_t(size_t(H) * 2 * W * 2 * C), p.rows = uint32_t(H), p.cols = uint32_t(W), p.a = uint32_t(C);
        run("upsample2dK", p.n, {B(x), B(y)}, p);
    }
    void geglu(HV x, HV y, int rows, int D) override {
        Params p;
        p.n = uint32_t(size_t(rows) * D), p.cols = uint32_t(D);
        run("gegluK", p.n, {B(x), B(y)}, p);
    }
    void swiglu(HV x, HV y, int rows, int D) override {
        Params p;
        p.n = uint32_t(size_t(rows) * D), p.cols = uint32_t(D);
        run("swigluK", p.n, {B(x), B(y)}, p);
    }
    void edgeConvGather(HV h, FV xyz, IV knn, HV out, int N, int startV, int countV, int K, int D) override {
        Params p;
        p.n = uint32_t(size_t(countV) * K * (2 * D + 4));
        p.rows = uint32_t(startV), p.cols = uint32_t(D), p.a = uint32_t(K), p.b = uint32_t(N);
        run("edgeConvGatherK", p.n, {B(h), B(xyz), B(knn), B(out)}, p);
    }
    void maxPoolK(HV x, HV out, int N, int K, int D) override {
        Params p;
        p.n = uint32_t(size_t(N) * D), p.cols = uint32_t(D), p.a = uint32_t(K);
        run("maxPoolKK", p.n, {B(x), B(out)}, p);
    }
    void graphEdgeGather(HV h, FV xyz, IV src, IV dst, HV out, int E, int D, bool diffH) override {
        Params p;
        p.n = uint32_t(size_t(E) * (2 * D + 4)), p.cols = uint32_t(D), p.a = diffH ? 1u : 0u;
        run("graphEdgeGatherK", p.n, {B(h), B(xyz), B(src), B(dst), B(out)}, p);
    }
    void graphEdgeMeanPool(HV msg, IV csrOff, IV csrIdx, FV outF, int N, int D) override {
        Params p;
        p.n = uint32_t(size_t(N) * D), p.cols = uint32_t(D);
        run("graphEdgeMeanPoolK", p.n, {B(msg), B(csrOff), B(csrIdx), B(outF)}, p);
    }
    void modulateRow(HV x, HV adaln6, int rows, int D, int shiftIdx, int scaleIdx) override {
        Params p;
        p.n = uint32_t(size_t(rows) * D), p.cols = uint32_t(D), p.a = uint32_t(shiftIdx), p.b = uint32_t(scaleIdx);
        run("modulateRowK", p.n, {B(x), B(adaln6)}, p);
    }
    void addGatedRowF(FV y, HV x, HV adaln6, int rows, int D, int gateIdx) override {
        Params p;
        p.n = uint32_t(size_t(rows) * D), p.cols = uint32_t(D), p.a = uint32_t(gateIdx);
        run("addGatedRowFK", p.n, {B(y), B(x), B(adaln6)}, p);
    }
    void concatCh2d(HV a, HV b, HV out, int rows, int Ca, int Cb) override {
        Params p;
        p.n = uint32_t(size_t(rows) * (Ca + Cb)), p.a = uint32_t(Ca), p.b = uint32_t(Cb);
        run("concatCh2dK", p.n, {B(a), B(b), B(out)}, p);
    }
    void addBroadcastH(HV y, HV b, int rows, int cols) override {
        Params p;
        p.n = uint32_t(size_t(rows) * cols), p.cols = uint32_t(cols);
        run("addBias", p.n, {B(y), B(b)}, p);
    }
    void causalAttention(HV q, HV k, HV v, HV o, int heads, int n, int hd) override {
        @autoreleasepool {
            const size_t nE = size_t(heads) * n * hd;
            ensure(kF, nE * 4), ensure(qF, nE * 4), ensure(oTmp, nE * 2);
            ensure(scores, size_t(heads) * n * n * 4), ensure(probs, size_t(heads) * n * n * 2);
            {
                Params p;
                p.n = uint32_t(nE), p.f0 = 1.0f;
                run("toF", p.n, {B(q), {qF, 0}}, p);
                run("toF", p.n, {B(k), {kF, 0}}, p);
            }
            matmul({qF, 0}, n, hd, false, {kF, 0}, n, hd, true, {scores, 0}, n, n, MPSDataTypeFloat32, MPSDataTypeFloat32, heads,
                   size_t(n) * hd * 4, size_t(n) * hd * 4, size_t(n) * n * 4);
            {
                Params p;
                p.cols = uint32_t(n), p.f0 = 1.0f / std::sqrt(float(hd));
                runRows("softmaxCausal", uint32_t(heads * n), {{scores, 0}, {probs, 0}}, p);
            }
            matmul({probs, 0}, n, n, false, B(v), n, hd, false, B(o), n, hd, MPSDataTypeFloat16, MPSDataTypeFloat16, heads,
                   size_t(n) * n * 2, size_t(n) * hd * 2, size_t(n) * hd * 2);
        }
    }

  private:
    using Bind = std::pair<id<MTLBuffer>, size_t>;
    template <class T>
    static Bind B(View<T> v) {
        return {v.buf ? v.buf->b : nil, v.off};
    }
    template <class T>
    Bind orDummy(View<T> v) const {
        return v.buf ? Bind{v.buf->b, v.off} : Bind{dummy, 0};
    }
    void ensure(__strong id<MTLBuffer>& b, size_t bytes) {
        if (b && b.length >= bytes) return;
        if (b) {
            pendingBytes += b.length;
            pendingRelease.push_back(b);
        }
        b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) {
            flush(true);
            b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        if (!b) throw std::runtime_error("Metal: out of memory for attention scratch");
    }
    id<MTLCommandBuffer> cmd() {
        if (!cb) cb = [queue commandBuffer];
        return cb;
    }
    id<MTLComputeCommandEncoder> enc() {
        if (!ce) ce = [cmd() computeCommandEncoder];
        return ce;
    }
    void endEncoder() {
        if (ce) [ce endEncoding], ce = nil;
    }
    void flush(bool wait) {
        @autoreleasepool {
            endEncoder();
            if (cb) {
                [cb commit];
                if (wait) {
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusError)
                        throw std::runtime_error(std::string("Metal: ") + (cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed"));
                    pendingRelease.clear();
                    pendingBytes = 0;
                } else {
                    last = cb;
                }
                cb = nil;
                ops = 0;
            } else if (wait && last) {
                [last waitUntilCompleted];
                pendingRelease.clear();
                pendingBytes = 0;
            }
            if (wait) last = nil;
        }
    }
    void counted() {
        if (++ops >= 256) {
            // Wait synchronously whenever dead buffers are waiting to be freed so unified RAM stays bounded.
            flush(pendingBytes >= (size_t(64) << 20) || pendingRelease.size() >= 8);
        }
    }
    id<MTLComputePipelineState> pipeline(const char* fn) {
        auto it = pipes.find(fn);
        if (it != pipes.end()) return it->second;
        NSError* err = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) throw std::runtime_error(std::string("Metal kernel missing: ") + fn);
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!ps) throw std::runtime_error(std::string("Metal pipeline ") + fn + ": " + (err ? err.localizedDescription.UTF8String : "failed"));
        pipes[fn] = ps;
        return ps;
    }
    void bindAll(id<MTLComputeCommandEncoder> e, std::initializer_list<Bind> bufs, const Params& p) {
        NSUInteger i = 0;
        for (const Bind& b : bufs) [e setBuffer:b.first offset:b.second atIndex:i++];
        [e setBytes:&p length:sizeof(p) atIndex:i];
    }
    void run(const char* fn, uint32_t threads, std::initializer_list<Bind> bufs, const Params& p) {
        if (threads == 0) return;
        @autoreleasepool {
            id<MTLComputeCommandEncoder> e = enc();
            id<MTLComputePipelineState> ps = pipeline(fn);
            [e setComputePipelineState:ps];
            bindAll(e, bufs, p);
            const NSUInteger tg = std::min<NSUInteger>(256, ps.maxTotalThreadsPerThreadgroup);
            [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            counted();
        }
    }
    void simple(const char* fn, size_t n, std::initializer_list<Bind> bufs) {
        Params p;
        p.n = uint32_t(n);
        run(fn, p.n, bufs, p);
    }
    void runRows(const char* fn, uint32_t rows, std::initializer_list<Bind> bufs, const Params& p) {
        if (rows == 0) return;
        @autoreleasepool {
            id<MTLComputeCommandEncoder> e = enc();
            [e setComputePipelineState:pipeline(fn)];
            bindAll(e, bufs, p);
            [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            counted();
        }
    }
    // result (batch of m x n) = left (m x k, or its transpose) * right (k x n, or n x k transposed); row-major
    void matmul(Bind a, int aRows, int aCols, bool ta, Bind b, int bRows, int bCols, bool tb, Bind c, int m, int n, MPSDataType inT, MPSDataType outT, int batch,
                size_t aStride, size_t bStride, size_t cStride) {
        @autoreleasepool {
            endEncoder();
            const size_t es = inT == MPSDataTypeFloat16 ? 2 : 4, os = outT == MPSDataTypeFloat16 ? 2 : 4;
            const int k = ta ? aRows : aCols;
            MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(aRows) columns:NSUInteger(aCols) matrices:NSUInteger(batch)
                                                                           rowBytes:NSUInteger(aCols) * es matrixBytes:batch > 1 ? aStride : NSUInteger(aRows) * aCols * es
                                                                           dataType:inT];
            MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(bRows) columns:NSUInteger(bCols) matrices:NSUInteger(batch)
                                                                           rowBytes:NSUInteger(bCols) * es matrixBytes:batch > 1 ? bStride : NSUInteger(bRows) * bCols * es
                                                                           dataType:inT];
            MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(m) columns:NSUInteger(n) matrices:NSUInteger(batch)
                                                                           rowBytes:NSUInteger(n) * os matrixBytes:batch > 1 ? cStride : NSUInteger(m) * n * os
                                                                           dataType:outT];
            MPSMatrix* A = [[MPSMatrix alloc] initWithBuffer:a.first offset:a.second descriptor:da];
            MPSMatrix* Bm = [[MPSMatrix alloc] initWithBuffer:b.first offset:b.second descriptor:db];
            MPSMatrix* C = [[MPSMatrix alloc] initWithBuffer:c.first offset:c.second descriptor:dc];
            const auto key = std::make_tuple(m, n, k, ta, tb);
            MPSMatrixMultiplication* mm;
            auto it = gemms.find(key);
            if (it != gemms.end()) mm = it->second;
            else {
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:ta transposeRight:tb resultRows:NSUInteger(m) resultColumns:NSUInteger(n)
                                                     interiorColumns:NSUInteger(k) alpha:1.0 beta:0.0];
                gemms[key] = mm;
            }
            mm.batchStart = 0, mm.batchSize = NSUInteger(batch);
            [mm encodeToCommandBuffer:cmd() leftMatrix:A rightMatrix:Bm resultMatrix:C];
            counted();
        }
    }

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLBuffer> dummy, qF, kF, oTmp, scores, probs;
    id<MTLCommandBuffer> cb, last;
    id<MTLComputeCommandEncoder> ce;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    std::map<std::tuple<int, int, int, bool, bool>, MPSMatrixMultiplication*> gemms;
    std::vector<id<MTLBuffer>> pendingRelease;
    size_t pendingBytes{};
    std::string devName;
    int ops{};
};

} // namespace

std::unique_ptr<Device> makeDevice() {
    @autoreleasepool {
        try {
            return std::make_unique<MetalDevice>();
        } catch (const std::exception&) {
            return nullptr;
        }
    }
}

} // namespace forge::ai
