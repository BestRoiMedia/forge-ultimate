#pragma once
// Forge inference engine: the GPU layer. Models (Models.cpp) are written once against this interface; each back end
// (CudaDevice.cu: CUDA + cuBLAS, MetalDevice.mm: Metal + Metal Performance Shaders) implements it. All work goes to
// one in-order queue; download() and sync() wait for it.
//
// Data types: activations and weights are fp16 ("H"), residual streams and norm parameters fp32 ("F"). Matrix
// products accumulate in fp32.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace forge::ai {

struct DevBuffer; // back-end memory object

// A typed position inside a device buffer (element offsets, so views can be sliced like pointers).
template <class T>
struct View {
    DevBuffer* buf{};
    size_t off{}; // bytes
    View operator+(size_t elements) const { return {buf, off + elements * sizeof(T)}; }
    explicit operator bool() const { return buf != nullptr; }
};
using half_t = uint16_t; // IEEE binary16 bits
using HV = View<half_t>;
using FV = View<float>;
using IV = View<int32_t>;

class Device {
  public:
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    virtual std::string backend() const = 0;

    virtual DevBuffer* alloc(size_t bytes) = 0;
    virtual void release(DevBuffer* b) = 0;
    virtual void upload(DevBuffer* b, size_t off, const void* src, size_t bytes) = 0;
    virtual void download(void* dst, DevBuffer* b, size_t off, size_t bytes) = 0; // waits for queued work
    virtual void copy(DevBuffer* dst, size_t dstOff, DevBuffer* src, size_t srcOff, size_t bytes) = 0;
    virtual void zero(DevBuffer* b, size_t off, size_t bytes) = 0;
    virtual void sync() = 0;
    virtual void trimScratch() {}

    // y[rows, out] = x[rows, in] W^T (+ b); W is [out, in] row-major
    virtual void linear(HV x, HV w, HV bias, HV y, int rows, int in, int out) = 0;
    // Scaled dot-product attention, heads laid out [head][token][d] for q, k, v and o.
    virtual void attention(HV q, HV k, HV v, HV o, int heads, int nq, int nk, int hd) = 0;

    // LayerNorm per row (fp32 statistics); g/b may be empty (no affine)
    virtual void layerNormF(FV x, HV y, FV g, FV b, int rows, int cols, float eps) = 0;
    virtual void layerNormH(HV x, HV y, FV g, FV b, int rows, int cols, float eps) = 0;
    virtual void rmsNorm(HV x, FV w, int rows, int cols, float eps) = 0; // in place
    virtual void gelu(HV x, size_t n) = 0;                                   // exact (erf)
    virtual void addToF(FV y, HV x, size_t n) = 0;                           // y += x
    virtual void addScaledToF(FV y, HV x, FV scale, size_t n, int cols) = 0; // y += x * scale[col]
    virtual void toF(HV x, FV y, size_t n, float sign) = 0;                  // y = sign * x
    virtual void toH(FV x, HV y, size_t n) = 0;
    // TripoSG's head split of `parts` concatenated projections (see Models.cpp); a, b, c are the parts in order
    virtual void gatherHeads(HV a, HV b, HV c, HV dst, int parts, int tokens, int heads, int hd) = 0;
    virtual void splitHeads(HV src, HV dst, int tokens, int heads, int hd) = 0;
    virtual void mergeHeads(HV src, HV dst, int tokens, int heads, int hd) = 0;
    virtual void freqEmbed(FV xyz, HV out, int n) = 0;                         // TripoSG point embedding, 51 wide
    virtual void timestep(float t, HV out, int dim) = 0;                       // sinusoid [sin, cos]
    virtual void concatFront(FV skip, FV x, HV out, int n, int D) = 0;         // [skip | x] per row
    virtual void cfgStep(FV x, FV vu, FV vc, size_t n, float g, float ds) = 0; // x += ds * (vu + g (vc - vu))
    // Rotary position embedding (rotate-half form) on x [heads][tokens][hd], in place, for tokens >= prefix; table is
    // [tokens - prefix][hd] cos values followed by the same count of sin values (fp32)
    virtual void rope(HV x, FV table, int heads, int tokens, int prefix, int hd) = 0;
    // TRELLIS.2 pieces
    virtual void silu(HV x, size_t n) = 0;
    virtual void geluTanh(HV x, size_t n) = 0;
    virtual void modulate(HV x, FV scale, FV shift, int rows, int cols) = 0; // x = x (1 + scale[c]) + shift[c]
    // q/k norm with a gain per head: x [heads][tokens][hd], gamma [heads][hd]; x / rms(x) * gamma (F.normalize * sqrt(hd))
    virtual void rmsNormHeads(HV x, FV gamma, int heads, int tokens, int hd) = 0;
    // rotary embedding on consecutive pairs (x[2i], x[2i+1]) of x [heads][tokens][hd]; table [tokens][hd/2] cos then sin
    virtual void ropePairs(HV x, FV table, int heads, int tokens, int hd) = 0;
    // 3 x 3 x 3 neighbourhoods (zero padded) of a dense D^3 grid, voxel-major [D^3][C] -> [D^3][C * 27], column c*27 + k
    virtual void im2col3(HV x, HV cols, int D, int C) = 0;
    // [D^3][C * 8] -> [(2D)^3][C]: channel c * 8 + (sx * 4 + sy * 2 + sz) goes to voxel (2x + sx, 2y + sy, 2z + sz)
    virtual void pixelShuffle3(HV x, HV out, int D, int C) = 0;
    // Sparse 3D (TRELLIS.2's shape decoder): voxels in a list, neighbours by table.
    // cols[r][v * C + c] = x[nb[r * 27 + v]][c] (0 where nb < 0); v = kx * 9 + ky * 3 + kz <-> offset (kx-1, ky-1, kz-1)
    virtual void sparseIm2col(HV x, IV nb, HV cols, int rows, int C) = 0;
    // children of a subdivision: out[j][c * rep + t] = x[parent[j] * stride + sub[j] * Cg + c]
    virtual void channelToSpace(HV x, IV parent, IV sub, HV out, int M, int Cg, int stride, int rep) = 0;
    virtual void addH(HV y, HV x, size_t n) = 0; // y += x
    // out[row, c] = x[row, c] for rows [0, rows); rows of x are `srcStride` apart, of out `dstStride` (both in elements)
    virtual void copyRowsH(HV x, HV out, int rows, int cols, int srcStride, int dstStride) = 0;
    // 2D image / UNet / AutoencoderKL / CLIP ops (pixel-major [H*W, C])
    virtual void groupNorm2d(HV x, HV y, FV gamma, FV beta, int hw, int C, int groups, float eps, bool applySilu) = 0;
    virtual void im2col2dStrip(HV x, HV cols, int H, int W, int C, int stride, int padL, int padT, int outY0, int outRows, int outW) = 0;
    virtual void upsample2d(HV x, HV y, int H, int W, int C) = 0;
    virtual void geglu(HV x, HV y, int rows, int D) = 0;
    virtual void concatCh2d(HV a, HV b, HV out, int rows, int Ca, int Cb) = 0;
    virtual void addBroadcastH(HV y, HV b, int rows, int cols) = 0; // y[r, c] += b[c]
    virtual void causalAttention(HV q, HV k, HV v, HV o, int heads, int n, int hd) = 0;
    // Forge Inspector Tier 2 & Stage 3 ops
    // SwiGLU: x[rows, 2*D] -> y[rows, D], y[r, d] = silu(x[r, d]) * x[r, D + d]
    virtual void swiglu(HV x, HV y, int rows, int D) = 0;
    // LocalEdgeConv gather: packs [countV * K, 2*D + 4] rows = [h_i, h_j - h_i, xyz_j - xyz_i, ||xyz_j - xyz_i||]
    virtual void edgeConvGather(HV h, FV xyz, IV knn, HV out, int N, int startV, int countV, int K, int D) = 0;
    // Max-pool over K neighbors: x[N * K, D] -> out[N, D]
    virtual void maxPoolK(HV x, HV out, int N, int K, int D) = 0;
    // Stage 3 Kiln ops:
    // Graph edge gather: src[E], dst[E] -> out[E, 2*D + 4] = [h[src], diffH ? (h[dst]-h[src]) : h[dst], xyz[dst]-xyz[src], ||dp||]
    virtual void graphEdgeGather(HV h, FV xyz, IV src, IV dst, HV out, int E, int D, bool diffH) = 0;
    // Deterministic CSR mean-pool residual: outF[v, d] += mean_{e in csrOff[v]..csrOff[v+1]} msg[csrIdx[e], d]
    virtual void graphEdgeMeanPool(HV msg, IV csrOff, IV csrIdx, FV outF, int N, int D) = 0;
    // Per-token AdaLN modulation from [rows, 6*D] chunks: x[r, c] = x[r, c] * (1 + adaln[r, scaleIdx*D + c]) + adaln[r, shiftIdx*D + c]
    virtual void modulateRow(HV x, HV adaln6, int rows, int D, int shiftIdx, int scaleIdx) = 0;
    // Per-token gated residual add into fp32 stream: y[r, c] += x[r, c] * adaln[r, gateIdx*D + c]
    virtual void addGatedRowF(FV y, HV x, HV adaln6, int rows, int D, int gateIdx) = 0;
};

// The best device this build and machine have, or nullptr.
std::unique_ptr<Device> makeDevice();
// The engine's shared device (throws if there is none); arrays not bound to a device use it.
Device& sharedDeviceRef();

// Owning typed device array.
template <class T>
class DArr {
  public:
    DArr() = default;
    DArr(Device& d, size_t n) : dev(&d) { resize(n); }
    ~DArr() { reset(); }
    DArr(const DArr&) = delete;
    DArr& operator=(const DArr&) = delete;
    DArr(DArr&& o) noexcept : dev(o.dev), buf(o.buf), count(o.count) { o.buf = nullptr, o.count = 0; }
    DArr& operator=(DArr&& o) noexcept {
        std::swap(dev, o.dev), std::swap(buf, o.buf), std::swap(count, o.count);
        return *this;
    }
    void bind(Device& d) { dev = &d; }
    void resize(size_t n) {
        if (n <= count) return;
        if (!dev) dev = &sharedDeviceRef();
        reset();
        buf = dev->alloc(std::max<size_t>(1, n) * sizeof(T));
        count = n;
    }
    void reset() {
        if (buf && dev) dev->release(buf);
        buf = nullptr, count = 0;
    }
    View<T> v() const { return {buf, 0}; }
    View<T> operator+(size_t e) const { return v() + e; }
    operator View<T>() const { return v(); }
    size_t size() const { return count; }
    bool empty() const { return count == 0; }
    void upload(const std::vector<T>& h) {
        resize(h.size());
        if (!h.empty()) dev->upload(buf, 0, h.data(), h.size() * sizeof(T));
    }
    std::vector<T> download(size_t n) const {
        std::vector<T> h(n);
        if (n) dev->download(h.data(), buf, 0, n * sizeof(T));
        return h;
    }

  private:
    Device* dev{};
    DevBuffer* buf{};
    size_t count{};
};

// fp32 <-> fp16 on the host
half_t floatToHalf(float f);
float halfToFloat(half_t h);

} // namespace forge::ai
