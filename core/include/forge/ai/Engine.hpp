#pragma once
// Forge's own inference engine for the shape models (no Python at run time). The models are written once
// (src/ai/Models.cpp) over a small GPU layer with a CUDA back end (NVIDIA) and a Metal back end (Apple). Weights are
// read straight from the published .safetensors files; Forge keeps an fp16 copy next to them (NAME.forge-f16) after
// the first load, which halves later load times.
//
// TripoSG (MIT, VAST-AI-Research): see Games/_research/triposg_teardown/TEARDOWN.md for the architecture.
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace forge::ai {

// True when this build has a GPU inference back end and a usable device is present.
bool available();
std::string deviceName();
std::string backendName(); // "cuda", "metal" or "none"
// Flush pending GPU queues and release cached scratch/GEMM pools back to the OS.
void releaseIdleMemory();

// TripoSG's VAE decoder: 2048 x 64 shape latents -> signed value (positive outside) at any query points in
// TripoSG's [-1, 1] box. Matches the reference pipeline's decode output (logits, already negated).
class TripoSGDecoder {
  public:
    explicit TripoSGDecoder(const std::string& vaeSafetensorsPath);
    ~TripoSGDecoder();
    TripoSGDecoder(const TripoSGDecoder&) = delete;
    TripoSGDecoder& operator=(const TripoSGDecoder&) = delete;

    // Run the 16 self-attention layers on the latents (once per shape); later queries reuse the result.
    // setLatents replaces every held shape with this one; addLatents keeps the others and returns the new index.
    void setLatents(const std::vector<float>& latents2048x64);
    int addLatents(const std::vector<float>& latents2048x64);
    // Values at points (x y z per point) for shape `shape` (default: the last one set). Chunks internally.
    std::vector<float> query(const std::vector<float>& pointsXYZ, int shape = -1);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// TripoSG's VAE encoder: a surface (points with normals, x y z nx ny nz) -> 2048 x 64 latents (the posterior mean).
// The 2048 query points are a farthest-point sample of the surface (sampleQueries).
class TripoSGEncoder {
  public:
    explicit TripoSGEncoder(const std::string& vaeSafetensorsPath);
    ~TripoSGEncoder();
    TripoSGEncoder(const TripoSGEncoder&) = delete;
    TripoSGEncoder& operator=(const TripoSGEncoder&) = delete;
    std::vector<float> encode(const std::vector<float>& pointsNormals, const std::vector<float>& queries);
    // 4 x count random points, then greedy farthest-point sampling down to `count` (as TripoSG's encoder).
    static std::vector<float> sampleQueries(const std::vector<float>& pointsNormals, int count, uint64_t seed);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// DINOv2 ViT-L/14 (Apache-2.0) as TripoSG conditions on it: RGB image -> 257 x 1024 tokens (CLS + 16 x 16 patches).
// Preprocessing matches the reference processor: bicubic resize of the shortest edge to 256, centre crop 224,
// ImageNet normalisation.
class DinoV2Encoder {
  public:
    explicit DinoV2Encoder(const std::string& modelSafetensorsPath);
    ~DinoV2Encoder();
    DinoV2Encoder(const DinoV2Encoder&) = delete;
    DinoV2Encoder& operator=(const DinoV2Encoder&) = delete;
    // rgb: width * height * 3 bytes, row-major from the top. Returns tokens * 1024 floats; tokenCount set.
    std::vector<float> encode(const std::vector<uint8_t>& rgb, int width, int height, int& tokenCount);
    // Already-normalised 3 x 224 x 224 pixels (channel-major), for checks against other preprocessors.
    std::vector<float> encodePixels(const std::vector<float>& chw, int& tokenCount);
    // The preprocessing alone: RGB -> normalised 3 x 224 x 224 (CPU).
    static std::vector<float> preprocess(const std::vector<uint8_t>& rgb, int width, int height);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// DINOv3 ViT-L/16 (Meta, DINOv3 License: commercial use and redistribution allowed; ship its licence) as TRELLIS.2
// conditions on it: RGB -> resized (Lanczos) to size x size, ImageNet-normalised -> 1 CLS + 4 register + (size/16)^2
// patch tokens of 1024, through a final LayerNorm without weights.
class DinoV3Encoder {
  public:
    explicit DinoV3Encoder(const std::string& modelSafetensorsPath);
    ~DinoV3Encoder();
    DinoV3Encoder(const DinoV3Encoder&) = delete;
    DinoV3Encoder& operator=(const DinoV3Encoder&) = delete;
    std::vector<float> encode(const std::vector<uint8_t>& rgb, int width, int height, int size, int& tokenCount);
    // Already-normalised 3 x size x size pixels (channel-major).
    std::vector<float> encodePixels(const std::vector<float>& chw, int size, int& tokenCount);
    static std::vector<float> preprocess(const std::vector<uint8_t>& rgb, int width, int height, int size);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Single view conditioning input for multi-view LoRA + continuous camera-pose adapter (1..6+ arbitrary views).
// `camDir` and `upDir` are unit vectors in TRELLIS.2 canonical Z-up space (+Z up, -Y front, +X right).
struct TrellisCamView {
    std::vector<float> cond; // tokens * 1024 LayerNorm'd DINOv3 features
    int tokens{0};           // 1029 (512px) or 4101 (1024px)
    std::array<float, 3> camDir{0.0f, -1.0f, 0.0f};
    std::array<float, 3> upDir{0.0f, 0.0f, 1.0f};
};

// TRELLIS.2's flow transformer (1.3 B, adaLN, 3D RoPE on voxel coordinates, cross-attention to DINOv3), over any set
// of voxels: the dense 16^3 structure grid (stage 1) or the active 64^3 voxels of a shape (stage 2). Tokens are
// token-major [N][C]; coords are N x (x, y, z).
class TrellisFlow {
  public:
    explicit TrellisFlow(const std::string& safetensorsPath, const std::string& loraPath = "");
    ~TrellisFlow();
    TrellisFlow(const TrellisFlow&) = delete;
    TrellisFlow& operator=(const TrellisFlow&) = delete;
    struct Settings {
        int steps{12};
        float guidance{7.5f}, rescale{0.5f}, intervalLo{0.6f}, intervalHi{1.0f}, rescaleT{3.0f};
    };
    bool hasCamEmbed() const;
    // Fuse 1..N posed views via the loaded CamPoseEmbedder (exact Fourier 6D -> MLP -> additive per-view token shift).
    std::vector<float> encodeMultiViewCond(const std::vector<TrellisCamView>& views, int& totalTokensOut) const;
    std::vector<float> velocity(const std::vector<float>& tokens, const std::vector<int>& coords, const std::vector<float>& cond, int condTokens, float t);
    // Euler flow sampling from `noise` (pipeline.json's FlowEulerGuidanceIntervalSampler)
    std::vector<float> sample(const std::vector<float>& noise, const std::vector<int>& coords, const std::vector<float>& cond, int condTokens,
                              const Settings& settings);
    // Multi-view Euler flow sampling across M image conditions with optional per-token spatial visibility weights.
    // `earlyWeights` (size M) anchors canonical orientation at high noise (t -> 1); `lateWeights` (size M) blends
    // views at mid/low noise; optional `tokenWeights` (size L * M, row-major per token) lets each 3D voxel weight
    // the views that directly see it most strongly (zero face dilution from rear views, zero rear blur from front!).
    std::vector<float> sampleMulti(const std::vector<float>& noise, const std::vector<int>& coords,
                                   const std::vector<std::vector<float>>& conds, const std::vector<int>& condTokens,
                                   const std::vector<float>& earlyWeights, const std::vector<float>& lateWeights,
                                   const std::vector<float>& tokenWeights, const Settings& settings);
    int inChannels() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// TRELLIS.2 (Microsoft, MIT) stage 1, the sparse structure: DINOv3 features of the picture (at 512) -> which voxels
// of a 64^3 grid hold surface. A 1.3 B transformer denoises a 16^3 x 8 latent (12 Euler steps, guidance 7.5 inside
// t in [0.6, 1] with rescale 0.7, time warp 5), and a 3D convolution decoder turns it into 64^3 occupancy logits.
class TrellisStructure {
  public:
    TrellisStructure(const std::string& flowSafetensors, const std::string& decoderSafetensors, const std::string& loraPath = "");
    ~TrellisStructure();
    TrellisStructure(const TrellisStructure&) = delete;
    TrellisStructure& operator=(const TrellisStructure&) = delete;
    struct Settings {
        int steps{12};
        float guidance{7.5f}, rescale{0.7f}, intervalLo{0.6f}, intervalHi{1.0f}, rescaleT{5.0f};
    };
    bool hasCamEmbed() const;
    std::vector<float> encodeMultiViewCond(const std::vector<TrellisCamView>& views, int& totalTokensOut) const;
    // noise: 8 x 16^3 (channel-first, as torch.randn(1, 8, 16, 16, 16)). Returns the decoder's 64^3 logits (x-major;
    // > 0 holds surface); the denoised latent goes to `latentOut` when given.
    std::vector<float> sample(const std::vector<float>& noise, const std::vector<float>& cond, int condTokens, const Settings& settings,
                              std::vector<float>* latentOut = nullptr);
    // Multi-view sparse structure sampling across M turnaround views (front anchors orientation early, all views refine).
    std::vector<float> sampleMulti(const std::vector<float>& noise, const std::vector<std::vector<float>>& conds,
                                   const std::vector<int>& condTokens, const std::vector<float>& earlyWeights,
                                   const std::vector<float>& lateWeights, const Settings& settings,
                                   std::vector<float>* latentOut = nullptr);
    // Checks: one prediction at t (the model's own scale, 0..1000), and the decoder alone.
    std::vector<float> velocity(const std::vector<float>& x, const std::vector<float>& cond, int condTokens, float t);
    std::vector<float> decode(const std::vector<float>& latent);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// TRELLIS.2 stage 3, the shape decoder (474 M, fp16): a sparse ConvNeXt U-Net that grows the shape latent's 64^3 voxels
// to 1024^3 in four doublings, each predicting which of a voxel's 8 children hold surface. Output per fine voxel: a
// dual vertex (in voxel units, margin 0.5), three edge-crossing flags and a split weight (TRELLIS's flexible dual grid).
class TrellisShapeDecoder {
  public:
    explicit TrellisShapeDecoder(const std::string& safetensorsPath);
    ~TrellisShapeDecoder();
    TrellisShapeDecoder(const TrellisShapeDecoder&) = delete;
    TrellisShapeDecoder& operator=(const TrellisShapeDecoder&) = delete;
    struct Output {
        int resolution{0};
        std::vector<int> coords;   // N x 3 at `resolution`
        std::vector<float> raw;    // N x 7 network outputs
        std::vector<float> vertex; // N x 3 dual vertex in voxel units ((1 + 2 m) sigmoid - m)
        std::vector<uint8_t> flags; // bit a: the surface crosses this voxel's max-corner line along axis a
        std::vector<float> split;  // softplus split weight
        std::vector<int> levelVoxels; // voxel count after each doubling
    };
    // slat: N x 32, already de-normalised (x std + mean); coords: N x 3 at 64^3
    Output decode(const std::vector<int>& coords, const std::vector<float>& slat);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// TripoSG's 1.44 B rectified-flow transformer: image features (DINOv2, tokens x 1024) -> shape latents 2048 x 64.
class TripoSGFlow {
  public:
    explicit TripoSGFlow(const std::string& transformerSafetensorsPath);
    ~TripoSGFlow();
    TripoSGFlow(const TripoSGFlow&) = delete;
    TripoSGFlow& operator=(const TripoSGFlow&) = delete;

    // Euler sampling over `steps` (sigma 1 -> 0) from `start` (2048 x 64; noise, or a noised shape when startStep > 0)
    // with classifier-free guidance against an all-zero image condition.
    std::vector<float> sample(const std::vector<float>& start, const std::vector<float>& imageTokens, int tokenCount, int steps = 50,
                              float guidance = 7.0f, int startStep = 0);
    // One prediction (for checks): velocity at timestep t (sigma * 1000) for x, with the image condition or the zero one.
    std::vector<float> velocity(const std::vector<float>& x, const std::vector<float>& imageTokens, int tokenCount, float t, bool conditional);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Marigold Normals v1.1 (CreativeML Open RAIL++-M): native Metal/CUDA SD2.1 AutoencoderKL + UNet2DConditionModel +
// OpenCLIP empty-prompt cache + zero-terminal-SNR v-prediction DDIM sampler (zero Python at runtime).
// Predicts unit camera-space surface normals (x right, y up, z toward viewer) directly from an RGB image.
class MarigoldNormals {
  public:
    explicit MarigoldNormals(const std::string& weightsDir);
    ~MarigoldNormals();
    MarigoldNormals(const MarigoldNormals&) = delete;
    MarigoldNormals& operator=(const MarigoldNormals&) = delete;

    struct Settings {
        int processingResolution{1536}; // longest side resized to this before padding to multiple of 8
        int steps{4};                   // DDIM denoising steps (Marigold v1.1 default: 4)
        int ensemble{4};                // ensemble passes averaged on the unit sphere (default: 4)
        uint64_t seed{7};
    };

    // rgb: width * height * 3 bytes (sRGB, row-major from top). Returns width * height * 3 float32 unit normals.
    std::vector<float> predict(const std::vector<uint8_t>& rgb, int width, int height, const Settings& settings);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Forge Inspector Tier 2 (Track A commercially_clean, ~20.3M params = ~39 MiB fp16):
// Native C++20/Metal/CUDA local-global 3D defect localization & surface restoration network.
// Runs over Forge's shared GPU layer (Device.hpp) with zero Python dependencies.
struct InspectorTier2Output {
    std::vector<float> exciseProb;    // [N] sigmoid(excise_logit) in [0, 1]
    std::vector<float> exciseLogit;   // [N] raw logit (useful for parity checks & custom thresholds)
    std::vector<float> defectProbs;   // [N * 7] softmax probabilities (0=clean, 1=needle, 2=burr, 3=floater, 4=stair, 5=slab, 6=jitter)
    std::vector<float> restoreDelta;  // [N * 3] continuous displacement in canonical unit-height space
    std::vector<uint8_t> defectClass; // [N] argmax class 0..6
};

class ForgeInspectorTier2 {
  public:
    explicit ForgeInspectorTier2(const std::string& safetensorsPath);
    ~ForgeInspectorTier2();
    ForgeInspectorTier2(const ForgeInspectorTier2&) = delete;
    ForgeInspectorTier2& operator=(const ForgeInspectorTier2&) = delete;

    // Run on a mesh/patch with per-vertex 22-dim scale-consistent features [N * 22] (canonical unit-height space).
    // Optional `knnIdx` [N * 16] (if empty, exact Euclidean k=16 kNN is computed automatically).
    // Optional `refTokens` [refCount * 1024] DINOv3 multi-view tokens (if empty, cross-attention is skipped).
    InspectorTier2Output infer(const std::vector<float>& feat22, int numVerts,
                               const std::vector<int32_t>& knnIdx = {},
                               const std::vector<float>& refTokens = {}, int refCount = 0);

    // Compute exact 22-dim vertex features matching training (`build_inspector_tier2_dataset.py` v2).
    // `vertsNorm` [N * 3] must be in canonical unit-height space ((V - ctr) / span, 1.0 == 1000 mm).
    static std::vector<float> computeFeatures22(const std::vector<float>& vertsNorm,
                                                const std::vector<uint32_t>& tris);

    // Compute exact Euclidean k=16 nearest neighbors on centered patch xyz (`feat22[i*22 + 0..2]`).
    static std::vector<int32_t> computeKnn16(const std::vector<float>& feat22, int numVerts);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// -----------------------------------------------------------------------------------------------------------------
// Forge Stage 3 — Kiln Spatially Addressable Mesh VAE v4 (`44.4M` params = `85 MiB` fp16) &
// Proxy-Geometry Asynchronous Flow DiT v5 (`216.3M` params = `413 MiB` fp16).
// Runs natively over Forge's shared GPU layer (`Device.hpp`: macOS Metal + Windows CUDA) with zero Python.
// -----------------------------------------------------------------------------------------------------------------

struct Stage3KilnDecodeOptions {
    float occThresh{0.5f};
    float edgeThresh{1.0f};
    float maxEdgeRatio{3.4f};
    float airTol{0.07f};
    int maxVerts{2600};
    int targetBudget{0};
    bool allowPlanarLoopClose{true};
};

struct Stage3KilnMesh {
    std::vector<float> verts;          // [M * 3] decoded vertex coordinates in [-1, 1]^3
    std::vector<uint32_t> tris;        // [F * 3] strictly manifold triangle indices
    std::vector<int32_t> activeAnchors;// [M] active anchor indices in [0, L)
    int quadCycles{0};                 // native 4-edge cycles decoded via Sinkhorn half-edge head
    std::vector<float> occLogits;      // [L] raw occupancy logits per anchor
    std::vector<float> allCoords;      // [L * 3] expected 512-bin coordinates for all anchors
};

// Deterministic Kiln Sec. B.2 anchor & matching utilities (CPU, C++20):
std::vector<int32_t> stage3VoxelizePoints64(const std::vector<float>& ptsNorm, int P);
std::vector<float> stage3SampleVoxelSobolAnchors(const std::vector<int32_t>& occVox64, int L, uint64_t seed = 0);
std::vector<int32_t> stage3MatchVerticesToAnchors(const std::vector<float>& verts, int N,
                                                  const std::vector<float>& anchors, int L,
                                                  int Kc = 64, int rounds = 48);

class ForgeStage3VAE {
  public:
    explicit ForgeStage3VAE(const std::string& safetensorsPath);
    ~ForgeStage3VAE();
    ForgeStage3VAE(const ForgeStage3VAE&) = delete;
    ForgeStage3VAE& operator=(const ForgeStage3VAE&) = delete;

    // Encode artist mesh graph (V [N*3] in [-1,1]^3, tris [T*3], injective vToA [N]) -> posterior mean z0 [L * 24].
    std::vector<float> encodeGraph(const std::vector<float>& anchors, int L,
                                   const std::vector<float>& verts, int N,
                                   const std::vector<uint32_t>& tris,
                                   const std::vector<int32_t>& vToA);

    // Decode latent z [L*24] + anchors [L*3] -> manifold mesh using 512-bin expectation coords,
    // spacetime edges, optional zero-leakage smooth-proxy filtering, and Sinkhorn half-edge cycle tracing.
    Stage3KilnMesh decode(const std::vector<float>& z, const std::vector<float>& anchors, int L,
                          const std::vector<float>& proxyPts = {}, const std::vector<float>& proxyNrm = {},
                          const Stage3KilnDecodeOptions& opts = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class ForgeStage3Flow {
  public:
    explicit ForgeStage3Flow(const std::string& safetensorsPath, const std::string& zStatsJsonPath = "");
    ~ForgeStage3Flow();
    ForgeStage3Flow(const ForgeStage3Flow&) = delete;
    ForgeStage3Flow& operator=(const ForgeStage3Flow&) = delete;

    std::array<float, 24> zMean() const;
    std::array<float, 24> zStd() const;

    // Compute zero-leakage local smooth-proxy features [L * 10] per anchor against proxy surface (pts, normals).
    static std::vector<float> computeAnchorProxyFeatures(const std::vector<float>& anchors, int L,
                                                         const std::vector<float>& proxyPts,
                                                         const std::vector<float>& proxyNrm, int P);

    // Compute zero-leakage 12-dim skeleton-frame anchor descriptor [L * 12] in canonical Kiln [-1, 1]^3 space
    // (matches Python `compute_anchor_skel_desc12_np` bit-for-bit: bone axis/u/radial, hinge ring tangent/axial/prox/bend, skin entropy).
    static std::vector<float> computeAnchorSkelDesc12(
        const std::vector<float>& anchors, int L,
        const std::vector<float>& bonesP, const std::vector<float>& bonesC,
        const std::vector<float>& hingePos, const std::vector<float>& hingeAxis,
        const std::vector<float>& hingeBend, const std::vector<float>& hingeRad,
        const std::vector<float>& surfVerts = {}, const std::vector<float>& surfEnt = {});

    // Single velocity evaluation v(y_t, t_field) [L * 24] for parity checks and custom ODE schedules.
    std::vector<float> velocity(const std::vector<float>& yT, const std::vector<float>& tField,
                                const std::vector<float>& anchors, int L, float budget,
                                const std::vector<float>& cond, int condTokens,
                                const std::vector<float>& proxyGeom,
                                const std::vector<float>& skelDesc = {});

    // Whole-mesh midpoint ODE synthesis from Gaussian noise -> denormalized VAE latent z_hat [L * 24].
    std::vector<float> sampleWhole(const std::vector<float>& anchors, int L,
                                   const std::vector<float>& proxyGeom, float budget,
                                   const std::vector<float>& cond, int condTokens,
                                   int steps = 24, float cfg = 1.6f, uint64_t seed = 42,
                                   const std::vector<float>& skelDesc = {});

    // Kiln Sec. D.3 localized asynchronous regional edit/refinement ODE:
    //   editAnchorMask[a] != 0 -> U (editable); closest `bandFrac` (15%) of U to K -> R (T=(1+s)/2, dt_rate=0.5);
    //   remaining anchors -> K (protected, T=1.0, locked verbatim to `z0Raw`).
    // Returns denormalized VAE latent z_hat [L * 24]. Optional `regionCodesOut` receives 0=U\R, 1=R, 2=K.
    std::vector<float> sampleRegional(const std::vector<float>& z0Raw,
                                      const std::vector<uint8_t>& editAnchorMask,
                                      const std::vector<float>& anchors, int L,
                                      const std::vector<float>& proxyGeom, float budget,
                                      const std::vector<float>& cond, int condTokens,
                                      float bandFrac = 0.15f, int steps = 24, float cfg = 1.6f,
                                      uint64_t seed = 42,
                                      std::vector<uint8_t>* regionCodesOut = nullptr,
                                      const std::vector<float>& skelDesc = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace forge::ai
