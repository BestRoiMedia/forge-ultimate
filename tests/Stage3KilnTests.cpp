// Contract & PyTorch parity tests for native C++20/Metal/CUDA Stage 3 Kiln runtime
// (`ForgeStage3VAE` + `ForgeStage3Flow` + Voxel-Sobol anchoring + Sinkhorn half-edge decoding).
#include "forge/ai/Engine.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("Stage3Kiln test failed: " + msg);
}

void testAnchoringMatchingAndProxyFeatures() {
    // 1. Flat square grid in [-0.5, 0.5]^2 at z = 0
    std::vector<float> pts, nrm;
    for (int iy = 0; iy < 16; ++iy) {
        for (int ix = 0; ix < 16; ++ix) {
            pts.push_back(-0.5f + float(ix) / 15.0f);
            pts.push_back(-0.5f + float(iy) / 15.0f);
            pts.push_back(0.0f);
            nrm.push_back(0.0f);
            nrm.push_back(0.0f);
            nrm.push_back(1.0f);
        }
    }
    const int N = int(pts.size() / 3);
    const auto vox = forge::ai::stage3VoxelizePoints64(pts, N);
    require(!vox.empty() && vox.size() % 3 == 0, "voxelize64 non-empty");

    const int L = 384;
    const auto anchors = forge::ai::stage3SampleVoxelSobolAnchors(vox, L, 42);
    require(int(anchors.size()) == L * 3, "anchors size L*3");
    for (float c : anchors) require(c >= -1.0f && c <= 1.0f, "anchors inside [-1, 1]^3");

    const auto vToA = forge::ai::stage3MatchVerticesToAnchors(pts, N, anchors, L, 64, 48);
    require(int(vToA.size()) == N, "vToA size N");
    std::set<int32_t> uniq(vToA.begin(), vToA.end());
    require(int(uniq.size()) == N, "matching strictly injective");

    // 2. Proxy features on flat plane -> planarity == 1.0, min_ndot == 1.0, signed_h == 0.0
    const auto pg = forge::ai::ForgeStage3Flow::computeAnchorProxyFeatures(anchors, L, pts, nrm, N);
    require(int(pg.size()) == L * 10, "proxyGeom size L*10");
    for (int a = 0; a < L; ++a) {
        require(std::fabs(pg[size_t(a) * 10 + 7] - 1.0f) < 1e-4f, "flat plane planarity == 1");
        require(std::fabs(pg[size_t(a) * 10 + 8]) < 1e-4f, "flat plane signed_h == 0");
        require(std::fabs(pg[size_t(a) * 10 + 9] - 1.0f) < 1e-4f, "flat plane min_ndot == 1");
    }
}

void testSkeletonDescriptor12() {
    // Canonical 2-bone vertical arm with elbow hinge at origin:
    //   Upper arm: (0, -0.5, 0) -> (0, 0, 0), Forearm: (0, 0, 0) -> (0, 0.5, 0)
    //   Hinge at (0, 0, 0), a_hat=(0, 1, 0), h_hat=(0, 0, 1), r_h=0.25
    const std::vector<float> bonesP = {0.0f, -0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> bonesC = {0.0f,  0.0f, 0.0f, 0.0f, 0.5f, 0.0f};
    const std::vector<float> hPos   = {0.0f, 0.0f, 0.0f};
    const std::vector<float> hAxis  = {0.0f, 1.0f, 0.0f};
    const std::vector<float> hBend  = {0.0f, 0.0f, 1.0f};
    const std::vector<float> hRad   = {0.25f};

    // Anchor 0: at elbow lateral ring (+0.25, 0, 0) -> bone_axis=(0,1,0), tang = (0,1,0)x(0.25,0,0) = (0,0,-1), axial=0, prox=exp(-0.5), bendAlign=0
    // Anchor 1: on hinge pin (0, 0, +0.25) -> bendAlign=+1.0, tang=(0,1,0)x(0,0,0.25)=(1,0,0)
    // Anchor 2: mid-forearm (0.1, 0.25, 0) -> bone_u = 0.5 -> 2u-1 = 0.0, radial = 0.1/0.5 = 0.2, axial = 0.25/0.25 = 1.0
    const std::vector<float> anchors = {
        0.25f, 0.0f,  0.0f,
        0.0f,  0.0f,  0.25f,
        0.10f, 0.25f, 0.0f,
    };
    const std::vector<float> surfV = {0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f, 0.10f, 0.25f, 0.0f};
    const std::vector<float> surfE = {0.80f, 0.50f, 0.00f};

    const auto sk = forge::ai::ForgeStage3Flow::computeAnchorSkelDesc12(
        anchors, 3, bonesP, bonesC, hPos, hAxis, hBend, hRad, surfV, surfE);
    require(sk.size() == 36, "skelDesc12 size L*12");

    // Anchor 0 checks
    require(std::fabs(sk[0 * 12 + 1] - 1.0f) < 1e-5f, "a0 bone_axis.y == 1");
    require(std::fabs(sk[0 * 12 + 4] - 0.5f) < 1e-5f, "a0 radial == 0.5");
    require(std::fabs(sk[0 * 12 + 7] + 1.0f) < 1e-5f, "a0 ring tangent.z == -1");
    require(std::fabs(sk[0 * 12 + 8]) < 1e-5f, "a0 axial == 0");
    require(std::fabs(sk[0 * 12 + 9] - std::exp(-0.5f)) < 1e-5f, "a0 prox == exp(-0.5)");
    require(std::fabs(sk[0 * 12 + 10]) < 1e-5f, "a0 bendAlign == 0");
    require(std::fabs(sk[0 * 12 + 11] - (0.15f + 0.85f * 0.80f)) < 1e-5f, "a0 skin activity");

    // Anchor 1 checks
    require(std::fabs(sk[1 * 12 + 5] - 1.0f) < 1e-5f, "a1 ring tangent.x == 1");
    require(std::fabs(sk[1 * 12 + 10] - 1.0f) < 1e-5f, "a1 bendAlign == +1");

    // Anchor 2 checks
    require(std::fabs(sk[2 * 12 + 3]) < 1e-5f, "a2 bone_u mid-shaft == 0");
    require(std::fabs(sk[2 * 12 + 4] - 0.2f) < 1e-5f, "a2 radial == 0.2");
    require(std::fabs(sk[2 * 12 + 8] - 1.0f) < 1e-5f, "a2 axial == 1.0");
    require(std::fabs(sk[2 * 12 + 11] - 0.15f) < 1e-5f, "a2 zero-entropy rig gate == 0.15");
}

std::string findFile(const char* envKey, const std::vector<std::string>& fallbacks) {
    if (const char* v = std::getenv(envKey); v && *v && fs::exists(v)) return v;
    for (const auto& p : fallbacks) if (fs::exists(p)) return p;
    return "";
}

void testGpuParityIfWeightsPresent() {
    if (!forge::ai::available()) {
        std::cout << "  [skip] GPU parity: no GPU backend available\n";
        return;
    }
    const std::string vaePath = findFile("FORGE_STAGE3_VAE_CKPT", {
        (std::getenv("FORGE_STAGE3_WEIGHTS_DIR") ? (std::string(std::getenv("FORGE_STAGE3_WEIGHTS_DIR")) + "/forge_s3_vae_v4_denoise_best.safetensors") : std::string()),
        "M:/forge-stage3/checkpoints/forge_s3_vae_v4_denoise/forge_s3_vae_v4_denoise_best.safetensors",
    });
    const std::string flowPath = findFile("FORGE_STAGE3_FLOW_CKPT", {
        (std::getenv("FORGE_STAGE3_WEIGHTS_DIR") ? (std::string(std::getenv("FORGE_STAGE3_WEIGHTS_DIR")) + "/forge_s3_flow_v5_best.safetensors") : std::string()),
        "M:/forge-stage3/checkpoints/forge_s3_flow_v5_proxy/forge_s3_flow_v5_best.safetensors",
    });
    const std::string refPath = findFile("FORGE_STAGE3_PARITY_REF", {
        (std::getenv("FORGE_STAGE3_WEIGHTS_DIR") ? (std::string(std::getenv("FORGE_STAGE3_WEIGHTS_DIR")) + "/stage3_kiln_parity_ref.bin") : std::string()),
        "M:/dev/stage3_kiln_parity_ref.bin",
    });
    if (vaePath.empty() || flowPath.empty() || refPath.empty()) {
        std::cout << "  [skip] GPU parity: weights/fixture not present on this host\n";
        return;
    }

    std::ifstream f(refPath, std::ios::binary);
    require(bool(f), "open parity fixture");
    int32_t hdr[7]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    const int L = hdr[0], N = hdr[1], T = hdr[2], P = hdr[3], Nc = hdr[4], refM = hdr[5], refFo = hdr[6];

    auto readF = [&](size_t n) { std::vector<float> v(n); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4)); return v; };
    auto readI = [&](size_t n) { std::vector<int32_t> v(n); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4)); return v; };

    const auto anchors = readF(size_t(L) * 3);
    const auto V = readF(size_t(N) * 3);
    const auto Fraw = readI(size_t(T) * 3);
    const auto vToA = readI(size_t(N));
    const auto pPts = readF(size_t(P) * 3);
    const auto pNrm = readF(size_t(P) * 3);
    const auto cond = readF(size_t(Nc) * 64);
    const auto refPg = readF(size_t(L) * 10);
    const auto yT = readF(size_t(L) * 24);
    const auto tf = readF(size_t(L));
    const auto refZ0 = readF(size_t(L) * 24);
    const auto refVel = readF(size_t(L) * 24);
    const auto refOcc = readF(size_t(L));
    const auto refCoords = readF(size_t(L) * 3);
    const auto refIdx = readI(size_t(refM));
    const auto refPV = readF(size_t(refM) * 3);
    const auto refPF = readI(size_t(refFo) * 3);
    (void)refIdx; (void)refPV; (void)refPF;

    std::vector<uint32_t> tris(Fraw.size());
    for (size_t i = 0; i < Fraw.size(); ++i) tris[i] = uint32_t(Fraw[i]);

    auto mae = [](const std::vector<float>& a, const std::vector<float>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += std::fabs(double(a[i]) - double(b[i]));
        return s / double(std::max<size_t>(1, a.size()));
    };

    // 1. Proxy features parity
    const auto pg = forge::ai::ForgeStage3Flow::computeAnchorProxyFeatures(anchors, L, pPts, pNrm, P);
    const double pgMae = mae(pg, refPg);
    std::cout << "  [" << forge::ai::backendName() << " / " << forge::ai::deviceName() << "] proxyGeom MAE = " << pgMae << "\n";
    require(pgMae < 1e-4, "proxyGeom matches PyTorch < 1e-4");

    // 2. VAE v4 Encoder + Decoder parity
    const auto t0 = std::chrono::steady_clock::now();
    forge::ai::ForgeStage3VAE vae(vaePath);
    const auto z0 = vae.encodeGraph(anchors, L, V, N, tris, vToA);
    const double z0Mae = mae(z0, refZ0);
    std::cout << "  VAE encodeGraph z0 MAE = " << z0Mae << "\n";
    require(z0Mae < 0.02, "VAE encodeGraph matches PyTorch");

    forge::ai::Stage3KilnDecodeOptions dopt;
    dopt.edgeThresh = 1.0f;
    dopt.maxEdgeRatio = 3.4f;
    dopt.airTol = 0.07f;
    dopt.targetBudget = N;
    const auto dec = vae.decode(refZ0, anchors, L, pPts, pNrm, dopt);
    const double occMae = mae(dec.occLogits, refOcc);
    const double coordMae = mae(dec.allCoords, refCoords);
    std::cout << "  VAE decode occ MAE = " << occMae << ", coords MAE = " << coordMae
              << ", verts = " << (dec.verts.size() / 3) << " (ref " << refM << "), tris = "
              << (dec.tris.size() / 3) << " (ref " << refFo << "), quads = " << dec.quadCycles << "\n";
    require(occMae < 0.05, "VAE occLogits match PyTorch");
    require(coordMae < 0.005, "VAE 512-bin coords match PyTorch < 0.005");
    require(!dec.tris.empty(), "VAE decoded non-empty faces");

    // Verify 0 non-manifold edges on decoded mesh using ForgeMesh topology auditor!
    forge::blender::ForgeMesh fm;
    for (size_t i = 0; i < dec.verts.size(); i += 3) fm.appendPoint({dec.verts[i], dec.verts[i + 1], dec.verts[i + 2]});
    for (size_t i = 0; i < dec.tris.size(); i += 3) fm.appendFace({dec.tris[i], dec.tris[i + 1], dec.tris[i + 2]});
    fm.buildTopology();
    const auto topo = fm.summarizeTopology();
    std::cout << "  VAE decoded topology: manifold=" << topo.manifold << " NM_edges=" << topo.nonManifoldEdges << "\n";
    require(topo.nonManifoldEdges == 0, "VAE Sinkhorn half-edge decode has 0 non-manifold edges");

    // 3. Flow v5 Async Velocity parity (3-region T_K=1.0, T_R=0.7, T_U=0.4 + 2048 TripoSG cond tokens + proxyGeom!)
    forge::ai::ForgeStage3Flow flow(flowPath);
    const auto vel = flow.velocity(yT, tf, anchors, L, float(N), cond, Nc, pg);
    const double velMae = mae(vel, refVel);
    std::cout << "  Flow v5 async velocity MAE = " << velMae << "\n";
    require(velMae < 0.02, "Flow v5 async velocity matches PyTorch");

    // 4. End-to-end Regional Asynchronous ODE (8 steps fast smoke + 100% K-region retention check!)
    std::vector<uint8_t> editMask(size_t(L), 0);
    for (int a = 0; a < L / 4; ++a) editMask[size_t(a)] = 1;
    std::vector<uint8_t> regCodes;
    const auto zReg = flow.sampleRegional(z0, editMask, anchors, L, pg, float(N), cond, Nc, 0.15f, 8, 1.6f, 200, &regCodes);
    double maxKDiff = 0.0;
    int cntU = 0, cntR = 0, cntK = 0;
    for (int a = 0; a < L; ++a) {
        if (regCodes[size_t(a)] == 0) ++cntU;
        else if (regCodes[size_t(a)] == 1) ++cntR;
        else {
            ++cntK;
            for (int c = 0; c < 24; ++c) {
                maxKDiff = std::max(maxKDiff, std::fabs(double(zReg[size_t(a) * 24 + size_t(c)]) - double(z0[size_t(a) * 24 + size_t(c)])));
            }
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  Regional ODE (U=" << cntU << ", R_band=" << cntR << ", K_locked=" << cntK
              << "): max K latent drift = " << maxKDiff << " (" << sec << "s total)\n";
    require(cntU > 0 && cntR > 0 && cntK > 0, "all 3 Kiln Sec. D.3 regions present");
    require(maxKDiff < 1e-4, "protected K anchors locked verbatim");

    // 5. Non-zero 12-dim skeleton descriptor GPU smoke check
    const std::vector<float> skelSmoke = forge::ai::ForgeStage3Flow::computeAnchorSkelDesc12(
        anchors, L,
        {0.0f, -0.5f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f,  0.0f, 0.0f, 0.0f, 0.5f, 0.0f},
        {0.0f,  0.0f, 0.0f},
        {0.0f,  1.0f, 0.0f},
        {0.0f,  0.0f, 1.0f},
        {0.25f});
    const auto velSk = flow.velocity(yT, tf, anchors, L, float(N), cond, Nc, pg, skelSmoke);
    require(velSk.size() == vel.size(), "skel velocity size");
    for (float v : velSk) require(std::isfinite(v), "skel velocity finite");
}

} // namespace

int main() {
    try {
        testAnchoringMatchingAndProxyFeatures();
        testSkeletonDescriptor12();
        testGpuParityIfWeightsPresent();
        std::cout << "stage3_kiln_contract: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
