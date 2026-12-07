#include "forge/Core.hpp"
#include "forge/FBX.hpp"
#include "forge/GLB.hpp"
#include "forge/Language.hpp"
#include "forge/Recipe.hpp"
#include "forge/Rigging.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/PathTraceRender.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include "forge/blender/ScatterAndSdfOps.hpp"
#include "forge/blender/SceneIOFormats.hpp"
#include "GlbEdit.hpp"
#include "PathTraceBackend.hpp"
#ifdef __APPLE__
#include "forge/Preview.hpp"
#endif
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace forge;
using namespace forge::blender;

namespace {

void requireTrue(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

json humanoidSkinSpec() {
    return json::parse(R"({
        "nodes": [
            {"id": "hips", "pos": [0.0, 0.92, 0.0], "radius": 0.13},
            {"id": "chest", "pos": [0.0, 1.34, 0.0], "radius": 0.15},
            {"id": "neck", "pos": [0.0, 1.50, 0.0], "radius": 0.065},
            {"id": "head", "pos": [0.0, 1.72, 0.02], "radius": 0.105},
            {"id": "l_sh", "pos": [0.19, 1.40, 0.0], "radius": 0.072},
            {"id": "l_el", "pos": [0.44, 1.40, -0.01], "radius": 0.056},
            {"id": "l_wr", "pos": [0.68, 1.40, 0.0], "radius": 0.046},
            {"id": "l_hand", "pos": [0.80, 1.40, 0.01], "radius": 0.040},
            {"id": "r_sh", "pos": [-0.19, 1.40, 0.0], "radius": 0.072},
            {"id": "r_el", "pos": [-0.44, 1.40, -0.01], "radius": 0.056},
            {"id": "r_wr", "pos": [-0.68, 1.40, 0.0], "radius": 0.046},
            {"id": "r_hand", "pos": [-0.80, 1.40, 0.01], "radius": 0.040},
            {"id": "l_hip", "pos": [0.10, 0.88, 0.0], "radius": 0.082},
            {"id": "l_kn", "pos": [0.10, 0.48, 0.02], "radius": 0.064},
            {"id": "l_an", "pos": [0.10, 0.08, 0.0], "radius": 0.052},
            {"id": "l_toe", "pos": [0.10, 0.04, 0.14], "radius": 0.046},
            {"id": "r_hip", "pos": [-0.10, 0.88, 0.0], "radius": 0.082},
            {"id": "r_kn", "pos": [-0.10, 0.48, 0.02], "radius": 0.064},
            {"id": "r_an", "pos": [-0.10, 0.08, 0.0], "radius": 0.052},
            {"id": "r_toe", "pos": [-0.10, 0.04, 0.14], "radius": 0.046}
        ],
        "edges": [
            ["hips", "chest"], ["chest", "neck"], ["neck", "head"],
            ["chest", "l_sh"], ["l_sh", "l_el"], ["l_el", "l_wr"], ["l_wr", "l_hand"],
            ["chest", "r_sh"], ["r_sh", "r_el"], ["r_el", "r_wr"], ["r_wr", "r_hand"],
            ["hips", "l_hip"], ["l_hip", "l_kn"], ["l_kn", "l_an"], ["l_an", "l_toe"],
            ["hips", "r_hip"], ["r_hip", "r_kn"], ["r_kn", "r_an"], ["r_an", "r_toe"]
        ]
    })");
}

int runCli(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    auto rc = blenderCliCommand(int(argv.size()), argv.data());
    requireTrue(rc.has_value(), "CLI verb not recognized: " + args[1]);
    return *rc;
}

bool pathTraceGpuAvailable() {
#ifdef __APPLE__
    if (!forge::gpu::supportsRaytracing()) return false;
#endif
    return forge::blender::pt::available();
}

} // namespace

int main(int argc, char** argv) {
    ensureBlenderRecipeHooksRegistered();
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge_blender_phase5_test";
    fs::remove_all(work);
    fs::create_directories(work);

    // -------------------------------------------------------------------------
    // 1. Card 1: `scatter` + `EXT_mesh_gpu_instancing` (surface & volume modes)
    // -------------------------------------------------------------------------
    const fs::path plateGlb = work / "plate.glb";
    const fs::path studGlb = work / "stud.glb";
    writeMeshGLB(box({0.36, 0.04, 0.36}, 0.004), plateGlb.string(), true);
    writeMeshGLB(box({0.014, 0.012, 0.014}, 0.002), studGlb.string(), true);

    const fs::path scatteredGlb = work / "plate_scattered.glb";
    {
        ScatterOptions sopts;
        sopts.protoGlb = studGlb.string();
        sopts.minSpacingMm = 35.0;
        sopts.maxCount = 80;
        sopts.maxSlopeDeg = 35.0;
        sopts.pictureDir = (work / "pics_scatter").string();
        const json rep = scatterInstancesGLB(plateGlb.string(), scatteredGlb.string(), sopts);
        requireTrue(rep.value("ok", false), "scatter failed: " + rep.dump());
        requireTrue(rep.value("visual_approval", true) == false, "scatter visual_approval must be false");
        requireTrue(rep.value("instance_count", size_t(0)) >= 12, "scatter produced too few instances");
        requireTrue(rep.value("min_spacing_achieved_mm", 0.0) >= 34.8, "scatter violated min spacing");
        requireTrue(rep.value("overlap_count", size_t(99)) == 0, "scatter had overlapping instances");
        requireTrue(rep.value("instanced_extension", "") == "EXT_mesh_gpu_instancing", "missing EXT_mesh_gpu_instancing");

        glbedit::Editor ed(scatteredGlb.string());
        bool foundExt = false;
        for (const auto& nd : ed.json["nodes"]) {
            if (nd.contains("extensions") && nd["extensions"].contains("EXT_mesh_gpu_instancing")) foundExt = true;
        }
        requireTrue(foundExt, "GLB node missing EXT_mesh_gpu_instancing payload");
        requireTrue(fs::exists(work / "pics_scatter" / "scatter-after.png"), "scatter picture missing");

        // Volume mode
        ScatterOptions vopts;
        vopts.protoGlb = studGlb.string();
        vopts.mode = "volume";
        vopts.minSpacingMm = 20.0;
        vopts.maxCount = 20;
        const json vrep = scatterInstancesGLB(plateGlb.string(), (work / "plate_vol_scatter.glb").string(), vopts);
        requireTrue(vrep.value("ok", false) && vrep.value("instance_count", size_t(0)) >= 2, "volume scatter failed");
    }

    // -------------------------------------------------------------------------
    // 2. Card 2: `sdf` Grid Booleans, Fillet, Offset & Smooth
    // -------------------------------------------------------------------------
    const fs::path pillarGlb = work / "pillar.glb";
    writeMeshGLB(box({0.10, 0.24, 0.10}, 0.004), pillarGlb.string(), true);
    {
        SdfGridOptions uopts;
        uopts.op = "union";
        uopts.secondGlb = pillarGlb.string();
        uopts.smoothMm = 12.0;
        uopts.voxelMm = 8.0;
        uopts.pictureDir = (work / "pics_sdf").string();
        const fs::path sdfUnionGlb = work / "sdf_union.glb";
        const json urep = applySdfGridOpGLB(plateGlb.string(), sdfUnionGlb.string(), uopts);
        requireTrue(urep.value("ok", false), "sdf union failed: " + urep.dump());
        requireTrue(urep.value("manifold", false) && urep.value("quads", size_t(0)) > 50, "sdf union not quad manifold");
        requireTrue(fs::exists(work / "pics_sdf" / "sdf-after.png"), "sdf picture missing");

        SdfGridOptions oopts;
        oopts.op = "offset";
        oopts.offsetMm = 8.0;
        oopts.voxelMm = 8.0;
        const json orep = applySdfGridOpGLB(pillarGlb.string(), (work / "sdf_offset.glb").string(), oopts);
        requireTrue(orep.value("ok", false), "sdf offset failed");
        requireTrue(orep.value("volume_after_m3", 0.0) > orep.value("volume_before_m3", 1e9), "positive sdf offset did not grow volume");

        for (const std::string subOp : {"subtract", "intersect", "fillet", "smooth"}) {
            SdfGridOptions sopts;
            sopts.op = subOp;
            sopts.secondGlb = pillarGlb.string();
            sopts.voxelMm = 9.0;
            sopts.smoothMm = 8.0;
            const json srep = applySdfGridOpGLB(plateGlb.string(), (work / ("sdf_" + subOp + ".glb")).string(), sopts);
            requireTrue(srep.value("ok", false), "sdf " + subOp + " failed: " + srep.dump());
        }
    }

    // -------------------------------------------------------------------------
    // 3. Card 3: `export-mesh` (FBX 7500 + USDA) & `import-mesh` (SVG / OBJ / PLY / STL)
    // -------------------------------------------------------------------------
    const fs::path rawHuman = work / "human_raw.glb";
    const fs::path riggedHuman = work / "human_rigged.glb";
    {
        SkinMeshOptions smopts;
        smopts.subdivideLevels = 1;
        smopts.autoRig = false;
        buildSkinMesh(humanoidSkinSpec(), rawHuman.string(), smopts);
        RigTemplateOptions rtopts;
        rtopts.archetype = "human";
        const json rrep = buildTemplateRigGLB(rawHuman.string(), riggedHuman.string(), rtopts);
        requireTrue(rrep.value("ok", false), "rig-template human failed");
    }

    // 3A. Binary FBX 7500 export + built-in `ufbx` round-trip check + `convertFBXMotionToGLB` cross-check!
    const fs::path humanFbx = work / "human_rigged.fbx";
    {
        ExportSceneOptions fopts;
        fopts.format = "fbx";
        fopts.pictureDir = (work / "pics_fbx").string();
        const json frep = exportSceneFromGLB(riggedHuman.string(), humanFbx.string(), fopts);
        requireTrue(frep.value("ok", false), "FBX export failed round-trip check: " + frep.dump());
        requireTrue(frep.value("matched_joints", size_t(0)) == frep.value("total_joints", size_t(999)) &&
                        frep.value("total_joints", size_t(0)) >= 40,
                    "FBX joint count mismatch: " + frep.dump());
        requireTrue(frep.value("max_joint_pos_error_mm", 99.0) < 0.5, "FBX joint position drift");
        requireTrue(frep.value("max_weight_error", 99.0) < 1e-3, "FBX skin weight drift");
        requireTrue(frep.value("max_clip_pos_error_mm", 99.0) < 2.0, "FBX clip animation drift");

        // Independent cross-check via Forge's existing `convertFBXMotionToGLB`!
        const json mrep = convertFBXMotionToGLB(humanFbx.string(), (work / "reimported_motion.glb").string());
        requireTrue(mrep.value("frames", size_t(0)) >= 10, "convertFBXMotionToGLB failed to read exported FBX");
    }

    // 3B. Pixar ASCII USD 1.0 export
    {
        const fs::path humanUsda = work / "human_rigged.usda";
        ExportSceneOptions uopts;
        uopts.format = "usda";
        const json urep = exportSceneFromGLB(riggedHuman.string(), humanUsda.string(), uopts);
        requireTrue(urep.value("ok", false) && fs::file_size(humanUsda) > 2000, "USDA export failed");
    }

    // 3C. Illustrator SVG -> 2D Profile + Watertight Multi-Contour Extruded Solid (with interior hole!)
    const fs::path emblemSvg = work / "illustrator_emblem.svg";
    {
        std::ofstream sf(emblemSvg);
        sf << R"SVG(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
          <g transform="translate(10, 10) scale(0.9)">
            <path d="M 100 10 C 155 10, 185 45, 185 95 C 185 150, 140 185, 100 195 C 60 185, 15 150, 15 95 C 15 45, 45 10, 100 10 Z"/>
            <circle cx="100" cy="95" r="32"/>
          </g>
        </svg>)SVG";
    }
    {
        ImportMeshOptions iopts;
        iopts.svgTargetWidthM = 0.32;
        iopts.svgExtrudeDepthM = 0.035;
        iopts.exportProfileJson = (work / "emblem.profile.json").string();
        iopts.pictureDir = (work / "pics_svg").string();
        const fs::path svgGlb = work / "emblem_svg.glb";
        const json srep = importExternalMeshToGLB(emblemSvg.string(), svgGlb.string(), iopts);
        requireTrue(srep.value("ok", false), "SVG import failed: " + srep.dump());
        requireTrue(srep.value("outer_contours", size_t(0)) == 1 && srep.value("hole_contours", size_t(0)) == 1,
                    "SVG EvenOdd outer/hole classification failed: " + srep.dump());
        requireTrue(srep.value("watertight", false), "SVG extruded solid is not watertight");
        requireTrue(fs::exists(iopts.exportProfileJson), "SVG .profile.json not exported");
    }

    // 3D. OBJ, PLY (ASCII), and Binary STL import
    {
        const fs::path objFile = work / "quad_prism.obj";
        {
            std::ofstream f(objFile);
            f << "v -0.1 0.0 -0.1\nv 0.1 0.0 -0.1\nv 0.1 0.0 0.1\nv -0.1 0.0 0.1\n"
              << "v -0.1 0.2 -0.1\nv 0.1 0.2 -0.1\nv 0.1 0.2 0.1\nv -0.1 0.2 0.1\n"
              << "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";
        }
        const json orep = importExternalMeshToGLB(objFile.string(), (work / "from_obj.glb").string(), {});
        requireTrue(orep.value("ok", false) && orep.value("quads", size_t(0)) == 6 && orep.value("watertight", false),
                    "OBJ quad import failed: " + orep.dump());

        const fs::path plyFile = work / "tetra.ply";
        {
            std::ofstream f(plyFile);
            f << "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
              << "element face 4\nproperty list uchar int vertex_indices\nend_header\n"
              << "0 0 0\n0.2 0 0\n0.1 0.2 0\n0.1 0.08 0.2\n"
              << "3 0 2 1\n3 0 1 3\n3 1 2 3\n3 2 0 3\n";
        }
        const json prep = importExternalMeshToGLB(plyFile.string(), (work / "from_ply.glb").string(), {});
        requireTrue(prep.value("ok", false) && prep.value("triangles", size_t(0)) == 4, "PLY import failed");

        const fs::path stlFile = work / "tri.stl";
        {
            std::ofstream f(stlFile);
            f << "solid s\nfacet normal 0 1 0\nouter loop\nvertex 0 0 0\nvertex 0.2 0 0\nvertex 0 0 0.2\nendloop\nendfacet\nendsolid s\n";
        }
        const json srep = importExternalMeshToGLB(stlFile.string(), (work / "from_stl.glb").string(), {});
        requireTrue(srep.value("ok", false) && srep.value("triangles", size_t(0)) == 1, "STL import failed");
    }

    // -------------------------------------------------------------------------
    // 4. Non-RT session scatter check (runs on all GPUs)
    // -------------------------------------------------------------------------
    {
        const auto sres = blenderSessionCommand({
            {"cmd", "scatter"},
            {"in", plateGlb.string()},
            {"out", (work / "session_scatter.glb").string()},
            {"proto", studGlb.string()},
            {"spacing_mm", 40.0},
        });
        requireTrue(sres.has_value() && sres->value("ok", false), "session scatter failed");
    }

    if (!pathTraceGpuAvailable()) {
        std::cout << "SKIP: blender_phase5_contract non-RT contracts (scatter, sdf, "
                     "FBX/USDA/SVG/OBJ/PLY/STL, session scatter) passed; hardware ray tracing "
                     "unavailable for Card 4 path-trace + EXR checks\n";
        return 77;
    }

    // -------------------------------------------------------------------------
    // 5. Card 4: `render --path-trace` + OpenEXR (16/32-bit) + Noise Convergence
    // -------------------------------------------------------------------------
    {
        PathTraceOptions rLow;
        rLow.width = 256;
        rLow.height = 256;
        rLow.samples = 6;
        rLow.maxBounces = 3;
        rLow.denoise = false;
        const json repLow = renderPathTracedGLB(scatteredGlb.string(), (work / "pt_6spp.png").string(), rLow);
        requireTrue(repLow.value("ok", false), "path-trace 6spp failed: " + repLow.dump());

        PathTraceOptions rHigh = rLow;
        rHigh.samples = 48;
        rHigh.denoise = true;
        rHigh.exrPath = (work / "pt_48spp_half.exr").string();
        rHigh.exrBits = 16;
        rHigh.pictureDir = (work / "pics_pt").string();
        const json repHigh = renderPathTracedGLB(scatteredGlb.string(), (work / "pt_48spp.png").string(), rHigh);
        requireTrue(repHigh.value("ok", false), "path-trace 48spp failed: " + repHigh.dump());

        // Verify Monte Carlo convergence (`raw_noise_estimate(48 spp) < raw_noise_estimate(6 spp)`)
        // AND denoiser improvement (`noise_estimate < raw_noise_estimate`)!
        requireTrue(repHigh.value("raw_noise_estimate", 1.0) < repLow.value("raw_noise_estimate", 0.0),
                    "path-trace Monte Carlo noise did not converge with 8x samples: low=" +
                        std::to_string(repLow.value("raw_noise_estimate", -1.0)) +
                        " high=" + std::to_string(repHigh.value("raw_noise_estimate", -1.0)));
        requireTrue(repHigh.value("noise_estimate", 1.0) < repHigh.value("raw_noise_estimate", 0.0),
                    "AOV denoiser did not lower noise estimate");

        int ew = 0, eh = 0, ep = 0;
        requireTrue(verifyOpenExrFile(rHigh.exrPath, ew, eh, ep) && ew == 256 && eh == 256 && ep == 1,
                    "16-bit HALF OpenEXR verification failed");

        PathTraceOptions r32 = rHigh;
        r32.samples = 8;
        r32.exrPath = (work / "pt_float32.exr").string();
        r32.exrBits = 32;
        r32.pictureDir.clear();
        const json rep32 = renderPathTracedGLB(scatteredGlb.string(), (work / "pt_32.png").string(), r32);
        requireTrue(rep32.value("ok", false) && verifyOpenExrFile(r32.exrPath, ew, eh, ep) && ep == 2,
                    "32-bit FLOAT OpenEXR verification failed");
    }

    // -------------------------------------------------------------------------
    // 6. CLI exit-code-2 render gate and `.forge` recipe + `require` checks
    // -------------------------------------------------------------------------
    {
        // CLI exit-code-2 gate check (must keep existing output untouched!)
        const fs::path guardedPng = work / "guarded_render.png";
        {
            std::ofstream gf(guardedPng);
            gf << "SENTINEL";
        }
        const auto guardedSize = fs::file_size(guardedPng);
        const int badRc = runCli({
            "forge-ultimate", "render",
            plateGlb.string(), guardedPng.string(),
            "--path-trace", "--width", "96", "--height", "96", "--samples", "4",
            "--max-noise", "0.00001"
        });
        requireTrue(badRc == 2, "failed render gate must exit with code 2");
        requireTrue(fs::file_size(guardedPng) == guardedSize, "failed render gate overwrote existing output");

        // `.forge` recipe testing direct `extrude(profile: "emblem.svg")`, `svg_extrude`, `scatter_instances`,
        // `sdf_union`, `export_scene`, `path_trace_render`, and all 4 Phase 5 `require` checks!
        const fs::path recipePath = work / "phase5_pipeline.forge";
        {
            std::ofstream rf(recipePath);
            rf << "asset phase5_showcase {\n"
               << "  let shield_direct = extrude(profile: \"" << emblemSvg.generic_string() << "\", width: 32cm, height: 3cm)\n"
               << "  let boss = box([8cm, 5cm, 8cm], bevel: 4mm)\n"
               << "  let fused = sdf_union(shield_direct, boss, smooth_radius: 6mm, voxel_size: 8mm)\n"
               << "  let stud = box([12mm, 10mm, 12mm], bevel: 2mm)\n"
               << "  let studded = scatter_instances(fused, target: stud, step: 45mm, count: 24, degrees: 75deg)\n"
               << "  let exported = export_scene(studded, out_path: \"shield_out.fbx\", mode: \"fbx\")\n"
               << "  let beauty = path_trace_render(exported, samples: 24, bounces: 3, resolution: 192, out_path: \"shield_pt.png\", exr_path: \"shield_pt.exr\")\n"
               << "  require scatter_overlaps(studded) <= 0\n"
               << "  require sdf_volume_drift(fused) <= 0.65\n"
               << "  require fbx_roundtrip_error(exported) <= 1mm\n"
               << "  require render_noise(beauty) <= 0.12\n"
               << "  show beauty\n"
               << "}\n";
        }
        const auto built = buildRecipe(recipePath.string(), (work / ".forge-cache").string());
        requireTrue(built.report.value("spatial_pass", false),
                    "Phase 5 .forge recipe assertions failed: " + built.report.dump(2));
        requireTrue(fs::exists(work / "shield_out.fbx") && fs::exists(work / "shield_pt.exr"),
                    "Phase 5 .forge recipe did not emit FBX/EXR outputs");
    }

    std::cout << "PASS: blender_phase5_contract (scatter, sdf, FBX/USDA/SVG/OBJ/PLY/STL IO, Metal path-trace + EXR)\n";
    return 0;
}
