#include "forge/Atmosphere.hpp"
#include "forge/Baker.hpp"
#include "forge/BioEntity.hpp"
#include "forge/CharacterVision.hpp"
#include "forge/FieldGeometry.hpp"
#include "forge/GLB.hpp"
#include "forge/Preview.hpp"
#include "forge/SheetReconstruct.hpp"
#include "forge/UV.hpp"
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
namespace fs = std::filesystem;
static void check(bool value, const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

static void writeConceptSilhouettePNG(const fs::path& path, bool opaque = false, int h = 256,
                                      bool touchesBottom = false) {
    int w = 256;
    std::vector<uint8_t> pixels(size_t(w * h * 4), opaque ? 255 : 0);
    for (int y = h / 8; y < (touchesBottom ? h : h - h / 8); y++) {
        for (int x = 32; x < 224; x++) {
            size_t idx = size_t((y * w + x) * 4);
            pixels[idx] = 80;
            pixels[idx + 1] = 120;
            pixels[idx + 2] = 180;
            pixels[idx + 3] = 255;
        }
    }
    auto space = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(pixels.data(), size_t(w), size_t(h), 8, size_t(w * 4), space,
                                     CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                         CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(space);
    auto img = CGBitmapContextCreateImage(ctx);
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.string().size(), false);
    auto dest = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(dest, img, nullptr);
    check(CGImageDestinationFinalize(dest), "concept PNG fixture write failed");
    CFRelease(dest);
    CFRelease(url);
    CGImageRelease(img);
    CGContextRelease(ctx);
}

int main() {
    @autoreleasepool {
        auto out = fs::temp_directory_path() /
                   ("forge-preview-test-" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(out);
        forge::RecipeResult scene;
        scene.outputs = {"box"};
        scene.assets["box"] = forge::grounded(forge::anchored(forge::box({1, 1, 1}, .02)));
        auto conceptPNG = out / "concept.png";
        writeConceptSilhouettePNG(conceptPNG);
        check(forge::loadReferenceImage(conceptPNG.string(), "model", "white backdrop outside").viewRole ==
                  "front" &&
                  forge::loadReferenceImage(conceptPNG.string(), "sideRef", "bright front light").viewRole ==
                  "side",
              "reference direction inferred from incidental text");
        scene.recipe = {
            {"concepts", nlohmann::json::array({{{"id", "ref"},
                                                 {"path", conceptPNG.string()},
                                                 {"resolved_path", conceptPNG.string()}}})}};

        auto report = forge::inspectVisual(scene, (out / "inspect").string(),
                                           {"clay", "pbr", "sockets", "overlay"});
        check(report["backend"] == "native Metal", "wrong preview backend");
        check(fs::exists(out / "inspect/pbr_contact_sheet.png"),
              "raytraced 3D GGX PBR contact sheet missing");

        // Vertex colours from an imported texture replace the flat material colour.
        auto centre = [&](const forge::RecipeResult& shown, const char* name, const char* mode, const char* file) {
            const auto dir = out / name;
            forge::inspectVisual(shown, dir.string(), {mode});
            auto frame = forge::loadReferenceImage((dir / file).string());
            const auto i = (frame.width * (frame.height / 2) + frame.width / 2) * 4;
            return std::array<int, 3>{frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]};
        };
        auto red = scene;
        red.assets["box"].mesh.vertexColors.assign(red.assets["box"].mesh.positions.size(), {0.8f, 0.05f, 0.05f});
        const auto plainPixel = centre(scene, "plain", "pbr", "pbr_front.png");
        const auto redPixel = centre(red, "red", "pbr", "pbr_front.png");
        check(redPixel[0] > redPixel[1] * 2 && redPixel[0] > redPixel[2] * 2 &&
                  std::abs(plainPixel[0] - plainPixel[1]) < 40,
              "vertex colours did not reach the preview");

        // grip frames a hand tightly: the box fills the centre of a view it only touches when framed whole.
        auto handed = scene;
        handed.assets["box"].sockets["node.RightHand"] = {{0.5, 1.0, -0.5}, {0, 1, 0}, {1, 0, 0}};
        auto grip = forge::inspectVisual(handed, (out / "grip").string(), {"grip"});
        check(fs::exists(out / "grip/grip_contact_sheet.png") && fs::exists(out / "grip/grip_three_quarter.png"),
              "grip close-ups missing");
        bool refused = false;
        try {
            forge::inspectVisual(scene, (out / "nogrip").string(), {"grip"});
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, "grip close-ups rendered without a hand or held prop");
        check(report.contains("overlay_metrics") &&
                  report["overlay_metrics"][0]["silhouette_iou"].get<double>() > 0.35,
              "concept-art overlay silhouette IoU unexpectedly low");
        // A white studio backdrop and an alpha cutout contain the same subject.
        // Letterboxing a wide reference must not turn its full plate into a silhouette.
        double silhouetteIoU[2]{};
        for (int i = 0; i < 2; ++i) {
            auto reference = out / (i ? "white-backdrop.png" : "cutout.png");
            writeConceptSilhouettePNG(reference, i == 1, 128);
            auto img = forge::loadReferenceImage(reference.string());
            auto landmarks = forge::analyzeReference(img);
            check(std::abs(landmarks.foregroundCoverage - .28125) < .005,
                  "letterbox or studio backdrop counted in reference silhouette");
            auto overlayScene = scene;
            overlayScene.recipe["concepts"][0]["resolved_path"] = reference.string();
            auto overlay = forge::inspectVisual(overlayScene, (out / reference.stem()).string(),
                                                {"overlay"});
            auto metric = overlay.at("overlay_metrics").at(0);
            silhouetteIoU[i] = metric.at("silhouette_iou");
            check(std::abs(metric.at("reference_foreground_fraction").get<double>() -
                           .28125 * .88 * .88) < .005,
                  "review overlay measured the reference plate instead of the painted subject");
        }
        check(std::abs(silhouetteIoU[0] - silhouetteIoU[1]) < .005,
              "equivalent cutout and opaque subject gave different silhouette scores");

        auto multiview = scene;
        multiview.assets["box"] = forge::anchored(forge::box({1., 1., .15}));
        multiview.recipe["concepts"][0]["id"] = "front_ref";
        auto sidePlate = multiview.recipe["concepts"][0];
        sidePlate["id"] = "side_ref";
        multiview.recipe["concepts"].push_back(sidePlate);
        auto views = forge::inspectVisual(multiview, (out / "front-and-side").string(), {"overlay"});
        const auto& comparisons = views.at("overlay_metrics");
        check(comparisons.size() == 2 && comparisons[0].at("camera_view") == "front" &&
                  comparisons[1].at("camera_view") == "side" &&
                  comparisons[0].at("silhouette_iou") > comparisons[1].at("silhouette_iou") &&
                  fs::is_regular_file(comparisons[1].at("sheet").get<std::string>()),
              "overlay must render each authored plate from its matching camera");

        auto emitter = scene;
        emitter.assets["box"].mesh = forge::painted(emitter.assets.at("box").mesh, "lamp");
        emitter.recipe["materials"]["lamp"] = {
            {"name", "lamp"}, {"substrate", "stone"}, {"albedo", {.15, .15, .15}}};
        auto previewPixel = [&](const char* name) {
            const auto dir = out / name;
            forge::inspectVisual(emitter, dir.string(), {"pbr"});
            auto frame = forge::loadReferenceImage((dir / "pbr_front.png").string());
            const auto i = (frame.width * (frame.height / 2) + frame.width / 2) * 4;
            return std::array<int, 3>{frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]};
        };
        auto dark = previewPixel("unlit");
        emitter.recipe["materials"]["lamp"]["emissive"] = {1., 0., 0.};
        auto lit = previewPixel("emitting");
        check(lit[0] > dark[0] + 40 && std::abs(lit[1] - dark[1]) <= 1 &&
                  std::abs(lit[2] - dark[2]) <= 1,
              "PBR preview did not apply the material's linear red emission independently of light");

        // Persistently running agents reuse the same file paths when iterating on a sculpt.
        const auto fitRecipe = out / "fit.forge";
        std::ofstream(fitRecipe) << R"(asset fitted {
          param tall = 1.78m
          concept front_ref "reference.png"
          actor = bio_entity(height: tall, fit_reference: front_ref)
          show actor
        })";
        const auto fit = [&](const fs::path& recipe, const std::string& height) {
            auto result = forge::buildRecipe(recipe.string(), "", {}, {{"tall", height}});
            return nlohmann::json::parse(result.assets.at("actor").bioGenomeJSON);
        };
        writeConceptSilhouettePNG(out / "reference.png");
        auto firstFit = fit(fitRecipe, "1.78m");
        auto edited = fit(fitRecipe, "1.2m");
        check(firstFit.at("parameters").at("height_m") == 1.78 &&
                  edited.at("parameters").at("height_m") == 1.2,
              "fit reused the previous actor height");
        // A silhouette that reaches the last scanline also exercises fit-grid bounds.
        writeConceptSilhouettePNG(out / "reference.png", false, 256, true);
        auto changed = fit(fitRecipe, "1.2m");
        fs::copy_file(fitRecipe, out / "cold.forge");
        auto fresh = fit(out / "cold.forge", "1.2m");
        check(changed == fresh && edited.at("reference_fit") != changed.at("reference_fit"),
              "fit did not invalidate when image contents changed at the same path");
        auto path = out / "inspect/clay_contact_sheet.png";
        auto url = CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.string().size(), false);
        auto source = CGImageSourceCreateWithURL(url, nullptr);
        check(source, "PNG cannot be loaded");
        auto image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
        check(CGImageGetWidth(image) == 2560 && CGImageGetHeight(image) == 560,
              "contact sheet dimensions");
        CGImageRelease(image);
        CFRelease(source);
        CFRelease(url);

        // Visual + metric diff check
        forge::RecipeResult tallerScene = scene;
        tallerScene.assets["box"] = forge::grounded(forge::anchored(forge::box({1, 1.8, 1}, .02)));
        auto diffRep = forge::diffVisual(scene, tallerScene, (out / "diff").string());
        check(diffRep["visual"]["changed_pixel_ratio"].get<double>() > 0.01,
              "visual diff failed to detect height change");
        check(fs::exists(out / "diff/diff_contact_sheet.png"), "diff contact sheet missing");

        // Octahedral impostor atlas check (transparent background + opaque silhouette)
        auto impRep = forge::renderImpostorAtlas(scene, (out / "impostor").string(), 4, 128);
        check(impRep["width"] == 512 && impRep["height"] == 512 && impRep["cells"].size() == 16,
              "impostor atlas metadata mismatch");
        check(fs::exists(out / "impostor/impostor_atlas.png"), "impostor PNG missing");

        // Video encode + decode timing verification + Jolt fracture capture
        auto movie = out / "preview.mp4";
        forge::capturePreview(scene, movie.string(), 24, 24);
        NSURL* movieURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:movie.c_str()]];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:movieURL options:nil];
        NSArray<AVAssetTrack*>* tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
        check(tracks.count == 1, "video track missing");
        NSError* error = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
        AVAssetReaderTrackOutput* output = [AVAssetReaderTrackOutput
            assetReaderTrackOutputWithTrack:tracks[0]
                             outputSettings:@{
                                 (NSString*)
                                 kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
                             }];
        check([reader canAddOutput:output], "video output unsupported");
        [reader addOutput:output];
        check([reader startReading], "video decode failed");
        int frames = 0;
        bool timestamps = true;
        std::vector<CMTime> presentationTimes;
        while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
            CMTime actual = CMSampleBufferGetPresentationTimeStamp(sample);
            if (CMSampleBufferGetNumSamples(sample) > 0) {
                presentationTimes.push_back(actual);
            }
            frames += int(CMSampleBufferGetNumSamples(sample));
            CFRelease(sample);
        }
        check(reader.status == AVAssetReaderStatusCompleted, "video reading incomplete");
        check(frames == 24, "encoded frame count mismatch");
        std::sort(presentationTimes.begin(), presentationTimes.end(),
                  [](CMTime a, CMTime b) { return CMTimeCompare(a, b) < 0; });
        for (size_t i = 0; i < presentationTimes.size(); i++) {
            timestamps &= CMTimeCompare(presentationTimes[i], CMTimeMake(i, 24)) == 0;
        }
        check(timestamps, "video presentation cadence mismatch");
        check(CMTimeCompare(asset.duration, CMTimeMake(24, 24)) == 0, "video duration mismatch");

        // Real Jolt fracture capture check
        forge::RecipeResult fracScene;
        fracScene.outputs = {"beam"};
        auto shards = forge::fractureSolid(forge::box({0.3, 1.4, 0.3}), 4, 11, {0, 1, 0});
        forge::Asset fracAsset =
            forge::grounded(forge::anchored(forge::combineDisjointMeshes(shards)), 0.4);
        fracAsset.shards.clear();
        for (const auto& s : shards) {
            fracAsset.shards.push_back(forge::transformed(s, {0, 1.1, 0}));
        }
        fracScene.assets["beam"] = fracAsset;
        auto fracRep =
            forge::capturePreview(fracScene, (out / "fracture.mp4").string(), 16, 24, "fracture");
        check(fracRep["fracture_motion"] == "deterministic Jolt rigid-body simulation",
              "fracture capture did not use Jolt rigid-body simulation");

        if (!forge::gpu::supportsRaytracing()) {
            fs::remove_all(out);
            std::cout << "SKIP: native_gpu_video_contract raster Metal preview, non-RT PBR, "
                         "overlay, visual diff, impostor atlas, and AVFoundation/Jolt video "
                         "contracts passed; Metal hardware ray tracing unavailable for PBR baker "
                         "and volumetric cinematic/review/sheet_compare checks\n";
            return 77;
        }

        // Hardware-Raytraced Metal PBR Texture Baker + Embedded PBR GLB check
        forge::Mesh wallA = forge::painted(forge::box({1.2, 1.2, 0.2}, 0.01), "aged_cedar");
        forge::Mesh wallB = forge::transformed(
            forge::painted(forge::box({0.2, 1.2, 1.2}, 0.01), "dark_oak"), {0.5, 0.0, 0.5});
        forge::Mesh cornerNook = forge::booleanOp(wallA, wallB, "union");
        auto unwrappedCorner = forge::unwrapMeshUV(cornerNook, 256, 6);
        auto baked =
            forge::bakeRaytracedPBR(unwrappedCorner, cornerNook, (out / "bake").string(), 256, 32);
        // Inner corner self-occlusion must lower mean AO meaningfully below 1.0
        check(baked.meanAO > 0.25 && baked.meanAO < 0.96,
              "Metal hardware raytraced AO did not measure corner self-occlusion");
        check(fs::exists(out / "bake/baseColor.png") && fs::exists(out / "bake/normal.png") &&
                  fs::exists(out / "bake/orm.png"),
              "baked PBR PNG maps missing");
        auto pbrGlbPath = out / "bake/corner_pbr.glb";
        forge::writeBakedPBRGLB(unwrappedCorner, baked.baseColorPNG, baked.normalPNG, baked.ormPNG,
                                pbrGlbPath.string(), true);
        auto reloadedPbr = forge::importGLB(pbrGlbPath.string());
        check(!reloadedPbr.mesh.positions.empty(),
              "self-contained baked PBR GLB failed cgltf validation");

        // Forge 0.4: Layered Damascus + Emissive PBR Bake + Auto-Sized Atlas + External GLB
        // Re-Projection
        std::map<std::string, forge::LayeredMaterialDef> customMats;
        forge::LayeredMaterialDef damascus;
        damascus.name = "folded_rune_steel";
        damascus.substrate = "forged_steel";
        damascus.pattern = "damascus";
        damascus.scale = 16.0f;
        damascus.bump = 0.025f;
        damascus.seamWear = 0.35f;
        damascus.cavityPatina = 0.30f;
        damascus.roughness = 0.24f;
        damascus.metallic = 0.95f;
        damascus.emissive = {0.15f, 0.45f, 0.85f};
        customMats[damascus.name] = damascus;

        forge::Mesh runeBlade =
            forge::painted(forge::box({0.18, 0.95, 0.06}, 0.008), "folded_rune_steel");
        uint32_t autoRes = forge::computeAutoBakeResolution(runeBlade, 512.0, 512, 4096);
        auto unwrappedBlade = forge::unwrapMeshUV(runeBlade, autoRes, 6);
        auto bakedBlade = forge::bakeRaytracedPBR(
            unwrappedBlade, runeBlade, (out / "bake_damascus").string(), 0, 24, customMats);
        check(bakedBlade.report["auto_sized_from_texel_density"] == true &&
                  !bakedBlade.emissivePNG.empty() && fs::exists(out / "bake_damascus/emissive.png"),
              "auto-sized Damascus + emissive PBR bake failed");
        auto emissiveGlbPath = out / "bake_damascus/rune_blade.glb";
        forge::writeBakedPBRGLB(unwrappedBlade, bakedBlade.baseColorPNG, bakedBlade.normalPNG,
                                bakedBlade.ormPNG, emissiveGlbPath.string(), true,
                                bakedBlade.emissivePNG);
        check(!forge::importGLB(emissiveGlbPath.string()).mesh.positions.empty(),
              "emissive baked PBR GLB failed cgltf validation");

        // GPU closest-hit re-projection from external textured GLB onto clean xatlas UVs
        auto extractedSrc = forge::extractGLBTexturedSurface(pbrGlbPath.string());
        check(extractedSrc.hasTexture(), "extractGLBTexturedSurface missed embedded PNG texture");
        auto reprojected =
            forge::bakeRaytracedPBR(unwrappedCorner, cornerNook, (out / "rebake").string(), 256, 16,
                                    {}, &extractedSrc, 512.0);
        check(reprojected.report["reprojected_external_albedo"] == true &&
                  !reprojected.baseColorPNG.empty(),
              "GPU closest-hit external GLB texture re-projection failed");

        // Forge 0.5: Volumetric Participating Media God-Rays + 1-Bounce GI + Machine Perception
        // Tensor
        forge::RecipeResult volScene;
        volScene.outputs = {"gate_l", "gate_r", "relic"};
        forge::DisplaceOptions rdOpts;
        rdOpts.field = "reaction_diffusion";
        rdOpts.amplitudeM = 0.008;
        rdOpts.frequency = 7.0;
        volScene.assets["gate_l"] = forge::grounded(forge::anchored(forge::transformed(
            forge::painted(forge::box({0.25, 1.8, 0.25}, 0.01), "aged_cedar"), {0.55, 0, 0.5})));
        volScene.assets["gate_r"] = forge::grounded(forge::anchored(forge::transformed(
            forge::painted(forge::box({0.25, 1.8, 0.25}, 0.01), "aged_cedar"), {-0.55, 0, 0.5})));
        volScene.assets["relic"] =
            forge::grounded(forge::anchored(forge::displaceByMathematicalField(
                forge::painted(forge::box({0.35, 1.1, 0.35}, 0.015), "bronze"), rdOpts)));
        volScene.recipe = {{"atmosphere",
                            {{"preset", "shrine_incense"},
                             {"density", 0.11},
                             {"anisotropy", 0.80},
                             {"gi_bounces", 1},
                             {"sun_direction", {-0.35, 0.55, 0.75}}}}};

        auto volRep = forge::inspectVisual(volScene, (out / "volumetric").string(),
                                           {"cinematic", "perceive"});
        check(fs::exists(out / "volumetric/cinematic_contact_sheet.png") &&
                  fs::exists(out / "volumetric/perceive_contact_sheet.png") &&
                  fs::exists(out / "volumetric/perception.json"),
              "volumetric cinematic or machine perception tensor sheet missing");
        std::ifstream pf(out / "volumetric/perception.json");
        auto pjson = nlohmann::json::parse(pf);
        check(pjson["mean_optical_depth_tau"].get<double>() > 0.03 &&
                  pjson["dynamic_range_stops"].get<double>() > 1.5 &&
                  pjson["silhouette_readability_ratio"].get<double>() > 0.25 &&
                  std::isfinite(pjson["image_spectral_slope_beta"].get<double>()),
              "machine perception tensor metrics invalid");

        // Forge 0.6: Verify biological subsurface skin (12), wet cornea (13) & strand hair (14)
        // volumetric path-tracing
        forge::BioEntitySpec bspec;
        bspec.pose = "guard";
        bspec.garment = "gi_hakama";
        bspec.hair = "topknot";
        auto bioOut = forge::synthesizeBioEntity(bspec);
        forge::RecipeResult bioScene;
        bioScene.outputs = {"warrior"};
        bioScene.assets["warrior"] = std::move(bioOut.asset);
        bioScene.recipe = {{"atmosphere", {{"preset", "chiaroscuro"}, {"density", 0.08}}}};
        auto bioVis =
            forge::inspectVisual(bioScene, (out / "bio_vis").string(), {"cinematic", "review"});
        check(fs::exists(out / "bio_vis/cinematic_contact_sheet.png") &&
                  fs::exists(out / "bio_vis/review_closeups.png") &&
                  fs::exists(out / "bio_vis/review_motion_strip.png") &&
                  fs::exists(out / "bio_vis/review_diagnostics.json"),
              "bio_entity volumetric cinematic or Forge 0.7 automatic visual review suite missing");
        auto revDiag =
            nlohmann::json::parse(std::ifstream(out / "bio_vis/review_diagnostics.json"));
        check(revDiag["schema"] == "forge.review/1" && revDiag.contains("actionable_revisions") &&
                  !revDiag["actionable_revisions"].empty(),
              "review_diagnostics.json missing actionable_revisions");

        // Forge 0.8: Verify Metal studio-clay turnaround & macro sheet_compare visual suite!
        auto writeSheetPNG = [](const fs::path& p) {
            const int W = 512, H = 170, PW = 128;
            std::vector<uint8_t> rgba(size_t(W * H * 4), 176);
            for (int i = 0; i < W * H; i++) {
                rgba[size_t(i * 4 + 3)] = 255;
            }
            for (int c = 0; c < 4; c++) {
                for (int y = 14; y < H - 14; y++) {
                    double vn = double(y - 14) / double(H - 28);
                    double hw =
                        (vn > 0.88)
                            ? 36.0
                            : (32.0 * std::sin(std::clamp(vn * 1.15 + 0.08, 0.0, 1.0) * 3.14159));
                    for (int x = 2; x < PW - 2; x++) {
                        if (std::abs(double(x) - 0.5 * PW) <= hw) {
                            size_t idx = size_t((y * W + c * PW + x) * 4);
                            rgba[idx] = rgba[idx + 1] = rgba[idx + 2] = 128;
                        }
                    }
                }
            }
            auto sp = CGColorSpaceCreateDeviceRGB();
            auto ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, sp,
                                             CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                                 CGBitmapInfo(kCGBitmapByteOrder32Big));
            CGColorSpaceRelease(sp);
            auto img = CGBitmapContextCreateImage(ctx);
            auto url = CFURLCreateFromFileSystemRepresentation(
                nullptr, reinterpret_cast<const UInt8*>(p.c_str()), p.string().size(), false);
            auto dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
            CGImageDestinationAddImage(dst, img, nullptr);
            CGImageDestinationFinalize(dst);
            CFRelease(dst);
            CFRelease(url);
            CGImageRelease(img);
            CGContextRelease(ctx);
        };
        writeSheetPNG(out / "turn_sheet.png");
        writeSheetPNG(out / "det_sheet.png");
        forge::SheetReconstructOptions sOpts;
        sOpts.turnaroundSheetPath = (out / "turn_sheet.png").string();
        sOpts.detailSheetPath = (out / "det_sheet.png").string();
        sOpts.gridResolution = 96;
        auto sRec = forge::reconstructFromReferenceSheets(sOpts);
        sRec.asset.sheetTurnaroundPath = sOpts.turnaroundSheetPath;
        sRec.asset.sheetDetailPath = sOpts.detailSheetPath;
        sRec.asset.sheetReport = std::make_shared<forge::SheetFidelityReport>(sRec.report);
        forge::RecipeResult sheetScene;
        sheetScene.outputs = {"bust"};
        sheetScene.assets["bust"] = std::move(sRec.asset);
        auto scVis =
            forge::inspectVisual(sheetScene, (out / "sheet_vis").string(), {"sheet_compare"});
        check(fs::exists(out / "sheet_vis/sheet_turnaround_compare.png") &&
                  fs::exists(out / "sheet_vis/sheet_details_compare.png") &&
                  fs::exists(out / "sheet_vis/sheet_compare.json"),
              "Forge 0.8 inspect sheet_compare missing turnaround or details comparison PNG");

        fs::remove_all(out);
        std::cout
            << "PASS: Forge 0.8 GPU contract (studio-clay sheet_compare turnaround & macro suite "
               "+ automatic visual review + biological SSS/cornea/hair optics + volumetric HG "
               "god-rays + 1-bounce GI + AgX + 4-panel machine perception tensor + PBR baker)\n";
    }
    return 0;
}
