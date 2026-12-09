#include "forge/GLB.hpp"
#include "forge/GameWeight.hpp"
#include "forge/ReferenceReview.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
using namespace forge;

void require(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

ReviewCamera frontCamera(int size = 360) {
    ReviewCamera camera;
    camera.name = "front";
    camera.pixelsPerMeter = 240;
    camera.width = camera.height = size;
    camera.originX = camera.originY = size * .5;
    return camera;
}

// A wall panel, and the same panel with three raised bars across it.
Mesh panel() { return box({1.0, 1.0, .1}); }
Mesh barredPanel() {
    std::vector<Mesh> parts{panel()};
    for (double y : {-.28, 0.0, .28}) parts.push_back(transformed(box({.8, .07, .08}), {0, y, .07}));
    return combineDisjointMeshes(parts);
}

AgreementInputs inputsFor(const ReviewScene& scene, const ReviewCamera& camera) {
    const ReviewRaster raster = rasterizeReview(scene, camera);
    AgreementInputs in;
    in.width = camera.width;
    in.height = camera.height;
    in.pixelsPerMeter = camera.pixelsPerMeter;
    in.modelColorRGB = shadeReviewColor(scene, raster);
    for (Vec3 light : {Vec3{-.62, .35, .7}, Vec3{.62, .35, .7}, Vec3{0, .8, .6}, Vec3{0, -.6, .8}})
        in.modelClay.push_back(shadeReviewClay(scene, camera, raster, light));
    in.modelDepth = raster.depth;
    in.modelMask.resize(raster.tri.size());
    in.modelPart.resize(raster.tri.size());
    for (size_t i = 0; i < raster.tri.size(); ++i) {
        in.modelMask[i] = raster.tri[i] != 0xffffffffu;
        in.modelPart[i] = in.modelMask[i] ? scene.triangleMesh[raster.tri[i]] : uint16_t(0xffff);
    }
    in.partNames = scene.meshNames;
    return in;
}

std::vector<uint8_t> drawingOf(const ReviewScene& scene, const ReviewCamera& camera) {
    const ReviewRaster raster = rasterizeReview(scene, camera);
    const auto clay = shadeReviewClay(scene, camera, raster, {0, .8, .6});
    std::vector<uint8_t> rgba(clay.size() * 4, 255);
    for (size_t i = 0; i < clay.size(); ++i) rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = clay[i];
    return rgba;
}

void testSculptedPaintedAndMissing() {
    const ReviewCamera camera = frontCamera();
    const ReviewScene bars = reviewSceneFromMesh(barredPanel(), "bars");
    const ReviewScene flat = reviewSceneFromMesh(panel(), "flat");
    const auto drawing = drawingOf(bars, camera);
    const J regions = J::array({{{"name", "middle bar"}, {"rect_px", {60, 150, 300, 210}}}});

    // The drawn bars exist as shape.
    AgreementInputs sculpted = inputsFor(bars, camera);
    sculpted.drawingRGBA = drawing;
    std::vector<uint8_t> overlay;
    const J good = scoreReferenceAgreement(sculpted, {}, regions, &overlay);
    require(good["drawn_edge_px"].get<size_t>() > 500, "the drawing of the barred panel has too few edges to grade");
    require(good["sculpted_score"].get<double>() > .85, "bars that exist in the model must count as sculpted: " + good.dump());
    require(good["missing"].get<double>() < .1, "a matching model must not report missing edges");
    require(good["silhouette_iou"].get<double>() > .99, "the same model drawn twice must share one outline");
    require(good["regions"][0]["sculpted_score"].get<double>() > .85, "the named region must be graded on its own");
    require(overlay.size() == size_t(camera.width) * size_t(camera.height) * 3, "the verdict picture has the wrong size");

    // The bars are in the drawing but the model is a flat panel: the outline still agrees.
    AgreementInputs missing = inputsFor(flat, camera);
    missing.drawingRGBA = drawing;
    const J bad = scoreReferenceAgreement(missing, {}, regions);
    require(bad["silhouette_iou"].get<double>() > .95, "the flat panel must keep the outline that hides the fault");
    require(bad["missing"].get<double>() > .85, "bars absent from the model must count as missing: " + bad.dump());
    require(bad["sculpted_score"].get<double>() < .1, "a flat panel must not score as sculpted");

    // The flat panel with the bars painted onto it.
    AgreementInputs painted = inputsFor(flat, camera);
    painted.drawingRGBA = drawing;
    for (size_t i = 0; i < painted.modelMask.size(); ++i)
        if (painted.modelMask[i])
            for (int c = 0; c < 3; ++c) painted.modelColorRGB[i * 3 + size_t(c)] = drawing[i * 4 + size_t(c)];
    const J paint = scoreReferenceAgreement(painted, {}, regions);
    require(paint["painted_only"].get<double>() > .85, "bars that exist only as colour must count as painted only: " + paint.dump());
    require(paint["sculpted_score"].get<double>() < .1, "painted bars must not score as sculpted");
    require(paint["present_score"].get<double>() > .85, "painted bars are still present");
    require(paint["shading_edges"]["painted_only"].get<double>() > .85, "grey-on-grey painted bars are shading edges");

    // Shape the drawing never had is reported from the other side.
    AgreementInputs invented = inputsFor(bars, camera);
    invented.drawingRGBA = drawingOf(flat, camera);
    const J extra = scoreReferenceAgreement(invented, {});
    require(extra["model_shape_not_in_drawing"].get<double>() > .8, "bars the artist never drew must be reported: " + extra.dump());
}

void testCoverageAndRequests(const fs::path& work) {
    const ReviewScene cube = reviewSceneFromMesh(box({1, 1, 1}), "cube");
    const J one = reviewReferenceCoverageScene(cube, {frontCamera()}, (work / "coverage").string());
    require(std::abs(one["shown_squarely"].get<double>() - 1.0 / 6.0) < .02, "one drawing of a cube shows one face in six: " + one.dump());
    require(!one["requests"].empty(), "five unseen faces must produce requests for more drawings");
    require(one["guessed_after_requests"].get<double>() < .05, "the requested drawings must cover the cube");
    require(fs::exists(work / "coverage" / one["requests"][0]["guide_picture"].get<std::string>()), "each request needs its guide picture");
    const ReviewImage guide = loadReviewImage((work / "coverage" / one["requests"][0]["guide_picture"].get<std::string>()).string());
    bool orange = false;
    for (size_t i = 0; i < guide.rgba.size(); i += 4) orange = orange || (guide.rgba[i] > guide.rgba[i + 2] + 60);
    require(orange, "the guide picture must mark the undrawn surface");

    std::vector<ReviewCamera> six;
    const Vec3 directions[6] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
    for (const Vec3& d : directions) {
        ReviewCamera camera = frontCamera();
        camera.towardCamera = d;
        camera.up = std::abs(d.y) > .5 ? Vec3{0, 0, -1} : Vec3{0, 1, 0};
        six.push_back(camera);
    }
    const J all = reviewReferenceCoverageScene(cube, six, "");
    require(all["guessed"].get<double>() < .01 && all["requests"].empty(), "six drawings of a cube leave nothing to guess: " + all.dump());

    // A box hidden inside the cube is not outside surface and must not be asked for.
    const ReviewScene nested = reviewSceneFromMesh(combineDisjointMeshes({box({1, 1, 1}), box({.4, .4, .4})}), "nested");
    const J hidden = reviewReferenceCoverageScene(nested, six, "");
    require(hidden["guessed"].get<double>() < .01, "hidden inner surfaces must not count as guessed");
    require(hidden["outside_surface_m2"].get<double>() < 6.1, "hidden inner surfaces must not count as outside surface");
}

void testModelFileAndViewsFile(const fs::path& work) {
    fs::create_directories(work);
    const fs::path model = work / "bars.glb";
    writeMeshGLB(barredPanel(), model.string());
    const ReviewScene scene = loadReviewScene(model.string());
    require(scene.triangles.size() == barredPanel().triangles.size(), "the model file must load every triangle");
    const auto cameras = parseReviewCameras(J::parse(R"({"views":[
        {"name":"front","yaw_deg":0,"origin_px":[300,250],"pixels_per_meter":240,"crop_px":[120,70,480,430]},
        {"name":"side","yaw_deg":90,"origin_px":[180,180],"pixels_per_meter":240,"size_px":[360,360]}]})"));
    require(cameras.size() == 2 && cameras[0].width == 360 && cameras[0].originX == 180 && cameras[0].originY == 180,
            "crop_px must move the origin into the cropped view");
    require(std::abs(cameras[1].towardCamera.x - 1) < 1e-9 && std::abs(cameras[1].towardCamera.z) < 1e-9, "yaw 90 looks from +X");
}

// A lighter copy keeps its shape and outline, reaches its budget, and never touches the source.
void testGameWeight(const fs::path& work) {
    const fs::path source = work / "rounded.glb", lighter = work / "rounded-light.glb";
    std::vector<std::vector<double>> profile;
    for (int i = 0; i <= 40; ++i) {
        const double angle = -1.5707963 + 3.1415926 * i / 40.0;
        profile.push_back({.02 + .5 * std::cos(angle) * (1 + .15 * std::sin(angle * 6)), .5 * std::sin(angle)});
    }
    const Mesh rounded = revolve(profile, 96);
    writeMeshGLB(rounded, source.string());
    const auto sizeBefore = fs::file_size(source);
    const size_t before = rounded.triangles.size() / 3;
    require(before > 2000, "the test shape is too simple to reduce: " + std::to_string(before));
    GameWeightOptions options;
    options.triangles = before / 6;
    const J report = makeGameWeight(source.string(), lighter.string(), options);
    require(report["triangles"]["before"].get<size_t>() == before, "game-weight must count the source triangles");
    require(report["triangles"]["after"].get<size_t>() <= options.triangles + options.triangles / 10, "game-weight must reach its budget: " + report.dump());
    require(report["reached_budget"].get<bool>(), "game-weight must say it reached its budget");
    require(report["compared_from_8_sides"]["outline_match_worst"].get<double>() > .97, "the lighter copy must keep the outline: " + report.dump());
    require(report["compared_from_8_sides"]["surface_moved_mm_mean_worst_side"].get<double>() < 8, "the lighter copy must keep the shape: " + report.dump());
    require(fs::file_size(source) == sizeBefore, "the source file must not change");
    require(fs::file_size(lighter) < sizeBefore / 2, "the lighter copy must be smaller on disk");
    require(loadReviewScene(lighter.string()).triangles.size() / 3 == report["triangles"]["after"].get<size_t>(), "the lighter copy must load with the reported count");
    bool refused = false;
    try {
        makeGameWeight(source.string(), source.string(), options);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "game-weight must refuse to overwrite its source");

    // Regression guard: even if a source mesh contains a single inverted-winding triangle / pinch seam,
    // game-weight's 0-1 BFS orientation pass must NEVER flood an inverted sheet across half the body.
    Mesh pinched = rounded;
    std::swap(pinched.triangles[1], pinched.triangles[2]);
    const fs::path pinchedSrc = work / "rounded-pinched.glb", pinchedOut = work / "rounded-pinched-light.glb";
    writeMeshGLB(pinched, pinchedSrc.string());
    const J pRep = makeGameWeight(pinchedSrc.string(), pinchedOut.string(), options);
    require(pRep["ok"].get<bool>(), "pinched game-weight must succeed");
    const ReviewScene srcScene = loadReviewScene(source.string());
    const ReviewScene outScene = loadReviewScene(pinchedOut.string());
    auto signedVolume = [](const ReviewScene& sc) {
        double v = 0.0;
        for (size_t t = 0; t + 2 < sc.triangles.size(); t += 3) {
            const auto& a = sc.positions[sc.triangles[t]];
            const auto& b = sc.positions[sc.triangles[t + 1]];
            const auto& c = sc.positions[sc.triangles[t + 2]];
            v += (a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x)) / 6.0;
        }
        return v;
    };
    const double vSrc = signedVolume(srcScene), vOut = signedVolume(outScene);
    require(vSrc > 0.0 && vOut > vSrc * 0.90,
            "game-weight must preserve outward winding volume without flipping sheets (src=" +
                std::to_string(vSrc) + ", out=" + std::to_string(vOut) + ")");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-reference-review-test";
        fs::remove_all(work);
        fs::create_directories(work);
        testSculptedPaintedAndMissing();
        testCoverageAndRequests(work);
        testModelFileAndViewsFile(work);
        testGameWeight(work);
        std::cout << "PASS: reference_review_contract\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
