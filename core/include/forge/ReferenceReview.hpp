#pragma once
#include "forge/Core.hpp"
#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

// Independent grading of a finished model against the drawings it was built from.
//
// `reference-agreement` looks inside the outline: does each fold, tear and edge the artist drew
// exist as real shape in the model, exist only as paint in its texture, or not exist at all?
// `reference-coverage` finds the parts of the model's outside that no drawing shows, and lists
// the extra views that would show them.
//
// Both read a finished GLB and a views file. Neither changes the model. Rendering is a plain
// CPU depth buffer in the drawing's own pixel grid, so results do not depend on a GPU.
namespace forge {

// One calibrated orthographic drawing. Screen-right is `up x towardCamera`; pixel Y grows down.
struct ReviewCamera {
    std::string name;
    Vec3 towardCamera{0, 0, 1};
    Vec3 up{0, 1, 0};
    double originX{}, originY{}; // pixel that shows world (0,0,0), inside this camera's image
    double pixelsPerMeter{400};
    int width{}, height{};
};

struct ReviewTexture {
    int width{}, height{};
    std::vector<uint8_t> rgba; // sRGB, straight alpha
};

struct ReviewSurfaceMap {
    int image{-1}, uv{}, wrapS{10497}, wrapT{10497};
    bool nearest{};
    double rotation{};
    std::array<double, 2> scale{1, 1}, offset{};
};

struct ReviewSurfaceLighting {
    double roughness{1}, metalness{1}, specular{1}, ior{1.5};
    std::array<double, 3> specularColor{1, 1, 1};
    ReviewSurfaceMap roughMetal, specularStrength, specularTint;
};

struct ReviewMaterial {
    std::string name;
    std::array<float, 4> factor{1, 1, 1, 1}; // linear
    int texture{-1};
    int texcoord{0};
    int normalTexture{-1}; // tangent-space normal map, when the material has one
    ReviewSurfaceLighting lighting;
};

struct ReviewScene {
    std::vector<Vec3> positions; // world metres
    std::vector<Vec3> normals;
    std::vector<std::array<float, 2>> uv0, uv1;
    std::vector<std::array<float, 3>> colors; // linear; empty when no mesh has vertex colours
    std::vector<std::array<float, 4>> tangents; // one per position (w is the handedness); all zero where a part has none
    std::vector<uint32_t> triangles;
    std::vector<uint16_t> triangleMesh;
    std::vector<int> triangleMaterial; // -1: plain grey
    std::vector<std::string> meshNames;
    std::vector<ReviewMaterial> materials;
    std::vector<ReviewTexture> textures;
};

struct ReviewRaster {
    int width{}, height{};
    std::vector<float> depth;    // metres along towardCamera; larger is nearer
    std::vector<uint32_t> tri;   // 0xffffffff where nothing was drawn
    std::vector<float> bary;     // two weights per pixel (third is 1 - a - b)
    bool covered(int x, int y) const { return tri[size_t(y) * size_t(width) + size_t(x)] != 0xffffffffu; }
};

// Every mesh in the GLB's default scene, in world space, in its rest pose.
ReviewScene loadReviewScene(const std::string& glbPath);
ReviewScene loadReviewScene(const std::string& glbPath, bool surfaceLighting);
// The same scene with one of its animations sampled at several times. `positions[i]` and
// `normals[i]` replace the scene's own for `times[i]`. Skinning is applied; animation -1 gives
// the rest pose only.
struct ReviewPoses {
    ReviewScene scene;
    std::vector<std::vector<Vec3>> positions, normals;
    std::vector<std::string> animations;
    std::string name;
    double durationSeconds{};
};
ReviewPoses loadReviewPoses(const std::string& glbPath, int animation, const std::vector<double>& times);
ReviewPoses loadReviewPoses(const std::string& glbPath, int animation, const std::vector<double>& times, bool surfaceLighting);
// A scene from one untextured mesh (tests, and models built in memory).
ReviewScene reviewSceneFromMesh(const Mesh& mesh, const std::string& name = "mesh");
ReviewRaster rasterizeReview(const ReviewScene& scene, const ReviewCamera& camera);
// Matte grey clay under one light given in camera space (x right, y up, z toward the camera),
// as 8-bit grey. Empty pixels are 255.
std::vector<uint8_t> shadeReviewClay(const ReviewScene& scene, const ReviewCamera& camera,
                                     const ReviewRaster& raster, Vec3 lightCameraSpace);
// The model's own colour with no lighting, RGB 8-bit sRGB. Empty pixels are white.
std::vector<uint8_t> shadeReviewColor(const ReviewScene& scene, const ReviewRaster& raster);

// A plain picture of a model from any side, for looking at: grey clay, unlit/lit colour, or direct PBR under a chosen key light.
struct ReviewPictureOptions {
    double yawDeg{0}, pitchDeg{0}; // 0 looks at the front (+Z); 90 at the model's left (+X)
    std::optional<Vec3> centre;    // middle of the picture, world metres; the model's middle when unset
    double widthM{0};              // width of the picture in metres; 0 fits the whole model
    int width{900}, height{1100};
    bool clay{true};
    bool normalMaps{false}; // shade with each material's normal map, as a game engine would
    bool directPBR{false};  // shade physical glTF roughness, metalness, KHR_materials_specular and cast shadows
    Vec3 keyCamera{-.45, .55, .7};
};
ReviewCamera reviewPictureCamera(const ReviewScene& scene, const ReviewPictureOptions& options);
std::vector<uint8_t> renderReviewPicture(const ReviewScene& scene, const ReviewPictureOptions& options); // RGB
void writeReviewPNG(const std::string& path, int width, int height, int channels, const std::vector<uint8_t>& samples);

struct ReviewImage {
    int width{}, height{};
    std::vector<uint8_t> rgba; // sRGB, straight alpha
};
ReviewImage loadReviewImage(const std::string& path);
bool decodeReviewImage(const uint8_t* bytes, size_t size, ReviewImage& out);

struct AgreementOptions {
    double tolerancePx{6};     // how far a drawn edge may sit from the model's edge
    double edgeSigmaPx{1.5};   // blur before edges are found
    double edgeThreshold{.07}; // contrast per pixel that counts as an edge: change / (brightness + 0.1)
    double chromaThreshold{.02};
    int bands{8};
};

// What became of every drawn edge inside the outline of one view.
struct EdgeTally {
    size_t drawn{}, sculpted{}, paintedOnly{}, missing{};
    size_t drawnForm{}, formSculpted{}, formPaintedOnly{}; // edges drawn as light and shade only
    double chanceSculpted{}, chancePainted{};              // what unrelated edges would score
    nlohmann::json json() const;
};

struct AgreementInputs {
    int width{}, height{};
    std::vector<uint8_t> drawingRGBA;   // the artist's view
    std::vector<uint8_t> modelColorRGB; // model colour, unlit
    std::vector<std::vector<uint8_t>> modelClay; // same view under several lights
    std::vector<float> modelDepth;
    std::vector<uint8_t> modelMask;
    std::vector<uint16_t> modelPart; // per pixel, 0xffff outside the model
    std::vector<std::string> partNames;
    double pixelsPerMeter{400};
};

// The scoring itself, on images that are already lined up. `overlay`, when given, receives an
// RGB picture: drawn edges in green (sculpted), amber (painted only) or red (missing), and
// model edges that nothing in the drawing explains in blue.
nlohmann::json scoreReferenceAgreement(const AgreementInputs& inputs, const AgreementOptions& options,
                                       const nlohmann::json& regions = nlohmann::json::array(),
                                       std::vector<uint8_t>* overlay = nullptr);

// Full check: reads the model and the views file, writes pictures and `agreement.json` into
// `outDirectory`, returns the report.
nlohmann::json reviewReferenceAgreement(const std::string& glbPath, const nlohmann::json& views,
                                        const std::string& baseDirectory, const std::string& outDirectory,
                                        const AgreementOptions& options = {});

struct CoverageOptions {
    int maxRequests{6};
    double wellSeenCosine{.35};   // a surface turned more than about 70 degrees away is "grazing"
    double searchPixelsPerMeter{0}; // 0 picks from the model size
    double stopAtFraction{.9};    // stop asking once this much of the gap would be shown
};
nlohmann::json reviewReferenceCoverage(const std::string& glbPath, const nlohmann::json& views,
                                       const std::string& baseDirectory, const std::string& outDirectory,
                                       const CoverageOptions& options = {});
nlohmann::json reviewReferenceCoverageScene(const ReviewScene& scene, const std::vector<ReviewCamera>& cameras,
                                            const std::string& outDirectory, const CoverageOptions& options = {});

// Reads `views` from a views file: either {"views":[...]} with per-view "image", optional
// "crop_px":[x0,y0,x1,y1], "origin_px", "pixels_per_meter" and "yaw_deg" or "toward_camera"/"up".
std::vector<ReviewCamera> parseReviewCameras(const nlohmann::json& views);

// One view of a views file with its drawing cut out of the sheet.
struct ReviewView {
    ReviewCamera camera;
    std::vector<uint8_t> rgba; // empty when the view has no image
    int cropX{}, cropY{};
};
std::vector<ReviewView> loadReviewViews(const nlohmann::json& document, const std::string& baseDirectory, bool needImages);
// For each view, which traced prop (the views file's "props") each pixel belongs to, or -1.
// A pixel belongs to a prop where its traced outline covers it (the smaller outline wins where
// two overlap) and where the prop's own part is what the model shows there, widened by `reachPx`.
// A drawing's pixels inside a prop are evidence about that prop only: sampling them for any
// other part paints or engraves a ghost of the prop onto it.
std::vector<std::vector<int16_t>> reviewPropOwners(const nlohmann::json& document, const std::vector<ReviewView>& views, const ReviewScene* scene,
                                                   std::vector<std::string>& names, int reachPx = 4);
// For each pixel, the depth of the nearest thing to the camera within `reachPx` of it (very
// negative where nothing is). A point well behind this is next to the edge of something in front
// of it (a hand over a hip). The model never lines up with the drawing to the pixel, so there the
// drawing may be showing the thing in front; such a point takes its colour from another view.
// Pixels marked in `ignore` (traced props, which have their own rule) do not count as something in front.
std::vector<float> reviewNearestNearby(const ReviewRaster& raster, int width, int height, int reachPx = 7, const std::vector<int16_t>* ignore = nullptr);
// Which pixels of a drawing are the figure: opaque, and unlike the page colour round the border.
std::vector<uint8_t> reviewDrawnFigure(const std::vector<uint8_t>& rgba, int width, int height);

// `forge-ultimate reference-agreement ...` and `reference-coverage ...`. Returns nothing when
// the command is not one of these.
std::optional<int> referenceReviewCommand(int argc, char** argv);
} // namespace forge
