// Private implementation included by ReferenceHull.cpp inside namespace forge.
namespace materialregion {
using Point = std::array<double, 2>;

inline bool inside(const std::vector<Point> &polygon, double x, double y) {
    bool odd = false;
    for (size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
        const auto &a = polygon[i];
        const auto &b = polygon[j];
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) odd = !odd;
    }
    return odd;
}

struct Values {
    std::optional<double> rough, metal;
};
inline Values values(const J &spec) {
    Values v;
    if (spec.contains("material")) {
        static const std::map<std::string, double> rough{{"metal", .4}, {"wood", .62}, {"leather", .55}, {"cloth", .92},
                                                         {"skin", .65}, {"bone", .5},  {"horn", .5},     {"shell", .5}};
        const auto name = spec.at("material").get<std::string>();
        auto it = rough.find(name);
        if (it == rough.end()) throw std::invalid_argument("unknown named material " + name);
        v.rough = it->second;
        v.metal = name == "metal" ? 1. : 0.;
    }
    if (spec.contains("roughness")) v.rough = spec.at("roughness").get<double>();
    if (spec.contains("metallic")) v.metal = spec.at("metallic").get<double>();
    if (!v.rough && !v.metal) throw std::invalid_argument("a material region needs a material, roughness or metallic");
    for (const auto n : {v.metal, v.rough})
        if (n && (!std::isfinite(*n) || *n < 0 || *n > 1)) throw std::invalid_argument("material region values must be between 0 and 1");
    return v;
}

struct Atlas {
    int material{}, texture{}, source{}, uvSet{};
    ReviewImage decoded;
    std::vector<uint8_t> marked;
    bool changed{};
};
inline Atlas readAtlas(glbedit::Editor &editor, int mat) {
    const J &json = editor.json;
    const J &pbr = json.at("materials").at(mat).at("pbrMetallicRoughness");
    if (!pbr.contains("metallicRoughnessTexture")) throw std::invalid_argument("material region needs an existing metallic/roughness atlas");
    const J &binding = pbr.at("metallicRoughnessTexture");
    Atlas a;
    a.material = mat;
    a.texture = binding.at("index");
    a.uvSet = binding.value("texCoord", 0);
    if (a.uvSet < 0 || a.uvSet > 1 || (binding.contains("extensions") && binding.at("extensions").contains("KHR_texture_transform")))
        throw std::invalid_argument("material regions support untransformed UV0/UV1 atlases");
    a.source = json.at("textures").at(a.texture).at("source");
    auto png = editor.imageBytes(a.source);
    if (!decodeReviewImage(png.data(), png.size(), a.decoded)) throw std::invalid_argument("cannot decode metallic/roughness texture");
    a.marked.resize(size_t(a.decoded.width) * a.decoded.height);
    return a;
}

inline std::optional<uint8_t> channel(std::optional<double> value, double factor) {
    if (!value) return {};
    if (factor <= 0 && *value == 0) return {};
    if (factor <= 0 || *value > factor + 1e-7)
        throw std::invalid_argument("requested regional surface value exceeds its global glTF material factor");
    return uint8_t(std::lround(std::clamp(*value / factor, 0., 1.) * 255));
}
inline void select(Atlas &a, const ReviewScene &scene, uint32_t tri, double u, double v) {
    const auto &uv = a.uvSet == 0 ? scene.uv0 : scene.uv1;
    if (uv.empty()) throw std::invalid_argument("material region needs the texture's UV set on its mesh");
    const auto &p = uv[scene.triangles[3 * tri]], &q = uv[scene.triangles[3 * tri + 1]], &r = uv[scene.triangles[3 * tri + 2]];
    const double x = (p[0] * u + q[0] * v + r[0] * (1 - u - v)) * a.decoded.width;
    const double y = (p[1] * u + q[1] * v + r[1] * (1 - u - v)) * a.decoded.height;
    if (x < -.01 || x > a.decoded.width + .01 || y < -.01 || y > a.decoded.height + .01)
        throw std::invalid_argument("material regions need a non-repeating UV atlas");
    const int ix = std::clamp(int(std::floor(x)), 0, a.decoded.width - 1), iy = std::clamp(int(std::floor(y)), 0, a.decoded.height - 1);
    a.marked[size_t(iy) * a.decoded.width + ix] = 1;
}
} // namespace materialregion
nlohmann::json applyReferenceMaterialRegions(const std::string &inputPath, const nlohmann::json &document, const std::string &base,
                                             const std::string &outputPath) {
    using namespace materialregion;
    glbedit::Editor editor(inputPath);
    const auto scene = loadReviewScene(inputPath);
    const auto views = loadReviewViews(document, base, false);
    if (!document.contains("material_regions") || !document.at("material_regions").is_array())
        throw std::invalid_argument("reference material pass needs the material_regions array");
    // The review renderer compacts used material IDs, while exported glTFs can keep
    // unused earlier materials. Follow the same default-scene order to preserve the
    // primitive's actual glTF binding, including materials shared by several meshes.
    const auto &sourceJson = editor.json;
    std::vector<int> sourceMaterials;
    std::vector<std::string> sourceMeshNames;
    auto visit = [&](auto &&self, int nodeId) -> void {
        const auto &node = sourceJson.at("nodes").at(nodeId);
        if (node.contains("mesh")) {
            const auto &m = sourceJson.at("meshes").at(node.at("mesh").get<int>());
            sourceMeshNames.push_back(m.value("name", node.value("name", std::string("mesh"))));
            for (const auto &prim : m.at("primitives")) {
                if (prim.value("mode", 4) != 4 || !prim.at("attributes").contains("POSITION")) continue;
                const int acc = prim.contains("indices") ? prim.at("indices").get<int>() : prim.at("attributes").at("POSITION").get<int>();
                size_t n = sourceJson.at("accessors").at(acc).at("count").get<size_t>() / 3;
                sourceMaterials.insert(sourceMaterials.end(), n, prim.value("material", -1));
            }
        }
        for (const auto &child : node.value("children", J::array()))
            self(self, child.get<int>());
    };
    for (const auto &root : sourceJson.at("scenes").at(sourceJson.value("scene", 0)).at("nodes"))
        visit(visit, root.get<int>());
    if (sourceMaterials.size() != scene.triangleMaterial.size() || sourceMeshNames.size() != scene.meshNames.size())
        throw std::invalid_argument("review scene topology does not match its source glTF");
    std::map<std::pair<std::string, int>, Atlas> atlases;
    J reports = J::array();
    for (const auto &reg : document.at("material_regions")) {
        const std::string mesh = reg.at("mesh"), label = reg.at("name");
        const auto val = values(reg);
        if (std::find(sourceMeshNames.begin(), sourceMeshNames.end(), mesh) == sourceMeshNames.end())
            throw std::invalid_argument("unknown material region mesh " + mesh);
        if (!reg.at("views").is_array() || reg.at("views").empty())
            throw std::invalid_argument("material region needs a visible source polygon");
        for (auto &[id, a] : atlases)
            std::fill(a.marked.begin(), a.marked.end(), 0);
        for (const auto &obs : reg.at("views")) {
            const std::string name = obs.at("view");
            auto vi = std::find_if(views.begin(), views.end(), [&](const ReviewView &v) { return v.camera.name == name; });
            if (vi == views.end()) throw std::invalid_argument("unknown material region view " + name);
            const auto &cam = vi->camera;
            auto poly = obs.at("polygon_px").get<std::vector<Point>>();
            if (poly.size() < 3) throw std::invalid_argument("material region polygon needs at least 3 points");
            double left = cam.width, top = cam.height, right = 0, bottom = 0;
            for (auto &p : poly) {
                p[0] -= vi->cropX;
                p[1] -= vi->cropY;
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || p[0] < 0 || p[0] > cam.width || p[1] < 0 || p[1] > cam.height)
                    throw std::invalid_argument("material region polygon is outside its calibrated view");
                left = std::min(left, p[0]);
                right = std::max(right, p[0]);
                top = std::min(top, p[1]);
                bottom = std::max(bottom, p[1]);
            }
            const int x0 = int(std::floor(left)), y0 = int(std::floor(top)), x1 = int(std::ceil(right)), y1 = int(std::ceil(bottom));
            if (x1 <= x0 || y1 <= y0) throw std::invalid_argument("material region polygon has zero extent");
            // Exact source-pixel samples include each visible texel hit. Rasterize only the
            // confirmed bounding box, with depth tests against the entire assembled mesh.
            std::set<uint32_t> visible;
            const auto toward = normalized(cam.towardCamera), screenRight = normalized(cross(cam.up, toward)),
                       up = normalized(cross(toward, screenRight));
            auto crop = cam;
            crop.originX -= x0;
            crop.originY -= y0;
            crop.width = x1 - x0;
            crop.height = y1 - y0;
            const auto raster = rasterizeReview(scene, crop);
            auto atlasFor = [&](uint32_t t) -> Atlas & {
                int m = sourceMaterials.at(t);
                if (m < 0) throw std::invalid_argument("material region mesh has no material");
                const auto key = std::make_pair(mesh, m);
                if (!atlases.count(key)) atlases.emplace(key, readAtlas(editor, m));
                return atlases.at(key);
            };
            for (int y = 0; y < crop.height; ++y)
                for (int x = 0; x < crop.width; ++x) {
                    const size_t i = size_t(y) * crop.width + x;
                    const auto t = raster.tri[i];
                    if (t == UINT32_MAX || sourceMeshNames[scene.triangleMesh[t]] != mesh || !inside(poly, x0 + x + .5, y0 + y + .5)) continue;
                    visible.insert(t);
                    select(atlasFor(t), scene, t, raster.bary[2 * i], raster.bary[2 * i + 1]);
                }
            // Fill every texel on each visible triangle at native atlas resolution, even when
            // a source pixel spans many UV texels. Verify the calibrated occlusion depth at
            // each sample to keep a cheek polygon from marking the far side of the head.
            for (uint32_t t : visible) {
                Atlas &a = atlasFor(t);
                const auto &uv = a.uvSet == 0 ? scene.uv0 : scene.uv1;
                const auto i = scene.triangles[3 * t], j = scene.triangles[3 * t + 1], k = scene.triangles[3 * t + 2];
                const double ax = uv.at(i)[0] * a.decoded.width, ay = uv[i][1] * a.decoded.height;
                const double bx = uv[j][0] * a.decoded.width, by = uv[j][1] * a.decoded.height;
                const double cx = uv[k][0] * a.decoded.width, cy = uv[k][1] * a.decoded.height;
                const double det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                if (std::fabs(det) < 1e-10) continue;
                for (int y = std::max(0, int(std::floor(std::min({ay, by, cy}))));
                     y < std::min(a.decoded.height, int(std::ceil(std::max({ay, by, cy})))); ++y)
                    for (int x = std::max(0, int(std::floor(std::min({ax, bx, cx}))));
                         x < std::min(a.decoded.width, int(std::ceil(std::max({ax, bx, cx})))); ++x) {
                        const double u = ((bx - x - .5) * (cy - y - .5) - (by - y - .5) * (cx - x - .5)) / det;
                        const double v = ((cx - x - .5) * (ay - y - .5) - (cy - y - .5) * (ax - x - .5)) / det;
                        if (u < 0 || v < 0 || u + v > 1) continue;
                        const auto at = scene.positions[i] * u + scene.positions[j] * v + scene.positions[k] * (1 - u - v);
                        const double sx = cam.originX + dot(at, screenRight), sy = cam.originY - dot(at, up);
                        if (!inside(poly, sx, sy)) continue;
                        const int ix = int(std::floor(sx)) - x0, iy = int(std::floor(sy)) - y0;
                        if (ix < 0 || iy < 0 || ix >= crop.width || iy >= crop.height) continue;
                        size_t pixel = size_t(iy) * crop.width + ix;
                        auto other = raster.tri[pixel];
                        if (other == UINT32_MAX || sourceMeshNames[scene.triangleMesh[other]] != mesh) continue;
                        if (other != t && std::abs(raster.depth[pixel] - dot(at, toward)) > 1.5 / cam.pixelsPerMeter) continue;
                        a.marked[size_t(y) * a.decoded.width + x] = 1;
                    }
            }
        }
        size_t selected = 0, changed = 0;
        for (auto &[key, a] : atlases)
            if (key.first == mesh) {
                const auto &pbr = editor.json.at("materials").at(a.material).at("pbrMetallicRoughness");
                const auto rough = channel(val.rough, pbr.value("roughnessFactor", 1.)),
                           metal = channel(val.metal, pbr.value("metallicFactor", 1.));
                for (size_t i = 0; i < a.marked.size(); ++i)
                    if (a.marked[i]) {
                        ++selected;
                        auto *p = &a.decoded.rgba[i * 4];
                        if ((rough && p[1] != *rough) || (metal && p[2] != *metal)) {
                            ++changed;
                            a.changed = true;
                        }
                        if (rough) p[1] = *rough;
                        if (metal) p[2] = *metal;
                    }
            }
        if (!selected) throw std::invalid_argument("material region has no visible textured pixels on " + mesh + ": " + label);
        reports.push_back({{"name", label}, {"mesh", mesh}, {"selected_texels", selected}, {"changed_texels", changed}});
    }
    auto &json = editor.json;
    for (auto &[key, a] : atlases)
        if (a.changed) {
            // Give this mesh its own edited material binding, even when another part uses the
            // same original atlas. All other bindings and all vertex streams remain identical.
            auto im = json.at("images").at(a.source);
            json["images"].push_back(im);
            const size_t image = json.at("images").size() - 1;
            editor.replaceImage(image, detail::png(a.decoded.width, a.decoded.height, 4, 8, a.decoded.rgba), "image/png");
            auto tex = json.at("textures").at(a.texture);
            tex["source"] = image;
            json["textures"].push_back(tex);
            auto mat = json.at("materials").at(a.material);
            mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] = json["textures"].size() - 1;
            json["materials"].push_back(mat);
            for (auto &m : json["meshes"])
                if (m.value("name", std::string()) == key.first)
                    for (auto &prim : m.at("primitives"))
                        if (prim.value("material", -1) == a.material) prim["material"] = json["materials"].size() - 1;
        }
    editor.write(outputPath);
    return {{"schema", "forge.reference-material-regions/1"}, {"ok", true}, {"output", outputPath}, {"regions", reports}};
}
