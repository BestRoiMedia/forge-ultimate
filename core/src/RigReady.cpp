#include "forge/RigReady.hpp"

#include "GlbEdit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace forge {
namespace {
using J = nlohmann::json;
using glbedit::Matrix;
double round3(double v) { return std::round(v * 1000) / 1000; }

struct Found {
    J checks = J::array();
    bool ok{true};
    double low[3]{1e30, 1e30, 1e30}, high[3]{-1e30, -1e30, -1e30};
};

void apply(const Matrix& m, const double* p, double* out) {
    for (int r = 0; r < 3; ++r) out[r] = m[size_t(r)] * p[0] + m[size_t(4 + r)] * p[1] + m[size_t(8 + r)] * p[2] + m[size_t(12 + r)];
}
bool isIdentity(const Matrix& m) {
    const Matrix none = glbedit::identity();
    for (size_t i = 0; i < 16; ++i)
        if (std::fabs(m[i] - none[i]) > 1e-6) return false;
    return true;
}
std::string plain(std::string name) {
    for (char& c : name)
        if (c == ' ' || c == '\t') c = '_';
    return name;
}

Found look(const glbedit::Editor& editor) {
    Found found;
    const J& json = editor.json;
    const std::vector<Matrix> world = editor.worldMatrices();
    const J meshes = json.value("meshes", J::array());
    const J nodes = json.value("nodes", J::array());
    J moved = J::array(), uneven = J::array(), notTriangles = J::array(), sharedMeshes = J::array();
    std::vector<std::array<double, 3>> points;
    std::map<std::string, int> names;
    J unnamed = J::array(), spaced = J::array();

    struct Instance {
        size_t mesh;
        int node;
    };
    std::vector<Instance> instances;
    std::map<size_t, int> meshUses;
    for (size_t n = 0; n < nodes.size(); ++n) {
        if (!nodes[n].contains("mesh")) continue;
        const size_t m = nodes[n]["mesh"].get<size_t>();
        if (m >= meshes.size()) continue;
        instances.push_back({m, int(n)});
        ++meshUses[m];
    }
    for (size_t m = 0; m < meshes.size(); ++m)
        if (!meshUses.count(m)) instances.push_back({m, -1});
    for (const auto& [m, uses] : meshUses)
        if (uses > 1) sharedMeshes.push_back(meshes[m].value("name", "mesh_" + std::to_string(m)));

    for (const Instance& inst : instances) {
        const size_t m = inst.mesh;
        const int node = inst.node;
        const Matrix toWorld = node >= 0 ? world[size_t(node)] : glbedit::identity();
        const std::string own = node >= 0 && nodes[size_t(node)].contains("name") ? nodes[size_t(node)]["name"].get<std::string>() : meshes[m].value("name", "");
        if (own.empty()) unnamed.push_back(m);
        else {
            ++names[own];
            if (plain(own) != own) spaced.push_back(own);
        }
        const bool skinned = node >= 0 && nodes[size_t(node)].contains("skin");
        if (!skinned && !isIdentity(toWorld)) {
            moved.push_back(own.empty() ? "mesh " + std::to_string(m) : own);
            double scale[3];
            for (int c = 0; c < 3; ++c) scale[c] = std::sqrt(toWorld[size_t(c * 4)] * toWorld[size_t(c * 4)] + toWorld[size_t(c * 4 + 1)] * toWorld[size_t(c * 4 + 1)] + toWorld[size_t(c * 4 + 2)] * toWorld[size_t(c * 4 + 2)]);
            if (std::fabs(scale[0] - scale[1]) > 1e-4 * scale[0] || std::fabs(scale[0] - scale[2]) > 1e-4 * scale[0]) uneven.push_back(own);
        }
        for (const auto& primitive : meshes[m].value("primitives", J::array())) {
            if (primitive.value("mode", 4) != 4) notTriangles.push_back(own);
            if (!primitive.contains("attributes") || !primitive["attributes"].contains("POSITION")) continue;
            const glbedit::Stream position = editor.read(primitive["attributes"]["POSITION"].get<size_t>());
            for (size_t v = 0; v < position.count; ++v) {
                const double p[3] = {position.at(v, 0), position.at(v, 1), position.at(v, 2)};
                double q[3];
                apply(skinned ? glbedit::identity() : toWorld, p, q);
                for (int k = 0; k < 3; ++k) found.low[k] = std::min(found.low[k], q[k]), found.high[k] = std::max(found.high[k], q[k]);
                points.push_back({q[0], q[1], q[2]});
            }
        }
    }
    if (points.empty()) throw std::invalid_argument("rig-ready: the file has no mesh");
    const double H = found.high[1] - found.low[1];
    auto add = [&](const std::string& name, bool ok, bool must, J what, const std::string& fix) {
        J item{{"check", name}, {"ok", ok}, {"found", std::move(what)}};
        if (!ok) item["fix"] = fix, item["must_fix"] = must;
        if (!ok && must) found.ok = false;
        found.checks.push_back(std::move(item));
    };
    add("no transform left on a part", moved.empty(), true, J{{"parts_with_a_transform", moved}, {"with_uneven_scale", uneven}},
        "Bake each part's move, turn and scale into its points (rig-ready --fix does). Other programs drop or misread a transform left on a mesh, and uneven scale breaks mirrored skinning.");
    add("real size", H > .05 && H < 6, false, J{{"height_m", round3(H)}}, "Models are in metres at their real size; scale the model before rigging.");
    add("stands on the floor", std::fabs(found.low[1]) <= .02 * H, true, J{{"lowest_point_m", round3(found.low[1])}},
        "Move the model so its lowest point is at height 0 (rig-ready --fix does).");
    const double middle = (found.low[0] + found.high[0]) / 2;
    add("in the middle", std::fabs(middle) <= .06 * H, false, J{{"off_centre_m", round3(middle)}},
        "Centre the model left to right on the origin, so one side can be mirrored onto the other (rig-ready --fix does when off-centre).");
    {
        // Feet point forward: what touches the floor reaches further to the front (+Z) than the shins above it.
        double feetFront = -1e30, shinFront = -1e30, feetBack = 1e30, shinBack = 1e30;
        for (const auto& p : points) {
            const double up = p[1] - found.low[1];
            if (up < .04 * H) feetFront = std::max(feetFront, p[2]), feetBack = std::min(feetBack, p[2]);
            else if (up > .12 * H && up < .25 * H) shinFront = std::max(shinFront, p[2]), shinBack = std::min(shinBack, p[2]);
        }
        const double forward = feetFront - shinFront, backward = shinBack - feetBack;
        const bool known = feetFront > -1e29 && shinFront > -1e29;
        const bool sideways = found.high[0] - found.low[0] < .8 * (found.high[2] - found.low[2]) && H > 1.5 * (found.high[0] - found.low[0]);
        add("faces front", (!known || forward >= backward - .01 * H) && !sideways, false, J{{"narrower_side_to_side_than_front_to_back", sideways}, {"feet_reach_past_the_shins_to_the_front_m", known ? J(round3(forward)) : J()}, {"to_the_back_m", known ? J(round3(backward)) : J()}},
            "The front of a model is +Z and up is +Y. This one looks turned round or lying on its side: turn it before rigging.");
    }
    J twice = J::array();
    for (const auto& [name, count] : names)
        if (count > 1) twice.push_back(name);
    add("every part named once", unnamed.empty() && twice.empty() && sharedMeshes.empty(), true,
        J{{"without_a_name", unnamed.size()}, {"used_more_than_once", twice}, {"shared_meshes", sharedMeshes}},
        "Give every part its own mesh and name (rig-ready --fix does). Tools pick parts by name; two parts with one name or sharing one mesh cannot be rigged apart.");
    add("plain names", spaced.empty(), false, J{{"names_with_spaces", spaced}}, "Use names without spaces (rig-ready --fix does); other programs cut a name at the space.");
    add("triangles only", notTriangles.empty(), true, J{{"parts_not_made_of_triangles", notTriangles}}, "Turn lines, points and strips into plain triangles before rigging.");
    const bool lights = json.contains("extensions") && json["extensions"].contains("KHR_lights_punctual");
    add("nothing but the model", !json.contains("cameras") && !lights, false, J{{"cameras", json.value("cameras", J::array()).size()}, {"lights", lights}},
        "Remove cameras and lights (rig-ready --fix does); only the model belongs in the file.");
    return found;
}
} // namespace

J checkRigReady(const std::string& modelGLB, const std::string& fixedPath) {
    glbedit::Editor editor(modelGLB);
    Found before = look(editor);
    J changed = J::array();
    std::string described = modelGLB;
    if (!fixedPath.empty()) {
        J& json = editor.json;
        const bool posed = json.contains("skins") || json.contains("animations");
        if (posed) changed.push_back("transforms left as they are: the model already has a skeleton or motion, which baking would break");
        else {
            // Unshare any mesh referenced by more than one node so baking each node's world
            // transform never collapses instanced parts (e.g. left/right shoulder pads) together.
            std::set<size_t> seenMeshes;
            size_t unshared = 0;
            if (json.contains("nodes")) {
                for (auto& node : json["nodes"]) {
                    if (!node.contains("mesh")) continue;
                    const size_t m = node["mesh"].get<size_t>();
                    if (!seenMeshes.insert(m).second) {
                        const size_t cloneIdx = json["meshes"].size();
                        json["meshes"].push_back(json["meshes"][m]);
                        node["mesh"] = cloneIdx;
                        ++unshared;
                    }
                }
            }
            if (unshared) changed.push_back(std::to_string(unshared) + " shared mesh instance(s) given their own mesh data");

            const std::vector<Matrix> world = editor.worldMatrices();
            const double H = before.high[1] - before.low[1];
            const double middle = (before.low[0] + before.high[0]) / 2;
            const bool recenterX = H > 1e-6 && std::fabs(middle) > .06 * H;
            std::map<std::pair<size_t, int>, size_t> done;
            std::map<std::pair<size_t, int>, glbedit::Stream> bakedNormalByKey;
            for (size_t m = 0; m < json["meshes"].size(); ++m) {
                const int node = glbedit::nodeOfMesh(json, m);
                Matrix w = node >= 0 ? world[size_t(node)] : glbedit::identity();
                w[13] -= before.low[1]; // feet on the floor
                if (recenterX) w[12] -= middle;
                // Directions turn with the inverse transpose, so uneven scale does not tilt them.
                const double a = w[0], b = w[4], c = w[8], d = w[1], e = w[5], f = w[9], g = w[2], h = w[6], i = w[10];
                const double cof[9] = {e * i - f * h, -(d * i - f * g), d * h - e * g, -(b * i - c * h), a * i - c * g, -(a * h - b * g), b * f - c * e, -(a * f - c * d), a * e - b * d};
                const double det = a * cof[0] + b * cof[1] + c * cof[2];
                if (det <= 0) throw std::invalid_argument("rig-ready: a part is mirrored (negative scale); un-mirror it in the program that made it");
                for (auto& primitive : json["meshes"][m]["primitives"]) {
                    const glbedit::Stream* bakedNormals = nullptr;
                    for (const char* name : {"POSITION", "NORMAL", "TANGENT"}) {
                        if (!primitive["attributes"].contains(name)) continue;
                        const size_t accessor = primitive["attributes"][name].get<size_t>();
                        const auto key = std::make_pair(accessor, node);
                        if (!done.count(key)) {
                            glbedit::Stream stream = editor.read(accessor);
                            for (size_t v = 0; v < stream.count; ++v) {
                                const double p[3] = {stream.at(v, 0), stream.at(v, 1), stream.at(v, 2)};
                                double q[3];
                                if (std::string(name) == "POSITION") apply(w, p, q);
                                else if (std::string(name) == "NORMAL") {
                                    for (int r = 0; r < 3; ++r) q[r] = cof[r] * p[0] + cof[3 + r] * p[1] + cof[6 + r] * p[2];
                                    const double size = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                                    if (size > 1e-12)
                                        for (double& value : q) value /= size;
                                } else {
                                    for (int r = 0; r < 3; ++r) q[r] = w[size_t(r)] * p[0] + w[size_t(4 + r)] * p[1] + w[size_t(8 + r)] * p[2];
                                    // Gram-Schmidt orthonormalize tangent against baked normal under uneven scale.
                                    if (bakedNormals && v < bakedNormals->count) {
                                        const double nx = bakedNormals->at(v, 0), ny = bakedNormals->at(v, 1), nz = bakedNormals->at(v, 2);
                                        const double ndott = nx * q[0] + ny * q[1] + nz * q[2];
                                        q[0] -= nx * ndott, q[1] -= ny * ndott, q[2] -= nz * ndott;
                                    }
                                    const double size = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                                    if (size > 1e-12)
                                        for (double& value : q) value /= size;
                                    else if (bakedNormals && v < bakedNormals->count) {
                                        const double nx = bakedNormals->at(v, 0), ny = bakedNormals->at(v, 1), nz = bakedNormals->at(v, 2);
                                        if (std::fabs(nx) < 0.9) q[0] = 0, q[1] = -nz, q[2] = ny;
                                        else q[0] = -nz, q[1] = 0, q[2] = nx;
                                        const double fallback = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                                        if (fallback > 1e-12)
                                            for (double& value : q) value /= fallback;
                                    }
                                }
                                for (int k = 0; k < 3; ++k) stream.at(v, k) = q[k];
                            }
                            done[key] = editor.add(stream, 34962, std::string(name) == "POSITION");
                            if (std::string(name) == "NORMAL") bakedNormalByKey[key] = std::move(stream);
                        }
                        primitive["attributes"][name] = done[key];
                        if (std::string(name) == "NORMAL") bakedNormals = &bakedNormalByKey.at(key);
                    }
                }
            }
            for (auto& node : json["nodes"]) node.erase("matrix"), node.erase("translation"), node.erase("rotation"), node.erase("scale");
            changed.push_back(recenterX ? "every part's move, turn and scale baked into its points, centred left-to-right, and set on the floor"
                                        : "every part's move, turn and scale baked into its points, and the model set on the floor");
        }
        std::set<std::string> used;
        size_t renamed = 0;
        for (size_t m = 0; m < json["meshes"].size(); ++m) {
            const int node = glbedit::nodeOfMesh(json, m);
            const std::string had = node >= 0 && json["nodes"][size_t(node)].contains("name") ? json["nodes"][size_t(node)]["name"].get<std::string>() : json["meshes"][m].value("name", "");
            std::string name = plain(had.empty() ? "part_" + std::to_string(m + 1) : had), unique = name;
            for (int n = 2; used.count(unique); ++n) unique = name + "_" + std::to_string(n);
            used.insert(unique);
            if (unique != had) ++renamed;
            json["meshes"][m]["name"] = unique;
            if (node >= 0) json["nodes"][size_t(node)]["name"] = unique;
        }
        if (renamed) changed.push_back(std::to_string(renamed) + " part name(s) made plain and unique");
        if (json.contains("cameras")) {
            json.erase("cameras");
            for (auto& node : json["nodes"]) node.erase("camera");
            changed.push_back("cameras removed");
        }
        if (json.contains("extensions") && json["extensions"].contains("KHR_lights_punctual")) {
            json["extensions"].erase("KHR_lights_punctual");
            for (auto& node : json["nodes"])
                if (node.contains("extensions")) node["extensions"].erase("KHR_lights_punctual");
            changed.push_back("lights removed");
        }
        editor.write(fixedPath);
        glbedit::Editor again(fixedPath);
        before = look(again);
        described = fixedPath;
    }
    J report{{"schema", "forge.rig-ready/1"}, {"ok", before.ok}, {"model", described}, {"checks", before.checks},
             {"size_m", {round3(before.high[0] - before.low[0]), round3(before.high[1] - before.low[1]), round3(before.high[2] - before.low[2])}}};
    if (!fixedPath.empty()) report["changed"] = changed;
    report["hint"] = before.ok ? "Ready to rig. A model with its arms held out from the body rigs far better than one with arms down: nothing has to be parted from the body afterwards."
                               : "Not ready: fix every check marked must_fix (rig-ready MODEL.glb --fix FIXED.glb does what needs no judgement), then check again.";
    return report;
}

} // namespace forge
