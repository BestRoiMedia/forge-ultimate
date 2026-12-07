#include "forge/blender/Multires.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace forge::blender {
namespace {
using J = nlohmann::json;
double r3(double v) { return std::round(v * 1000.0) / 1000.0; }
std::string deltaName(const std::string& n) { return "sculpt_layer:" + n; }
std::string startName(const std::string& n) { return "sculpt_layer_start:" + n; }

std::shared_ptr<ForgeMeshExtras> extrasCopy(const ForgeMesh& m) {
    return m.extras ? std::make_shared<ForgeMeshExtras>(*m.extras) : std::make_shared<ForgeMeshExtras>();
}
void eraseAttr(ForgeMesh& m, const std::string& name) { m.attributes.erase(ForgeMesh::attrKey(AttrDomain::Point, name)); }

J layerInfo(const ForgeMesh& m, const std::string& name, const J& meta) {
    double mx = 0.0, sum = 0.0;
    size_t moved = 0;
    if (const auto* d = m.findAttribute(AttrDomain::Point, deltaName(name)))
        for (size_t i = 0; i + 2 < d->fdata.size(); i += 3) {
            const double l = std::sqrt(d->fdata[i] * d->fdata[i] + d->fdata[i + 1] * d->fdata[i + 1] + d->fdata[i + 2] * d->fdata[i + 2]) * 1000.0;
            mx = std::max(mx, l);
            sum += l;
            if (l > 0.01) ++moved;
        }
    return {{"name", name},
            {"intensity", meta.value("intensity", 1.0)},
            {"recording", meta.value("recording", false)},
            {"max_mm", r3(mx)},
            {"points_moved", moved},
            {"mean_mm_of_moved", moved ? r3(sum / double(moved)) : 0.0}};
}
} // namespace

J sculptLayer(ForgeMesh& mesh, const std::string& action, const std::string& name, double value) {
    auto ext = extrasCopy(mesh);
    J& layers = ext->meta["sculpt_layers"];
    if (!layers.is_object()) layers = J::object();
    const size_t n = mesh.numPoints();
    J rep = {{"schema", "forge.sculpt-layer/1"}, {"action", action}, {"layer", name}};
    auto need = [&](bool exists) {
        if (name.empty()) throw std::invalid_argument("sculpt-layer " + action + " needs a layer name");
        if (exists && !layers.contains(name)) throw std::invalid_argument("sculpt-layer: no layer named '" + name + "'");
    };
    if (action == "begin") {
        need(false);
        if (layers.contains(name) && !layers[name].value("recording", false))
            throw std::invalid_argument("sculpt-layer begin: '" + name + "' exists; bake or delete it first");
        AttributeLayer& s = mesh.ensureAttribute(AttrDomain::Point, startName(name), AttrType::Vec3);
        for (size_t i = 0; i < n; ++i) {
            s.fdata[3 * i] = mesh.positions[i].x;
            s.fdata[3 * i + 1] = mesh.positions[i].y;
            s.fdata[3 * i + 2] = mesh.positions[i].z;
        }
        layers[name] = {{"intensity", 1.0}, {"recording", true}};
    } else if (action == "end") {
        need(true);
        const auto* s = mesh.findAttribute(AttrDomain::Point, startName(name));
        if (!layers[name].value("recording", false) || !s) throw std::invalid_argument("sculpt-layer end: '" + name + "' is not recording");
        if (s->fdata.size() != 3 * n)
            throw std::invalid_argument("sculpt-layer end: the point count changed while recording (a tool changed topology); delete the layer");
        AttributeLayer& d = mesh.ensureAttribute(AttrDomain::Point, deltaName(name), AttrType::Vec3);
        for (size_t i = 0; i < n; ++i) {
            d.fdata[3 * i] = mesh.positions[i].x - s->fdata[3 * i];
            d.fdata[3 * i + 1] = mesh.positions[i].y - s->fdata[3 * i + 1];
            d.fdata[3 * i + 2] = mesh.positions[i].z - s->fdata[3 * i + 2];
        }
        eraseAttr(mesh, startName(name));
        layers[name] = {{"intensity", 1.0}, {"recording", false}};
    } else if (action == "set" || action == "delete" || action == "bake") {
        need(true);
        if (layers[name].value("recording", false)) throw std::invalid_argument("sculpt-layer " + action + ": end '" + name + "' first");
        const auto* d = mesh.findAttribute(AttrDomain::Point, deltaName(name));
        if (!d || d->fdata.size() != 3 * n) throw std::invalid_argument("sculpt-layer: layer '" + name + "' does not fit this mesh");
        const double old = layers[name].value("intensity", 1.0);
        const double target = action == "set" ? value : (action == "delete" ? 0.0 : old);
        const double k = target - old;
        for (size_t i = 0; i < n; ++i) {
            mesh.positions[i].x += k * d->fdata[3 * i];
            mesh.positions[i].y += k * d->fdata[3 * i + 1];
            mesh.positions[i].z += k * d->fdata[3 * i + 2];
        }
        if (action == "set") {
            layers[name]["intensity"] = target;
        } else {
            eraseAttr(mesh, deltaName(name));
            layers.erase(name);
        }
        rep["intensity_from"] = old;
        rep["intensity_to"] = target;
    } else if (action != "list") {
        throw std::invalid_argument("sculpt-layer: action is begin, end, set, delete, bake or list");
    }
    J list = J::array();
    for (auto it = layers.begin(); it != layers.end(); ++it) list.push_back(layerInfo(mesh, it.key(), it.value()));
    if (layers.empty()) ext->meta.erase("sculpt_layers");
    mesh.extras = ext;
    mesh.modified = true;
    rep["ok"] = true;
    rep["layers"] = list;
    rep["hint"] = "Grade with and without a layer: `sculpt-layer --set NAME=0` to a second file, then reference-agreement on both.";
    return rep;
}

} // namespace forge::blender
