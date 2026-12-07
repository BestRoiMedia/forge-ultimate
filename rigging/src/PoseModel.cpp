#include "forge/PoseModel.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace forge {
PoseModel loadPoseModel(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::invalid_argument("cannot open pose model '" + path + "'");
    char magic[8];
    uint32_t headerBytes = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&headerBytes), 4);
    if (!in || std::memcmp(magic, "FPOSE001", 8) != 0 || headerBytes == 0 || headerBytes > (1u << 24))
        throw std::invalid_argument("'" + path + "' is not a Forge pose model");
    std::string text(headerBytes, ' ');
    in.read(text.data(), headerBytes);
    nlohmann::json header;
    try {
        header = nlohmann::json::parse(text);
    } catch (const std::exception&) {
        throw std::invalid_argument("pose model '" + path + "' has a damaged header");
    }
    PoseModel model;
    if (header.value("format", "") != "forge.pose_model/1" || header.value("activation", "") != "relu")
        throw std::invalid_argument("pose model '" + path + "' uses an unsupported format");
    model.joints = header.at("joints").get<std::vector<std::string>>();
    model.mean = header.at("mean").get<std::vector<float>>();
    model.deviation = header.at("std").get<std::vector<float>>();
    model.report = header.value("report", nlohmann::json::object());
    const size_t n = model.joints.size();
    if (n == 0 || n > 256 || model.mean.size() != n * 3 || model.deviation.size() != n * 3)
        throw std::invalid_argument("pose model '" + path + "' has mismatched joint tables");
    size_t width = n * 4;
    for (const auto& shape : header.at("layers")) {
        PoseModel::Layer layer;
        layer.inputs = shape.at(0).get<size_t>();
        layer.outputs = shape.at(1).get<size_t>();
        if (layer.inputs != width || layer.outputs == 0 || layer.outputs > 8192)
            throw std::invalid_argument("pose model '" + path + "' has mismatched layers");
        layer.weights.resize(layer.inputs * layer.outputs);
        layer.bias.resize(layer.outputs);
        in.read(reinterpret_cast<char*>(layer.weights.data()),
                std::streamsize(layer.weights.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(layer.bias.data()),
                std::streamsize(layer.bias.size() * sizeof(float)));
        if (!in)
            throw std::invalid_argument("pose model '" + path + "' is truncated");
        width = layer.outputs;
        model.layers.push_back(std::move(layer));
    }
    if (model.layers.empty() || width != n * 3)
        throw std::invalid_argument("pose model '" + path + "' does not end in joint positions");
    for (float d : model.deviation)
        if (!(d > 0) || !std::isfinite(d))
            throw std::invalid_argument("pose model '" + path + "' has an invalid scale");
    return model;
}

std::vector<Vec3> completePose(const PoseModel& model, const std::vector<Vec3>& positions,
                               const std::vector<uint8_t>& known) {
    const size_t n = model.joints.size();
    if (positions.size() != n || known.size() != n)
        throw std::invalid_argument("pose model input does not match its joints");
    std::vector<float> x(n * 4, 0.0f), y;
    for (size_t j = 0; j < n; ++j) {
        if (!known[j])
            continue;
        const double p[3] = {positions[j].x, positions[j].y, positions[j].z};
        for (size_t k = 0; k < 3; ++k) {
            if (!std::isfinite(p[k]))
                throw std::invalid_argument("pose model input must be finite");
            x[j * 3 + k] = float((p[k] - model.mean[j * 3 + k]) / model.deviation[j * 3 + k]);
        }
        x[n * 3 + j] = 1.0f;
    }
    for (size_t l = 0; l < model.layers.size(); ++l) {
        const auto& layer = model.layers[l];
        y.assign(layer.outputs, 0.0f);
        for (size_t o = 0; o < layer.outputs; ++o) {
            const float* w = &layer.weights[o * layer.inputs];
            float sum = layer.bias[o];
            for (size_t i = 0; i < layer.inputs; ++i)
                sum += w[i] * x[i];
            y[o] = l + 1 < model.layers.size() ? std::max(sum, 0.0f) : sum;
        }
        x.swap(y);
    }
    std::vector<Vec3> out(n);
    for (size_t j = 0; j < n; ++j)
        out[j] = {double(x[j * 3]) * model.deviation[j * 3] + model.mean[j * 3],
                  double(x[j * 3 + 1]) * model.deviation[j * 3 + 1] + model.mean[j * 3 + 1],
                  double(x[j * 3 + 2]) * model.deviation[j * 3 + 2] + model.mean[j * 3 + 2]};
    return out;
}
} // namespace forge
