// Final safety net for every delivered model: each mesh's triangles get one consistent winding (neighbours run a shared
// edge in opposite directions) facing outward (positive signed volume per closed piece). Points are joined by position,
// so texture seams do not break a piece apart. Index order only; nothing moves.
#include "forge/Portable.hpp"
#include "GlbEdit.hpp"
#include "forge/ReferenceFinish.hpp"
#include <cmath>
#include <filesystem>
#include <unordered_map>

namespace forge {
nlohmann::json rewindGlbConsistently(const std::string& inputGlb, const std::string& outputGlb) {
    using glbedit::Editor;
    using glbedit::Stream;
    Editor ed(inputGlb);
    nlohmann::json parts = nlohmann::json::array();
    size_t total = 0;
    auto& meshes = ed.json["meshes"];
    for (size_t m = 0; m < meshes.size(); ++m)
        for (auto& prim : meshes[m]["primitives"]) {
            if (prim.value("mode", 4) != 4 || !prim.contains("indices") || !prim["attributes"].contains("POSITION")) continue;
            const Stream pos = ed.read(prim["attributes"]["POSITION"].get<size_t>());
            Stream ind = ed.read(prim["indices"].get<size_t>());
            const size_t nt = ind.count / 3;
            struct QuantPos {
                int64_t x, y, z;
                bool operator==(const QuantPos& o) const { return x == o.x && y == o.y && z == o.z; }
            };
            struct QuantPosHash {
                size_t operator()(const QuantPos& q) const {
                    uint64_t h = uint64_t(q.x) * 0x9e3779b97f4a7c15ULL;
                    h ^= uint64_t(q.y) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
                    h ^= uint64_t(q.z) * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
                    return size_t(h);
                }
            };
            std::unordered_map<QuantPos, uint32_t, QuantPosHash> at;
            std::vector<uint32_t> wid(pos.count);
            std::vector<std::array<double, 3>> P;
            for (size_t i = 0; i < pos.count; ++i) {
                const QuantPos key{std::llround(pos.at(i, 0) * 1e6), std::llround(pos.at(i, 1) * 1e6), std::llround(pos.at(i, 2) * 1e6)};
                auto [it, fresh] = at.emplace(key, uint32_t(P.size()));
                if (fresh) P.push_back({pos.at(i, 0), pos.at(i, 1), pos.at(i, 2)});
                wid[i] = it->second;
            }
            std::vector<std::array<uint32_t, 3>> T(nt);
            for (size_t t = 0; t < nt; ++t)
                for (int k = 0; k < 3; ++k) T[t][size_t(k)] = wid[size_t(ind.at(t * 3 + size_t(k), 0))];
            std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, bool>>> edges;
            for (size_t t = 0; t < nt; ++t)
                for (int k = 0; k < 3; ++k) {
                    const uint32_t a = T[t][size_t(k)], b = T[t][size_t((k + 1) % 3)];
                    if (a != b) edges[(uint64_t(std::min(a, b)) << 32) | std::max(a, b)].push_back({uint32_t(t), a < b});
                }
            std::vector<int8_t> flip(nt, -1);
            std::vector<uint32_t> comp(nt, 0);
            uint32_t comps = 0;
            for (size_t seed = 0; seed < nt; ++seed) {
                if (flip[seed] >= 0) continue;
                flip[seed] = 0;
                comp[seed] = comps;
                std::vector<uint32_t> stack = {uint32_t(seed)};
                while (!stack.empty()) {
                    const uint32_t t = stack.back();
                    stack.pop_back();
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t a = T[t][size_t(k)], b = T[t][size_t((k + 1) % 3)];
                        if (a == b) continue;
                        const auto& list = edges[(uint64_t(std::min(a, b)) << 32) | std::max(a, b)];
                        if (list.size() != 2) continue;
                        const bool mine = (a < b) != (flip[t] == 1);
                        for (const auto& [u, dir] : list) {
                            if (u == t || flip[u] >= 0) continue;
                            flip[u] = dir == mine ? 1 : 0;
                            comp[u] = comps;
                            stack.push_back(u);
                        }
                    }
                }
                ++comps;
            }
            std::vector<double> vol(comps, 0.0);
            for (size_t t = 0; t < nt; ++t) {
                const auto &a = P[T[t][0]], &b = P[T[t][1]], &c = P[T[t][2]];
                const double v = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
                vol[comp[t]] += flip[t] == 1 ? -v : v;
            }
            size_t changed = 0;
            for (size_t t = 0; t < nt; ++t)
                if ((flip[t] == 1) != (vol[comp[t]] < 0)) {
                    std::swap(ind.at(t * 3 + 1, 0), ind.at(t * 3 + 2, 0));
                    ++changed;
                }
            if (!changed) continue;
            prim["indices"] = ed.add(ind, 34963);
            total += changed;
            parts.push_back({{"mesh", meshes[m].value("name", std::string())}, {"triangles_rewound", changed}});
        }
    if (total > 0) { // the editor will not overwrite its own source: write beside it, then move into place
        const std::string staged = outputGlb + ".rewind.tmp.glb";
        ed.write(staged);
        forge::renameReplacing(staged, outputGlb);
    } else if (outputGlb != inputGlb) {
        std::filesystem::copy_file(inputGlb, outputGlb, std::filesystem::copy_options::overwrite_existing);
    }
    return {{"schema", "forge.rewind/1"}, {"triangles_rewound", total}, {"parts", parts}};
}
} // namespace forge
