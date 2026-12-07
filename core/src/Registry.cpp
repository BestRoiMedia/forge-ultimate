#include "forge/Portable.hpp"
#include "forge/Registry.hpp"
#include "forge/DirectoryLock.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

static fs::path indexFilePath(const std::string& registryDir) {
    fs::path dir =
        registryDir.empty() ? fs::current_path() / ".forge-registry" : fs::absolute(registryDir);
    return dir / "index.json";
}

static J readRegistryIndex(const fs::path& file) {
    if (!fs::exists(file)) {
        return {{"schema", "forge.registry/1"}, {"entries", J::array()}};
    }
    std::ifstream in(file);
    if (!in) {
        throw std::runtime_error("cannot read registry index: " + file.string());
    }
    auto root = J::parse(in);
    if (!root.is_object() || !root.contains("schema") || root.at("schema") != "forge.registry/1")
        throw std::runtime_error("unsupported Forge registry schema: " + file.string());
    if (!root.contains("entries") || !root.at("entries").is_array())
        throw std::runtime_error("registry index requires an entries array: " + file.string());
    for (const auto& entry : root.at("entries")) {
        if (!entry.is_object() || !entry.contains("id") || !entry.at("id").is_string() ||
            !entry.contains("path") || !entry.at("path").is_string())
            throw std::runtime_error("registry entry requires a string id and path: " + file.string());
    }
    return root;
}

void validateRegistry(const std::string& registryDir) {
    readRegistryIndex(indexFilePath(registryDir));
}

static void writeRegistryIndex(const fs::path& file, const J& root) {
    auto tmp = file;
    tmp += ".pending";
    std::ofstream out(tmp);
    out << root.dump(2) << '\n';
    out.close();
    if (!out) {
        throw std::runtime_error("cannot save registry index: " + file.string());
    }
    forge::renameReplacing(tmp, file);
}

nlohmann::json indexAssetInRegistry(const std::string& recipePath, const std::string& registryDir,
                                    const std::string& thumbnailPath) {
    return indexAssetInRegistry(buildRecipe(recipePath), recipePath, registryDir, thumbnailPath);
}

nlohmann::json indexAssetInRegistry(const RecipeResult& built, const std::string& recipePath,
                                    const std::string& registryDir, const std::string& thumbnailPath) {
    if (!built.report.value("spatial_pass", true)) {
        throw std::runtime_error("cannot register asset failing spatial assertions: " + recipePath);
    }

    std::vector<Mesh> parts;
    std::set<std::string> socketNames;
    double totalMass = 0.0;
    for (const auto& outId : built.outputs) {
        const auto& a = built.assets.at(outId);
        parts.push_back(a.mesh);
        for (const auto& [sk, _] : a.sockets) {
            socketNames.insert(sk);
        }
        std::string mat =
            a.mesh.faceMaterials.empty() ? "unassigned" : a.mesh.faceMaterials.front();
        totalMass += computeMassProperties(a.mesh, lookupMaterial(mat).densityKgM3).massKg;
    }
    Mesh combined = combineDisjointMeshes(parts);
    auto m = inspect(combined);

    std::string assetId = built.recipe.value("asset", fs::path(recipePath).stem().string());
    J socketsArr = J::array();
    for (const auto& sk : socketNames) {
        socketsArr.push_back(sk);
    }

    J entry = {{"id", assetId},
               {"path", fs::weakly_canonical(fs::absolute(recipePath)).string()},
               {"role", built.recipe.value("role", "prop")},
               {"style", built.recipe.value("style", "")},
               {"tags", built.recipe.value("tags", J::array())},
               {"variants", built.recipe.value("variants", J::array())},
               {"params", built.recipe.value("params", J::array())},
               {"sockets", socketsArr},
               {"triangles", m.triangles},
               {"vertices", m.vertices},
               {"volume_m3", m.volume},
               {"mass_kg", totalMass},
               {"dimensions_m",
                {m.maximum.x - m.minimum.x, m.maximum.y - m.minimum.y, m.maximum.z - m.minimum.z}},
               {"bounds_m",
                {{m.minimum.x, m.minimum.y, m.minimum.z}, {m.maximum.x, m.maximum.y, m.maximum.z}}},
               {"spatial_pass", true}};
    if (!thumbnailPath.empty()) {
        entry["thumbnail"] = fs::absolute(thumbnailPath).string();
    }

    fs::path idxFile = indexFilePath(registryDir);
    fs::create_directories(idxFile.parent_path());
    // Hold the directory lock across the entire read/modify/rename transaction.
    // The index file itself is replaced, so its inode cannot serve as a stable lock.
    DirectoryLock lock(idxFile.parent_path());
    J root = readRegistryIndex(idxFile);
    J updated = J::array();
    bool replaced = false;
    for (const auto& existing : root["entries"]) {
        if (existing.value("id", "") == assetId ||
            existing.value("path", "") == entry["path"].get<std::string>()) {
            if (!replaced) updated.push_back(entry);
            replaced = true;
        } else {
            updated.push_back(existing);
        }
    }
    if (!replaced) {
        updated.push_back(entry);
    }
    root["entries"] = updated;
    writeRegistryIndex(idxFile, root);
    return {{"registry", idxFile.string()}, {"entry", entry}, {"total_entries", updated.size()}};
}

nlohmann::json queryRegistry(const std::string& registryDir, const RegistryQuery& q) {
    fs::path idxFile = indexFilePath(registryDir);
    J root = readRegistryIndex(idxFile);
    J matches = J::array();
    for (const auto& e : root["entries"]) {
        if (!q.role.empty() && e.value("role", "") != q.role) {
            continue;
        }
        if (!q.style.empty() && e.value("style", "") != q.style) {
            continue;
        }
        if (q.maxTriangles > 0 && e.value("triangles", size_t(0)) > q.maxTriangles) {
            continue;
        }
        if (!q.tag.empty()) {
            bool hasTag = false;
            for (const auto& t : e.value("tags", J::array())) {
                if (t.get<std::string>() == q.tag) {
                    hasTag = true;
                }
            }
            if (!hasTag) {
                continue;
            }
        }
        if (!q.socket.empty()) {
            bool hasSock = false;
            for (const auto& s : e.value("sockets", J::array())) {
                if (s.get<std::string>() == q.socket) {
                    hasSock = true;
                }
            }
            if (!hasSock) {
                continue;
            }
        }
        if (!q.text.empty()) {
            std::string hay = e.dump();
            if (hay.find(q.text) == std::string::npos) {
                continue;
            }
        }
        matches.push_back(e);
    }
    return {{"registry", idxFile.string()}, {"count", matches.size()}, {"matches", matches}};
}
} // namespace forge
