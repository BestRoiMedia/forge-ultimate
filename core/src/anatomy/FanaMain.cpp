#include "forge/anatomy/AnatomyCLI.hpp"
#include "forge/anatomy/AnatomyGPU.hpp"
#include "forge/anatomy/AnatomyModel.hpp"
#include "forge/anatomy/AnatomyRegistry.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace forge::anatomy {
namespace fs = std::filesystem;
using J = nlohmann::json;

J runAnatomyCLICommand(const std::vector<std::string>& args) {
    if (args.empty()) {
        throw std::invalid_argument(
            "usage: forge anatomy <parse-registry|audit-coverage|run|diff> ...");
    }
    const std::string& sub = args[0];
    auto optionValue = [&](size_t& i) -> const std::string& {
        const auto& option = args[i];
        if (++i >= args.size() || args[i].empty() || args[i].starts_with("--"))
            throw std::invalid_argument(option + " requires a value");
        return args[i];
    };
    auto unexpected = [&](const std::string& arg) {
        throw std::invalid_argument("unexpected argument to " + sub + ": " + arg);
    };

    if (sub == "parse-registry") {
        if (args.size() < 2) {
            throw std::invalid_argument(
                "usage: parse-registry <registry.fana> [--families FAMILIES.tsv]");
        }
        std::string regPath = args[1];
        std::string famPath;
        for (size_t i = 2; i < args.size(); i++) {
            if (args[i] == "--families") {
                famPath = optionValue(i);
            } else {
                unexpected(args[i]);
            }
        }
        auto reg = loadFanaRegistryFile(regPath, famPath);
        auto unboundGate = validateBindingsForInstantiation(reg, {});
        J out = reg.summaryJSON();
        out["instantiation_without_bindings_blocked"] = !unboundGate.ok;
        out["unbound_validation"] = unboundGate.toJSON();
        return out;
    }

    if (sub == "audit-coverage") {
        if (args.size() < 2) {
            throw std::invalid_argument(
                "usage: audit-coverage <references.tsv> [--require-full-body]");
        }
        bool reqBody = false;
        for (size_t i = 2; i < args.size(); i++) {
            if (args[i] == "--require-full-body") {
                reqBody = true;
            } else {
                unexpected(args[i]);
            }
        }
        auto refs = loadReferencesTSVFile(args[1]);
        auto report = auditReferenceCoverage(refs, reqBody);
        J out = report.toJSON();
        out["ok"] = report.valid;
        return out;
    }

    if (sub == "run") {
        if (args.size() < 2) {
            throw std::invalid_argument(
                "usage: run <recipe.fana_recipe> [--out DIR] [--cache DIR]");
        }
        std::string recPath = args[1];
        std::string outOverride, cacheDir;
        for (size_t i = 2; i < args.size(); i++) {
            if (args[i] == "--out") {
                outOverride = optionValue(i);
            } else if (args[i] == "--cache") {
                cacheDir = optionValue(i);
            } else {
                unexpected(args[i]);
            }
        }
        auto rec = loadFanaRecipeFile(recPath);
        auto scene = instantiateAnatomyScene(rec, cacheDir);
        auto assertRes = evaluateAssertions(rec, scene);

        J measured = J::object();
        for (const auto& [qid, spec] : rec.measurements) {
            measured[qid] = {{"metric", spec.first},
                             {"target", spec.second},
                             {"si_value", scene.queryMetric(spec.first, spec.second)}};
        }

        J inspectsOut = J::array();
        for (auto ic : rec.inspects) {
            if (!outOverride.empty()) {
                ic.outDir = outOverride;
            }
            inspectsOut.push_back(inspectAnatomySceneGPU(scene, ic));
        }

        J capturesOut = J::array();
        for (auto cc : rec.captures) {
            if (!outOverride.empty() && !cc.outPath.empty()) {
                cc.outPath = (fs::path(outOverride) / fs::path(cc.outPath).filename()).string();
            } else if (!outOverride.empty()) {
                cc.outPath = (fs::path(outOverride) / (cc.sequence + ".mp4")).string();
            }
            capturesOut.push_back(captureAnatomyVideoGPU(rec, cc));
        }

        J manifest = {{"schema", "forge.fana_run/0.1"},
                      {"ok", assertRes.allPassed},
                      {"recipe_path", fs::absolute(recPath).string()},
                      {"scene", scene.reportJSON()},
                      {"measurements", measured},
                      {"assertions", assertRes.checks},
                      {"inspects", inspectsOut},
                      {"captures", capturesOut}};

        if (!outOverride.empty()) {
            fs::create_directories(outOverride);
            std::ofstream mf(fs::path(outOverride) / "fana_manifest.json");
            mf << manifest.dump(2) << '\n';
        }
        return manifest;
    }

    if (sub == "diff") {
        if (args.size() < 3) {
            throw std::invalid_argument("usage: diff <before.fana_recipe> <after.fana_recipe>");
        }
        if (args.size() > 3)
            unexpected(args[3]);
        auto recA = loadFanaRecipeFile(args[1]);
        auto recB = loadFanaRecipeFile(args[2]);
        auto scA = instantiateAnatomyScene(recA);
        auto scB = instantiateAnatomyScene(recB);
        return diffAnatomyScenes(recA, scA, recB, scB);
    }

    throw std::invalid_argument("unknown anatomy subcommand '" + sub + "'");
}

} // namespace forge::anatomy

#ifdef FORGE_FANA_STANDALONE_MAIN
int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        for (int i = 1; i < argc; i++) {
            args.emplace_back(argv[i]);
        }
        auto res = forge::anatomy::runAnatomyCLICommand(args);
        std::cout << res.dump(2) << std::endl;
        return res.value("ok", true) ? 0 : 1;
    } catch (const std::exception& e) {
        nlohmann::json err = {{"ok", false}, {"error", e.what()}};
        std::cerr << err.dump(2) << std::endl;
        return 1;
    }
}
#endif
