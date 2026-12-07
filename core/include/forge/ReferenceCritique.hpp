#pragma once
#include <nlohmann/json.hpp>
#include <string>

// `reference-critique`: "I can see this in the drawing and not in the model, so fix it".
//
// A tracer only builds what it detects. Detail it never picks up (a torn hem, a row of rivets)
// stays missing however often the build is run, because nothing ever looks at the result beside
// the drawing and says what is not there. This command makes that look possible and makes it
// stick:
//   1. It cuts every drawing into tiles, measures in each how much drawn detail the model lacks as
//      real shape, and enlarges the worst ones: drawing, model colour and model shape side by side.
//   2. The agent looks at those pictures and writes down, in plain words, what the drawing shows
//      that the shape does not have (a findings file). That is a statement of fact about the
//      drawing; it does not depend on any tracer having found it.
//   3. On the next build the same command is run with the earlier critique and the findings. Each
//      finding is marked still open, improved or gone, from the tile's own measure. A finding is
//      never dropped just because a build ran.
namespace forge {
struct CritiqueOptions {
    int tiles{8};               // how many of the worst tiles to enlarge
    double tileMeters{.22};     // tile size on the character
    std::string previousPath;   // an earlier critique.json to compare with
    std::string findingsPath;   // what the agent has noted so far
};
nlohmann::json critiqueAgainstReference(const std::string& glbPath, const nlohmann::json& views, const std::string& baseDirectory,
                                        const std::string& outDirectory, const CritiqueOptions& options = {});
} // namespace forge
