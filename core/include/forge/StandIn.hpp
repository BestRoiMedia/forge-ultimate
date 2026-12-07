#pragma once
#include <nlohmann/json.hpp>
#include <string>

// `stand-in`: a low-detail copy of a rigged model, cut into rigid pieces, for blocking out motion.
//
// Skin that bends is slow to draw and slow to judge a pose by. A stand-in has no skin at all:
// the model's surface is cut where one bone's hold gives way to the next, each piece is closed
// at its cut ends, reduced to a few hundred triangles, and hung on its one joint as a plain
// rigid part. The skeleton and every motion in the file are carried across untouched, so a
// motion blocked on the stand-in plays on the full model as it is. The source is never changed.
namespace forge {
struct StandInOptions {
    size_t triangles{3000};      // budget for the whole stand-in
    double smallestPiece{.08};   // a piece smaller than this share of the model's height joins the piece it hangs from (fingers join the hand)
};
nlohmann::json makeStandIn(const std::string& riggedGLB, const std::string& standInGLB, const StandInOptions& options = {});
} // namespace forge
