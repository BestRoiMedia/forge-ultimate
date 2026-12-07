#include "forge/Language.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
namespace forge {
using J = nlohmann::json;
namespace {
struct Token {
    std::string text;
    size_t line, column;
    bool string{}, number{};
};
struct Value {
    J value;
    std::string dimension;
    Token at;
};

// Include parameters have already been evaluated in the parent scope. Keep their
// dimension when spelling literals for the child, including each vector component.
static std::string overrideLiteral(const J& value, const std::string& dimension) {
    if (dimension.empty())
        return value.dump();
    if (value.is_array()) {
        std::string text = "[";
        for (const auto& element : value) {
            if (text.size() > 1)
                text += ",";
            text += overrideLiteral(element, dimension);
        }
        return text + "]";
    }
    static const std::map<std::string, std::string> units = {
        {"length", "m"}, {"angle", "deg"}, {"volume", "m3"}, {"time", "s"}};
    return value.is_number() ? value.dump() + units.at(dimension) : value.dump();
}

static std::vector<Token> tokenizeSource(const std::string& source, const std::string& filename) {
    auto failAt = [&](size_t ln, size_t col, const std::string& m) -> void {
        throw LanguageError(
            ln, col, filename + ":" + std::to_string(ln) + ":" + std::to_string(col) + ": " + m);
    };
    if (source.size() > 4 * 1024 * 1024) {
        throw LanguageError(1, 1, "Forge source exceeds 4 MiB");
    }
    std::vector<Token> tokens;
    size_t line = 1, column = 1;
    int nesting = 0;
    for (size_t i = 0; i < source.size();) {
        char c = source[i];
        if (c == '\n') {
            if (!nesting) {
                tokens.push_back({";", line, column});
            }
            i++;
            line++;
            column = 1;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            i++;
            column++;
            continue;
        }
        if (c == '#' || (c == '/' && i + 1 < source.size() && source[i + 1] == '/')) {
            while (i < source.size() && source[i] != '\n') {
                i++;
                column++;
            }
            continue;
        }
        Token t{"", line, column};
        size_t start = i;
        if (c == '"') {
            i++;
            bool escaped = false;
            while (i < source.size()) {
                char ch = source[i++];
                if (ch == '\n') {
                    failAt(t.line, t.column, "unterminated string");
                }
                if (ch == '"' && !escaped) {
                    break;
                }
                if (ch == '\\' && !escaped) {
                    escaped = true;
                } else {
                    escaped = false;
                }
            }
            try {
                t.text = J::parse(source.substr(start, i - start)).get<std::string>();
            } catch (...) {
                failAt(t.line, t.column, "invalid string literal");
            }
            t.string = true;
        } else if (std::isdigit(static_cast<unsigned char>(c)) ||
                   (c == '-' && i + 1 < source.size() &&
                    (std::isdigit(static_cast<unsigned char>(source[i + 1])) ||
                     source[i + 1] == '.')) ||
                   (c == '.' && i + 1 < source.size() &&
                    std::isdigit(static_cast<unsigned char>(source[i + 1])))) {
            if (c == '-') {
                i++;
            }
            while (i < source.size() &&
                   (std::isdigit(static_cast<unsigned char>(source[i])) || source[i] == '.')) {
                i++;
            }
            if (i < source.size() && (source[i] == 'e' || source[i] == 'E')) {
                i++;
                if (i < source.size() && (source[i] == '+' || source[i] == '-')) {
                    i++;
                }
                while (i < source.size() && std::isdigit(static_cast<unsigned char>(source[i]))) {
                    i++;
                }
            }
            t.text = source.substr(start, i - start);
            try {
                size_t used;
                (void)std::stod(t.text, &used);
                if (used != t.text.size()) {
                    failAt(t.line, t.column, "malformed number");
                }
            } catch (const LanguageError&) {
                throw;
            } catch (...) {
                failAt(t.line, t.column, "invalid number");
            }
            t.number = true;
        } else if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            while (i < source.size() &&
                   (std::isalnum(static_cast<unsigned char>(source[i])) || source[i] == '_')) {
                i++;
            }
            t.text = source.substr(start, i - start);
        } else {
            t.text = c;
            i++;
            if ((c == '-' && i < source.size() && source[i] == '>') ||
                (c == '<' && i < source.size() && source[i] == '=')) {
                t.text += source[i++];
            }
            if (c == '(' || c == '[') {
                if (++nesting > 64) {
                    failAt(t.line, t.column, "expression nesting exceeds 64");
                }
            }
            if (c == ')' || c == ']') {
                if (--nesting < 0) {
                    failAt(t.line, t.column, "unmatched closing bracket");
                }
            }
        }
        column += i - start;
        tokens.push_back(t);
        if (tokens.size() > 500000) {
            failAt(t.line, t.column, "too many tokens");
        }
    }
    tokens.push_back({"<eof>", line, column});
    return tokens;
}

class Parser {
    std::vector<Token> tokens;
    size_t cursor{};
    std::string filename;
    std::map<std::string, std::string> rawOverrides;
    std::map<std::string, Value> params;
    J paramSpecs = J::array();
    J nodes = J::array(), assertions = J::array(), actions = J::array(), concepts = J::array();
    J tags = J::array(), variants = J::array(), materials = J::object(), atmosphere = J::object(),
      anatomies = J::object();
    std::string assetRole, assetStyle;
    std::set<std::string> ids;
    size_t synthetic{};

    const Token& peek() const { return tokens.at(cursor); }
    Token take() { return tokens.at(cursor++); }
    bool accept(const std::string& s) {
        if (peek().text == s && !peek().string) {
            take();
            return true;
        }
        return false;
    }
    [[noreturn]] void fail(const Token& t, const std::string& m) const {
        throw LanguageError(t.line, t.column,
                            filename + ":" + std::to_string(t.line) + ":" +
                                std::to_string(t.column) + ": " + m);
    }
    Token expect(const std::string& text) {
        if (peek().text != text || peek().string) {
            fail(peek(), "expected '" + text + "', got '" + peek().text + "'");
        }
        return take();
    }
    std::string name() {
        auto t = take();
        if (t.string || t.number || t.text.empty() ||
            (!std::isalpha(static_cast<unsigned char>(t.text[0])) && t.text[0] != '_')) {
            fail(t, "expected a name");
        }
        return t.text;
    }
    std::string string() {
        if (!peek().string) {
            fail(peek(), "expected a quoted path or string");
        }
        return take().text;
    }
    void separators() {
        while (accept(";")) {
        }
    }

    static J scaleNumericJson(const J& node, double factor, const Token& at,
                              const std::string& filename) {
        if (node.is_number()) {
            double out = node.get<double>() * factor;
            if (!std::isfinite(out)) {
                throw LanguageError(at.line, at.column,
                                    filename + ":" + std::to_string(at.line) + ":" +
                                        std::to_string(at.column) +
                                        ": non-finite numeric expression");
            }
            return out;
        }
        if (node.is_array()) {
            J arr = J::array();
            for (const auto& el : node) {
                arr.push_back(scaleNumericJson(el, factor, at, filename));
            }
            return arr;
        }
        throw LanguageError(at.line, at.column,
                            filename + ":" + std::to_string(at.line) + ":" +
                                std::to_string(at.column) +
                                ": arithmetic '*' and '/' require numeric or vector/profile operands");
    }

    Value atom() {
        Token t = take();
        if (t.text == "(" && !t.string) {
            auto v = value();
            expect(")");
            return v;
        }
        if (t.text == "[" && !t.string) {
            J array = J::array();
            std::string dimension;
            while (peek().text != "]" || peek().string) {
                auto v = value();
                if (!v.dimension.empty()) {
                    if (v.dimension == "reference") {
                        fail(v.at, "undefined parameter or symbol '" + v.value.get<std::string>() +
                                       "' inside vector");
                    }
                    if (!dimension.empty() && dimension != v.dimension) {
                        fail(v.at, "mixed units in vector/profile");
                    }
                    dimension = v.dimension;
                }
                array.push_back(v.value);
                if (!accept(",")) {
                    break;
                }
            }
            expect("]");
            return {array, dimension, t};
        }
        if (t.string) {
            return {t.text, "", t};
        }
        if (t.number) {
            double n = std::stod(t.text);
            std::string d;
            const std::map<std::string, std::pair<double, std::string>> units = {
                {"m", {1, "length"}},         {"cm", {.01, "length"}},
                {"mm", {.001, "length"}},     {"m3", {1, "volume"}},
                {"cm3", {.000001, "volume"}}, {"mm3", {1e-9, "volume"}},
                {"s", {1, "time"}},           {"ms", {.001, "time"}},
                {"deg", {1, "angle"}},        {"rad", {180 / 3.141592653589793, "angle"}}};
            if (!peek().string) {
                auto it = units.find(peek().text);
                if (it != units.end()) {
                    take();
                    n *= it->second.first;
                    d = it->second.second;
                }
            }
            if (!std::isfinite(n)) {
                fail(t, "number must be finite");
            }
            return {n, d, t};
        }
        if (t.text == "true" || t.text == "false") {
            return {t.text == "true", "", t};
        }
        if (!t.text.empty() &&
            (std::isalpha(static_cast<unsigned char>(t.text[0])) || t.text[0] == '_')) {
            auto pit = params.find(t.text);
            if (pit != params.end() && peek().text != ".") {
                return {pit->second.value, pit->second.dimension, t};
            }
            if ((t.text == "human" || t.text == "joinery" || t.text == "profiles" ||
                 t.text == "ratio" || t.text == "std") &&
                peek().text == "." && !peek().string) {
                std::string qualified = t.text;
                while (accept(".")) {
                    qualified += "." + name();
                }
                double cval = 0.0;
                std::string cdim;
                if (lookupStdConstant(qualified, cval, cdim)) {
                    return {cval, cdim, t};
                }
                std::vector<std::vector<double>> prof;
                if (lookupStdProfile(qualified, prof)) {
                    return {prof, "length", t};
                }
                fail(t, "unknown standard library entry '" + qualified + "'");
            }
            if (peek().text == "(" && !peek().string) {
                std::string synthId = "_inline_" + std::to_string(++synthetic);
                parseOpCall(synthId, t.text, t);
                return {synthId, "reference", t};
            }
            // Bare proportion/angle constants (unless shadowed by an existing node id or parameter)
            if (!ids.contains(t.text)) {
                double cval = 0.0;
                std::string cdim;
                if (lookupStdConstant(t.text, cval, cdim)) {
                    return {cval, cdim, t};
                }
            }
            return {t.text, "reference", t};
        }
        fail(t, "expected a value");
    }

    Value value() {
        Value lhs = atom();
        while (!peek().string && (peek().text == "*" || peek().text == "/")) {
            Token opTok = take();
            Value rhs = atom();
            if (lhs.dimension == "reference" || rhs.dimension == "reference") {
                const Value& badRef = lhs.dimension == "reference" ? lhs : rhs;
                fail(badRef.at, "cannot apply '" + opTok.text + "' to symbol '" +
                                    badRef.value.get<std::string>() + "'");
            }
            if (opTok.text == "*") {
                if (lhs.value.is_number() && rhs.value.is_number()) {
                    if (!lhs.dimension.empty() && !rhs.dimension.empty()) {
                        fail(opTok, "cannot multiply '" + lhs.dimension + "' by '" + rhs.dimension +
                                        "'; scale by a dimensionless ratio");
                    }
                    double prod = lhs.value.get<double>() * rhs.value.get<double>();
                    if (!std::isfinite(prod)) {
                        fail(opTok, "numeric product overflow");
                    }
                    std::string outDim = lhs.dimension.empty() ? rhs.dimension : lhs.dimension;
                    lhs = {prod, outDim, lhs.at};
                } else if (lhs.value.is_array() && rhs.value.is_number() && rhs.dimension.empty()) {
                    lhs = {scaleNumericJson(lhs.value, rhs.value.get<double>(), opTok, filename),
                           lhs.dimension, lhs.at};
                } else if (lhs.value.is_number() && lhs.dimension.empty() && rhs.value.is_array()) {
                    lhs = {scaleNumericJson(rhs.value, lhs.value.get<double>(), opTok, filename),
                           rhs.dimension, lhs.at};
                } else {
                    fail(opTok, "'*' expects numbers or a vector/profile scaled by a unitless ratio");
                }
            } else {
                if (!rhs.value.is_number()) {
                    fail(opTok, "'/' divisor must be a scalar number");
                }
                double denom = rhs.value.get<double>();
                if (!std::isfinite(denom) || std::abs(denom) < 1e-15) {
                    fail(opTok, "division by zero in recipe expression");
                }
                if (lhs.value.is_number()) {
                    std::string outDim;
                    if (rhs.dimension.empty()) {
                        outDim = lhs.dimension;
                    } else if (lhs.dimension == rhs.dimension) {
                        outDim = ""; // e.g. length / length -> dimensionless ratio!
                    } else {
                        fail(opTok, "cannot divide '" +
                                        (lhs.dimension.empty() ? "unitless" : lhs.dimension) +
                                        "' by '" + rhs.dimension + "'");
                    }
                    double quot = lhs.value.get<double>() / denom;
                    if (!std::isfinite(quot)) {
                        fail(opTok, "numeric division overflow");
                    }
                    lhs = {quot, outDim, lhs.at};
                } else if (lhs.value.is_array() && rhs.dimension.empty()) {
                    lhs = {scaleNumericJson(lhs.value, 1.0 / denom, opTok, filename), lhs.dimension,
                           lhs.at};
                } else {
                    fail(opTok, "'/' on a vector/profile requires a unitless divisor");
                }
            }
        }
        return lhs;
    }

    Value parseOverrideLiteral(const std::string& paramName, const std::string& raw,
                               const Token& at) {
        Parser sub(raw, "<override:" + paramName + ">", {});
        sub.params = params;
        auto v = sub.value();
        sub.expect("<eof>");
        if (v.dimension == "reference") {
            if (!sub.nodes.empty())
                fail(at, "override for parameter '" + paramName + "' must be a literal");
            // Unquoted string override (such as --variant damaged -> state=damaged)
            return {v.value.get<std::string>(), "", at};
        }
        return v;
    }

    void end() {
        if ((peek().text != "}" || peek().string) && peek().text != "<eof>" && !accept(";")) {
            fail(peek(), "expected newline or ';'");
        }
        separators();
    }

    std::pair<std::string, std::string> socket() {
        auto n = name();
        expect(".");
        std::string s = name();
        while (accept(".")) {
            s += '.' + name();
        }
        return {n, s};
    }

    void add(J node, Token at) {
        std::string id = node.at("id");
        if (!ids.insert(id).second || params.contains(id)) {
            fail(at, "duplicate node or parameter '" + id + "'");
        }
        node["source"] = {{"file", filename}, {"line", at.line}, {"column", at.column}};
        nodes.push_back(std::move(node));
    }

    void parseParam() {
        Token at = peek();
        std::string pname = name();
        if (params.contains(pname) || ids.contains(pname)) {
            fail(at, "duplicate parameter '" + pname + "'");
        }
        expect("=");
        Value defVal = value();
        if (defVal.dimension == "reference") {
            fail(defVal.at, "parameter default must be a literal or standard constant");
        }
        Value resolved = defVal;
        auto ov = rawOverrides.find(pname);
        if (ov != rawOverrides.end()) {
            resolved = parseOverrideLiteral(pname, ov->second, at);
            if (defVal.value.type() != resolved.value.type() &&
                !(defVal.value.is_number() && resolved.value.is_number())) {
                fail(at, "override for parameter '" + pname + "' expects " +
                             defVal.value.type_name());
            }
            if (!resolved.dimension.empty() && defVal.dimension != resolved.dimension) {
                fail(at, "override unit mismatch for parameter '" + pname + "'");
            }
            if (resolved.dimension.empty()) {
                resolved.dimension = defVal.dimension;
            }
        }
        params.emplace(pname, resolved);
        paramSpecs.push_back({{"name", pname},
                              {"default", defVal.value},
                              {"value", resolved.value},
                              {"dimension", defVal.dimension}});
        end();
    }

    void parseOpCall(const std::string& id, const std::string& op, Token at) {
        expect("(");
        std::map<std::string, Value> args;
        std::vector<Value> positional;
        while (peek().text != ")" || peek().string) {
            if (cursor + 1 < tokens.size() && tokens[cursor + 1].text == ":" &&
                !tokens[cursor + 1].string) {
                std::string key = name();
                expect(":");
                auto v = value();
                if (args.contains(key)) {
                    fail(v.at, "duplicate argument '" + key + "'");
                }
                args.emplace(key, std::move(v));
            } else {
                positional.push_back(value());
            }
            if (!accept(",")) {
                break;
            }
        }
        expect(")");

        if (op == "include") {
            if (positional.size() != 1 || !positional[0].value.is_string()) {
                fail(at, "include requires a quoted recipe path as first argument");
            }
            J overridesObj = J::object();
            for (auto& [k, v] : args) {
                if (v.dimension == "reference") {
                    fail(v.at, "include override '" + k + "' must be a concrete value");
                }
                overridesObj[k] = overrideLiteral(v.value, v.dimension);
            }
            add({{"id", id},
                 {"op", "include"},
                 {"path", positional[0].value},
                 {"overrides", overridesObj},
                 {"inputs", J::array()}},
                at);
            return;
        }

        if (op == "select_state") {
            if (positional.size() != 1 || !positional[0].value.is_string()) {
                fail(at, "select_state requires a state string or state parameter as first arg");
            }
            std::string activeState = positional[0].value.get<std::string>();
            if (args.empty()) {
                fail(at, "select_state requires named state branches");
            }
            J cases = J::object();
            for (auto& [k, v] : args) {
                if (v.dimension != "reference") {
                    fail(v.at, "select_state branch '" + k + "' must name a node");
                }
                cases[k] = v.value;
            }
            if (!cases.contains(activeState)) {
                fail(at, "active state '" + activeState + "' is not handled in select_state");
            }
            std::string chosen = cases.at(activeState).get<std::string>();
            add({{"id", id},
                 {"op", "select_state"},
                 {"selected_state", activeState},
                 {"cases", cases},
                 {"inputs", J::array({chosen})}},
                at);
            return;
        }

        std::map<std::string, std::vector<std::string>> keys = {
            {"box", {"dimensions", "bevel", "material"}},
            {"stone", {"dimensions", "seed", "detail", "weathering", "material"}},
            {"bio_entity",
             {"height",
              "build",
              "pose",
              "exertion",
              "gaze_target",
              "skin_material",
              "garment",
              "garment_material",
              "garment_flare",
              "seam_relief",
              "cloth_thickness",
              "obi_tension",
              "hair",
              "hair_material",
              "hair_density",
              "hair_direction",
              "hair_clump_tightness",
              "anatomy",
              "fit_reference",
              "appearance_from",
              "head_sheet",
              "detail_sheet",
              "wind",
              "time",
              "material"}},
            {"reconstruct_sheet",
             {"turnaround", "details", "height", "resolution", "grid_resolution", "relief",
              "pedestal", "material"}},
            {"extrude", {"profile", "width", "height", "divisions", "twist", "taper", "material"}},
            {"revolve", {"profile", "segments", "degrees", "material"}},
            {"cloth_layer", {"guides", "material"}},
            {"cloth_cut", {"guides", "material", "collider"}},
            {"cloth_fray", {"guides", "material"}},
            {"garment_panels", {"guides", "material"}},
            {"contour_relief",
             {"guides", "from_reference", "pattern", "preset", "view", "depth", "joint_width",
              "bevel", "margin", "rows", "cols", "ratio", "subdivide_mm", "collider", "material"}},
            {"surface_relief",
             {"guides", "from_reference", "pattern", "preset", "view", "depth", "joint_width",
              "bevel", "margin", "rows", "cols", "ratio", "subdivide_mm", "collider", "material"}},
            {"union", {}},
            {"subtract", {}},
            {"intersect", {}},
            {"hull", {}},
            {"paint", {"material"}},
            {"weather", {"age", "seed", "material"}},
            {"displace",
             {"field", "amplitude", "frequency", "octaves", "lobes", "seed", "material"}},
            {"fracture", {"pieces", "seed", "grain", "material"}},
            {"mortise", {"socket", "dimensions", "offset"}},
            {"tenon", {"socket", "dimensions", "offset"}},
            {"ground", {"floor"}},
            {"cut", {"normal", "offset", "side"}},
            {"carve", {"dimensions", "center"}},
            {"transform", {"translation", "rotation_degrees", "scale"}},
            {"mirror", {"normal"}},
            {"linear_array", {"count", "step"}},
            {"radial_array", {"count", "degrees"}},
            {"phyllotaxis_array", {"count", "spread", "divergence", "rise", "taper"}},
            {"golden_spiral", {"count", "spread", "divergence", "rise", "taper"}},
            {"socket", {"name", "from", "offset", "normal", "tangent"}},
            {"import",
             {"path", "height", "clip", "time", "loop", "reference", "forward", "reproject_pbr"}},
            {"auto_rig", {"path", "height", "archetype", "template", "hands", "material"}},
            {"grip", {"hand", "target", "style"}},
            {"gait", {"style", "speed", "duration", "time", "loop"}},
            {"facial_morphs", {"preset", "active", "weight"}},
            {"drape",
             {"collider", "pin", "duration", "compliance", "bend", "damping", "wind", "floor"}},
            {"secondary_motion",
             {"part", "attach_bone", "prefix", "segments", "stiffness", "damping", "wind", "time",
              "duration"}},
            {"retarget",
             {"source", "clip", "time", "loop", "lock_feet", "grip_offset", "left_hand_target",
              "max_wrist_bend"}},
            {"animate", {"keys", "model", "fps", "time", "loop"}},
            {"motion_match",
             {"index", "route", "speed", "kinds", "packs", "words", "exclude", "facing", "duration", "settle",
              "blend", "follow", "stickiness", "time"}},
            {"hold",
             {"prop", "hand", "offset", "rotation_degrees", "curl", "support", "support_offset", "lock",
              "time", "loop"}},
            {"foot_fix",
             {"joints", "floor", "contact_height", "max_speed", "blend_frames", "in_place", "time",
              "loop"}},
            {"trajectory", {"joint", "smooth", "time", "loop"}},
            {"twist_spread", {"joints", "feet", "amount", "time", "loop"}},
            {"keep_clear", {"margin", "time", "loop"}},
            {"crowd_bake", {"fps", "triangles", "height", "name", "time"}},
            {"character_package", {"height", "name", "in_place", "time"}},
            {"ragdoll",
             {"start", "duration", "gravity", "floor", "friction", "mass", "swing", "twist", "time"}},
            {"motion_physics",
             {"gravity", "floor", "contact_height", "correct", "rotation", "max_rotation",
              "follow_through", "from", "blend_frames", "time", "loop"}},
            {"destructible", {"material", "strength"}},
            {"mesh_select",
             {"name", "by", "domain", "bounds", "center", "radius", "degrees", "seed", "rings",
              "attribute", "min", "max", "material"}},
            {"extrude_faces", {"region", "offset", "material"}},
            {"inset_faces", {"region", "inset", "depth", "material"}},
            {"loop_cut", {"cuts", "axis", "ratio", "material"}},
            {"bridge_loops", {"region", "material"}},
            {"fill_holes", {"max_edges", "material"}},
            {"dissolve_region", {"region", "material"}},
            {"tris_to_quads", {"degrees", "material"}},
            {"knife_project", {"plane", "material"}},
            {"bisect_mesh", {"normal", "offset", "material"}},
            {"symmetrize_mesh", {"axis", "material"}},
            {"mesh_clean", {"weld_distance", "max_edges", "material"}},
            {"voxel_remesh", {"voxel_size", "iterations", "material"}},
            {"quad_remesh", {"edge_length", "quads", "iterations", "material"}},
            {"subdivide_smooth", {"levels", "scheme", "crease", "crease_region", "multires", "material"}},
            {"bevel_edges",
             {"region", "degrees", "width", "segments", "shape", "clamp_overlap", "harden_normals",
              "material"}},
            {"solidify", {"thickness", "shell_offset", "even_thickness", "fill_rim", "region", "material"}},
            {"shrinkwrap", {"target", "mode", "offset", "keep_above", "region", "material"}},
            {"weld_vertices", {"weld_distance", "boundary_only", "region", "material"}},
            {"smooth_mesh", {"iterations", "strength", "preserve_volume", "region", "material"}},
            {"corrective_smooth", {"target", "iterations", "strength", "region", "material"}},
            {"lattice_deform", {"taper", "twist", "bend_offset", "region", "material"}},
            {"surface_deform", {"target", "collider", "region", "material"}},
            {"laplacian_deform", {"region", "translation", "material"}},
            {"skin_mesh", {"spec", "levels", "segments", "material"}},
            {"sculpt_goal",
             {"goal", "region", "amount", "falloff", "detail", "mask_mode", "from_sheet",
              "translation", "material"}},
            {"uv_seams", {"degrees", "hidden_bias", "views", "plan", "material"}},
            {"uv_unwrap", {"method", "iterations", "uv_margin", "material"}},
            {"uv_pack", {"resolution", "margin_px", "udim_tiles", "rotate_islands", "material"}},
            {"bake_maps",
             {"target", "resolution", "margin_px", "cage_extrude", "max_ray", "ao_samples", "maps",
              "out_dir", "material"}},
            {"weighted_normals", {"mode", "degrees", "region", "normal", "material"}},
            {"data_transfer",
             {"target", "mode", "attributes", "max_ray", "strength", "region", "material"}},
            {"dirt_pass", {"cavity", "wear", "ao_samples", "radius", "material"}},
            {"heat_weights",
             {"mirror_x", "force_heat", "strength", "max_influences", "rings", "material"}},
            {"weight_edit",
             {"mode", "region", "joint", "target", "max_influences", "threshold", "rings",
              "strength", "min_dist", "max_dist", "axis", "from_coord", "to_coord", "material"}},
            {"rig_constraints",
             {"spec", "constraint_type", "bone", "joint", "influence", "scale", "chain_length",
              "bake", "material"}},
            {"corrective_shapes",
             {"degrees", "delta_threshold", "iterations", "joints", "material"}},
            {"rig_template",
             {"path", "archetype", "guides", "include_fingers", "include_twist", "include_jaw",
              "use_heat", "material"}},
            {"skeleton_edit", {"mode", "joint", "cuts", "axis", "material"}},
            {"clip_curves",
             {"clip", "degrees", "pos_tol", "hold_at", "hold_duration", "time_scale", "time", "material"}},
            {"clip_filter",
             {"mode", "clip", "group", "cutoff_hz", "degrees", "strength", "lock_feet", "time", "material"}},
            {"nla_layer",
             {"target", "mask", "mode", "weight", "start", "time_scale", "blend", "lock_spine",
              "lock_feet", "time", "material"}},
            {"mirror_clip", {"replace", "time", "material"}},
            {"pose_library",
             {"mode", "name", "path", "time", "weight", "mask", "mirrored", "export_key", "material"}},
            {"xpbd_cloth",
             {"path", "clip", "cloth_mesh", "compliance", "bend", "damping", "margin", "wind",
              "substeps", "iterations", "time", "material"}},
            {"hair_strands",
             {"joint", "region", "count", "children", "segments", "height", "width", "clump",
              "puff", "curl_radius", "stiffness", "damping", "mode", "material"}},
            {"bake_sim",
             {"mode", "clip", "fps", "triangles", "out_dir", "cache_dir", "time", "material"}},
            {"scatter_instances",
             {"target", "mode", "step", "count", "min", "max", "degrees", "region", "seed",
              "realize", "material"}},
            {"sdf_union", {"smooth_radius", "voxel_size", "material"}},
            {"sdf_subtract", {"smooth_radius", "voxel_size", "material"}},
            {"sdf_intersect", {"smooth_radius", "voxel_size", "material"}},
            {"sdf_fillet", {"smooth_radius", "voxel_size", "material"}},
            {"sdf_offset", {"offset", "voxel_size", "material"}},
            {"sdf_smooth", {"iterations", "voxel_size", "material"}},
            {"svg_extrude", {"path", "width", "height", "detail", "export_profile", "material"}},
            {"import_mesh", {"path", "scale_factor", "flip_yz", "width", "height", "material"}},
            {"export_scene", {"out_path", "mode", "fps", "material"}},
            {"path_trace_render",
             {"samples", "bounces", "resolution", "out_path", "exr_path", "exr_bits", "denoise",
              "material"}}};
        if (!keys.contains(op)) {
            fail(at, "unknown operation '" + op + "'");
        }
        J n = {{"id", id}, {"op", op}, {"inputs", J::array()}};
        size_t p = 0;
        if ((op == "box" || op == "stone") && !positional.empty()) {
            n["dimensions"] = positional[0].value;
            if (!positional[0].dimension.empty() && positional[0].dimension != "length") {
                fail(positional[0].at, op + " dimensions require length");
            }
            p = 1;
        } else if ((op == "import" || op == "auto_rig" || op == "rig_template" ||
                    op == "xpbd_cloth" || op == "svg_extrude" || op == "import_mesh") &&
                   !positional.empty() && positional[0].value.is_string() &&
                   positional[0].dimension != "reference") {
            n["path"] = positional[0].value;
            p = 1;
        } else if (op == "cloth_layer" && !positional.empty()) {
            const auto& guide = positional.front();
            if (!guide.value.is_string() || guide.dimension == "reference" || guide.value == "")
                fail(guide.at, "cloth_layer requires a quoted guide file path");
            n["guides"] = guide.value;
            p = 1;
        } else if (op == "reconstruct_sheet" && !positional.empty() &&
                   positional[0].value.is_string() && positional[0].dimension != "reference") {
            n["turnaround"] = positional[0].value;
            p = 1;
        }
        for (; p < positional.size(); p++) {
            auto& v = positional[p];
            if (v.dimension != "reference") {
                fail(v.at, "positional geometry inputs must be node names; use named parameters");
            }
            n["inputs"].push_back(v.value);
        }
        std::set<std::string> lengths = {
            "detail",    "dimensions",  "bevel",       "profile",
            "height",    "offset",      "center",      "translation",
            "step",      "floor",       "grip_offset", "left_hand_target",
            "amplitude", "gaze_target", "seam_relief", "cloth_thickness",
            "contact_height", "support_offset", "margin", "spread", "rise", "depth", "joint_width",
            "bounds", "inset", "weld_distance", "voxel_size", "edge_length", "width", "thickness",
            "bend_offset", "radius", "amount", "falloff", "cage_extrude", "max_ray",
            "min_dist", "max_dist", "from_coord", "to_coord", "delta_threshold",
            "pos_tol", "curl_radius", "smooth_radius"};
        std::set<std::string> angles = {"twist", "degrees", "rotation_degrees", "max_wrist_bend",
                                        "swing", "max_rotation", "facing", "divergence"};
        std::set<std::string> times = {"time", "duration", "start", "settle", "blend",
                                       "hold_at", "hold_duration"};
        std::set<std::string> nodeRefArgs = {"target", "collider", "part", "prop"};
        for (auto& [key, v] : args) {
            if (std::find(keys[op].begin(), keys[op].end(), key) == keys[op].end()) {
                fail(v.at, "unknown parameter '" + key + "' for " + op);
            }
            if (n.contains(key)) {
                fail(v.at, "duplicate parameter '" + key + "'");
            }
            if ((op == "cloth_layer" || op == "cloth_cut" || op == "cloth_fray") && key == "guides" &&
                (!v.value.is_string() || v.dimension == "reference" || v.value == ""))
                fail(v.at, op + " requires a quoted guide file path");
            if (nodeRefArgs.contains(key)) {
                if (v.dimension != "reference") {
                    fail(v.at, "'" + key + "' for " + op + " must reference a geometry node");
                }
                n[key] = v.value;
                continue;
            }
            std::string required = lengths.contains(key)  ? "length"
                                   : angles.contains(key) ? "angle"
                                   : times.contains(key)  ? "time"
                                                          : "";
            if (v.dimension != "reference" && !v.dimension.empty() && v.dimension != required) {
                fail(v.at, "wrong units for '" + key + "'; expected " +
                               (required.empty() ? "unitless value" : required));
            }
            std::string targetKey = (op == "retarget" && key == "source") ? "motion_source" : key;
            if (n.contains(targetKey)) {
                fail(v.at, "duplicate parameter '" + key + "'");
            }
            n[targetKey] = v.value;
        }
        const std::map<std::string, std::vector<std::string>> required = {
            {"box", {"dimensions"}},
            {"stone", {"dimensions"}},
            {"extrude", {"profile", "height"}},
            {"revolve", {"profile"}},
            {"cloth_layer", {"guides"}},
            {"cloth_cut", {"guides"}},
            {"cloth_fray", {"guides"}},
            {"garment_panels", {"guides"}},
            {"paint", {"material"}},
            {"weather", {"age"}},
            {"fracture", {"pieces"}},
            {"mortise", {"dimensions"}},
            {"tenon", {"dimensions"}},
            {"carve", {"dimensions", "center"}},
            {"cut", {"normal"}},
            {"mirror", {"normal"}},
            {"linear_array", {"count", "step"}},
            {"radial_array", {"count"}},
            {"phyllotaxis_array", {"count", "spread"}},
            {"golden_spiral", {"count", "spread"}},
            {"socket", {"name"}},
            {"import", {"path"}},
            {"reconstruct_sheet", {"turnaround"}},
            {"secondary_motion", {"part"}},
            {"animate", {"keys"}},
            {"motion_match", {"index", "route"}},
            {"hold", {"prop"}},
            {"retarget", {"motion_source"}},
            {"mesh_select", {"name", "by"}},
            {"shrinkwrap", {"target"}},
            {"corrective_smooth", {"target"}},
            {"surface_deform", {"target", "collider"}},
            {"skin_mesh", {"spec"}},
            {"bake_maps", {"target"}},
            {"data_transfer", {"target"}},
            {"nla_layer", {"target"}},
            {"scatter_instances", {"target"}},
            {"svg_extrude", {"path"}},
            {"import_mesh", {"path"}},
            {"export_scene", {"out_path"}}};
        if (auto r = required.find(op); r != required.end()) {
            for (auto& key : r->second) {
                if (!n.contains(key)) {
                    fail(at, "missing parameter '" + key + "' for " + op);
                }
            }
        }
        size_t count = n["inputs"].size();
        bool primitive = op == "box" || op == "stone" || op == "bio_entity" ||
                         op == "reconstruct_sheet" || op == "extrude" || op == "revolve" ||
                         op == "cloth_layer" || op == "skin_mesh" ||
                         op == "import" || op == "svg_extrude" || op == "import_mesh" ||
                         (op == "auto_rig" && n.contains("path")) ||
                         (op == "rig_template" && n.contains("path")) ||
                         (op == "xpbd_cloth" && n.contains("path"));
        bool multiple = op == "union" || op == "subtract" || op == "intersect" || op == "hull" ||
                        op == "crowd_bake" || op == "character_package" ||
                        op == "sdf_union" || op == "sdf_subtract" || op == "sdf_intersect";
        if ((primitive && count != 0) || (!primitive && !multiple && count != 1) ||
            (multiple && count < 1)) {
            fail(at, "wrong number of geometry inputs for " + op);
        }
        // Append secondary node-ref arguments into inputs[] after primary input for DAG tracking
        for (const char* refKey : {"target", "collider", "part", "prop"}) {
            if (n.contains(refKey)) {
                n["inputs"].push_back(n[refKey]);
            }
        }
        for (auto& key : {"count", "segments", "divisions", "pieces", "seed", "octaves", "lobes",
                          "resolution", "grid_resolution", "rows", "cols",
                          "cuts", "max_edges", "iterations", "quads", "levels", "rings",
                          "margin_px", "udim_tiles", "ao_samples", "max_influences", "chain_length",
                          "children", "substeps", "samples", "bounces", "exr_bits"}) {
            if (n.contains(key) &&
                (!n[key].is_number() || std::floor(n[key].get<double>()) != n[key].get<double>())) {
                fail(at, std::string(key) + " must be an integer");
            }
        }
        if (op == "cut" && n.contains("side") && n["side"] != "positive" &&
            n["side"] != "negative") {
            fail(at, "cut side must be positive or negative");
        }
        if (op == "destructible" && n.contains("strength") &&
            (!n["strength"].is_number() || n["strength"].get<double>() <= 0)) {
            fail(at, "strength must be positive");
        }
        if (op == "weather" && (!n["age"].is_number() || n["age"].get<double>() < 0.0 ||
                                n["age"].get<double>() > 1.0)) {
            fail(at, "weather age must be a number in [0, 1]");
        }
        if ((op == "import" || op == "retarget" || op == "gait" || op == "motion_physics" ||
             op == "animate" || op == "foot_fix" || op == "trajectory" || op == "twist_spread" || op == "keep_clear") &&
            n.contains("loop") &&
            !n["loop"].is_boolean()) {
            fail(at, "loop must be true or false");
        }
        if (op == "import" && n.contains("reproject_pbr") && !n["reproject_pbr"].is_boolean()) {
            fail(at, "reproject_pbr must be true or false");
        }
        if (op == "motion_match") {
            for (const char* text : {"index", "route", "kinds", "packs", "words", "exclude"})
                if (n.contains(text) && !n[text].is_string())
                    fail(at, std::string(text) + " must be text in quotes");
            for (const char* number : {"speed", "follow", "stickiness"})
                if (n.contains(number) && (!n[number].is_number() || n[number].get<double>() < 0))
                    fail(at, std::string(number) + " must be a number of zero or more");
        }
        if (op == "animate" && !n["keys"].is_string())
            fail(at, "keys must be the path of a pose keys file");
        if (op == "animate" && n.contains("model") && !n["model"].is_string())
            fail(at, "model must be the path of a pose model file");
        if (op == "hold") {
            for (const char* flag : {"support", "lock", "loop"})
                if (n.contains(flag) && !n[flag].is_boolean())
                    fail(at, std::string(flag) + " must be true or false");
            if (n.contains("hand") && n["hand"] != "right" && n["hand"] != "left")
                fail(at, "hand must be \"right\" or \"left\"");
            if (n.contains("curl") && (!n["curl"].is_number() || n["curl"].get<double>() < 0.0 ||
                                        n["curl"].get<double>() > 1.0))
                fail(at, "curl must be a number in [0, 1]");
        }
        if (op == "foot_fix" && n.contains("in_place") && !n["in_place"].is_boolean())
            fail(at, "in_place must be true or false");
        if (op == "foot_fix" && n.contains("joints") && !n["joints"].is_string())
            fail(at, "joints must be a comma-separated list of joint names");
        if (op == "trajectory" && n.contains("smooth") &&
            (!n["smooth"].is_number() || n["smooth"].get<double>() < 0.0 ||
             n["smooth"].get<double>() > 1.0))
            fail(at, "smooth must be a number in [0, 1]");
        if (op == "character_package") {
            if (n.contains("name") && !n["name"].is_string())
                fail(at, "name must be text in quotes");
            if (n.contains("in_place") && !n["in_place"].is_boolean())
                fail(at, "in_place must be true or false");
        }
        if (op == "crowd_bake") {
            for (const char* number : {"fps", "triangles"})
                if (n.contains(number) && (!n[number].is_number() || n[number].get<double>() < 1 ||
                                           std::floor(n[number].get<double>()) != n[number].get<double>()))
                    fail(at, std::string(number) + " must be a whole number of 1 or more");
            if (n.contains("name") && !n["name"].is_string())
                fail(at, "name must be text in quotes");
        }
        if (op == "twist_spread") {
            if (n.contains("amount") && (!n["amount"].is_number() || n["amount"].get<double>() < 0.0 ||
                                          n["amount"].get<double>() > 1.0))
                fail(at, "amount must be a number in [0, 1]");
            if (n.contains("feet") && !n["feet"].is_boolean())
                fail(at, "feet must be true or false");
            if (n.contains("joints") && !n["joints"].is_string())
                fail(at, "joints must be a comma-separated list of joint names");
        }
        if (op == "trajectory" && n.contains("joint") && !n["joint"].is_string())
            fail(at, "joint must be a joint name");
        if (op == "motion_physics") {
            for (const char* flag : {"correct", "rotation"})
                if (n.contains(flag) && !n[flag].is_boolean())
                    fail(at, std::string(flag) + " must be true or false");
            if (n.contains("follow_through") &&
                (!n["follow_through"].is_number() || n["follow_through"].get<double>() < 0.0 ||
                 n["follow_through"].get<double>() > 1.0))
                fail(at, "follow_through must be a number in [0, 1]");
            if (n.contains("gravity") &&
                (!n["gravity"].is_number() || n["gravity"].get<double>() <= 0.0))
                fail(at, "gravity must be positive");
            if (n.contains("from") && !n["from"].is_string())
                fail(at, "from must be a joint name");
        }
        if (op == "retarget" && n.contains("lock_feet") && !n["lock_feet"].is_boolean()) {
            fail(at, "lock_feet must be true or false");
        }
        if (op == "reconstruct_sheet" && n.contains("pedestal") && !n["pedestal"].is_boolean()) {
            fail(at, "pedestal must be true or false");
        }
        if ((op == "phyllotaxis_array" || op == "golden_spiral")) {
            if (!n["spread"].is_number() || n["spread"].get<double>() <= 0.0) {
                fail(at, op + " spread must be a positive length");
            }
            if (n.contains("taper") && (!n["taper"].is_number() || n["taper"].get<double>() < 0.0 ||
                                        n["taper"].get<double>() > 0.95)) {
                fail(at, op + " taper must be in [0, 0.95]");
            }
        }
        add(n, at);
    }

    void parseMaterialBlock() {
        Token at = peek();
        std::string matName = peek().string ? string() : name();
        if (materials.contains(matName)) {
            fail(at, "duplicate material definition '" + matName + "'");
        }
        expect("{");
        separators();
        J m = {{"name", matName}};
        const std::set<std::string> allowed = {
            "substrate", "pattern",  "scale",  "bump",         "seam_wear", "cavity_patina",
            "roughness", "metallic", "albedo", "patina_color", "emissive"};
        while (peek().text != "}" || peek().string) {
            if (peek().text == "<eof>") {
                fail(peek(), "missing closing '}' for material '" + matName + "'");
            }
            Token kt = peek();
            std::string k = name();
            if (!allowed.contains(k)) {
                fail(kt, "unknown material property '" + k + "'");
            }
            if (!accept(":")) {
                accept("=");
            }
            auto v = value();
            if (!v.dimension.empty()) {
                fail(v.at, "material property '" + k + "' expects a unitless value");
            }
            m[k] = v.value;
            end();
        }
        expect("}");
        end();
        materials[matName] = std::move(m);
    }

    void parseAnatomyBlock() {
        Token at = peek();
        std::string anatName = peek().string ? string() : name();
        if (anatomies.contains(anatName)) {
            fail(at, "duplicate anatomy definition '" + anatName + "'");
        }
        expect("{");
        separators();
        J a = {{"name", anatName}};
        const std::set<std::string> allowed = {"eyelids",
                                               "lips",
                                               "cheekbones",
                                               "nose",
                                               "jaw",
                                               "ears",
                                               "fingers",
                                               "muscle_tone",
                                               "subcutaneous_fat",
                                               "head_scale",
                                               "shoulder_scale",
                                               "hip_scale",
                                               "waist_scale",
                                               "protected_regions"};
        while (peek().text != "}" || peek().string) {
            if (peek().text == "<eof>") {
                fail(peek(), "missing closing '}' for anatomy '" + anatName + "'");
            }
            Token kt = peek();
            std::string k = name();
            if (!allowed.contains(k)) {
                fail(kt, "unknown anatomy sculpt property '" + k + "'");
            }
            if (!accept(":")) {
                accept("=");
            }
            auto v = value();
            if (!v.dimension.empty()) {
                fail(v.at, "anatomy property '" + k + "' expects a unitless value");
            }
            a[k] = v.value;
            end();
        }
        expect("}");
        end();
        anatomies[anatName] = std::move(a);
    }

    void parseAtmosphereBlock() {
        Token at = peek();
        if (!atmosphere.empty()) {
            fail(at, "duplicate atmosphere block in asset");
        }
        expect("{");
        separators();
        const std::set<std::string> allowed = {
            "preset",        "solve_lighting", "density",        "height_falloff", "anisotropy",
            "color",         "plume",          "gi_bounces",     "sun_direction",  "sun_kelvin",
            "sun_intensity", "contrast",       "rim_separation", "bloom"};
        while (peek().text != "}" || peek().string) {
            if (peek().text == "<eof>") {
                fail(peek(), "missing closing '}' for atmosphere block");
            }
            Token kt = peek();
            std::string k = name();
            if (!allowed.contains(k)) {
                fail(kt, "unknown atmosphere property '" + k + "'");
            }
            if (!accept(":")) {
                accept("=");
            }
            auto v = value();
            if (!v.dimension.empty()) {
                fail(v.at, "atmosphere property '" + k + "' expects a unitless value");
            }
            atmosphere[k] = v.value;
            end();
        }
        expect("}");
        end();
    }

    void binding() {
        Token at = peek();
        accept("let");
        std::string id = name();
        expect("=");
        std::string op = name();
        parseOpCall(id, op, at);
        end();
    }

    void parseRequire() {
        Token checkTok = peek();
        std::string check = name();
        expect("(");
        J c = {{"check", check},
               {"source",
                {{"file", filename}, {"line", checkTok.line}, {"column", checkTok.column}}}};
        std::string expectedDim;
        if (check == "contact") {
            auto a = socket();
            expect(",");
            auto b = socket();
            c["a"] = a.first;
            c["socket_a"] = a.second;
            c["b"] = b.first;
            c["socket_b"] = b.second;
            expectedDim = "length";
        } else if (check == "grounding") {
            c["a"] = name();
            expectedDim = "length";
        } else if (check == "interpenetration") {
            c["a"] = name();
            expect(",");
            c["b"] = name();
            expectedDim = "volume";
        } else if (check == "stability") {
            c["a"] = name();
            if (accept(",")) {
                c["support"] = name();
            }
            expectedDim = "angle_or_length";
        } else if (check == "articulation") {
            c["a"] = name();
            expect(",");
            c["b"] = name();
            while (accept(",")) {
                std::string k = name();
                expect(":");
                auto v = value();
                if (k == "pivot" || k == "slide") {
                    if (!v.dimension.empty() && v.dimension != "length") {
                        fail(v.at, k + " requires length coordinates");
                    }
                    c[k] = v.value;
                } else if (k == "axis") {
                    c[k] = v.value;
                } else if (k == "sweep") {
                    if (!v.dimension.empty() && v.dimension != "angle") {
                        fail(v.at, "sweep requires angle units");
                    }
                    c[k] = v.value;
                } else if (k == "socket") {
                    if (!v.value.is_string()) {
                        fail(v.at, "socket requires a quoted socket name");
                    }
                    c[k] = v.value;
                } else if (k == "steps") {
                    c[k] = v.value;
                } else {
                    fail(v.at, "unknown articulation parameter '" + k + "'");
                }
            }
            expectedDim = "volume";
        } else if (check == "playable") {
            bool first = true;
            while (peek().text != ")" || peek().string) {
                if (!first) {
                    expect(",");
                }
                first = false;
                std::string k = name();
                expect(":");
                auto v = value();
                if (k != "from" && k != "to" && k != "radius" && k != "height" && k != "step") {
                    fail(v.at, "unknown playable parameter '" + k + "'");
                }
                if (!v.dimension.empty() && v.dimension != "length") {
                    fail(v.at, "playable parameter '" + k + "' requires length units");
                }
                c[k] = v.value;
            }
            if (!c.contains("from") || !c.contains("to")) {
                fail(checkTok, "playable requires from: [...] and to: [...]");
            }
            expectedDim = "length";
        } else if (check == "budget") {
            std::string metric = name();
            if (metric != "triangles") {
                fail(checkTok, "budget metric must be triangles");
            }
            c["metric"] = metric;
            expectedDim = "";
        } else if (check == "style_compliance") {
            expectedDim = "";
        } else if (check == "uv_valid") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "rig_integrity") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "pose_limits") {
            c["a"] = name();
            expectedDim = "angle";
        } else if (check == "motion_quality" || check == "motion_physics") {
            c["a"] = name();
            expectedDim = "length";
        } else if (check == "grip_quality") {
            c["a"] = name();
            expectedDim = "length";
        } else if (check == "morph_integrity") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "drape_quality") {
            c["a"] = name();
            expectedDim = "length";
        } else if (check == "pbr_valid") {
            if (peek().text != ")" || peek().string) {
                c["a"] = name();
            }
            expectedDim = "";
        } else if (check == "lighting_quality") {
            expectedDim = "";
        } else if (check == "detail_spectrum") {
            if (peek().text != ")" || peek().string) {
                c["a"] = name();
            }
            expectedDim = "";
        } else if (check == "bio_plausibility") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "view_consistency") {
            expectedDim = "";
        } else if (check == "reference_fit") {
            c["a"] = name();
            if (accept(",")) {
                c["ref"] = peek().string ? string() : name();
            }
            expectedDim = "";
        } else if (check == "sheet_fidelity") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "remesh_deviation") {
            c["a"] = name();
            if (accept(",")) {
                c["b"] = name();
            }
            expectedDim = "length";
        } else if (check == "self_intersections" || check == "non_manifold_edges" ||
                   check == "non_quad_share" || check == "uv_stretch" ||
                   check == "visible_seam_share" || check == "bake_ray_misses" ||
                   check == "joint_stretch" || check == "unweighted_vertices" ||
                   check == "cloth_penetrations" || check == "scatter_overlaps" ||
                   check == "sdf_volume_drift" || check == "render_noise") {
            c["a"] = name();
            expectedDim = "";
        } else if (check == "constraint_error" || check == "foot_slip" ||
                   check == "sim_decode_error" || check == "fbx_roundtrip_error") {
            c["a"] = name();
            expectedDim = "length";
        } else if (check == "clip_pop_deg") {
            c["a"] = name();
            expectedDim = "angle";
        } else if (check == "line_art_chamfer") {
            c["a"] = name();
            while (accept(",")) {
                std::string k = name();
                expect(":");
                auto v = value();
                if (k != "views") {
                    fail(v.at, "unknown line_art_chamfer parameter '" + k + "'");
                }
                if (!v.value.is_string()) {
                    fail(v.at, "views requires a quoted views.json path");
                }
                c[k] = v.value;
            }
            expectedDim = "";
        } else if (check == "thin_walls") {
            c["a"] = name();
            if (accept(",")) {
                std::string k = name();
                expect(":");
                auto v = value();
                if (k != "min_thickness") {
                    fail(v.at, "unknown thin_walls parameter '" + k + "'");
                }
                if (!v.dimension.empty() && v.dimension != "length") {
                    fail(v.at, "min_thickness requires length units");
                }
                c[k] = v.value;
            }
            expectedDim = "";
        } else {
            fail(checkTok, "unknown spatial or lint check '" + check + "'");
        }
        expect(")");
        bool strict = !accept("<=");
        if (strict) {
            expect("<");
        }
        c["strict"] = strict;
        auto v = value();
        if (!v.value.is_number()) {
            fail(v.at, "tolerance must be numeric");
        }
        if (expectedDim == "angle_or_length") {
            if (!v.dimension.empty() && v.dimension != "angle" && v.dimension != "length") {
                fail(v.at, "stability tolerance expects angle (deg) or length (m/cm/mm)");
            }
            c["unit"] = v.dimension.empty() ? "angle" : v.dimension;
        } else if (!v.dimension.empty() && v.dimension != expectedDim) {
            fail(v.at, "wrong tolerance units; expected " +
                           (expectedDim.empty() ? "unitless number" : expectedDim));
        }
        c["tolerance"] = v.value;
        assertions.push_back(c);
        end();
    }

  public:
    Parser(const std::string& source, std::string file,
           std::map<std::string, std::string> overrides)
        : tokens(tokenizeSource(source, file)), filename(std::move(file)),
          rawOverrides(std::move(overrides)) {}

    J parse() {
        separators();
        expect("asset");
        std::string asset = name();
        expect("{");
        separators();
        J outputs = J::array();
        while (peek().text != "}" || peek().string) {
            if (peek().text == "<eof>") {
                fail(peek(), "missing asset closing brace");
            }
            if (accept("param")) {
                parseParam();
            } else if (accept("role")) {
                assetRole = string();
                end();
            } else if (accept("use_style")) {
                assetStyle = string();
                end();
            } else if (accept("tags")) {
                do {
                    tags.push_back(string());
                } while (accept(","));
                end();
            } else if (accept("variants")) {
                do {
                    variants.push_back(string());
                } while (accept(","));
                end();
            } else if (accept("material")) {
                parseMaterialBlock();
            } else if (accept("anatomy")) {
                parseAnatomyBlock();
            } else if (accept("atmosphere")) {
                parseAtmosphereBlock();
            } else if (accept("concept")) {
                std::string id = name(), path = string();
                std::string prompt;
                if (accept("prompt")) {
                    prompt = string();
                }
                concepts.push_back({{"id", id}, {"path", path}, {"prompt", prompt}});
                end();
            } else if (accept("mount")) {
                Token at = peek();
                auto s = socket();
                expect("->");
                auto t = socket();
                expect("flush");
                std::string output;
                if (accept("as")) {
                    output = name();
                } else {
                    fail(peek(), "mount requires 'as placed_name'; source nodes remain immutable");
                }
                add({{"id", output},
                     {"op", "attach"},
                     {"inputs", {s.first, t.first}},
                     {"source_socket", s.second},
                     {"target_socket", t.second}},
                    at);
                end();
            } else if (accept("require")) {
                parseRequire();
            } else if (accept("show")) {
                do {
                    outputs.push_back(name());
                } while (accept(","));
                end();
            } else if (accept("inspect")) {
                J modes = J::array();
                while ((peek().text != ";" || peek().string) &&
                       (peek().text != "}" || peek().string)) {
                    modes.push_back(name());
                }
                actions.push_back({{"kind", "inspect"}, {"modes", modes}});
                end();
            } else if (accept("capture")) {
                J action = {{"kind", "capture"}, {"mode", name()}};
                while ((peek().text != ";" || peek().string) &&
                       (peek().text != "}" || peek().string)) {
                    std::string key = name();
                    expect(":");
                    auto v = value();
                    if (key != "duration" && key != "fps" && key != "loop" && key != "follow") {
                        fail(v.at, "unknown capture parameter");
                    }
                    if (key == "duration" && !v.dimension.empty() && v.dimension != "time") {
                        fail(v.at, "capture duration requires seconds");
                    }
                    if (key == "fps" &&
                        (!v.value.is_number() || !v.dimension.empty() ||
                         std::floor(v.value.get<double>()) != v.value.get<double>())) {
                        fail(v.at, "fps must be a unitless integer");
                    }
                    if (key == "loop" && !v.value.is_boolean()) {
                        fail(v.at, "capture loop must be true or false");
                    }
                    if (key == "follow" && !v.value.is_boolean()) {
                        fail(v.at, "capture follow must be true or false");
                    }
                    action[key] = v.value;
                }
                actions.push_back(action);
                end();
            } else {
                binding();
            }
        }
        expect("}");
        separators();
        expect("<eof>");
        for (const auto& [key, value] : rawOverrides) {
            if (!params.contains(key))
                fail(tokens.front(),
                     "unknown parameter override '" + key + "' in asset '" + asset + "'");
        }
        if (outputs.empty()) {
            fail(tokens[0], "asset requires 'show node, ...' to select its assembled pieces");
        }
        J out = {{"schema", "forge.recipe/1"},
                 {"language", "forge/0.8"},
                 {"asset", asset},
                 {"nodes", nodes},
                 {"outputs", outputs},
                 {"assertions", assertions},
                 {"actions", actions},
                 {"concepts", concepts}};
        if (!materials.empty()) {
            out["materials"] = materials;
        }
        if (!anatomies.empty()) {
            out["anatomies"] = anatomies;
        }
        if (!atmosphere.empty()) {
            out["atmosphere"] = atmosphere;
        }
        if (!paramSpecs.empty()) {
            out["params"] = paramSpecs;
        }
        if (!assetRole.empty()) {
            out["role"] = assetRole;
        }
        if (!assetStyle.empty()) {
            out["style"] = assetStyle;
        }
        if (!tags.empty()) {
            out["tags"] = tags;
        }
        if (!variants.empty()) {
            out["variants"] = variants;
        }
        return out;
    }
};
} // namespace

nlohmann::json compileForge(const std::string& source, const std::string& filename,
                            const std::map<std::string, std::string>& paramOverrides) {
    return Parser(source, filename, paramOverrides).parse();
}
} // namespace forge
