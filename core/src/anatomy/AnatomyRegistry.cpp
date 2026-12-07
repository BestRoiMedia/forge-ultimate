#include "forge/anatomy/AnatomyRegistry.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace forge::anatomy {
namespace fs = std::filesystem;

namespace {

static std::vector<std::string> splitSemiList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ';')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        size_t b = item.find_last_not_of(" \t\r\n");
        if (a != std::string::npos && b != std::string::npos) {
            out.push_back(item.substr(a, b - a + 1));
        }
    }
    return out;
}

static bool isNonSurfaceFamily(const std::string& fam) {
    return fam == "joint_constraint" || fam == "tension_constraint" || fam == "attachment_socket" ||
           fam == "routing_surface";
}

struct RegToken {
    std::string text;
    SourceSpan span;
};

static std::vector<RegToken> lexRegistry(const std::string& src, const std::string& file) {
    std::vector<RegToken> toks;
    int line = 1, col = 1;
    size_t i = 0, n = src.size();
    while (i < n) {
        char c = src[i];
        if (c == '\n') {
            line++;
            col = 1;
            i++;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            col++;
            i++;
            continue;
        }
        if (c == '#' || (c == '/' && i + 1 < n && src[i + 1] == '/')) {
            while (i < n && src[i] != '\n') {
                i++;
            }
            continue;
        }
        if (c == ';' || c == ':' || c == '{' || c == '}' || c == '[' || c == ']' || c == ',') {
            toks.push_back({std::string(1, c), {file, line, col}});
            col++;
            i++;
            continue;
        }
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.') {
            int startCol = col;
            size_t start = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_' ||
                             src[i] == '.')) {
                i++;
                col++;
            }
            toks.push_back({src.substr(start, i - start), {file, line, startCol}});
            continue;
        }
        throw AnatomyError({file, line, col},
                           std::string("unexpected character '") + c + "' in FANA_REGISTRY");
    }
    toks.push_back({"<eof>", {file, line, col}});
    return toks;
}

static bool isIdent(const std::string& s) {
    if (s.empty() || !(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) {
        return false;
    }
    for (char c : s) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
            return false;
        }
    }
    return true;
}

static bool isUnsignedInt(const std::string& s) {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

} // namespace

bool isValidFanaPath(const std::string& p) {
    if (p.empty() || p.front() == '.' || p.back() == '.') {
        return false;
    }
    std::stringstream ss(p);
    std::string seg;
    bool first = true;
    while (std::getline(ss, seg, '.')) {
        if (seg.empty()) {
            return false;
        }
        if (first) {
            if (!isIdent(seg)) {
                return false;
            }
            first = false;
        } else {
            if (!isIdent(seg) && !isUnsignedInt(seg)) {
                return false;
            }
        }
    }
    return true;
}

std::map<std::string, FamilyContract> loadBuiltinFamilyContracts() {
    static const char* kBuiltinTSV =
        R"(family	mathematical_output	required_bindings	validation
bone_volume	closed_loft_and_articular_charts	center_curve; transported_frames; section_reference_radius; section_coefficients; caps; rigid_bind; landmarks; cortical_thickness; presence	closed_oriented_boundary; positive_sections; rigid_length; bounded_distance
organ_volume	multi_chart_closed_volume	lobed_chart_graph; local_frame; dimensions; attachments; compliance; presence	closed_boundary; no_silent_physiology_claim; overlap_policy
skin_chart	trimmed_bicubic_patch	control_lattice; knot_vectors; trim_loops; seam_maps; thickness; sliding_constraints; parent_drivers	G0_G1_seams; no_folds; preserved_apertures; bounds
surface_patch	trimmed_bicubic_patch	control_lattice; trims; thickness; attachment; material_coordinates	orientation; seam_error; bounded_projection
cavity	oriented_negative_tissue_domain	rim_curve; interior_charts; depth_extent; adjacency; presence	open_aperture_preserved; tissue_closedness; collision_sign
layer_shell	finite_thickness_offset_domain	parent_surface; layer_thickness; variation_chart; material; contact_order	positive_thickness; no_layer_inversion; distance_validity
eye_layer	sphere_cap_annulus_or_optical_aperture	globe_frame; radius_or_axes; role; cap_shape; aperture; optical_material	role_correct; noninterpenetration; orientation; attachment
eyelid_band	curved_band_on_globe	upper_lower_curves; canthus_anchors; thickness; globe_ref; contact_curve; blink_parameter	canthus_shared; globe_contact; blink_seal; no_lid_inversion
ear_patch	trimmed_relief_chart	root_attachment; helix_rim; antihelix_branches; concha_boundary; canal; thickness	relief_not_flat_sticker; posterior_attachment; open_concha; bounded_trim
muscle_bundle	deformable_fascicle_sweep	origin_patch; insertion_patch; centerline; section_area; rest_volume; tendon_refs; fiber_direction; activation; constitutive_law	bound_attachment; positive_Jacobian; measured_volume_error; routing
joint_constraint	residual_and_Jacobian	parent_child_frames; articular_surfaces; DOFs; coupling; limits; compliance; physical_owner	valid_SE3; range_and_surface_contact; no_duplicate_owner
tension_constraint	tension_only_residual	attachment_pair; slack_length; strain_curve; routing; physical_owner	no_compressive_force; strain_and_attachment_errors
cartilage_layer	compliant_surface_shell	articular_parent; thickness_field; constitutive_law; contact_surfaces	positive_thickness; coherent_contact; no_bone_penetration
routed_tendon	constrained_swept_curve	origin_insertion; pulley_surfaces; sheath_clearance; rest_length; section; friction	tension_path; no_bone_intersection; attachment; strain
routing_surface	contact_patch_and_path_constraints	parent_chart; contact_domain; allowed_sliding; wrap_direction; thickness	orientation; route_continuity; contact_clearance
branching_tube	bounded_branch_sweep	centerline_tree; radii; junctions; parent_binding; LOD; presence	positive_radii; branch_continuity; bounded_count; no_physiology_claim
nail_plate	curved_thin_plate	bed_chart; proximal_fold; free_edge; thickness; attachment	bed_contact; positive_thickness; free_edge_clearance
tooth_layer	nested_crown_root_volumes	socket; crown_root_shapes; enamel_dentin_thickness; eruption; presence	rigid_attachment; layer_order; jaw_contact; absence_explicit
bounded_detail	band_limited_chart_displacement_or_material	chart_ref; amplitude; frequency; gradient_bound; channels; provenance	no_fold; no_identity_erasure; color_not_shape
strand_field	follicle_anchored_elastic_rods	follicle_density; growth_frame; curves; radius; seed; elastic_parameters; LOD	anchored_roots; bounded_count; no_helmet_solid
attachment_socket	oriented_chart_frame	parent_feature; chart_parameter; contact_normal; tangent; sliding_DOF; semantic_role	resolved_parent; normalized_basis; contact_error
garment_shell	sewn_material_charts_with_drape	patterns; seams; ease; grain; thickness; material; sockets; collision_layers; solver_state	rest_pattern_preserved; cloth_contact; layer_clearance; pose_regression
)";
    return parseFamiliesTSV(kBuiltinTSV, "<builtin:FAMILIES.tsv>");
}

std::map<std::string, FamilyContract> parseFamiliesTSV(const std::string& tsvText,
                                                       const std::string& filename) {
    std::map<std::string, FamilyContract> out;
    std::istringstream ss(tsvText);
    std::string line;
    int lineNo = 0;
    while (std::getline(ss, line)) {
        lineNo++;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::vector<std::string> cols;
        std::stringstream ls(line);
        std::string cell;
        while (std::getline(ls, cell, '\t')) {
            cols.push_back(cell);
        }
        if (lineNo == 1 && !cols.empty() && cols[0] == "family") {
            continue;
        }
        if (cols.size() < 4) {
            throw AnatomyError({filename, lineNo, 1}, "FAMILIES.tsv row requires 4 tab columns");
        }
        if (!isIdent(cols[0])) {
            throw AnatomyError({filename, lineNo, 1},
                               "invalid family identifier '" + cols[0] + "'");
        }
        if (out.contains(cols[0])) {
            throw AnatomyError({filename, lineNo, 1}, "duplicate family '" + cols[0] + "'");
        }
        FamilyContract fc;
        fc.name = cols[0];
        fc.mathematicalOutput = cols[1];
        fc.requiredBindings = splitSemiList(cols[2]);
        fc.validations = splitSemiList(cols[3]);
        fc.producesSurfaceField = !isNonSurfaceFamily(fc.name);
        out[fc.name] = std::move(fc);
    }
    return out;
}

std::map<std::string, FamilyContract> loadFamiliesTSVFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open FAMILIES.tsv: " + path);
    }
    std::string text((std::istreambuf_iterator<char>(f)), {});
    return parseFamiliesTSV(text, path);
}

ParsedRegistry parseFanaRegistry(const std::string& source, const std::string& filename,
                                 const std::map<std::string, FamilyContract>* customFamilies) {
    ParsedRegistry reg;
    reg.families = customFamilies ? *customFamilies : loadBuiltinFamilyContracts();

    auto toks = lexRegistry(source, filename);
    size_t pos = 0;
    auto peek = [&]() -> const RegToken& { return toks[pos]; };
    auto consume = [&]() -> const RegToken& { return toks[pos++]; };
    auto expect = [&](const std::string& text) -> const RegToken& {
        if (peek().text != text) {
            throw AnatomyError(peek().span, "expected '" + text + "', got '" + peek().text + "'");
        }
        return consume();
    };

    expect("FANA_REGISTRY");
    const auto& verTok = consume();
    {
        auto dot = verTok.text.find('.');
        if (dot == std::string::npos || !isUnsignedInt(verTok.text.substr(0, dot)) ||
            !isUnsignedInt(verTok.text.substr(dot + 1))) {
            throw AnatomyError(verTok.span, "invalid FANA_REGISTRY version '" + verTok.text +
                                                "' (expected major.minor)");
        }
    }
    reg.version = verTok.text;
    expect(";");

    static const std::set<std::string> kValidTiers = {
        "hero", "detail", "internal", "clothing", "internal_optional", "optional_variant"};

    // Known anatomical shared-physical-structure aliases (SPEC.txt Section 1 line 40):
    // Named spinal joints share physical disc/articular structures with indexed spinal segments.
    static const std::map<std::string, std::string> kKnownSharedOwners = {
        {"joint.mid.atlanto_occipital", "physical.joint.C0_C1"},
        {"joint.mid.atlanto_axial", "physical.joint.C1_C2"},
        {"joint.spine.segment1", "physical.joint.C1_C2"},
        {"joint.mid.lumbosacral", "physical.joint.L5_S1"},
        {"joint.spine.segment23", "physical.joint.L5_S1"},
        {"skin.L.upper_eyelid", "eye.L.upper_lid"},
        {"skin.R.upper_eyelid", "eye.R.upper_lid"},
        {"skin.L.lower_eyelid", "eye.L.lower_lid"},
        {"skin.R.lower_eyelid", "eye.R.lower_lid"}};

    std::set<std::string> seenOwners;

    while (peek().text != "<eof>") {
        const auto& kwTok = expect("feature");
        const auto& idTok = consume();
        if (!isValidFanaPath(idTok.text)) {
            throw AnatomyError(idTok.span, "invalid feature path '" + idTok.text + "'");
        }
        if (reg.indexById.contains(idTok.text)) {
            throw AnatomyError(idTok.span, "duplicate feature ID '" + idTok.text + "'");
        }
        expect(":");
        const auto& famTok = consume();
        if (!isIdent(famTok.text) || !reg.families.contains(famTok.text)) {
            throw AnatomyError(famTok.span, "undefined anatomy family '" + famTok.text + "'");
        }
        expect("{");
        expect("frame");
        const auto& frameTok = consume();
        if (!isValidFanaPath(frameTok.text)) {
            throw AnatomyError(frameTok.span, "invalid frame path '" + frameTok.text + "'");
        }
        expect(";");

        expect("inputs");
        expect("[");
        std::vector<std::string> inputs;
        if (peek().text != "]") {
            while (true) {
                const auto& inTok = consume();
                if (!isValidFanaPath(inTok.text)) {
                    throw AnatomyError(inTok.span, "invalid input slot path '" + inTok.text + "'");
                }
                inputs.push_back(inTok.text);
                if (peek().text == ",") {
                    consume();
                } else {
                    break;
                }
            }
        }
        if (inputs.empty()) {
            throw AnatomyError(kwTok.span,
                               "feature '" + idTok.text + "' must declare at least one input slot");
        }
        expect("]");
        expect(";");

        expect("tier");
        const auto& tierTok = consume();
        if (!isIdent(tierTok.text) || !kValidTiers.contains(tierTok.text)) {
            throw AnatomyError(tierTok.span, "unknown feature tier '" + tierTok.text + "'");
        }
        expect(";");

        expect("evidence");
        const auto& evTok = consume();
        auto evOpt = parseEvidenceKind(evTok.text);
        if (!evOpt.has_value()) {
            throw AnatomyError(evTok.span, "unknown evidence enum '" + evTok.text + "'");
        }
        expect(";");
        expect("}");

        RegistryFeature feat;
        feat.id = idTok.text;
        feat.family = famTok.text;
        feat.frame = frameTok.text;
        feat.inputs = std::move(inputs);
        feat.tier = tierTok.text;
        feat.evidence = *evOpt;
        feat.span = kwTok.span;

        if (auto aliasIt = kKnownSharedOwners.find(feat.id); aliasIt != kKnownSharedOwners.end()) {
            feat.physicalOwner = aliasIt->second;
            if (seenOwners.contains(feat.physicalOwner)) {
                feat.isAlias = true;
                reg.aliasToCanonicalOwner[feat.id] = feat.physicalOwner;
            } else {
                seenOwners.insert(feat.physicalOwner);
            }
        } else {
            feat.physicalOwner = feat.id;
            seenOwners.insert(feat.physicalOwner);
        }

        if (feat.family == "bone_volume") {
            reg.boneBlueprintCount++;
        }
        if (feat.evidence == EvidenceKind::UNBOUND) {
            for (const auto& slot : feat.inputs) {
                reg.unresolvedSlots.push_back(feat.id + "->" + slot);
            }
        }

        reg.indexById[feat.id] = reg.features.size();
        reg.features.push_back(std::move(feat));
    }

    // Verify bilateral symmetry completeness: every .L. feature must have a matching .R. feature
    // of the identical family!
    for (const auto& f : reg.features) {
        auto posL = f.id.find(".L.");
        if (posL != std::string::npos) {
            std::string partner = f.id;
            partner.replace(posL, 3, ".R.");
            auto it = reg.indexById.find(partner);
            if (it == reg.indexById.end()) {
                throw AnatomyError(f.span, "missing bilateral '.R.' counterpart '" + partner +
                                               "' for '" + f.id + "'");
            }
            if (reg.features[it->second].family != f.family) {
                throw AnatomyError(f.span, "bilateral counterpart '" + partner +
                                               "' has mismatched family '" +
                                               reg.features[it->second].family + "'");
            }
        }
    }

    return reg;
}

ParsedRegistry loadFanaRegistryFile(const std::string& path, const std::string& familiesTsvPath) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open FANA registry file: " + path);
    }
    std::string src((std::istreambuf_iterator<char>(f)), {});
    if (!familiesTsvPath.empty()) {
        auto fams = loadFamiliesTSVFile(familiesTsvPath);
        return parseFanaRegistry(src, path, &fams);
    }
    fs::path sibling = fs::path(path).parent_path() / "FAMILIES.tsv";
    if (fs::is_regular_file(sibling)) {
        auto fams = loadFamiliesTSVFile(sibling.string());
        return parseFanaRegistry(src, path, &fams);
    }
    return parseFanaRegistry(src, path, nullptr);
}

nlohmann::json ParsedRegistry::summaryJSON() const {
    std::map<std::string, size_t> byFamily, byTier;
    for (const auto& f : features) {
        byFamily[f.family]++;
        byTier[f.tier]++;
    }
    return {{"version", version},
            {"feature_count", features.size()},
            {"bone_blueprint_instances", boneBlueprintCount},
            {"unresolved_slot_count", unresolvedSlots.size()},
            {"shared_owner_aliases", aliasToCanonicalOwner.size()},
            {"counts_by_family", byFamily},
            {"counts_by_tier", byTier}};
}

nlohmann::json InstantiationValidation::toJSON() const {
    return {{"ok", ok},
            {"unresolved_mandatory_count", unresolvedMandatory.size()},
            {"unresolved_mandatory_sample",
             std::vector<std::string>(unresolvedMandatory.begin(),
                                      unresolvedMandatory.begin() +
                                          std::min<size_t>(16, unresolvedMandatory.size()))},
            {"undeclared_optional_drops", undeclaredOptionalDrops},
            {"duplicate_owner_conflicts", duplicateOwnerConflicts},
            {"missing_family_bindings", missingFamilyBindings}};
}

InstantiationValidation
validateBindingsForInstantiation(const ParsedRegistry& reg,
                                 const std::map<std::string, BindingRecord>& bindings,
                                 const std::set<std::string>& scopePrefixes) {
    InstantiationValidation out;
    std::map<std::string, std::string> activeConstraintOwners;

    auto inScope = [&](const std::string& id) {
        if (scopePrefixes.empty()) {
            return true;
        }
        for (const auto& pre : scopePrefixes) {
            if (id.rfind(pre, 0) == 0) {
                return true;
            }
        }
        return false;
    };

    for (const auto& feat : reg.features) {
        if (!inScope(feat.id)) {
            continue;
        }
        auto bit = bindings.find(feat.id);
        bool isMandatory = (feat.tier == "hero");

        if (bit == bindings.end()) {
            if (isMandatory) {
                out.unresolvedMandatory.push_back(feat.id);
            } else {
                // SPEC.txt G0: "All optional/absent features declared, never silently dropped."
                out.undeclaredOptionalDrops.push_back(feat.id);
            }
            continue;
        }

        const BindingRecord& br = bit->second;
        if (br.presence != PresenceState::Present) {
            continue; // Explicitly declared absent or optional_uninstantiated!
        }

        if (br.evidence == EvidenceKind::UNBOUND) {
            out.unresolvedMandatory.push_back(feat.id + " (evidence=UNBOUND)");
            continue;
        }

        // Prevent duplicate physical-owner constraint application
        if (feat.family == "joint_constraint" || feat.family == "tension_constraint") {
            std::string owner = br.physicalOwner.empty() ? feat.physicalOwner : br.physicalOwner;
            if (auto prev = activeConstraintOwners.find(owner);
                prev != activeConstraintOwners.end() && !feat.isAlias) {
                out.duplicateOwnerConflicts.push_back(owner + " claimed by both '" + prev->second +
                                                      "' and '" + feat.id + "'");
            } else {
                activeConstraintOwners[owner] = feat.id;
            }
        }

        // Verify family contract required binding slots are represented in
        // scalar/vec3/array/attachments
        if (auto fit = reg.families.find(feat.family); fit != reg.families.end()) {
            for (const auto& reqSlot : fit->second.requiredBindings) {
                if (reqSlot == "presence" || reqSlot == "physical_owner" ||
                    reqSlot == "local_frame") {
                    continue;
                }
                bool present =
                    br.scalarParams.contains(reqSlot) || br.vec3Params.contains(reqSlot) ||
                    br.arrayParams.contains(reqSlot) ||
                    (!br.attachments.empty() && (reqSlot.find("attach") != std::string::npos ||
                                                 reqSlot.find("ref") != std::string::npos ||
                                                 reqSlot.find("parent") != std::string::npos ||
                                                 reqSlot.find("socket") != std::string::npos ||
                                                 reqSlot.find("canthus") != std::string::npos ||
                                                 reqSlot.find("landmarks") != std::string::npos));
                if (!present) {
                    out.missingFamilyBindings.push_back(feat.id + " missing '" + reqSlot + "'");
                }
            }
        }
    }

    out.ok = out.unresolvedMandatory.empty() && out.undeclaredOptionalDrops.empty() &&
             out.duplicateOwnerConflicts.empty() && out.missingFamilyBindings.empty();
    return out;
}

std::vector<ReferenceViewDecl> loadReferencesTSVFile(const std::string& tsvPath) {
    std::ifstream f(tsvPath);
    if (!f) {
        throw std::runtime_error("cannot open references.tsv: " + tsvPath);
    }
    fs::path baseDir = fs::path(tsvPath).parent_path();
    std::vector<ReferenceViewDecl> out;
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        lineNo++;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::vector<std::string> cols;
        std::stringstream ls(line);
        std::string cell;
        while (std::getline(ls, cell, '\t')) {
            cols.push_back(cell);
        }
        if (lineNo == 1 && !cols.empty() && cols[0] == "id") {
            continue;
        }
        if (cols.size() < 4) {
            throw AnatomyError({tsvPath, lineNo, 1}, "references.tsv requires 4 tab columns");
        }
        ReferenceViewDecl decl;
        decl.id = cols[0];
        fs::path imgPath = cols[1];
        if (imgPath.is_relative()) {
            imgPath = baseDir / imgPath;
        }
        decl.path = imgPath.string();
        auto ev = parseEvidenceKind(cols[2]);
        if (!ev.has_value()) {
            throw AnatomyError({tsvPath, lineNo, 1}, "unknown evidence '" + cols[2] + "'");
        }
        decl.evidence = *ev;
        decl.role = cols[3];

        // Assign canonical nominal camera directions in FANA coordinates (+X=subj left, +Y=up,
        // +Z=posterior):
        if (decl.id == "front" || decl.id == "eyes") {
            decl.cameraPositionDir = {0.0, 0.0, -1.0};
            decl.hasExplicitCamera = true;
        } else if (decl.id == "side" || decl.id == "nose-lips" || decl.id == "ear") {
            // Subject's anatomical left side (+X) facing left on screen when camera is at +X!
            decl.cameraPositionDir = {1.0, 0.0, 0.0};
            decl.hasExplicitCamera = true;
        } else if (decl.id == "three-quarter" || decl.id == "mouth-jaw") {
            decl.cameraPositionDir = normalize3({0.56, 0.02, -0.83});
            decl.hasExplicitCamera = true;
        } else if (decl.id == "under-chin") {
            decl.cameraPositionDir = normalize3({0.46, -0.34, -0.82});
            decl.hasExplicitCamera = true;
        } else if (decl.id == "back") {
            decl.cameraPositionDir = {0.0, 0.0, 1.0};
            decl.hasExplicitCamera = true;
        }
        out.push_back(std::move(decl));
    }
    return out;
}

nlohmann::json ReferenceCoverageReport::toJSON() const {
    return {{"total_views", totalViews},
            {"head_front_present", headFrontPresent},
            {"head_profile_present", headProfilePresent},
            {"head_oblique_present", headObliquePresent},
            {"head_under_jaw_present", headUnderJawPresent},
            {"head_rear_present", headRearPresent},
            {"posterior_is_proposed_design", posteriorIsProposedDesign},
            {"body_measured_or_observed", bodyMeasuredOrObserved},
            {"valid", valid},
            {"errors", errors},
            {"missing_coverage", missingCoverage}};
}

ReferenceCoverageReport auditReferenceCoverage(const std::vector<ReferenceViewDecl>& views,
                                               bool requireFullBodyApproval) {
    ReferenceCoverageReport rep;
    rep.totalViews = views.size();
    std::set<std::string> seenIds;

    const double cos30 = std::cos(30.0 * 3.14159265358979323846 / 180.0);
    const double sin45 = std::sin(45.0 * 3.14159265358979323846 / 180.0);

    for (const auto& v : views) {
        if (!seenIds.insert(v.id).second) {
            rep.valid = false;
            rep.errors.push_back("duplicate reference view id '" + v.id + "'");
        }
        Vec3d dir = normalize3(v.cameraPositionDir, {0.0, 0.0, -1.0});

        if (v.id == "back" || v.role.find("posterior") != std::string::npos) {
            // SPEC.txt Section 7 & G0: "A view named 'back' with a front-facing camera does not
            // satisfy rear coverage." Posterior hemisphere means camera sits on +Z side (dir.z >=
            // cos(30 deg)) with |dir.y| <= sin(45 deg)!
            if (!v.hasExplicitCamera || dir.z < cos30 || std::abs(dir.y) > sin45) {
                rep.valid = false;
                rep.errors.push_back("mismatched posterior camera orientation on view '" + v.id +
                                     "': cameraPositionDir.z=" + std::to_string(dir.z) +
                                     " does not face the posterior (+Z) occiput within 30 degrees");
            } else {
                rep.headRearPresent = true;
                if (v.evidence == EvidenceKind::INFERRED_GENERATED_LATER ||
                    v.evidence == EvidenceKind::INFERRED_GENERATED ||
                    v.evidence == EvidenceKind::DESIGN_PRIOR) {
                    rep.posteriorIsProposedDesign = true;
                }
            }
        }
        if (dir.z < -0.85 && std::abs(dir.x) < 0.35 && std::abs(dir.y) < 0.35) {
            rep.headFrontPresent = true;
        }
        if (std::abs(dir.x) > 0.85 && std::abs(dir.y) < 0.35) {
            rep.headProfilePresent = true;
        }
        if (dir.z < -0.45 && std::abs(dir.x) >= 0.35 && std::abs(dir.y) < 0.25) {
            rep.headObliquePresent = true;
        }
        if (dir.y < -0.22 && dir.z < -0.35) {
            rep.headUnderJawPresent = true;
        }
    }

    if (!rep.headFrontPresent) {
        rep.missingCoverage.push_back("head.front");
    }
    if (!rep.headProfilePresent) {
        rep.missingCoverage.push_back("head.profile");
    }
    if (!rep.headObliquePresent) {
        rep.missingCoverage.push_back("head.three_quarter");
    }
    if (!rep.headUnderJawPresent) {
        rep.missingCoverage.push_back("head.under_jaw");
    }
    if (!rep.headRearPresent) {
        rep.missingCoverage.push_back("rear_missing:head.posterior_occiput_and_nape");
    }

    // Body observations are explicitly absent in the head reference set (SPEC.txt Section 1 & 7)
    if (!rep.bodyMeasuredOrObserved) {
        rep.missingCoverage.push_back("body.proportions_design_prior_only");
        rep.missingCoverage.push_back("hands.palm_dorsal_design_prior_only");
        rep.missingCoverage.push_back("feet.plantar_dorsal_design_prior_only");
        if (requireFullBodyApproval) {
            rep.valid = false;
            rep.errors.push_back(
                "full-body visual likeness approval blocked: body/hands/feet rely on design_prior "
                "without measured subject body references");
        }
    }

    return rep;
}

} // namespace forge::anatomy
