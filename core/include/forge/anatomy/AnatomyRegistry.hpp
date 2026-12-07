#pragma once
#include "forge/anatomy/AnatomyTypes.hpp"
#include <map>
#include <set>
#include <string>
#include <vector>

namespace forge::anatomy {

struct FamilyContract {
    std::string name;
    std::string mathematicalOutput;
    std::vector<std::string> requiredBindings;
    std::vector<std::string> validations;
    bool producesSurfaceField{true};
};

struct RegistryFeature {
    std::string id;
    std::string family;
    std::string frame;
    std::vector<std::string> inputs;
    std::string tier;
    EvidenceKind evidence{EvidenceKind::UNBOUND};
    std::string physicalOwner; // Canonical physical structure owner (prevents duplicate constraint
                               // application)
    bool isAlias{false};
    SourceSpan span;
};

struct ParsedRegistry {
    std::string version;
    std::vector<RegistryFeature> features;
    std::map<std::string, size_t> indexById;
    std::map<std::string, FamilyContract> families;
    std::vector<std::string> unresolvedSlots;
    std::map<std::string, std::string> aliasToCanonicalOwner;
    size_t boneBlueprintCount{0};

    nlohmann::json summaryJSON() const;
};

struct ReferenceViewDecl {
    std::string id;
    std::string path;
    EvidenceKind evidence{EvidenceKind::INFERRED_GENERATED};
    std::string role;
    // Camera position direction from subject origin in authoritative FANA world coords:
    // Front camera sits at -Z ({0, 0, -1}) looking +Z? WAIT:
    // Authoritative SPEC.txt: Subject looks toward -Z; +Z is POSTERIOR (occiput)!
    // Therefore:
    //   - Front camera sits in front of face at (0, 0, -D) looking toward +Z!
    //   - Left-profile camera sits on subject's anatomical left (+X, 0, 0) looking toward -X!
    //   - Back (posterior) camera sits behind occiput at (0, 0, +D) looking toward -Z!
    Vec3d cameraPositionDir{0.0, 0.0, -1.0};
    bool hasExplicitCamera{false};
};

struct ReferenceCoverageReport {
    size_t totalViews{0};
    bool headFrontPresent{false};
    bool headProfilePresent{false};
    bool headObliquePresent{false};
    bool headUnderJawPresent{false};
    bool headRearPresent{false};
    bool posteriorIsProposedDesign{false};
    bool bodyMeasuredOrObserved{false};
    bool valid{true};
    std::vector<std::string> errors;
    std::vector<std::string> missingCoverage;

    nlohmann::json toJSON() const;
};

std::map<std::string, FamilyContract> loadBuiltinFamilyContracts();
std::map<std::string, FamilyContract>
parseFamiliesTSV(const std::string& tsvText, const std::string& filename = "FAMILIES.tsv");
std::map<std::string, FamilyContract> loadFamiliesTSVFile(const std::string& path);

bool isValidFanaPath(const std::string& p);

ParsedRegistry
parseFanaRegistry(const std::string& source, const std::string& filename = "registry.fana",
                  const std::map<std::string, FamilyContract>* customFamilies = nullptr);
ParsedRegistry loadFanaRegistryFile(const std::string& path,
                                    const std::string& familiesTsvPath = "");

// Validates a set of BindingRecords against a ParsedRegistry for finished subject instantiation:
// - Rejects any mandatory (tier == "hero" or "clothing" when active) feature whose binding is
// missing or UNBOUND.
// - Requires optional/variant/internal features to be either bound OR explicitly marked
// AbsentExplicit / OptionalUninstantiated.
// - Rejects duplicate physical_owner active constraints unless marked as alias.
// - Validates required family parameter names from FAMILIES.tsv.
struct InstantiationValidation {
    bool ok{false};
    std::vector<std::string> unresolvedMandatory;
    std::vector<std::string> undeclaredOptionalDrops;
    std::vector<std::string> duplicateOwnerConflicts;
    std::vector<std::string> missingFamilyBindings;
    nlohmann::json toJSON() const;
};

InstantiationValidation
validateBindingsForInstantiation(const ParsedRegistry& reg,
                                 const std::map<std::string, BindingRecord>& bindings,
                                 const std::set<std::string>& scopePrefixes = {});

std::vector<ReferenceViewDecl> loadReferencesTSVFile(const std::string& tsvPath);
ReferenceCoverageReport auditReferenceCoverage(const std::vector<ReferenceViewDecl>& views,
                                               bool requireFullBodyApproval = false);

} // namespace forge::anatomy
