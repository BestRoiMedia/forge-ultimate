#include "forge/Portable.hpp"
#include "forge/Provider.hpp"
#include "forge/DirectoryLock.hpp"
#include <chrono>
#include <cstdlib>
#include <curl/curl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <regex>
namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;
static J load(const fs::path& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot read provider record");
    return J::parse(in);
}
static void save(const fs::path& path, const J& record) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    auto tmp = path;
    tmp += ".pending";
    std::ofstream out(tmp);
    out << record.dump(2);
    out.close();
    if (!out)
        throw std::runtime_error("cannot save provider dispatch");
    forge::renameReplacing(tmp, path);
}
static std::string key(const std::string& file) {
    if (const char* value = std::getenv("TRIPO_API_KEY"))
        if (*value)
            return value;
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("TRIPO_API_KEY=", 0))
            continue;
        auto v = line.substr(14);
        while (!v.empty() && std::isspace(static_cast<unsigned char>(v.back())))
            v.pop_back();
        if (v.size() > 1 &&
            (v.front() == '\'' && v.back() == '\'' || v.front() == '"' && v.back() == '"'))
            v = v.substr(1, v.size() - 2);
        if (!v.empty())
            return v;
    }
    throw std::runtime_error("TRIPO_API_KEY is not configured");
}
struct Response {
    std::string bytes;
    size_t limit;
};
static size_t received(char* p, size_t size, size_t count, void* context) {
    auto& r = *static_cast<Response*>(context);
    size_t n = size * count;
    if (n > r.limit - r.bytes.size())
        return 0;
    r.bytes.append(p, n);
    return n;
}
static std::string request(const std::string& url, const std::string& auth, const J* body = nullptr,
                           const std::string& upload = "") {
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (initialized != CURLE_OK)
        throw std::runtime_error("native HTTP initialization failed");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
    if (!curl)
        throw std::runtime_error("HTTP allocation failed");
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 180L);
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
    Response result{{}, auth.empty() ? size_t(512) * 1024 * 1024 : size_t(16) * 1024 * 1024};
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, received);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &result);
    curl_slist* headers = nullptr;
    if (!auth.empty())
        headers = curl_slist_append(headers, ("Authorization: Bearer " + auth).c_str());
    std::string encoded;
    if (body) {
        encoded = body->dump();
        headers = curl_slist_append(headers, "Content-Type: application/json");
        curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, encoded.c_str());
        curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(encoded.size()));
    }
    curl_mime* mime = nullptr;
    if (!upload.empty()) {
        mime = curl_mime_init(curl.get());
        auto part = curl_mime_addpart(mime);
        curl_mime_name(part, "file");
        curl_mime_filedata(part, upload.c_str());
        curl_easy_setopt(curl.get(), CURLOPT_MIMEPOST, mime);
    }
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers);
    auto code = curl_easy_perform(curl.get());
    long status = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
    if (mime)
        curl_mime_free(mime);
    curl_slist_free_all(headers);
    if (code != CURLE_OK)
        throw std::runtime_error(
            "native HTTPS request failed; inspect dispatch before retrying a submission");
    if (status < 200 || status >= 300)
        throw std::runtime_error("provider HTTP status " + std::to_string(status) +
                                 "; no automatic retry");
    return result.bytes;
}
static J api(const std::string& path, const std::string& auth, const J* body = nullptr,
             const std::string& upload = "") {
    auto record = J::parse(request("https://openapi.tripo3d.ai/v3" + path, auth, body, upload));
    if (record.value("code", 0) != 0)
        throw std::runtime_error("provider rejected request; no automatic retry");
    return record.contains("data") ? record["data"] : record;
}
static bool terminalFailure(const std::string& status) {
    return status == "failed" || status == "cancelled" || status == "banned" || status == "expired";
}

static J stageResult(const fs::path& manifest, const std::string& stage, const std::string& task,
                     const std::string& status, int paidCalls) {
    J result = {{"ok", !terminalFailure(status)}, {"backend", "native C++/libcurl"},
                {"status", status}, {"task_id", task}, {"manifest", manifest.string()},
                {"paid_calls_executed", paidCalls}, {"new_paid_calls", paidCalls}};
    if (terminalFailure(status)) {
        result["error"] = "Tripo " + stage + " task " + task + " ended with status " + status;
        result["task_report"] = fs::absolute(manifest.parent_path() / stage / "task.json").generic_string();
        result["next_action"] = "inspect the saved task report before starting another task";
    } else {
        result["next_action"] = status == "success" ? "compile and inspect" :
                                                     "call stage again to poll this same task";
    }
    return result;
}

J tripoStage(const J& q, const std::string& keyFile) {
    fs::path manifest = q.at("manifest");
    const bool execute = q.value("execute", false);
    std::optional<DirectoryLock> lock;
    // Serialize stage decisions and manifest updates for this asset. The durable
    // submission_started record covers process failure after sending the request.
    if (execute) lock.emplace(fs::absolute(manifest).parent_path());
    auto record = load(manifest);
    std::string stage = q.at("stage"), endpoint;
    J body;
    bool paid = stage != "rig_check";
    fs::path out = manifest.parent_path() / stage, dispatch = out / "dispatch.json";
    if (stage == "model") {
        endpoint = "/generation/image-to-model";
        body = {{"input", "<uploaded reference>"},
                {"model", "v3.1-20260211"},
                {"texture", true},
                {"pbr", true},
                {"texture_version", "v3.5-20260815"},
                {"texture_quality", "standard"},
                {"geometry_quality", "standard"},
                {"texture_alignment", "original_image"},
                {"face_limit", 16000},
                {"smart_low_poly", true},
                {"delight", true}};
    } else if (stage == "rig_check" || stage == "rig" || stage == "animate") {
        std::string previous = stage == "animate" ? "rig" : "model", task;
        auto prior = manifest.parent_path() / previous / "dispatch.json";
        if (fs::exists(prior))
            task = load(prior).value("task_id", "");
        else if (record["stages"].contains(previous))
            task = record["stages"][previous].value("task_id", "");
        if (task.empty())
            throw std::invalid_argument("previous provider task ID is missing");
        body = {{"input", task}};
        if (stage == "rig_check")
            endpoint = "/animations/rig-check";
        if (stage == "rig") {
            endpoint = "/animations/rig";
            body.update({{"model", "v3.0-20260909"},
                         {"rig_type", "biped"},
                         {"spec", "mixamo"},
                         {"out_format", "glb"}});
        }
        if (stage == "animate") {
            endpoint = "/animations/retarget";
            auto presets =
                q.value("presets", std::vector<std::string>{"idle", "walk", "slash", "fall"});
            if (presets.empty() || presets.size() > 5)
                throw std::invalid_argument("animation stage needs 1-5 presets");
            J names = J::array();
            for (auto p : presets)
                names.push_back(p.rfind("preset:", 0) == 0 ? p : "preset:" + p);
            body.update({{"out_format", "glb"},
                         {"export_with_geometry", true},
                         {"animate_in_place", true}});
            if (names.size() == 1)
                body["animation"] = names[0];
            else
                body["animations"] = names;
        }
    } else
        throw std::invalid_argument("unknown provider stage");
    J prior;
    bool exists = fs::exists(dispatch);
    if (exists)
        prior = load(dispatch);
    bool resume = exists && prior.contains("task_id");
    if (exists && !resume)
        throw std::runtime_error(
            "ambiguous prior submission: inspect dispatch; Forge will not resubmit it");
    std::string task = resume ? prior.at("task_id").get<std::string>() : "";
    J savedFailure;
    if (resume && record.contains("stages") && record.at("stages").contains(stage)) {
        const auto& saved = record.at("stages").at(stage);
        const auto status = saved.value("status", "");
        if (saved.value("task_id", "") == task && terminalFailure(status))
            savedFailure = stageResult(manifest, stage, task, status, 0);
    }
    if (!execute) {
        J plan = {{"execute", false}, {"backend", "native C++/libcurl"}, {"endpoint", endpoint},
                  {"body", body}, {"resumes_existing_task", resume}, {"paid_calls_executed", 0},
                  {"new_paid_calls", paid && !resume ? 1 : 0}};
        if (!savedFailure.is_null())
            plan.update(savedFailure);
        return plan;
    }
    if (!savedFailure.is_null())
        return savedFailure;
    if (paid && !resume && q.value("max_new_paid_calls", 0) != 1)
        throw std::invalid_argument(
            "new paid stage requires max_new_paid_calls:1; provider credit price is not capped");
    auto auth = key(keyFile);
    if (!resume) {
        if (stage == "model") {
            auto image = record.at("reference").get<std::string>();
            if (!fs::is_regular_file(image))
                throw std::runtime_error("reference image missing");
            body["input"] = api("/files", auth, nullptr, image).at("file_token");
        }
        prior = {{"provider", "tripo"},
                 {"endpoint", endpoint},
                 {"status", "submission_started"},
                 {"request", body}};
        save(dispatch, prior);
        auto submitted = api(endpoint, auth, &body);
        task = submitted.at("task_id");
        prior["task_id"] = task;
        prior["status"] = "submitted";
        save(dispatch, prior);
    }
    if (!std::regex_match(task, std::regex("[A-Za-z0-9_-]{1,128}")))
        throw std::runtime_error("invalid provider task ID");
    auto state = api("/tasks/" + task, auth);
    save(out / "task.json", state);
    std::string status = state.value("status", "");
    record["stages"][stage] = {{"status", status}, {"task_id", task}};
    if (status == "success") {
        if (state.contains("credits_consumed") && !prior.value("credits_logged", false)) {
            J cost = {{"provider", "tripo"},
                      {"task_id", task},
                      {"stage", stage},
                      {"credits_consumed", state["credits_consumed"]}};
            save(out / "cost.json", cost);
            prior["credits_logged"] = true;
            save(dispatch, prior);
        }
        J files = J::array();
        if (state.contains("output"))
            for (auto& [name, value] : state["output"].items())
                if (value.is_string()) {
                    std::string url = value;
                    if (url.rfind("https://", 0))
                        continue;
                    auto noQuery = url.substr(0, url.find('?'));
                    std::string extension = fs::path(noQuery).extension().string();
                    if (extension != ".glb" && extension != ".fbx" && extension != ".png" &&
                        extension != ".webp" && extension != ".jpg")
                        continue;
                    if (!std::regex_match(name, std::regex("[A-Za-z0-9_-]{1,80}")))
                        continue;
                    auto file = out / (extension == ".glb" ? "model.glb" : name + extension);
                    if (!fs::exists(file)) {
                        auto bytes = request(url, "");
                        auto pending = file;
                        pending += ".pending";
                        std::ofstream f(pending, std::ios::binary);
                        f.write(bytes.data(), bytes.size());
                        f.close();
                        if (!f)
                            throw std::runtime_error("provider download write failed");
                        forge::renameReplacing(pending, file);
                    }
                    files.push_back(file.string());
                    if (extension == ".glb")
                        record["stages"][stage]["path"] = file.string();
                }
        record["stages"][stage]["files"] = files;
    }
    save(manifest, record);
    return stageResult(manifest, stage, task, status, paid && !resume ? 1 : 0);
}
} // namespace forge
