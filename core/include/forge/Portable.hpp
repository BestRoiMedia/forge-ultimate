#pragma once
// Small OS shims so Forge's C++ builds on macOS, Linux and Windows alike.
#include <cstdint>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace forge {

inline long processId() {
#if defined(_WIN32)
    return long(_getpid());
#else
    return long(getpid());
#endif
}

// Rename `from` onto `to`, replacing it. On Windows a just-written file can be briefly locked (antivirus scans,
// handles closing late), so the rename is retried for up to about a second before the error is reported.
inline void renameReplacing(const std::filesystem::path& from, const std::filesystem::path& to) {
#if defined(_WIN32)
    for (int attempt = 0;; ++attempt) {
        std::error_code ec;
        std::filesystem::rename(from, to, ec);
        if (!ec) return;
        if (attempt >= 8) {
            // still refused (Windows denies some renames across a just-created staging folder): copy, then
            // remove the staged file
            std::error_code cec;
            std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, cec);
            if (cec) throw std::filesystem::filesystem_error("rename", from, to, ec);
            std::filesystem::remove(from, cec);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
#else
    std::filesystem::rename(from, to);
#endif
}

// A scratch folder private to this process, under the system temp folder, removed when the process exits.
// Forge's intermediate files go here: two Forge processes doing the same step must never share a scratch file.
inline const std::filesystem::path& processTempDir() {
    struct TempDirHolder {
        std::filesystem::path dir;
        TempDirHolder() {
            std::random_device rd;
            dir = std::filesystem::temp_directory_path() /
                  ("forge-" + std::to_string(processId()) + "-" + std::to_string((uint64_t(rd()) << 16) ^ uint64_t(rd())));
            std::filesystem::create_directories(dir);
        }
        ~TempDirHolder() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };
    static const TempDirHolder holder;
    return holder.dir;
}

inline void setEnv(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
inline void unsetEnv(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// Create a new, empty file next to `pattern`'s location: the trailing "XXXXXX" of `pattern` is replaced with a unique
// suffix (mkstemp semantics). Returns false when no file could be created.
inline bool makeUniqueFile(std::string& pattern) {
#if defined(_WIN32)
    const size_t at = pattern.rfind("XXXXXX");
    if (at == std::string::npos) return false;
    std::random_device rd;
    std::mt19937_64 rng((uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ uint64_t(processId()));
    static const char* chars = "abcdefghijklmnopqrstuvwxyz0123456789";
    for (int attempt = 0; attempt < 100; ++attempt) {
        for (size_t i = 0; i < 6; ++i) pattern[at + i] = chars[rng() % 36];
        FILE* f = nullptr;
        const std::wstring wpat = std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(pattern.data()), pattern.size())).wstring();
        if (_wfopen_s(&f, wpat.c_str(), L"wbx") == 0 && f) { // "x": fail if it exists
            fclose(f);
            return true;
        }
    }
    return false;
#else
    const int fd = mkstemp(pattern.data());
    if (fd < 0) return false;
    close(fd);
    return true;
#endif
}

} // namespace forge
