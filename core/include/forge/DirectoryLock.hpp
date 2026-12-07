#pragma once
// Exclusive lock on an output directory, held for the lock object's lifetime (one writer at a time).
// POSIX: flock on the directory. Windows: LockFileEx on a ".forge-lock" file inside it.
#include <filesystem>
#include <stdexcept>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace forge {
class DirectoryLock {
  public:
    explicit DirectoryLock(const std::filesystem::path& directory) {
#if defined(_WIN32)
        const std::filesystem::path lockFile = directory / ".forge-lock";
        handle = CreateFileW(lockFile.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open output directory " + directory.string());
        OVERLAPPED ov{};
        if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
            CloseHandle(handle);
            throw std::runtime_error("cannot lock output directory " + directory.string());
        }
#else
        descriptor = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (descriptor < 0) throw std::runtime_error("cannot open output directory " + directory.string());
        while (flock(descriptor, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            close(descriptor);
            throw std::runtime_error("cannot lock output directory " + directory.string());
        }
#endif
    }
    ~DirectoryLock() {
#if defined(_WIN32)
        OVERLAPPED ov{};
        UnlockFileEx(handle, 0, MAXDWORD, MAXDWORD, &ov);
        CloseHandle(handle);
#else
        close(descriptor);
#endif
    }
    DirectoryLock(const DirectoryLock&) = delete;
    DirectoryLock& operator=(const DirectoryLock&) = delete;

  private:
#if defined(_WIN32)
    HANDLE handle{};
#else
    int descriptor{-1};
#endif
};
} // namespace forge
