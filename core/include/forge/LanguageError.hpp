#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>

namespace forge {
struct LanguageError : std::runtime_error {
    std::size_t line, column;
    LanguageError(std::size_t l, std::size_t c, const std::string& message)
        : std::runtime_error(message), line(l), column(c) {}
};
} // namespace forge
