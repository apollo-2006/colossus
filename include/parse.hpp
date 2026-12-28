#pragma once
// numbers from the command line, whole or not at all: "500k" is an error, not 500.
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

template <class T>
T parse_number(const std::string& option, const std::string& text) {
    T v{};
    const char* end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, v);
    bool good = error == std::errc{} && stop == end;
    if constexpr (std::is_floating_point_v<T>) good = good && std::isfinite(v);
    if (!good) {
        const char* want = std::is_floating_point_v<T> ? "a number" : std::is_unsigned_v<T> ? "a whole number, 0 or more" : "a whole number";
        throw std::runtime_error(option + " wants " + want + ", not '" + text + "'");
    }
    return v;
}
