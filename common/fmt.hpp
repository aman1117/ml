#pragma once
/// @file
/// Text formatting for every program in this repo.
///
///     f("{:>8.3f} {:,} {:.1%}", 3.14159, 1234567, 0.256)   ->  "   3.142 1,234,567 25.6%"
///     print("epoch {:4d} | loss {:.3f}", epoch, loss)       ->  same, written to stdout + newline
///
/// The rules are those of C++20 std::format, plus the things std::format lacks and every table
/// here needs: thousands separators `{:,}`, percentages `{:.1%}`, shortest round-trip floats that
/// always look like floats (`1.0`, not `1`), and containers (`[1, 2, 3]`).
/// With no arguments the text is printed exactly as written, so braces need no escaping.

#include <concepts>
#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace lab {

using i64 = std::int64_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

/// Shortest decimal text that reads back as exactly the same number: 0.1, 1.0, 1e-05, nan, inf.
std::string repr(double x);
std::string repr(float x);
/// 'text' in quotes, with control characters escaped.
std::string repr(std::string_view s);
inline std::string repr(const std::string& s) { return repr(std::string_view(s)); }
inline std::string repr(const char* s) { return repr(std::string_view(s)); }
inline std::string repr(char c) { return repr(std::string_view(&c, 1)); }
inline std::string repr(bool b) { return b ? "True" : "False"; }
template <class I>
    requires(std::is_integral_v<I> && !std::is_same_v<I, bool> && !std::is_same_v<I, char>)
std::string repr(I v) {
    return std::to_string(v);
}

template <class T> std::string repr(const std::vector<T>& v);
template <class T> std::string repr(const std::deque<T>& v);
template <class T> std::string repr(const std::set<T>& v);
template <class T, std::size_t N> std::string repr(const std::array<T, N>& v);
template <class K, class V> std::string repr(const std::map<K, V>& m);
template <class A, class B> std::string repr(const std::pair<A, B>& p);
template <class... T> std::string repr(const std::tuple<T...>& t);
template <class T> std::string repr(const std::optional<T>& o);

namespace detail {
template <class It> std::string repr_range(It b, It e, char open, char close) {
    std::string s(1, open);
    for (It it = b; it != e; ++it) {
        if (it != b) s += ", ";
        using V = typename std::iterator_traits<It>::value_type;
        s += repr(static_cast<V>(*it));
    }
    return s + close;
}
}  // namespace detail

template <class T> std::string repr(const std::vector<T>& v) {
    return detail::repr_range(v.begin(), v.end(), '[', ']');
}
template <class T> std::string repr(const std::deque<T>& v) {
    return detail::repr_range(v.begin(), v.end(), '[', ']');
}
template <class T, std::size_t N> std::string repr(const std::array<T, N>& v) {
    return detail::repr_range(v.begin(), v.end(), '[', ']');
}
template <class T> std::string repr(const std::set<T>& v) {
    return v.empty() ? "set()" : detail::repr_range(v.begin(), v.end(), '{', '}');
}
template <class K, class V> std::string repr(const std::map<K, V>& m) {
    std::string s = "{";
    for (const auto& [k, v] : m) {
        if (s.size() > 1) s += ", ";
        s += repr(k) + ": " + repr(v);
    }
    return s + "}";
}
template <class A, class B> std::string repr(const std::pair<A, B>& p) {
    return "(" + repr(p.first) + ", " + repr(p.second) + ")";
}
template <class... T> std::string repr(const std::tuple<T...>& t) {
    std::string s = "(";
    std::apply([&](const auto&... e) { ((s += (s.size() > 1 ? ", " : "") + repr(e)), ...); }, t);
    if constexpr (sizeof...(T) == 1) s += ",";
    return s + ")";
}
template <class T> std::string repr(const std::optional<T>& o) { return o ? repr(*o) : "None"; }

/// One type-erased argument of f() / print().
struct Arg {
    enum Kind { Int, UInt, Float, Float32, Bool, Str } kind = Int;
    i64 i = 0;
    u64 u = 0;
    double d = 0;
    std::string s;

    Arg() = default;
    template <class T> Arg(const T& v) {  // NOLINT: implicit on purpose
        using U = std::decay_t<T>;
        if constexpr (std::is_same_v<U, bool>) {
            kind = Bool, i = v;
        } else if constexpr (std::is_same_v<U, char>) {
            kind = Str, s = std::string(1, v);
        } else if constexpr (std::is_enum_v<U>) {
            kind = Int, i = static_cast<i64>(v);
        } else if constexpr (std::is_integral_v<U> && std::is_signed_v<U>) {
            kind = Int, i = static_cast<i64>(v);
        } else if constexpr (std::is_integral_v<U>) {
            kind = UInt, u = static_cast<u64>(v);
        } else if constexpr (std::is_same_v<U, float>) {
            kind = Float32, d = v;
        } else if constexpr (std::is_floating_point_v<U>) {
            kind = Float, d = static_cast<double>(v);
        } else if constexpr (std::is_convertible_v<const T&, std::string_view>) {
            kind = Str, s = std::string(std::string_view(v));
        } else {
            kind = Str, s = repr(v);
        }
    }
};

/// Format `args` into `spec`. Throws std::invalid_argument on a malformed spec.
std::string vformat(std::string_view spec, const Arg* args, std::size_t n);
/// Format one value with the part after the colon: format_one(0.25, ".1%") == "25.0%".
std::string format_one(const Arg& a, std::string_view spec);

inline std::string f(std::string_view text) { return std::string(text); }
template <class A0, class... A> std::string f(std::string_view spec, const A0& a0, const A&... a) {
    const Arg arr[] = {Arg(a0), Arg(a)...};
    return vformat(spec, arr, 1 + sizeof...(A));
}

/// Write text to stdout without a newline.
void write_out(std::string_view s);
inline void print() { write_out("\n"); }
inline void print(std::string_view text) {
    write_out(text);
    write_out("\n");
}
template <class A0, class... A> void print(std::string_view spec, const A0& a0, const A&... a) {
    std::string s = f(spec, a0, a...);
    s += '\n';
    write_out(s);
}
/// Like print(), but without the final newline.
template <class... A> void out(std::string_view spec, const A&... a) { write_out(f(spec, a...)); }
/// Like print(), to stderr.
template <class... A> void eprint(std::string_view spec, const A&... a) {
    std::string s = f(spec, a...) + "\n";
    std::fwrite(s.data(), 1, s.size(), stderr);
}

/// Round to n decimals, correctly rounded from the exact binary value (ties to even).
double round_to(double x, int n);
/// Nearest integer, ties to even: round_even(2.5) == 2, round_even(3.5) == 4.
i64 round_even(double x);

/// Integer division and remainder that round towards minus infinity, as in mathematics:
/// floordiv(-7, 2) == -4 and floormod(-7, 2) == 1 (C++'s / and % give -3 and -1).
constexpr i64 floordiv(std::integral auto x, std::integral auto y) {
    const i64 a = static_cast<i64>(x), b = static_cast<i64>(y);
    const i64 q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}
constexpr i64 floormod(std::integral auto x, std::integral auto y) {
    const i64 a = static_cast<i64>(x), b = static_cast<i64>(y);
    const i64 r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;
}
double floormod(double a, double b);

}  // namespace lab
