#include "common/fmt.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>

#include "common/text.hpp"

namespace lab {
namespace {

/// Turn the scientific form printed by std::to_chars ("1.234e-05") into the usual notation:
/// plain decimals while the exponent is in [-4, 16), scientific outside.
template <class F> std::string shortest(F x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string t(buf, res.ptr);
    std::string sign;
    if (t[0] == '-') {
        sign = "-";
        t.erase(0, 1);
    }
    const std::size_t e = t.find('e');
    std::string digits = t.substr(0, e);
    const int exp10 = std::atoi(t.c_str() + e + 1);
    if (const auto dot = digits.find('.'); dot != std::string::npos) digits.erase(dot, 1);
    const int n = static_cast<int>(digits.size());
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 < 0) return sign + "0." + std::string(-exp10 - 1, '0') + digits;
        if (n <= exp10 + 1) return sign + digits + std::string(exp10 + 1 - n, '0') + ".0";
        return sign + digits.substr(0, exp10 + 1) + "." + digits.substr(exp10 + 1);
    }
    std::string m = digits.substr(0, 1);
    if (n > 1) m += "." + digits.substr(1);
    char ebuf[16];
    std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    return sign + m + ebuf;
}

struct Spec {
    std::string fill = " ";
    char align = 0;  // '<' '>' '^' '='
    char sign = '-';
    bool alt = false, zero = false;
    int width = -1, prec = -1;
    char group = 0;  // ',' or '_'
    char type = 0;
};

[[noreturn]] void bad(std::string_view spec) {
    throw std::invalid_argument("bad format spec '" + std::string(spec) + "'");
}

Spec parse(std::string_view s) {
    Spec p;
    std::size_t i = 0;
    const auto is_align = [](char c) { return c == '<' || c == '>' || c == '^' || c == '='; };
    if (!s.empty()) {
        const std::size_t len = utf8_char_len(s, 0);  // the fill may be any one character
        if (len < s.size() && is_align(s[len])) {
            p.fill = std::string(s.substr(0, len));
            p.align = s[len];
            i = len + 1;
        } else if (is_align(s[0])) {
            p.align = s[0];
            i = 1;
        }
    }
    if (i < s.size() && (s[i] == '+' || s[i] == '-' || s[i] == ' ')) p.sign = s[i++];
    if (i < s.size() && s[i] == '#') p.alt = true, ++i;
    if (i < s.size() && s[i] == '0') p.zero = true, ++i;
    if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        p.width = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
            p.width = p.width * 10 + (s[i++] - '0');
    }
    if (i < s.size() && (s[i] == ',' || s[i] == '_')) p.group = s[i++];
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) bad(s);
        p.prec = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])))
            p.prec = p.prec * 10 + (s[i++] - '0');
    }
    if (i < s.size()) p.type = s[i++];
    if (i != s.size()) bad(s);
    return p;
}

std::string group_digits(const std::string& digits, char sep, int every) {
    std::string out;
    const int n = static_cast<int>(digits.size());
    for (int k = 0; k < n; ++k) {
        if (k && (n - k) % every == 0) out += sep;
        out += digits[k];
    }
    return out;
}

std::string pad(const std::string& sign, const std::string& body, const Spec& p, char def_align) {
    char align = p.align ? p.align : (p.zero ? '=' : def_align);
    const std::string fill = (p.zero && !p.align) ? "0" : p.fill;
    const int len = static_cast<int>(utf8_len(sign) + utf8_len(body));
    const int gap = p.width > len ? p.width - len : 0;
    const auto rep = [&](int n) {
        std::string s;
        for (int k = 0; k < n; ++k) s += fill;
        return s;
    };
    switch (align) {
        case '<': return sign + body + rep(gap);
        case '^': return rep(gap / 2) + sign + body + rep(gap - gap / 2);
        case '=': return sign + rep(gap) + body;
        default: return rep(gap) + sign + body;
    }
}

std::string c_format(const char* fmt, int prec, double x) {
    char small[128];
    const int n = std::snprintf(small, sizeof small, fmt, prec, x);
    if (n < static_cast<int>(sizeof small)) return std::string(small, n);
    std::string big(n + 1, '\0');
    std::snprintf(big.data(), big.size(), fmt, prec, x);
    big.resize(n);
    return big;
}

std::string format_float(double x, bool is_f32, const Spec& p) {
    std::string sign;
    if (std::signbit(x) && !std::isnan(x)) {
        sign = "-";
        x = -x;
    } else if (p.sign != '-') {
        sign = std::string(1, p.sign);
    }
    std::string body, suffix;
    char t = p.type;
    if (t == '%') {
        x *= 100;
        t = 'f';
        suffix = "%";
    }
    if (!std::isfinite(x)) {
        body = std::isnan(x) ? "nan" : "inf";
    } else {
        const int prec = p.prec < 0 ? 6 : p.prec;
        switch (t) {
            case 'f':
            case 'F': body = c_format(p.alt ? "%#.*f" : "%.*f", prec, x); break;
            case 'e': body = c_format("%.*e", prec, x); break;
            case 'E': body = c_format("%.*E", prec, x); break;
            case 'g': body = c_format(p.alt ? "%#.*g" : "%.*g", prec, x); break;
            case 'G': body = c_format("%.*G", prec, x); break;
            case 'n': body = c_format("%.*g", prec, x); break;
            case 0:
                if (p.prec < 0) {
                    body = is_f32 ? shortest(static_cast<float>(x)) : shortest(x);
                } else {  // like 'g', but switches to exponents one digit earlier and keeps ".0"
                    const int pr = p.prec == 0 ? 1 : p.prec;
                    body = c_format("%.*g", pr, x);
                    if (body.find('e') == std::string::npos && body.find('.') == std::string::npos) {
                        if (static_cast<int>(body.size()) >= pr && body != "0")
                            body = c_format("%.*e", pr - 1, x);
                        else
                            body += ".0";
                        if (const auto e = body.find('e'); e != std::string::npos) {
                            std::string m = body.substr(0, e);
                            if (m.find('.') != std::string::npos) {
                                while (m.back() == '0') m.pop_back();
                                if (m.back() == '.') m.pop_back();
                            }
                            body = m + body.substr(e);
                        }
                    }
                }
                break;
            default: throw std::invalid_argument(std::string("bad float format type '") + t + "'");
        }
    }
    if (p.group) {
        std::size_t end = 0;
        while (end < body.size() && std::isdigit(static_cast<unsigned char>(body[end]))) ++end;
        body = group_digits(body.substr(0, end), p.group, 3) + body.substr(end);
    }
    return pad(sign, body + suffix, p, '>');
}

std::string format_int(bool neg, u64 mag, const Spec& p) {
    std::string digits, prefix;
    switch (p.type) {
        case 0:
        case 'd':
        case 'n': digits = std::to_string(mag); break;
        case 'x':
        case 'X':
        case 'o':
        case 'b': {
            const int base = p.type == 'b' ? 2 : p.type == 'o' ? 8 : 16;
            const char* alphabet = p.type == 'X' ? "0123456789ABCDEF" : "0123456789abcdef";
            do {
                digits.insert(digits.begin(), alphabet[mag % base]);
                mag /= base;
            } while (mag);
            if (p.alt) prefix = std::string("0") + p.type;
            break;
        }
        case 'c': return pad("", utf8_encode(static_cast<char32_t>(mag)), p, '<');
        default: throw std::invalid_argument(std::string("bad integer format type '") + p.type + "'");
    }
    if (p.group) digits = group_digits(digits, p.group, p.type == 'x' || p.type == 'b' ? 4 : 3);
    std::string sign = neg ? "-" : p.sign != '-' ? std::string(1, p.sign) : "";
    if (p.zero && p.group && p.width > 0) {  // zeros take part in the grouping: {:010,}
        while (static_cast<int>(sign.size() + prefix.size() + digits.size()) < p.width) {
            std::string raw;
            for (char c : digits)
                if (c != p.group) raw += c;
            const std::string next = group_digits("0" + raw, p.group, 3);
            digits = next;
        }
    }
    return pad(sign + prefix, digits, p, '>');
}

bool is_float_type(char t) {
    return t == 'f' || t == 'F' || t == 'e' || t == 'E' || t == 'g' || t == 'G' || t == '%';
}

}  // namespace

std::string repr(double x) { return shortest(x); }
std::string repr(float x) { return shortest(x); }

std::string repr(std::string_view s) {
    const char q = (s.find('\'') != std::string_view::npos && s.find('"') == std::string_view::npos)
                       ? '"'
                       : '\'';
    std::string r(1, q);
    for (const unsigned char c : s) {
        if (c == '\n') r += "\\n";
        else if (c == '\t') r += "\\t";
        else if (c == '\r') r += "\\r";
        else if (c == '\\') r += "\\\\";
        else if (c == static_cast<unsigned char>(q)) r += '\\', r += static_cast<char>(c);
        else if (c < 32 || c == 127) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            r += b;
        } else r += static_cast<char>(c);
    }
    return r + q;
}

std::string format_one(const Arg& a, std::string_view spec) {
    const Spec p = parse(spec);
    switch (a.kind) {
        case Arg::Str: {
            if (p.type != 0 && p.type != 's') bad(spec);
            std::string s = a.s;
            if (p.prec >= 0) s = utf8_prefix(s, static_cast<std::size_t>(p.prec));
            return pad("", s, p, '<');
        }
        case Arg::Bool:
            if (spec.empty()) return a.i ? "True" : "False";
            if (p.type == 's') return pad("", a.i ? "True" : "False", p, '<');
            [[fallthrough]];
        case Arg::Int:
            if (is_float_type(p.type)) return format_float(static_cast<double>(a.i), false, p);
            return format_int(a.i < 0, a.i < 0 ? 0 - static_cast<u64>(a.i) : static_cast<u64>(a.i), p);
        case Arg::UInt:
            if (is_float_type(p.type)) return format_float(static_cast<double>(a.u), false, p);
            return format_int(false, a.u, p);
        case Arg::Float: return format_float(a.d, false, p);
        case Arg::Float32: return format_float(a.d, true, p);
    }
    return {};
}

std::string vformat(std::string_view s, const Arg* args, std::size_t n) {
    std::string out;
    std::size_t next = 0;
    const auto take = [&](std::string_view id) -> const Arg& {
        const std::size_t k = id.empty() ? next++ : static_cast<std::size_t>(std::atoi(std::string(id).c_str()));
        if (k >= n) throw std::invalid_argument("format: not enough arguments for '" + std::string(s) + "'");
        return args[k];
    };
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '{') {
            if (i + 1 < s.size() && s[i + 1] == '{') {
                out += '{';
                i += 2;
                continue;
            }
            std::size_t j = i + 1;
            std::string id, spec;
            bool as_repr = false;
            while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) id += s[j++];
            const Arg& a = take(id);
            if (j + 1 < s.size() && s[j] == '!' && s[j + 1] == 'r') as_repr = true, j += 2;
            if (j < s.size() && s[j] == ':') {
                ++j;
                while (j < s.size() && s[j] != '}') {
                    if (s[j] == '{') {  // nested width or precision: {:>{}} or {:.{}f}
                        std::string nid;
                        ++j;
                        while (j < s.size() && s[j] != '}') nid += s[j++];
                        ++j;
                        const Arg& w = take(nid);
                        spec += format_one(w, "");
                    } else {
                        spec += s[j++];
                    }
                }
            }
            if (j >= s.size() || s[j] != '}')
                throw std::invalid_argument("format: unbalanced '{' in '" + std::string(s) + "'");
            if (as_repr && a.kind == Arg::Str) out += format_one(Arg(repr(a.s)), spec);
            else out += format_one(a, spec);
            i = j + 1;
        } else if (c == '}') {
            out += '}';
            i += (i + 1 < s.size() && s[i + 1] == '}') ? 2 : 1;
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

namespace {
/// An exception that nobody caught ends the program with its message. Without this, Windows ends it silently.
[[noreturn]] void say_why() {
    std::fflush(stdout);
    if (const std::exception_ptr e = std::current_exception()) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            std::fprintf(stderr, "error: %s\n", x.what());
        } catch (...) {
            std::fprintf(stderr, "error: an unknown exception\n");
        }
    } else {
        std::fprintf(stderr, "error: std::terminate was called\n");
    }
    std::fflush(stderr);
    std::_Exit(1);
}
const std::terminate_handler usual = std::set_terminate(say_why);
}  // namespace

void write_out(std::string_view s) { std::fwrite(s.data(), 1, s.size(), stdout); }

double round_to(double x, int n) {
    if (!std::isfinite(x)) return x;
    if (n >= 0) return std::strtod(c_format("%.*f", n, x).c_str(), nullptr);
    const double p = std::pow(10.0, -n);
    return static_cast<double>(round_even(x / p)) * p;
}

i64 round_even(double x) {
    const double r = std::nearbyint(x);  // the default rounding mode is ties-to-even
    return static_cast<i64>(r);
}

double floormod(double a, double b) {
    double r = std::fmod(a, b);
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

}  // namespace lab
