#include "common/text.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace lab {

std::size_t utf8_char_len(std::string_view s, std::size_t i) {
    if (i >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const std::size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    return std::min(n, s.size() - i);
}

bool utf8_valid(std::string_view s) {
    for (std::size_t i = 0; i < s.size();) {
        const auto b = [&](std::size_t k) { return i + k < s.size() ? static_cast<unsigned char>(s[i + k]) : 0u; };
        const auto more = [&](std::size_t k) { return (b(k) & 0xC0) == 0x80; };
        if (b(0) < 0x80) {
            ++i;
        } else if (b(0) >= 0xC2 && b(0) <= 0xDF && more(1)) {
            i += 2;
        } else if ((b(0) >> 4) == 14 && more(1) && more(2) && !(b(0) == 0xE0 && b(1) < 0xA0) && !(b(0) == 0xED && b(1) >= 0xA0)) {
            i += 3;
        } else if (b(0) >= 0xF0 && b(0) <= 0xF4 && more(1) && more(2) && more(3) && !(b(0) == 0xF0 && b(1) < 0x90) && !(b(0) == 0xF4 && b(1) >= 0x90)) {
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

std::size_t utf8_len(std::string_view s) {
    std::size_t n = 0;
    for (const char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

std::string utf8_prefix(std::string_view s, std::size_t n) { return utf8_sub(s, 0, n); }

std::string utf8_sub(std::string_view s, std::size_t from, std::size_t to) {
    std::size_t i = 0, k = 0;
    while (i < s.size() && k < from) i += utf8_char_len(s, i), ++k;
    std::size_t j = i;
    while (j < s.size() && k < to) j += utf8_char_len(s, j), ++k;
    return std::string(s.substr(i, j - i));
}

std::vector<std::string> utf8_chars(std::string_view s) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t n = utf8_char_len(s, i);
        out.emplace_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::u32string utf8_decode(std::string_view s) {
    std::u32string out;
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t n = utf8_char_len(s, i);
        const auto b = [&](std::size_t k) { return static_cast<unsigned char>(s[i + k]); };
        char32_t c = b(0);
        if (n == 2) c = (c & 0x1F) << 6 | (b(1) & 0x3F);
        else if (n == 3) c = (c & 0x0F) << 12 | (b(1) & 0x3F) << 6 | (b(2) & 0x3F);
        else if (n == 4) c = (c & 0x07) << 18 | (b(1) & 0x3F) << 12 | (b(2) & 0x3F) << 6 | (b(3) & 0x3F);
        out += c;
        i += n;
    }
    return out;
}

std::string utf8_encode(char32_t c) {
    std::string s;
    if (c < 0x80) {
        s += static_cast<char>(c);
    } else if (c < 0x800) {
        s += static_cast<char>(0xC0 | c >> 6);
        s += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        s += static_cast<char>(0xE0 | c >> 12);
        s += static_cast<char>(0x80 | (c >> 6 & 0x3F));
        s += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | c >> 18);
        s += static_cast<char>(0x80 | (c >> 12 & 0x3F));
        s += static_cast<char>(0x80 | (c >> 6 & 0x3F));
        s += static_cast<char>(0x80 | (c & 0x3F));
    }
    return s;
}

std::string utf8_encode(std::u32string_view s) {
    std::string out;
    for (const char32_t c : s) out += utf8_encode(c);
    return out;
}

std::vector<std::string> split(std::string_view s, std::string_view sep) {
    std::vector<std::string> out;
    std::size_t i = 0;
    for (;;) {
        const std::size_t j = s.find(sep, i);
        if (j == std::string_view::npos) break;
        out.emplace_back(s.substr(i, j - i));
        i = j + sep.size();
    }
    out.emplace_back(s.substr(i));
    return out;
}

std::vector<std::string> split(std::string_view s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    const auto space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    while (i < s.size()) {
        while (i < s.size() && space(s[i])) ++i;
        std::size_t j = i;
        while (j < s.size() && !space(s[j])) ++j;
        if (j > i) out.emplace_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

std::vector<std::string> split_lines(std::string_view s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t j = s.find('\n', i);
        if (j == std::string_view::npos) j = s.size();
        std::size_t e = j;
        if (e > i && s[e - 1] == '\r') --e;
        out.emplace_back(s.substr(i, e - i));
        i = j + 1;
    }
    return out;
}

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out += sep;
        out += parts[i];
    }
    return out;
}

std::string lstrip(std::string_view s, std::string_view chars) {
    const std::size_t i = s.find_first_not_of(chars);
    return i == std::string_view::npos ? "" : std::string(s.substr(i));
}
std::string rstrip(std::string_view s, std::string_view chars) {
    const std::size_t i = s.find_last_not_of(chars);
    return i == std::string_view::npos ? "" : std::string(s.substr(0, i + 1));
}
std::string strip(std::string_view s, std::string_view chars) { return lstrip(rstrip(s, chars), chars); }

std::string lower(std::string_view s) {
    std::string r(s);
    for (char& c : r)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return r;
}
std::string upper(std::string_view s) {
    std::string r(s);
    for (char& c : r)
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
    return r;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    std::string out;
    std::size_t i = 0;
    for (;;) {
        const std::size_t j = s.find(from, i);
        if (j == std::string::npos) break;
        out.append(s, i, j - i);
        out += to;
        i = j + from.size();
    }
    out.append(s, i, std::string::npos);
    return out;
}

bool contains(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }

std::size_t count_of(std::string_view s, std::string_view part) {
    std::size_t n = 0;
    for (std::size_t i = s.find(part); i != std::string_view::npos; i = s.find(part, i + part.size())) ++n;
    return n;
}

std::string repeat(std::string_view s, long long n) {
    std::string out;
    if (n > 0) out.reserve(s.size() * static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) out += s;
    return out;
}

std::string ljust(std::string_view s, std::size_t width, char fill) {
    const std::size_t n = utf8_len(s);
    return std::string(s) + std::string(width > n ? width - n : 0, fill);
}
std::string rjust(std::string_view s, std::size_t width, char fill) {
    const std::size_t n = utf8_len(s);
    return std::string(width > n ? width - n : 0, fill) + std::string(s);
}
std::string center(std::string_view s, std::size_t width, char fill) {
    const std::size_t n = utf8_len(s);
    const std::size_t gap = width > n ? width - n : 0;
    const std::size_t left = gap / 2 + (gap & width & 1);  // an odd gap leans left on odd widths
    return std::string(left, fill) + std::string(s) + std::string(gap - left, fill);
}

std::vector<std::string> wrap(std::string_view s, std::size_t width) {
    std::vector<std::string> lines;
    std::string cur;
    for (const std::string& w : split(s)) {
        if (!cur.empty() && utf8_len(cur) + 1 + utf8_len(w) > width) {
            lines.push_back(cur);
            cur.clear();
        }
        cur += (cur.empty() ? "" : " ") + w;
    }
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

std::string read_file(const std::string& path) {
    std::ifstream in(std::filesystem::path(path), std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return std::move(ss).str();
}

void write_file(const std::string& path, std::string_view text) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void append_file(const std::string& path, std::string_view text) {
    std::ofstream out(std::filesystem::path(path), std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("cannot append to " + path);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

bool file_exists(const std::string& path) { return std::filesystem::exists(std::filesystem::path(path)); }

#ifndef LAB_ROOT
#define LAB_ROOT "."
#endif
std::string repo_path(const std::string& relative) {
    const std::filesystem::path root(LAB_ROOT);
    return (relative.empty() ? root : root / relative).generic_string();
}
std::string shown_path(const std::string& path) {
    std::error_code ec;
    const auto rel = std::filesystem::relative(path, LAB_ROOT, ec);
    return ec || rel.empty() || *rel.begin() == ".." ? path : rel.generic_string();
}

}  // namespace lab
