#include "common/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "common/text.hpp"

namespace lab {
namespace {

class Parser {
  public:
    explicit Parser(std::string_view t) : t_(t) {}
    Json document() {
        Json v = value(0);
        space();
        if (i_ != t_.size()) fail("extra text after the value");
        return v;
    }

  private:
    [[noreturn]] void fail(const std::string& why) const {
        throw std::invalid_argument("JSON: " + why + " at character " + std::to_string(i_));
    }
    void space() {
        while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\n' || t_[i_] == '\t' || t_[i_] == '\r')) ++i_;
    }
    char peek() {
        space();
        if (i_ >= t_.size()) fail("unexpected end");
        return t_[i_];
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++i_;
    }
    bool word(std::string_view w) {
        if (t_.substr(i_, w.size()) != w) return false;
        i_ += w.size();
        return true;
    }
    Json value(int depth) {
        if (depth > 500) fail("nested too deeply");
        const char c = peek();
        if (c == '{') {
            ++i_;
            if (peek() == '}') return ++i_, Json::object();
            std::vector<Json::Member> members;
            for (;;) {
                if (peek() != '"') fail("expected a quoted key");
                std::string k = string();
                expect(':');
                members.emplace_back(std::move(k), value(depth + 1));
                if (peek() == ',') ++i_;
                else return expect('}'), Json::from_members(std::move(members));
            }
        }
        if (c == '[') {
            ++i_;
            Json a = Json::array();
            if (peek() == ']') return ++i_, a;
            for (;;) {
                a.push_back(value(depth + 1));
                if (peek() == ',') ++i_;
                else return expect(']'), a;
            }
        }
        if (c == '"') return Json(string());
        if (word("true")) return Json(true);
        if (word("false")) return Json(false);
        if (word("null")) return Json();
        if (word("NaN")) return Json(std::nan(""));
        if (word("Infinity")) return Json(HUGE_VAL);
        if (word("-Infinity")) return Json(-HUGE_VAL);
        return number();
    }
    Json number() {
        const std::size_t b = i_;
        const auto digits = [&] {
            const std::size_t s = i_;
            while (i_ < t_.size() && t_[i_] >= '0' && t_[i_] <= '9') ++i_;
            if (i_ == s) fail("expected a value");
        };
        if (i_ < t_.size() && t_[i_] == '-') ++i_;
        if (i_ < t_.size() && t_[i_] == '0') ++i_;
        else digits();
        bool real = false;
        if (i_ < t_.size() && t_[i_] == '.') real = true, ++i_, digits();
        if (i_ < t_.size() && (t_[i_] == 'e' || t_[i_] == 'E')) {
            real = true, ++i_;
            if (i_ < t_.size() && (t_[i_] == '+' || t_[i_] == '-')) ++i_;
            digits();
        }
        const std::string s(t_.substr(b, i_ - b));
        if (!real) {
            i64 v;
            const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
            if (r.ec == std::errc()) return Json(v);
        }
        return Json(std::strtod(s.c_str(), nullptr));
    }
    unsigned hex4() {
        if (i_ + 4 > t_.size()) fail("bad \\u escape");
        unsigned v = 0;
        const auto r = std::from_chars(t_.data() + i_, t_.data() + i_ + 4, v, 16);
        if (r.ptr != t_.data() + i_ + 4) fail("bad \\u escape");
        i_ += 4;
        return v;
    }
    std::string string() {
        expect('"');
        std::string s;
        for (;;) {
            if (i_ >= t_.size()) fail("unterminated string");
            const char c = t_[i_++];
            if (c == '"') return s;
            if (static_cast<unsigned char>(c) < 32) fail("control character in a string");
            if (c != '\\') {
                s += c;
                continue;
            }
            if (i_ >= t_.size()) fail("unterminated string");
            switch (const char e = t_[i_++]) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case '"':
                case '\\':
                case '/': s += e; break;
                case 'u': {
                    char32_t u = hex4();
                    if (u >= 0xD800 && u < 0xDC00 && t_.substr(i_, 2) == "\\u") {  // a surrogate pair
                        i_ += 2;
                        u = 0x10000 + ((u - 0xD800) << 10) + (hex4() - 0xDC00);
                    }
                    s += utf8_encode(u);
                    break;
                }
                default: --i_; fail("bad escape");
            }
        }
    }
    std::string_view t_;
    std::size_t i_ = 0;
};

[[noreturn]] void wrong_type(const char* want, const Json& got) {
    throw std::runtime_error(std::string("JSON: expected ") + want + ", got " + got.type_name());
}

}  // namespace

Json Json::from_members(std::vector<Member> m) {
    Json j = object();
    if (m.size() <= 16) {
        for (Member& x : m) j[x.first] = std::move(x.second);
        return j;
    }
    std::unordered_map<std::string, std::size_t> place;
    for (Member& x : m) {
        const auto [at, is_new] = place.emplace(x.first, j.obj_.size());
        if (is_new) j.obj_.push_back(std::move(x));
        else j.obj_[at->second].second = std::move(x.second);
    }
    return j;
}

Json Json::parse(std::string_view text) { return Parser(text).document(); }
Json::List Json::parse_lines(std::string_view text) {
    List out;
    for (const std::string& line : split_lines(text))
        if (!strip(line).empty()) out.push_back(parse(line));
    return out;
}

std::string json_quote(std::string_view s, bool ascii) {
    std::string out = "\"";
    const auto unicode = [&](unsigned v) {
        char b[8];
        std::snprintf(b, sizeof b, "\\u%04x", v);
        out += b;
    };
    for (std::size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c >= 0x80) {
            const std::size_t n = utf8_char_len(s, i);
            if (ascii) {
                const char32_t u = utf8_decode(s.substr(i, n))[0];
                if (u >= 0x10000) unicode(0xD800 + ((u - 0x10000) >> 10)), unicode(0xDC00 + ((u - 0x10000) & 0x3FF));
                else unicode(u);
            } else {
                out += s.substr(i, n);
            }
            i += n;
            continue;
        }
        ++i;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 32) unicode(c);
                else out += static_cast<char>(c);
        }
    }
    return out + '"';
}

void Json::write(std::string& out, const Style& st, int depth) const {
    const auto newline = [&](int d) {
        if (st.indent >= 0) out += '\n' + std::string(static_cast<std::size_t>(d * st.indent), ' ');
    };
    const std::string sep = st.indent >= 0 ? rstrip(st.item_sep) : st.item_sep;
    switch (type_) {
        case Null: out += "null"; break;
        case Bool: out += i_ ? "true" : "false"; break;
        case Int: out += std::to_string(i_); break;
        case Real:
            if (std::isnan(d_)) out += "NaN";
            else if (std::isinf(d_)) out += d_ > 0 ? "Infinity" : "-Infinity";
            else out += lab::repr(d_);
            break;
        case String: out += json_quote(s_, st.ascii); break;
        case Array:
            out += '[';
            for (std::size_t i = 0; i < list_.size(); ++i) {
                if (i) out += sep;
                newline(depth + 1);
                list_[i].write(out, st, depth + 1);
            }
            if (!list_.empty()) newline(depth);
            out += ']';
            break;
        case Object: {
            std::vector<const Member*> m;
            for (const Member& x : obj_) m.push_back(&x);
            if (st.sort_keys) std::sort(m.begin(), m.end(), [](auto a, auto b) { return a->first < b->first; });
            out += '{';
            for (std::size_t i = 0; i < m.size(); ++i) {
                if (i) out += sep;
                newline(depth + 1);
                out += json_quote(m[i]->first, st.ascii) + st.key_sep;
                m[i]->second.write(out, st, depth + 1);
            }
            if (!m.empty()) newline(depth);
            out += '}';
        }
    }
}

std::string Json::dump(const Style& style) const {
    std::string out;
    write(out, style, 0);
    return out;
}

std::string Json::type_name() const {
    static constexpr const char* names[] = {"null", "boolean", "integer", "number", "string", "array", "object"};
    return names[type_];
}

bool Json::boolean() const {
    if (type_ != Bool) wrong_type("boolean", *this);
    return i_ != 0;
}
i64 Json::integer() const {
    if (type_ == Real && d_ == std::floor(d_)) return static_cast<i64>(d_);
    if (type_ != Int) wrong_type("integer", *this);
    return i_;
}
double Json::number() const {
    if (type_ == Int) return static_cast<double>(i_);
    if (type_ != Real) wrong_type("number", *this);
    return d_;
}
const std::string& Json::str() const& {
    if (type_ != String) wrong_type("string", *this);
    return s_;
}
const Json::List& Json::items() const& {
    if (type_ != Array) wrong_type("array", *this);
    return list_;
}
Json::List& Json::items() & {
    if (type_ != Array) wrong_type("array", *this);
    return list_;
}
const std::vector<Json::Member>& Json::members() const& {
    if (type_ != Object) wrong_type("object", *this);
    return obj_;
}

const Json& Json::operator[](i64 i) const& {
    const List& v = items();
    if (i < 0) i += static_cast<i64>(v.size());
    if (i < 0 || i >= static_cast<i64>(v.size())) throw std::out_of_range("JSON: array index out of range");
    return v[static_cast<std::size_t>(i)];
}
Json& Json::operator[](i64 i) & { return const_cast<Json&>(static_cast<const Json&>(*this)[i]); }
const Json& Json::at(std::string_view key) const& {
    for (const Member& m : members())
        if (m.first == key) return m.second;
    throw std::out_of_range("JSON: no member '" + std::string(key) + "'");
}
Json& Json::operator[](std::string_view key) & {
    if (type_ == Null) type_ = Object;
    if (type_ != Object) wrong_type("object", *this);
    for (Member& m : obj_)
        if (m.first == key) return m.second;
    obj_.emplace_back(std::string(key), Json());
    return obj_.back().second;
}
bool Json::contains(std::string_view key) const {
    return type_ == Object && std::any_of(obj_.begin(), obj_.end(), [&](const Member& m) { return m.first == key; });
}
Json Json::get(std::string_view key, Json other) const { return contains(key) ? at(key) : other; }
bool Json::erase(std::string_view key) {
    const auto it = std::find_if(obj_.begin(), obj_.end(), [&](const Member& m) { return m.first == key; });
    if (it == obj_.end()) return false;
    obj_.erase(it);
    return true;
}
void Json::push_back(Json v) {
    if (type_ == Null) type_ = Array;
    items().push_back(std::move(v));
}
std::size_t Json::size() const { return type_ == Array ? list_.size() : type_ == Object ? obj_.size() : 0; }

bool operator==(const Json& a, const Json& b) {
    if (a.is_number() && b.is_number()) return a.type_ == Json::Int && b.type_ == Json::Int ? a.i_ == b.i_ : a.number() == b.number();
    if (a.type_ != b.type_) return false;
    switch (a.type_) {
        case Json::Null: return true;
        case Json::Bool: return a.i_ == b.i_;
        case Json::String: return a.s_ == b.s_;
        case Json::Array: return a.list_ == b.list_;
        default:
            return a.obj_.size() == b.obj_.size() && std::all_of(a.obj_.begin(), a.obj_.end(), [&](const Json::Member& m) {
                       return b.contains(m.first) && b.at(m.first) == m.second;
                   });
    }
}

}  // namespace lab
