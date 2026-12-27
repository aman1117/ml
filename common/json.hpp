#pragma once
/// @file
/// JSON values, parsing and printing. Objects keep the order in which keys were added.
///
/// Finding a key compares it with every key of the object, which is fast for small objects. To use many keys of a
/// large one, go through members(). A new key may move the others, so copy a value before you store it in the
/// same object: `Json v = a["x"]; a["y"] = v;`.

#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/fmt.hpp"

namespace lab {

class Json {
  public:
    enum Type { Null, Bool, Int, Real, String, Array, Object };
    using List = std::vector<Json>;
    using Member = std::pair<std::string, Json>;

    Json() {}
    Json(std::nullptr_t) {}                          // NOLINT: conversions are the point of this type
    Json(bool b) : type_(Bool), i_(b) {}             // NOLINT
    template <class T>
        requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
    Json(T v) : type_(Int), i_(static_cast<i64>(v)) {}  // NOLINT
    Json(double v) : type_(Real), d_(v) {}           // NOLINT
    Json(const char* s) : type_(String), s_(s) {}    // NOLINT
    Json(std::string s) : type_(String), s_(std::move(s)) {}  // NOLINT
    Json(std::string_view s) : type_(String), s_(s) {}        // NOLINT
    Json(List v) : type_(Array), list_(std::move(v)) {}       // NOLINT
    template <class T> Json(const std::vector<T>& v) : type_(Array) {  // NOLINT
        for (const auto& x : v) list_.push_back(Json(static_cast<T>(x)));
    }
    static Json array() {
        Json j;
        j.type_ = Array;
        return j;
    }
    static Json array(std::initializer_list<Json> v) { return Json(List(v)); }
    static Json object() {
        Json j;
        j.type_ = Object;
        return j;
    }
    static Json object(std::initializer_list<Member> m) {
        Json j = object();
        for (const Member& x : m) j[x.first] = x.second;
        return j;
    }
    /// Any number of members, fast. If a key comes twice, its last value counts.
    static Json from_members(std::vector<Member> m);

    /// Throws std::invalid_argument with the position of the first error.
    static Json parse(std::string_view text);
    /// One JSON value per line.
    static List parse_lines(std::string_view text);

    struct Style {
        int indent;                   ///< spaces per level; -1 writes everything on one line
        std::string item_sep, key_sep;
        bool sort_keys, ascii;        ///< ascii: escape every non-ASCII character
    };
    std::string dump() const { return dump(Style{-1, ", ", ": ", false, true}); }
    /// Indented, for people to read.
    std::string pretty(int indent = 2, bool sort_keys = false) const { return dump(Style{indent, ", ", ": ", sort_keys, false}); }
    std::string dump(const Style& style) const;
    /// No spaces, sorted keys: equal values give equal bytes (used for hashing and signing).
    std::string canonical() const { return dump(Style{-1, ",", ":", true, true}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Null; }
    bool is_bool() const { return type_ == Bool; }
    bool is_int() const { return type_ == Int; }
    bool is_number() const { return type_ == Int || type_ == Real; }
    bool is_string() const { return type_ == String; }
    bool is_array() const { return type_ == Array; }
    bool is_object() const { return type_ == Object; }
    /// "null", "boolean", "integer", "number", "string", "array" or "object".
    std::string type_name() const;

    // Checked access: a wrong type throws std::runtime_error naming both types.
    bool boolean() const;
    i64 integer() const;
    double number() const;
    // On a temporary they return a copy, so `for (const Json& x : Json::parse(s).items())` is safe.
    const std::string& str() const&;
    std::string str() && { return std::as_const(*this).str(); }
    const List& items() const&;
    List& items() &;
    List items() && { return std::as_const(*this).items(); }
    const std::vector<Member>& members() const&;
    std::vector<Member> members() && { return std::as_const(*this).members(); }

    /// Array element (negative counts from the end) or object member.
    const Json& operator[](i64 i) const&;
    Json& operator[](i64 i) &;
    Json operator[](i64 i) && { return std::as_const(*this)[i]; }
    const Json& operator[](int i) const& { return (*this)[static_cast<i64>(i)]; }
    Json& operator[](int i) & { return (*this)[static_cast<i64>(i)]; }
    Json operator[](int i) && { return std::as_const(*this)[static_cast<i64>(i)]; }
    const Json& at(std::string_view key) const&;  ///< throws if missing
    Json at(std::string_view key) && { return std::as_const(*this).at(key); }
    const Json& operator[](std::string_view key) const& { return at(key); }
    Json& operator[](std::string_view key) &;     ///< creates the member if missing
    Json operator[](std::string_view key) && { return std::as_const(*this).at(key); }
    const Json& operator[](const char* key) const& { return at(key); }
    Json& operator[](const char* key) & { return (*this)[std::string_view(key)]; }
    Json operator[](const char* key) && { return std::as_const(*this).at(key); }
    bool contains(std::string_view key) const;
    Json get(std::string_view key) const { return get(key, Json()); }  ///< null if missing
    Json get(std::string_view key, Json other) const;
    bool erase(std::string_view key);
    void push_back(Json v);
    std::size_t size() const;
    bool empty() const { return size() == 0; }

    friend bool operator==(const Json& a, const Json& b);

  private:
    void write(std::string& out, const Style& st, int depth) const;
    Type type_ = Null;
    i64 i_ = 0;
    double d_ = 0;
    std::string s_;
    List list_;
    std::vector<Member> obj_;
};

inline std::string repr(const Json& j) { return j.dump(); }
/// A JSON string literal, quotes included.
std::string json_quote(std::string_view s, bool ascii = true);

}  // namespace lab
