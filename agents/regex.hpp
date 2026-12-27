#pragma once
/// @file
/// A small regular-expression engine: what the scripted policy reads requests and tool output with, and
/// what the checkers in tasks.jsonl are written in.
///
///     static const Regex number(R"((?<![\w.])\d+(?:\.\d+)?)");
///     if (const auto m = number.search("about 0.5 MB per token")) print("{}", (*m)[0]);   // 0.5
///
/// Why not std::regex: it has no look-behind ("not right after a letter"), sees UTF-8 as single bytes, and
/// is slow on long texts. Here a pattern is compiled into a small program, and the program runs with
/// backtracking: take the first choice, and if the rest does not fit, return to the last choice and
/// take the other way.
///
/// Patterns:  . [a-z] [^a-z] \d \w \s \D \W \S \b ^ $ ( ) (?: ) | * + ? {2} {1,3} and the lazy *? +? ??
///            (?= ) (?! ) look ahead; (?<= ) (?<! ) look at the ONE character before
/// Flags:     i = ignore case (or (?i) at the start), m = ^ and $ also at line ends, s = . also takes "\n"

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/fmt.hpp"
#include "common/text.hpp"

namespace agents {

using namespace lab;

struct Match {
    std::size_t begin = 0, end = 0;   ///< bytes [begin, end) of the text
    std::vector<std::string> groups;  ///< groups[0] is the whole match; a group that took no part is ""
    const std::string& operator[](std::size_t i) const { return groups[i]; }
};

/// Letters, digits and "_". Letters of other alphabets count too; arrows, dashes and symbols do not.
inline bool is_word_char(char32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    if (c < 0xC0)
        return c == 0xAA || c == 0xB2 || c == 0xB3 || c == 0xB5 || c == 0xB9 || c == 0xBA || (c >= 0xBC && c <= 0xBE);
    if (c >= 0x2000 && c < 0x2C00) {  // of the symbols only ² and ₂ and their kind, without their signs ⁺ ⁻ ⁼
        const bool sign = c < 0x2090 && (c & 15) >= 10 && (c & 15) <= 14;
        return c >= 0x2070 && c < 0x20A0 && !sign;
    }
    return c != 0xD7 && c != 0xF7 && !(c >= 0x300 && c < 0x370) && !(c >= 0x3000 && c < 0x3040) && c < 0x1F000;
}
inline bool is_space_char(char32_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r') || c == 0xA0 || (c >= 0x2000 && c <= 0x200A) || c == 0x202F ||
           c == 0x3000;
}

class Regex {
  public:
    explicit Regex(std::string_view pattern, std::string_view flags = "") : pattern_(pattern) {
        ignore_case_ = take("(?i)") || contains(flags, "i");
        lines_ = contains(flags, "m"), dot_all_ = contains(flags, "s");
        code_ = alternatives();
        if (at_ != pattern_.size()) fail("a ')' too many");
        code_.push_back({Done});
    }

    /// The first match that starts at byte `from` or later.
    std::optional<Match> search(std::string_view text, std::size_t from = 0) const {
        Memory memory(groups_);
        for (std::size_t i = from; i <= text.size(); ++i) {
            if (i < text.size() && (static_cast<unsigned char>(text[i]) & 0xC0) == 0x80)
                continue;  // inside a character
            if (auto m = match_at(text, i, false, memory)) return m;
        }
        return std::nullopt;
    }
    bool found_in(std::string_view text) const { return search(text).has_value(); }
    /// Does the pattern fit the whole text?
    bool matches(std::string_view text) const {
        Memory memory(groups_);
        return match_at(text, 0, true, memory).has_value();
    }
    /// All matches from left to right, without overlaps.
    std::vector<Match> find_all(std::string_view text) const {
        std::vector<Match> out;
        for (std::size_t at = 0; at <= text.size();) {
            auto m = search(text, at);
            if (!m) break;
            at = m->end + (m->end == m->begin);
            out.push_back(std::move(*m));
        }
        return out;
    }
    /// Put `with` in the place of every match; \1 in it stands for group 1.
    std::string replace(std::string_view text, std::string_view with) const {
        std::string out;
        std::size_t at = 0;
        for (const Match& m : find_all(text)) {
            out += text.substr(at, m.begin - at);
            for (std::size_t i = 0; i < with.size(); ++i) {
                if (with[i] == '\\') out += m[static_cast<std::size_t>(with[++i] - '0')];
                else out += with[i];
            }
            at = m.end;
        }
        return out + std::string(text.substr(at));
    }
    /// The pieces between the matches.
    std::vector<std::string> split(std::string_view text) const {
        std::vector<std::string> out;
        std::size_t at = 0;
        for (const Match& m : find_all(text)) {
            out.emplace_back(text.substr(at, m.begin - at));
            at = m.end;
        }
        out.emplace_back(text.substr(at));
        return out;
    }

  private:
    // ---- the program ------------------------------------------------------------------------------
    enum Op { Char, OneOf, Fork, Jump, Mark, LineStart, LineEnd, WordEdge, Look, Done };
    struct Step {
        Op op;
        int a = 0, b = 0;     // Fork: two ways to go on, a first. Jump, Look: go on at a. Mark, OneOf: number a
        char32_t c = 0;       // Char
        bool must = true;     // Look: must it match, or must it not?
        bool before = false;  // Look: at the character before instead of ahead
    };
    /// Distances in Fork, Jump and Look are relative, so pieces of code can be joined and repeated.
    using Code = std::vector<Step>;
    struct Class {
        bool negated = false;
        std::vector<std::pair<char32_t, char32_t>> ranges;
        std::string kinds;              // any of d w s D W S
        std::array<bool, 128> ascii{};  // the answer for the most common characters, worked out in advance

        bool has(char32_t c) const {
            if (c < 128) return ascii[c];
            return compute(c) != negated;
        }
        bool compute(char32_t c) const {
            for (const auto& [lo, hi] : ranges)
                if (c >= lo && c <= hi) return true;
            for (const char k : kinds) {
                const char low = static_cast<char>(k | 0x20);
                const bool is = low == 'd' ? c >= '0' && c <= '9' : low == 'w' ? is_word_char(c) : is_space_char(c);
                if (is == (k == low)) return true;
            }
            return false;
        }
    };

    // ---- compiling: one function per level of the grammar -----------------------------------------
    [[noreturn]] void fail(const std::string& why) const {
        throw std::invalid_argument("regex " + pattern_ + ": " + why);
    }
    bool more() const { return at_ < pattern_.size(); }
    bool take(std::string_view s) {
        if (std::string_view(pattern_).substr(at_, s.size()) != s) return false;
        at_ += s.size();
        return true;
    }
    static void append(Code& to, const Code& piece) { to.insert(to.end(), piece.begin(), piece.end()); }
    static int length(const Code& c) { return static_cast<int>(c.size()); }

    /// A|B|C
    Code alternatives() {
        Code first;
        while (more() && pattern_[at_] != '|' && pattern_[at_] != ')') append(first, repeated());
        if (!take("|")) return first;
        const Code rest = alternatives();
        Code out = {{Fork, 1, length(first) + 2}};
        append(out, first);
        out.push_back({Jump, length(rest) + 1});
        append(out, rest);
        return out;
    }
    /// One piece and how often it may come: A* A+ A? A{1,3}
    Code repeated() {
        const Code piece = atom();
        int least = 1, most = 1;  // most = -1: no limit
        if (take("*")) least = 0, most = -1;
        else if (take("+")) most = -1;
        else if (take("?")) least = 0;
        else if (at_ + 1 < pattern_.size() && pattern_[at_] == '{' && is_digit(pattern_[at_ + 1])) {
            ++at_;
            least = most = number();
            if (take(",")) most = more() && is_digit(pattern_[at_]) ? number() : -1;
            if (!take("}")) fail("expected '}'");
        } else {
            return piece;
        }
        const bool lazy = take("?");  // prefer to stop instead of preferring to go on
        const auto fork = [&](int in, int past) { return lazy ? Step{Fork, past, in} : Step{Fork, in, past}; };
        const int n = length(piece);
        Code out;
        for (int i = 0; i < least; ++i) append(out, piece);
        if (most < 0) {
            out.push_back(fork(1, n + 2));
            append(out, piece);
            out.push_back({Jump, -(n + 1)});
        }
        for (int i = least; i < most; ++i) out.push_back(fork(1, n + 1)), append(out, piece);
        return out;
    }
    /// One character, one class of characters, or a group.
    Code atom() {
        if (take("(?:")) return closed(alternatives());
        if (take("(?=")) return look(true, false);
        if (take("(?!")) return look(false, false);
        if (take("(?<=")) return look(true, true);
        if (take("(?<!")) return look(false, true);
        if (take("(")) {
            const int group = ++groups_;
            Code out = {{Mark, 2 * group}};
            append(out, closed(alternatives()));
            out.push_back({Mark, 2 * group + 1});
            return out;
        }
        if (take("[")) return {one_of(bracket())};
        if (take(".")) return {one_of(dot_all_ ? Class{true, {}, "", {}} : Class{true, {{'\n', '\n'}}, "", {}})};
        if (take("^")) return {{LineStart}};
        if (take("$")) return {{LineEnd}};
        if (take("\\b")) return {{WordEdge}};
        if (take("\\")) {
            const char e = escaped();
            if (is_kind(e)) return {one_of(Class{false, {}, std::string(1, e), {}})};
            return {{Char, 0, 0, fold(meaning(e))}};
        }
        const auto [c, n] = char_at(pattern_, at_);
        at_ += n;
        return {{Char, 0, 0, fold(c)}};
    }
    Code closed(Code inside) {
        if (!take(")")) fail("a ')' is missing");
        return inside;
    }
    Code look(bool must, bool before) {
        const Code inside = closed(alternatives());
        Code out = {{Look, length(inside) + 2, 0, 0, must, before}};
        append(out, inside);
        out.push_back({Done});
        return out;
    }
    Class bracket() {
        Class set{take("^"), {}, "", {}};
        for (bool first = true; first || !take("]"); first = false) {
            if (!more()) fail("a ']' is missing");
            if (take("\\")) {
                const char e = escaped();
                if (is_kind(e)) set.kinds += e;
                else set.ranges.push_back({meaning(e), meaning(e)});
                continue;
            }
            const auto [lo, n] = char_at(pattern_, at_);
            at_ += n;
            char32_t hi = lo;
            if (at_ + 1 < pattern_.size() && pattern_[at_] == '-' && pattern_[at_ + 1] != ']') {
                const auto [last, m] = char_at(pattern_, at_ + 1);
                hi = last, at_ += 1 + m;
            }
            set.ranges.push_back({lo, hi});
        }
        return set;
    }
    Step one_of(Class set) {
        for (char32_t c = 0; c < 128; ++c) {
            const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            set.ascii[c] = (set.compute(c) || (ignore_case_ && letter && set.compute(c ^ 0x20))) != set.negated;
        }
        classes_.push_back(std::move(set));
        return {OneOf, static_cast<int>(classes_.size()) - 1};
    }
    char escaped() {
        if (!more()) fail("nothing after the last backslash");
        return pattern_[at_++];
    }
    static bool is_kind(char e) { return std::string_view("dwsDWS").find(e) != std::string_view::npos; }
    static char32_t meaning(char e) { return static_cast<char32_t>(e == 'n' ? '\n' : e == 't' ? '\t' : e); }
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }
    int number() {
        int v = 0;
        while (more() && is_digit(pattern_[at_])) v = 10 * v + (pattern_[at_++] - '0');
        return v;
    }

    // ---- running ----------------------------------------------------------------------------------
    static constexpr std::size_t NONE = std::string::npos;
    /// A way not taken yet (group < 0), or a group border to put back when we return past it.
    struct Choice {
        int step = 0;
        std::size_t at = 0;
        int group = -1;
    };
    struct Memory {
        explicit Memory(int groups) : marks(static_cast<std::size_t>(2 * groups + 2), NONE) {}
        std::vector<std::size_t> marks;  ///< marks[2g] and marks[2g + 1]: where group g begins and ends
        std::vector<Choice> open;
    };

    /// The character that starts at byte i and its length; length 0 at the end.
    static std::pair<char32_t, std::size_t> char_at(std::string_view s, std::size_t i) {
        if (i >= s.size()) return {0, 0};
        const auto b = static_cast<unsigned char>(s[i]);
        if (b < 0x80) return {b, 1};
        const std::size_t n = utf8_char_len(s, i);
        return {utf8_decode(s.substr(i, n))[0], n};
    }
    static std::size_t char_before(std::string_view s, std::size_t i) {
        do --i;
        while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80);
        return i;
    }
    char32_t fold(char32_t c) const { return ignore_case_ && c >= 'A' && c <= 'Z' ? c + 32 : c; }

    std::optional<Match> match_at(std::string_view text, std::size_t begin, bool whole, Memory& memory) const {
        const std::size_t end = run(text, 0, begin, whole, memory);
        if (end == NONE) return std::nullopt;
        const auto& marks = memory.marks;
        Match m{begin, end, {std::string(text.substr(begin, end - begin))}};
        for (std::size_t g = 2; g < marks.size(); g += 2)
            m.groups.emplace_back(marks[g] == NONE || marks[g + 1] == NONE
                                      ? std::string_view()
                                      : text.substr(marks[g], marks[g + 1] - marks[g]));
        return m;
    }

    /// Run the program from one step at one place. Returns where the match ends.
    std::size_t run(std::string_view text, int pc, std::size_t at, bool whole, Memory& memory) const {
        auto& [marks, open] = memory;
        const std::size_t bottom = open.size();
        for (int budget = 5'000'000;; --budget) {
            if (budget == 0) throw std::runtime_error("regex " + pattern_ + ": too many ways to match this text");
            const Step& s = code_[static_cast<std::size_t>(pc)];
            bool ok = true;
            int next = pc + 1;
            switch (s.op) {
                case Char:
                case OneOf: {
                    const auto [c, n] = char_at(text, at);
                    ok = n > 0 && (s.op == Char ? fold(c) == s.c : classes_[static_cast<std::size_t>(s.a)].has(c));
                    at += n;
                    break;
                }
                case Fork:
                    open.push_back({pc + s.b, at});
                    next = pc + s.a;
                    break;
                case Jump:
                    next = pc + s.a;
                    break;
                case Mark:
                    open.push_back({0, marks[static_cast<std::size_t>(s.a)], s.a});
                    marks[static_cast<std::size_t>(s.a)] = at;
                    break;
                case LineStart:
                    ok = at == 0 || (lines_ && text[at - 1] == '\n');
                    break;
                case LineEnd:
                    ok = at == text.size() || (text[at] == '\n' && (lines_ || at + 1 == text.size()));
                    break;
                case WordEdge: {
                    const bool left = at > 0 && is_word_char(char_at(text, char_before(text, at)).first);
                    ok = left != (at < text.size() && is_word_char(char_at(text, at).first));
                    break;
                }
                case Look: {
                    bool found = false;
                    if (!s.before) found = run(text, pc + 1, at, false, memory) != NONE;
                    else if (at > 0) found = run(text, pc + 1, char_before(text, at), false, memory) == at;
                    ok = found == s.must;
                    next = pc + s.a;
                    break;
                }
                case Done:
                    ok = !whole || at == text.size();
                    if (ok) {
                        open.resize(bottom);
                        return at;
                    }
            }
            if (ok) {
                pc = next;
                continue;
            }
            while (open.size() > bottom && open.back().group >= 0) {  // undo the borders set since the last choice
                marks[static_cast<std::size_t>(open.back().group)] = open.back().at;
                open.pop_back();
            }
            if (open.size() == bottom) return NONE;
            pc = open.back().step, at = open.back().at;
            open.pop_back();
        }
    }

    std::string pattern_;
    std::size_t at_ = 0;  // while compiling: the next character of the pattern
    bool ignore_case_ = false, lines_ = false, dot_all_ = false;
    int groups_ = 0;
    std::vector<Class> classes_;
    Code code_;
};

}  // namespace agents
