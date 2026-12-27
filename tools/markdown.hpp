#pragma once
/// @file
/// Reading Markdown the way GitHub does: which lines are code, what the anchors of the headings
/// are, where links point, and which formulas GitHub will fail to show. Used by docs_check and the
/// other documentation tools.
///
/// Why formulas break on GitHub: Markdown is processed first and the maths second. So inside
/// $...$ a backslash before punctuation disappears (`\,` becomes `,` and `\{` becomes `{`), a pair
/// of `*` becomes italics, and `|` ends a table cell. A formula is only recognised when the opening
/// dollar follows a space, "(" or "**" and the closing one is not followed by a letter or digit;
/// inside *italics* and link texts it is never recognised. The rules below were measured with
/// GitHub's own renderer.

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "common/dict.hpp"
#include "common/fmt.hpp"
#include "common/text.hpp"

namespace lab::md {

namespace fs = std::filesystem;

struct Fence {
    std::string language;
    int line = 0;  // of the first content line, from 1
    bool indented = false;
    std::vector<std::string> content;
};

/// One Markdown file, split into prose and fenced code.
struct Doc {
    std::string path;  // relative to the repository root
    std::vector<std::string> lines;
    std::vector<std::string> prose;  // same numbering; code lines are empty
    std::vector<Fence> fences;
    bool balanced = true;

    static Doc load(const std::string& path) {
        Doc d;
        d.path = path;
        d.lines = split_lines(read_file(repo_path(path)));
        bool in = false;
        std::string mark;
        for (std::size_t i = 0; i < d.lines.size(); ++i) {
            const std::string s = lstrip(replace_all(d.lines[i], "> ", ""));
            if (!in && s.starts_with("```")) {
                in = true;
                mark = s.substr(0, s.find_first_not_of('`'));
                d.fences.push_back({strip(s.substr(std::min(mark.size(), s.size()))), static_cast<int>(i) + 2, !d.lines[i].empty() && d.lines[i][0] == ' ', {}});
                d.prose.emplace_back();
            } else if (in && s.starts_with(mark) && strip(s, "` ").empty()) {
                in = false;
                d.prose.emplace_back();
            } else if (in) {
                d.fences.back().content.push_back(d.lines[i]);
                d.prose.emplace_back();
            } else {
                d.prose.push_back(d.lines[i]);
            }
        }
        d.balanced = !in;
        return d;
    }
    std::string text() const { return join(lines, "\n"); }
};

/// A line with `code spans` blanked out (same length, so columns still match).
inline std::string without_code(const std::string& line) {
    std::string out = line;
    for (std::size_t i = 0; i < out.size();) {
        if (out[i] != '`') {
            ++i;
            continue;
        }
        std::size_t n = 0;
        while (i + n < out.size() && out[i + n] == '`') ++n;
        std::size_t j = i + n;
        for (; j < out.size(); ++j) {  // the closing run must have the same length
            if (out[j] != '`') continue;
            std::size_t m = 0;
            while (j + m < out.size() && out[j + m] == '`') ++m;
            if (m == n) break;
            j += m - 1;
        }
        if (j >= out.size()) {
            i += n;
            continue;
        }
        std::fill(out.begin() + static_cast<std::ptrdiff_t>(i), out.begin() + static_cast<std::ptrdiff_t>(j + n), ' ');
        i = j + n;
    }
    return out;
}

/// GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens.
inline std::string slug(const std::string& heading) {
    std::string t;
    for (std::size_t i = 0; i < heading.size();) {  // [text](url) counts as its text
        if (heading[i] == '[') {
            const auto close = heading.find("](", i), end = close == std::string::npos ? close : heading.find(')', close);
            if (end != std::string::npos) {
                t += heading.substr(i + 1, close - i - 1);
                i = end + 1;
                continue;
            }
        }
        t += heading[i++];
    }
    std::u32string out;
    for (char32_t c : utf8_decode(strip(t))) {
        if (c >= 'A' && c <= 'Z') c += 32;
        else if ((c >= 0x391 && c <= 0x3A9) || (c >= 0xC0 && c <= 0xDE && c != 0xD7)) c += 32;  // Greek and accented capitals
        const bool word = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                          (c >= 0xAA && c != 0xAB && c != 0xAC && c != 0xAE && c != 0xAF && c != 0xB0 && c != 0xB1 && c != 0xB4 && c != 0xB6 &&
                           c != 0xB7 && c != 0xB8 && c != 0xBB && c != 0xBF && c != 0xD7 && c != 0xF7 && !(c >= 0x2000 && c < 0x2C00) && c < 0x1F000);
        if (c == ' ') out += U'-';
        else if (word) out += c;
    }
    return utf8_encode(out);
}

struct Heading {
    int level = 0, line = 0;
    std::string text, anchor;
};
inline std::vector<Heading> headings(const Doc& d) {
    std::vector<Heading> out;
    std::map<std::string, int> seen;
    for (std::size_t i = 0; i < d.prose.size(); ++i) {
        const std::string& l = d.prose[i];
        std::size_t n = 0;
        while (n < l.size() && l[n] == '#') ++n;
        if (n == 0 || n > 6 || n >= l.size() || l[n] != ' ') continue;
        const std::string t = strip(rstrip(strip(l.substr(n)), "#"));
        const std::string s = slug(t);
        const int k = seen[s]++;
        out.push_back({static_cast<int>(n), static_cast<int>(i) + 1, t, k ? s + "-" + std::to_string(k) : s});
    }
    return out;
}
/// Everything a link into this file may point at.
inline std::set<std::string> anchors(const Doc& d) {
    std::set<std::string> out;
    for (const Heading& h : headings(d)) out.insert(h.anchor);
    for (const std::string& l : d.prose)
        for (const char* key : {"<a name=\"", "<a id=\""})
            for (auto p = l.find(key); p != std::string::npos; p = l.find(key, p + 1)) {
                const std::size_t b = p + std::string(key).size();
                out.insert(lower(l.substr(b, l.find('"', b) - b)));
            }
    return out;
}

struct Link {
    int line = 0;
    bool image = false;
    std::string text, target;
};
inline std::vector<Link> links(const Doc& d) {
    std::vector<Link> out;
    for (std::size_t i = 0; i < d.prose.size(); ++i) {
        const std::string l = without_code(d.prose[i]);
        for (std::size_t p = l.find("]("); p != std::string::npos; p = l.find("](", p + 1)) {
            std::size_t b = p;  // walk back to the matching '['
            for (int depth = 1; b > 0 && depth > 0;) {
                --b;
                if (l[b] == ']') ++depth;
                else if (l[b] == '[') --depth;
            }
            std::size_t e = p + 2;
            for (int depth = 1; e < l.size(); ++e) {
                if (l[e] == '(') ++depth;
                else if (l[e] == ')' && --depth == 0) break;
            }
            if (e >= l.size()) continue;
            const std::string target = d.prose[i].substr(p + 2, e - p - 2);
            out.push_back({static_cast<int>(i) + 1, b > 0 && l[b - 1] == '!', d.prose[i].substr(b + 1, p - b - 1), target.substr(0, target.find(' '))});
        }
        for (const char* key : {"src=\"", "href=\""})
            for (auto p = l.find(key); p != std::string::npos; p = l.find(key, p + 1)) {
                const std::size_t b = p + std::string(key).size();
                out.push_back({static_cast<int>(i) + 1, key[0] == 's', "", l.substr(b, l.find('"', b) - b)});
            }
    }
    return out;
}

inline std::string percent_decode(const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i)
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            out += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            out += s[i];
        }
    return out;
}

/// Is position `at` inside *single-star italics*? Double stars (bold) are skipped, and so are
/// stars inside formulas and stars used as bullets.
inline bool italic_at(const std::string& s, std::size_t at) {
    bool italic = false, math = false;
    for (std::size_t i = 0; i < at; ++i) {
        if (s[i] == '$') math = !math;
        if (math || s[i] != '*' || (i && s[i - 1] == '\\')) continue;
        std::size_t n = 1;
        while (i + n < s.size() && s[i + n] == '*') ++n;
        const bool bullet = (i == 0 || s[i - 1] == '\n') && i + n < s.size() && s[i + n] == ' ';
        const bool lonely = i + n < s.size() && s[i + n] == ' ' && i > 0 && s[i - 1] == ' ';
        if (n % 2 == 1 && !bullet && !lonely) italic = !italic;
        i += n - 1;
    }
    return italic;
}

/// Commands that GitHub's maths renderer refuses: the page shows a red box instead of the formula.
/// (The list is in the JavaScript of github.com, class MathRendererElement.)
inline std::string refused_command(const std::string& formula) {
    for (const char* c : {"operatorname", "phantom", "hphantom", "vphantom", "colorbox", "fcolorbox", "definecolor", "mathchoice", "unicode", "mmlToken",
                          "DeclareMathOperator", "DeclarePairedDelimiters", "renewtagform", "newtagform", "Newextarrow"})
        if (contains(formula, std::string("\\") + c)) return std::string("GitHub refuses \\") + c + (std::string(c) == "operatorname" ? "; write \\mathrm{...}" : "");
    return "";
}

/// Inside \text{...} only plain letters are allowed: the renderer stops at _ and ^ (and at $, # and &).
inline std::string broken_text(const std::string& formula) {
    for (const char* command : {"\\text{", "\\textbf{", "\\textit{", "\\mbox{"})
        for (auto p = formula.find(command); p != std::string::npos; p = formula.find(command, p + 1)) {
            int depth = 0;
            bool inner = false;  // $...$ inside \text{...} is maths again
            for (std::size_t i = p + std::string(command).size() - 1; i < formula.size(); ++i) {
                const char c = formula[i];
                if (c == '{') ++depth;
                if (c == '}' && --depth == 0) break;
                if (c == '$') inner = !inner;
                if (!inner && formula[i - 1] != '\\' && (c == '_' || c == '^' || c == '#' || c == '&')) return std::string("'") + c + "' is not allowed inside " + command + "...}; use a space or a hyphen";
            }
        }
    return "";
}

/// One message per formula that GitHub will not show as written.
inline std::vector<std::pair<int, std::string>> math_problems(const Doc& d) {
    std::vector<std::pair<int, std::string>> out;
    long budget = 0;  // GitHub stops showing formulas once their number plus their opening braces passes 2000 on one page
    for (const Fence& f : d.fences) {
        if (f.language != "math") continue;
        if (f.indented) out.push_back({f.line - 1, "a ```math block inside a list is shown as code: use one line of $$...$$ instead"});
        const std::string body = join(f.content, "\n");
        budget += 1 + static_cast<long>(std::count(body.begin(), body.end(), '{'));
        if (const std::string why = refused_command(body); !why.empty()) out.push_back({f.line, why});
        if (const std::string why = broken_text(body); !why.empty()) out.push_back({f.line, why});
        for (auto p = body.find('<'); p != std::string::npos; p = body.find('<', p + 1))
            if (p + 1 < body.size() && std::isalpha(static_cast<unsigned char>(body[p + 1]))) {
                out.push_back({f.line, "'<' followed by a letter is read as an HTML tag; write \\lt and a space"});
                break;
            }
    }
    static const std::vector<std::string> tex = {"\\times", "\\text", "\\approx", "\\frac", "\\cdot", "\\le ", "\\ge ", "\\sqrt", "\\sum", "\\lambda", "\\mu", "\\sigma"};
    std::vector<std::pair<int, std::string>> para;
    const auto flush = [&] {
        std::string all;
        for (const auto& [n, l] : para) all += l + "\n";
        if (para.empty()) return;
        const int first = para[0].first;
        // Pair up the dollars of the paragraph.
        std::vector<std::size_t> at;
        for (std::size_t i = 0; i < all.size(); ++i)
            if (all[i] == '$') {
                if (i + 1 < all.size() && all[i + 1] == '$') at.push_back(i), ++i;
                else at.push_back(i);
            }
        const auto where = [&](std::size_t i) { return first + static_cast<int>(std::count(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(i), '\n')); };
        if (at.size() % 2) {
            out.push_back({first, "unbalanced $ (write a literal dollar as \\$): " + strip(utf8_prefix(all, 60))});
            para.clear();
            return;
        }
        std::string outside = all;
        for (std::size_t k = 0; k + 1 < at.size(); k += 2) {
            const std::size_t a = at[k], b = at[k + 1];
            const bool wide = all.compare(a, 2, "$$") == 0;
            const std::size_t open = wide ? 2 : 1;
            const std::string body = all.substr(a + open, b - a - open);
            const std::string show = "$" + utf8_prefix(replace_all(body, "\n", " "), 50) + "$";
            const char before = a ? all[a - 1] : ' ', after = b + open < all.size() ? all[b + open] : ' ';
            std::fill(outside.begin() + static_cast<std::ptrdiff_t>(a), outside.begin() + static_cast<std::ptrdiff_t>(std::min(b + open, all.size())), ' ');
            const auto bad = [&](const std::string& why) { out.push_back({where(a), why + ": " + show}); };
            for (std::size_t i = 0; i + 1 < body.size(); ++i)
                if (body[i] == '\\' && std::ispunct(static_cast<unsigned char>(body[i + 1]))) {
                    static const std::map<char, std::string> fix = {{'{', "\\lbrace"}, {'}', "\\rbrace"}, {',', "\\thinspace, or nothing"}, {';', "\\quad, or nothing"},
                        {'%', "a % outside the formula"}, {'_', "a hyphen"}, {'|', "\\lVert ... \\rVert"}, {'!', "nothing"}, {'\\', "a ```math block"}};
                    const auto it = fix.find(body[i + 1]);
                    bad(std::string("GitHub drops the backslash of \\") + body[i + 1] + " here; use " + (it == fix.end() ? "another command" : it->second));
                    break;
                }
            if (body.find('*') != std::string::npos) bad("'*' can turn into italics; use \\ast");
            if (body.find('<') != std::string::npos && body.find('<') + 1 < body.size() && std::isalpha(static_cast<unsigned char>(body[body.find('<') + 1])))
                bad("'<' followed by a letter can be read as an HTML tag; put a space after it");
            const bool strong = a >= 2 && all[a - 1] == '*' && all[a - 2] == '*';
            if (!(std::isspace(static_cast<unsigned char>(before)) || before == '(' || strong)) bad("not shown as maths: the opening $ must follow a space or '('");
            if (std::isalnum(static_cast<unsigned char>(after)) || after == '_' || after == '}') bad("not shown as maths: a letter or digit touches the closing $");
            if (italic_at(all, a)) bad("not shown as maths: formulas do not work inside *italics*");
            if (const auto open_br = all.rfind('[', a); open_br != std::string::npos) {
                const auto close_br = all.find("](", open_br);
                const auto next = all.find('[', a);  // "[0, 1) ... $x$ ... [text](url)" is not a link text
                if (close_br != std::string::npos && close_br > a && all.find(']', open_br) == close_br && (next == std::string::npos || next > close_br)) bad("not shown as maths: formulas do not work inside a link text");
            }
            if (!wide && !body.empty() && (body[0] == ' ' || body.back() == ' ')) bad("not shown as maths: no spaces just inside the $ signs");
            if (body.find('\n') != std::string::npos) bad("not shown as maths: a formula must stay on one line");
            if (!wide && !body.empty() && body.back() == ')' && std::string(")]'\"").find(after) != std::string::npos)
                bad(std::string("not shown as maths: it ends in ')' and ") + after + " follows directly; move the bracket or add a word");
            for (const char* word : {"select", "begin"})
                if (const auto w = body.find(word); !wide && w != std::string::npos && (w == 0 || body[w - 1] != '\\')) bad(std::string("GitHub hides a formula that contains the letters '") + word + "'; use another word");
            if (const std::string why = refused_command(body); !why.empty()) bad(why);
            if (const std::string why = broken_text(body); !why.empty()) bad(why);
            budget += 1 + static_cast<long>(std::count(body.begin(), body.end(), '{'));
        }
        // Markdown reads "_ ... _" as italics before the maths is seen. By its rules a _ after punctuation, as in )_ or }_,
        // can open italics, and a _ before punctuation, as in x_{, can close them.
        std::optional<std::size_t> opener;
        for (std::size_t k = 0; k + 1 < at.size(); k += 2) {
            const std::size_t a = at[k], b = at[k + 1];
            if (all.compare(a, 2, "$$") == 0) continue;  // display maths is safe
            if (all[0] == '|' && k && all.substr(at[k - 1], a - at[k - 1]).find('|') != std::string::npos) opener.reset();  // the next table cell
            for (std::size_t i = a + 1; i < b; ++i) {
                if (all[i] != '_' || all[i - 1] == '\\') continue;
                const auto space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
                const auto mark = [](char c) { return std::ispunct(static_cast<unsigned char>(c)) != 0; };
                const char p = all[i - 1], n = all[i + 1];
                const bool left = !space(n) && (!mark(n) || space(p) || mark(p)), right = !space(p) && (!mark(p) || space(n) || mark(n));
                if (opener && right && (!left || mark(n))) {
                    const std::size_t from = all.rfind('$', *opener), to = all.find('$', *opener);
                    out.push_back({where(*opener), "not shown as maths: Markdown reads the two _ in \"" + replace_all(all.substr(*opener - 1, 3), "\n", " ") + "\" and \"" + replace_all(all.substr(i - 1, 3), "\n", " ") +
                                                       "\" as italics; remove braces around single characters or use a ```math block: " + utf8_prefix(all.substr(from, to - from + 1), 60)});
                    opener.reset();
                } else if (left && (!right || mark(p))) {
                    opener = i;
                }
            }
        }
        for (const std::string& t : tex)
            if (const auto p = outside.find(t); p != std::string::npos) {
                out.push_back({where(p), "LaTeX outside a formula: " + strip(utf8_prefix(outside.substr(p > 20 ? p - 20 : 0), 60))});
                break;
            }
        para.clear();
    };
    for (std::size_t i = 0; i < d.prose.size(); ++i) {
        const int n = static_cast<int>(i) + 1;
        std::string l = replace_all(without_code(d.prose[i]), "\\$", "  ");
        const std::string s = lstrip(l);
        if (strip(l).empty()) {
            flush();
        } else if (s.starts_with("|")) {  // every table row stands alone; | inside a formula splits the cell
            flush();
            bool in = false;
            for (std::size_t k = 0; k < l.size(); ++k) {
                if (l[k] == '$') in = !in;
                if (in && l[k] == '|' && k && l[k - 1] != '\\' && std::count(l.begin(), l.end(), '$') % 2 == 0) {
                    out.push_back({n, "| inside a formula splits the table cell; use \\mid or \\lvert: " + strip(utf8_prefix(l, 60))});
                    break;
                }
            }
            para.push_back({n, l});
            flush();
        } else {
            para.push_back({n, l});
        }
    }
    flush();
    if (budget > 1900) out.push_back({1, "too much maths for one page: formulas plus '{' make " + std::to_string(budget) + ", and GitHub stops showing formulas after 2000"});
    return out;
}

/// All Markdown files of the repository (or of some folders), sorted, relative to the root.
inline std::vector<std::string> files(const std::vector<std::string>& folders = {}) {
    static const std::set<std::string> skip = {".git", "build", "mine", "node_modules", "out", ".cache", ".venv"};
    std::vector<std::string> out;
    const fs::path root = repo_path();
    for (const std::string& f : folders.empty() ? std::vector<std::string>{"."} : folders) {
        const fs::path base = root / f;
        if (fs::is_regular_file(base)) {
            out.push_back(f);
            continue;
        }
        for (auto it = fs::recursive_directory_iterator(base); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_directory() && skip.count(it->path().filename().string())) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->path().extension() == ".md") out.push_back(fs::relative(it->path(), root).generic_string());
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/// "## Heading" -> its text, in file order.
inline std::vector<std::pair<std::string, std::string>> sections(const Doc& d) {
    std::vector<std::pair<std::string, std::string>> out;
    for (std::size_t i = 0; i < d.lines.size(); ++i) {
        if (!d.prose[i].empty() && d.lines[i].starts_with("## ")) out.push_back({strip(d.lines[i].substr(3)), ""});
        else if (!out.empty()) out.back().second += d.lines[i] + "\n";
    }
    return out;
}
inline const std::string* find_section(const std::vector<std::pair<std::string, std::string>>& s, const std::string& word) {
    for (const auto& [name, body] : s)
        if (contains(lower(name), lower(word))) return &body;
    return nullptr;
}

/// Checks that apply to every Markdown file of every repository.
class Linter {
  public:
    /// The other repositories of this set; links into them are checked when they are cloned next to
    /// this one.
    std::vector<std::string> siblings;
    std::string self;  // this repository's name
    int sibling_links = 0, skipped_links = 0;

    std::vector<std::string> check(const Doc& d) {
        std::vector<std::string> out;
        const auto say = [&](int line, const std::string& m) { out.push_back(f("{}:{}: {}", d.path, line, m)); };
        if (!d.balanced) say(static_cast<int>(d.lines.size()), "a ``` block is never closed");
        const std::string all = d.text();
        if (count_of(all, "<details>") != count_of(all, "</details>")) say(1, "<details> and </details> do not match");
        for (const auto& [line, m] : math_problems(d)) say(line, m);

        const bool tmpl = contains(d.path, "template");
        for (std::size_t i = 0; i < d.prose.size(); ++i) {
            const std::string l = without_code(d.prose[i]);
            if (!tmpl)
                for (const char* w : {"TODO", "TBD", "FIXME", "lorem ipsum"})
                    if (has_word(l, w)) say(static_cast<int>(i) + 1, std::string("placeholder ") + w);
            for (const char c : d.lines[i])
                if (static_cast<unsigned char>(c) < 32 && c != '\t') {
                    say(static_cast<int>(i) + 1, "control character");
                    break;
                }
        }
        for (const Link& k : links(d)) link(d, k, say);
        for (const Fence& f : d.fences)
            if (f.language == "mermaid") mermaid(f, say);
        programs(d, say);
        return out;
    }

  private:
    template <class Say> void link(const Doc& d, const Link& k, const Say& say) {
        const std::string& t = k.target;
        if (t.starts_with("mailto:")) return;
        if (t.starts_with("http://") || t.starts_with("https://")) {
            const std::string base = "https://github.com/aman1117/";
            if (!t.starts_with(base)) return;
            std::string rest = t.substr(base.size());
            const std::string repo = rest.substr(0, rest.find_first_of("/#"));
            if (repo != self && std::find(siblings.begin(), siblings.end(), repo) == siblings.end()) return;
            rest = rest.size() > repo.size() ? rest.substr(repo.size() + 1) : "";
            const fs::path root = repo == self ? fs::path(repo_path()) : fs::path(repo_path()) / ".." / repo;
            if (!fs::exists(root / ".git") && !fs::exists(root / "README.md")) {
                ++skipped_links;
                return;
            }
            ++sibling_links;
            if (rest.empty()) return;
            if (!rest.starts_with("blob/main/") && !rest.starts_with("tree/main/")) return;
            rest = rest.substr(10);
            const std::string frag = rest.find('#') == std::string::npos ? "" : rest.substr(rest.find('#') + 1);
            const fs::path file = root / percent_decode(rest.substr(0, rest.find('#')));
            if (!fs::exists(file)) say(k.line, "broken link into " + repo + ": " + t);
            else if (!frag.empty() && file.extension() == ".md" && !anchor_set(file.string()).count(percent_decode(frag))) say(k.line, "broken anchor into " + repo + ": " + t);
            return;
        }
        const std::string rel = percent_decode(t.substr(0, t.find('#')));
        const fs::path here = fs::path(repo_path(d.path));
        const fs::path full = rel.empty() ? here : here.parent_path() / rel;
        if (!fs::exists(full)) {
            say(k.line, "broken link: " + t);
            return;
        }
        if (const auto h = t.find('#'); h != std::string::npos && full.extension() == ".md") {
            const std::string frag = percent_decode(t.substr(h + 1));
            if (!frag.empty() && !anchor_set(full.string()).count(frag)) say(k.line, "broken anchor: " + t);
        }
    }
    /// `./run folder/program` must name an existing program, and `file.hpp` an existing file.
    template <class Say> void programs(const Doc& d, const Say& say) {
        const std::string folder = fs::path(d.path).parent_path().generic_string();
        for (std::size_t i = 0; i < d.lines.size(); ++i) {
            const std::string& l = d.lines[i];
            for (auto p = l.find("./run "); p != std::string::npos; p = l.find("./run ", p + 1)) {
                std::string name = l.substr(p + 6);
                name = name.substr(0, name.find_first_of(" `\t\"'|)>;,"));
                if (name.empty() || name == "checks" || name.find_first_of("<[*{") != std::string::npos || contains(name, "...") || contains(name, "NN")) continue;
                if (!file_exists(repo_path(rstrip(name, ".") + (name.ends_with(".cpp") ? "" : ".cpp")))) say(static_cast<int>(i) + 1, "no such program: ./run " + name);
            }
            if (contains(l, ".py") && !contains(l, "github.com")) {
                const auto p = l.find(".py");
                if (p + 3 >= l.size() || !std::isalnum(static_cast<unsigned char>(l[p + 3]))) say(static_cast<int>(i) + 1, "mentions a Python file: " + strip(utf8_prefix(l, 70)));
            }
        }
        for (const Fence& f : d.fences)
            if (f.language == "python") say(f.line, "Python code block");
        for (std::size_t i = 0; i < d.prose.size(); ++i) {
            const std::string& l = d.prose[i];
            for (const char* ext : {".hpp", ".cpp"})
                for (auto p = l.find(ext); p != std::string::npos; p = l.find(ext, p + 1)) {
                    if (p + 4 < l.size() && (std::isalnum(static_cast<unsigned char>(l[p + 4])) || l[p + 4] == '_')) continue;
                    std::size_t b = p;
                    while (b > 0 && (std::isalnum(static_cast<unsigned char>(l[b - 1])) || std::string("_/.-*<>").find(l[b - 1]) != std::string::npos)) --b;
                    const std::string name = l.substr(b, p + 4 - b);
                    if (name.find_first_of("*<>") != std::string::npos || contains(l.substr(b > 24 ? b - 24 : 0, std::min<std::size_t>(b, 24)), "github.com") || contains(name, "//")) continue;
                    if (const auto end = l.find(']', p); end != std::string::npos && l.compare(end, 10, "](https://") == 0 && l.rfind('[', p) != std::string::npos) continue;  // the text of a link to another repository
                    if (!known_file(folder, name)) say(static_cast<int>(i) + 1, "no such file: " + name);
                }
        }
    }
    bool known_file(const std::string& folder, const std::string& name) {
        if (name == "llama.cpp" || name == "whisper.cpp") return true;  // well-known projects with a file-like name
        const fs::path root = repo_path();
        std::string n = name;
        while (n.starts_with("../")) n = n.substr(3);
        for (const fs::path& base : {root / folder, root, root / "common"})
            if (fs::exists(base / name) || fs::exists(base / n)) return true;
        if (names_.empty())
            for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
                const std::string leaf = it->path().filename().string();
                if (it->is_directory() && (leaf.starts_with("build") || leaf == ".git" || leaf == "mine")) it.disable_recursion_pending();
                else names_.insert(leaf);
            }
        for (const std::string& s : siblings) {
            const fs::path other = root / ".." / s;
            if (n.starts_with(s + "/") && (!fs::exists(other) || fs::exists(root / ".." / n))) return true;
        }
        return !contains(n, "/") && names_.count(n);
    }
    /// A label with ( ) { } must be quoted, or GitHub shows an error box instead of the diagram.
    template <class Say> static void mermaid(const Fence& f, const Say& say) {
        for (std::size_t i = 0; i < f.content.size(); ++i) {
            const std::string& l = f.content[i];
            if (lstrip(l).starts_with("%%")) continue;
            for (std::size_t p = l.find('['); p != std::string::npos; p = l.find('[', p + 1)) {
                if (p && (l[p - 1] == '[' || l[p - 1] == '(')) continue;
                if (p + 1 >= l.size() || std::string("[\"(/\\").find(l[p + 1]) != std::string::npos) continue;
                const auto e = l.find(']', p);
                if (e != std::string::npos && l.substr(p, e - p).find_first_of("(){}\"") != std::string::npos && l.substr(p, e - p).find('"') == std::string::npos)
                    say(f.line + static_cast<int>(i), "mermaid: quote this label: " + l.substr(p, e - p + 1));
            }
        }
    }
    static bool has_word(const std::string& l, const std::string& w) {
        for (auto p = l.find(w); p != std::string::npos; p = l.find(w, p + 1)) {
            const bool a = p == 0 || !std::isalnum(static_cast<unsigned char>(l[p - 1])), b = p + w.size() >= l.size() || !std::isalnum(static_cast<unsigned char>(l[p + w.size()]));
            if (a && b) return true;
        }
        return false;
    }
    const std::set<std::string>& anchor_set(const std::string& file) {
        auto it = anchors_.find(file);
        if (it == anchors_.end()) {
            Doc d;
            d.lines = split_lines(read_file(file));
            bool in = false;
            for (const std::string& l : d.lines) {
                const bool mark = lstrip(l).starts_with("```");
                d.prose.push_back(in || mark ? "" : l);
                if (mark) in = !in;
            }
            it = anchors_.emplace(file, anchors(d)).first;
        }
        return it->second;
    }
    std::map<std::string, std::set<std::string>> anchors_;
    std::set<std::string> names_;
};

}  // namespace lab::md
