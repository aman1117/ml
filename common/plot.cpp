#include "common/plot.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "common/text.hpp"

namespace lab::plot {

Theme& theme() {
    static Theme t;
    return t;
}

// ---------------------------------------------------------------- colours

namespace {

const std::vector<std::string> kCycle = {"#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                                         "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"};

/// Accept matplotlib-style shorthands ("C0", "k", "0.7", "tab:blue") besides any CSS colour.
std::string css(const std::string& c) {
    static const std::map<std::string, std::string> names = {
        {"k", "#000000"}, {"w", "#ffffff"}, {"r", "#ff0000"}, {"g", "#008000"}, {"b", "#0000ff"},
        {"c", "#00bfbf"}, {"m", "#bf00bf"}, {"y", "#bfbf00"}, {"tab:blue", kCycle[0]},
        {"tab:orange", kCycle[1]}, {"tab:green", kCycle[2]}, {"tab:red", kCycle[3]},
        {"tab:purple", kCycle[4]}, {"tab:brown", kCycle[5]}, {"tab:pink", kCycle[6]},
        {"tab:gray", kCycle[7]}, {"tab:olive", kCycle[8]}, {"tab:cyan", kCycle[9]}};
    if (const auto it = names.find(c); it != names.end()) return it->second;
    if (c.size() == 2 && c[0] == 'C' && std::isdigit(static_cast<unsigned char>(c[1]))) return kCycle[c[1] - '0'];
    if (!c.empty() && (std::isdigit(static_cast<unsigned char>(c[0])) || c[0] == '.')) {
        const int v = std::clamp(static_cast<int>(std::lround(std::atof(c.c_str()) * 255)), 0, 255);
        return f("#{:02x}{:02x}{:02x}", v, v, v);
    }
    return c;
}

std::array<double, 3> rgb(const std::string& hex) {
    const auto two = [&](int i) { return static_cast<double>(std::stoi(hex.substr(i, 2), nullptr, 16)); };
    if (hex.size() == 7) return {two(1), two(3), two(5)};
    return {128, 128, 128};
}

struct Map {
    std::vector<std::string> stops;
    bool stepped = false;
};
std::map<std::string, Map>& maps() {
    static std::map<std::string, Map> m = {
        {"viridis", {{"#440154", "#482475", "#414487", "#355f8d", "#2a788e", "#21918c", "#22a884", "#44bf70", "#7ad151", "#bddf26", "#fde725"}, false}},
        {"magma", {{"#000004", "#140e36", "#3b0f70", "#641a80", "#8c2981", "#b73779", "#de4968", "#f7705c", "#fe9f6d", "#fecf92", "#fcfdbf"}, false}},
        {"plasma", {{"#0d0887", "#41049d", "#6a00a8", "#8f0da4", "#b12a90", "#cc4778", "#e16462", "#f2844b", "#fca636", "#fcce25", "#f0f921"}, false}},
        {"Blues", {{"#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"}, false}},
        {"Greens", {{"#f7fcf5", "#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c", "#00441b"}, false}},
        {"Oranges", {{"#fff5eb", "#fee6ce", "#fdd0a2", "#fdae6b", "#fd8d3c", "#f16913", "#d94801", "#a63603", "#7f2704"}, false}},
        {"Reds", {{"#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15", "#67000d"}, false}},
        {"Purples", {{"#fcfbfd", "#efedf5", "#dadaeb", "#bcbddc", "#9e9ac8", "#807dba", "#6a51a3", "#54278f", "#3f007d"}, false}},
        {"Greys", {{"#ffffff", "#f0f0f0", "#d9d9d9", "#bdbdbd", "#969696", "#737373", "#525252", "#252525", "#000000"}, false}},
        {"gray", {{"#000000", "#ffffff"}, false}},
        {"RdBu_r", {{"#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"}, false}},
        {"coolwarm", {{"#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#edd1c2", "#f7a889", "#e26952", "#b40426"}, false}},
        {"tab10", {kCycle, true}}};
    return m;
}

}  // namespace

void add_cmap(const std::string& name, const std::vector<std::string>& colors, bool stepped) {
    std::vector<std::string> c;
    for (const std::string& s : colors) c.push_back(css(s));
    maps()[name] = {c, stepped};
}

std::string cmap_color(const std::string& name0, double t) {
    std::string name = name0;
    bool flip = false;
    if (!maps().count(name) && name.size() > 2 && name.ends_with("_r")) name.resize(name.size() - 2), flip = true;
    else if (!maps().count(name) && maps().count(name + "_r")) name += "_r", flip = true;
    const auto it = maps().find(name);
    if (it == maps().end()) throw std::invalid_argument("unknown colour map " + name0);
    if (std::isnan(t)) return "#d9d9d9";
    t = std::clamp(flip ? 1 - t : t, 0.0, 1.0);
    const auto& s = it->second.stops;
    const int n = static_cast<int>(s.size());
    if (it->second.stepped || n == 1) return s[std::min(n - 1, static_cast<int>(t * n))];
    const double p = t * (n - 1);
    const int i = std::min(n - 2, static_cast<int>(p));
    const auto a = rgb(s[i]), b = rgb(s[i + 1]);
    const auto mix = [&](int k) { return static_cast<int>(std::lround(a[k] + (b[k] - a[k]) * (p - i))); };
    return f("#{:02x}{:02x}{:02x}", mix(0), mix(1), mix(2));
}

// ---------------------------------------------------------------- text: metrics and simple maths

namespace {

// Advance widths (1/1000 em) of ASCII 32..126 in Helvetica / Arial, regular and bold.
constexpr short kWidth[95] = {278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
                              556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
                              611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
                              667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
                              222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584};
constexpr short kBold[95] = {278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
                             556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
                             611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
                             667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
                             278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584};

double char_width(char32_t c, bool bold, bool mono) {
    if (c >= 0x300 && c < 0x370) return 0;  // combining accents sit on the previous letter
    if (mono) return c >= 0x1F000 ? 1.2 : 0.602;
    if (c >= 32 && c < 127) return (bold ? kBold : kWidth)[c - 32] / 1000.0;
    if (c == 0xB7 || c == 0x2009 || c == 0x200A) return 0.28;
    if ((c >= 0xB2 && c <= 0xB3) || c == 0xB9 || (c >= 0x2070 && c <= 0x209F)) return 0.35;  // super/subscripts
    if (c >= 0xC0 && c < 0x250) return 0.56;
    if (c >= 0x370 && c < 0x400) return c < 0x3B1 ? 0.7 : 0.57;  // Greek
    if (c == 0x2013) return 0.556;
    if (c == 0x2014 || c == 0x2026 || (c >= 0x2190 && c < 0x2200)) return 1.0;  // dash, ellipsis, arrows
    if (c >= 0x2200 && c < 0x2300) return 0.6;  // mathematical operators
    if (c >= 0x2500 && c < 0x2600) return 0.7;
    if (c >= 0x2700 && c < 0x27C0) return 0.8;
    if (c >= 0x2E80) return 1.05;
    return 0.6;
}

struct Run {
    std::string text;
    double scale = 1, dy = 0;  // dy in em, positive is up
    bool italic = false;
};

const std::map<std::string, std::string>& tex_symbols() {
    static const std::map<std::string, std::string> m = {
        {"alpha", "α"}, {"beta", "β"}, {"gamma", "γ"}, {"delta", "δ"}, {"epsilon", "ε"}, {"varepsilon", "ε"}, {"zeta", "ζ"},
        {"eta", "η"}, {"theta", "θ"}, {"kappa", "κ"}, {"lambda", "λ"}, {"mu", "μ"}, {"nu", "ν"}, {"xi", "ξ"}, {"pi", "π"},
        {"rho", "ρ"}, {"sigma", "σ"}, {"tau", "τ"}, {"phi", "φ"}, {"varphi", "φ"}, {"chi", "χ"}, {"psi", "ψ"}, {"omega", "ω"},
        {"Gamma", "Γ"}, {"Delta", "Δ"}, {"Theta", "Θ"}, {"Lambda", "Λ"}, {"Pi", "Π"}, {"Sigma", "Σ"}, {"Phi", "Φ"}, {"Psi", "Ψ"},
        {"Omega", "Ω"}, {"cdot", "·"}, {"times", "×"}, {"div", "÷"}, {"pm", "±"}, {"le", "≤"}, {"leq", "≤"}, {"ge", "≥"},
        {"geq", "≥"}, {"ne", "≠"}, {"neq", "≠"}, {"approx", "≈"}, {"sim", "∼"}, {"propto", "∝"}, {"infty", "∞"}, {"sum", "Σ"},
        {"prod", "Π"}, {"int", "∫"}, {"partial", "∂"}, {"nabla", "∇"}, {"in", "∈"}, {"to", "→"}, {"rightarrow", "→"},
        {"leftarrow", "←"}, {"Rightarrow", "⇒"}, {"dots", "…"}, {"ldots", "…"}, {"cdots", "⋯"}, {"odot", "⊙"}, {"oplus", "⊕"},
        {"mid", "|"}, {"cap", "∩"}, {"cup", "∪"}, {"subset", "⊂"}, {"emptyset", "∅"}, {"top", "⊤"}, {"circ", "∘"}, {"ell", "ℓ"},
        {"langle", "⟨"}, {"rangle", "⟩"}, {"lfloor", "⌊"}, {"rfloor", "⌋"}, {"lceil", "⌈"}, {"rceil", "⌉"}, {",", " "},
        {";", " "}, {"quad", "  "}, {"!", ""}, {"log", "log\u2009"}, {"ln", "ln\u2009"}, {"exp", "exp"}, {"max", "max"}, {"min", "min"},
        {"sin", "sin\u2009"}, {"cos", "cos\u2009"}, {"tanh", "tanh"}, {"left", ""}, {"right", ""}, {"%", "%"}, {"_", "_"}, {"{", "{"}, {"}", "}"}};
    return m;
}

/// Turn "x_1^2", "\\lambda/\\mu", "\\hat{y}" into runs of text with shifts and sizes.
class MathText {
  public:
    explicit MathText(std::string_view s) : s_(s) {}
    std::vector<Run> parse() {
        group(1, 0, false);
        return out_;
    }

  private:
    void put(const std::string& t, double scale, double dy, bool italic) {
        if (t.empty()) return;
        if (!out_.empty() && out_.back().scale == scale && out_.back().dy == dy && out_.back().italic == italic) out_.back().text += t;
        else out_.push_back({t, scale, dy, italic});
    }
    /// One {...} group, or a single symbol.
    void argument(double scale, double dy, bool upright) {
        if (i_ < s_.size() && s_[i_] == '{') {
            ++i_;
            group(scale, dy, upright);
        } else {
            symbol(scale, dy, upright);
        }
    }
    void group(double scale, double dy, bool upright) {
        while (i_ < s_.size() && s_[i_] != '}') symbol(scale, dy, upright);
        if (i_ < s_.size()) ++i_;
    }
    void symbol(double scale, double dy, bool upright) {
        if (i_ >= s_.size()) return;
        const char c = s_[i_];
        if (c == ' ') {  // spaces mean nothing in maths; operators bring their own
            ++i_;
            if (upright) put(" ", scale, dy, false);
        } else if (c == '^' || c == '_') {
            ++i_;
            argument(scale * 0.72, dy + (c == '^' ? 0.38 : -0.2) * scale, upright);
        } else if (c == '{') {
            ++i_;
            group(scale, dy, upright);
        } else if (c == '\\') {
            ++i_;
            std::string name;
            while (i_ < s_.size() && std::isalpha(static_cast<unsigned char>(s_[i_]))) name += s_[i_++];
            if (name.empty() && i_ < s_.size()) name = s_[i_++];
            const auto accent = [&](const char* mark) {
                const std::size_t before = out_.size();
                argument(scale, dy, upright);
                if (out_.size() >= before && !out_.empty()) out_.back().text += mark;
            };
            if (name == "frac" || name == "dfrac" || name == "tfrac") {
                argument(scale, dy, upright);
                put("/", scale, dy, false);
                argument(scale, dy, upright);
            } else if (name == "sqrt") {
                put("√", scale, dy, false);
                const bool brace = i_ < s_.size() && s_[i_] == '{';
                const bool wide = brace && s_.find('}', i_) != std::string_view::npos && s_.find('}', i_) - i_ > 3;
                if (wide) put("(", scale, dy, false);
                argument(scale, dy, upright);
                if (wide) put(")", scale, dy, false);
            } else if (name == "mathrm" || name == "text" || name == "operatorname" || name == "mathbf") {
                argument(scale, dy, true);
            } else if (name == "hat") {
                accent("\u0302");
            } else if (name == "bar" || name == "overline") {
                accent("\u0304");
            } else if (name == "tilde") {
                accent("\u0303");
            } else if (const auto it = tex_symbols().find(name); it != tex_symbols().end()) {
                static const std::string relations = "≤≥≠≈∼∝∈→←⇒×±∩∪⊂⊕";
                const bool spaced = scale == 1 && it->second.size() > 1 && relations.find(it->second) != std::string::npos;
                put(spaced ? " " + it->second + " " : it->second, scale, dy, false);
            } else {
                put(name, scale, dy, false);
            }
        } else {
            const std::size_t n = utf8_char_len(s_, i_);
            const std::string t(s_.substr(i_, n));
            i_ += n;
            const bool first = out_.empty() || out_.back().text.empty() || std::string("(=<>+,/|[ ").find(out_.back().text.back()) != std::string::npos;
            const bool op = !upright && scale == 1 && (c == '=' || c == '<' || c == '>' || ((c == '+' || c == '-') && !first));
            const std::string shown = t == "-" ? "−" : t;
            put(op ? " " + shown + " " : shown, scale, dy, !upright && n == 1 && std::isalpha(static_cast<unsigned char>(c)));
        }
    }
    std::string_view s_;
    std::size_t i_ = 0;
    std::vector<Run> out_;
};

std::vector<Run> runs_of(const std::string& line) {
    std::size_t dollars = 0;
    for (std::size_t i = 0; i < line.size(); ++i) dollars += line[i] == '$' && (i == 0 || line[i - 1] != '\\');
    if (dollars == 0 || dollars % 2) return {{replace_all(line, "\\$", "$")}};
    std::vector<Run> out;
    std::string cur;
    bool math = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size() && line[i + 1] == '$') {
            cur += '$';
            ++i;
        } else if (line[i] == '$') {
            if (math) {
                for (Run& r : MathText(cur).parse()) out.push_back(r);
            } else if (!cur.empty()) {
                out.push_back({cur});
            }
            cur.clear();
            math = !math;
        } else {
            cur += line[i];
        }
    }
    if (!cur.empty()) out.push_back({cur});
    return out;
}

double line_width(const std::vector<Run>& runs, double size, bool bold, bool mono) {
    double w = 0;
    for (const Run& r : runs)
        for (const char32_t c : utf8_decode(r.text)) w += char_width(c, bold, mono) * r.scale;
    return w * size;
}

constexpr double kAscent = 0.75, kDescent = 0.21;

std::string num(double v) {
    std::string s = f("{:.2f}", v);
    while (s.back() == '0') s.pop_back();
    if (s.back() == '.') s.pop_back();
    return s == "-0" ? "0" : s;
}
std::string escape(const std::string& s) {
    return replace_all(replace_all(replace_all(replace_all(s, "&", "&amp;"), "<", "&lt;"), ">", "&gt;"), "\"", "&quot;");
}

struct TextLook {
    double size = 11;
    std::string color = "#1a1a1a", ha = "left", va = "baseline";
    double rotation = 0, alpha = 1, spacing = 1.2;
    bool bold = false, italic = false, mono = false;
};

struct Extent {
    double x0, y0, x1, y1;
};

}  // namespace

// ---------------------------------------------------------------- canvas: writes SVG, tracks bounds

class Canvas {
  public:
    std::string body, defs;
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    int next_id = 0;

    void see(double x, double y, double r = 0) {
        if (!std::isfinite(x) || !std::isfinite(y) || quiet_) return;
        x0 = std::min(x0, x - r), x1 = std::max(x1, x + r), y0 = std::min(y0, y - r), y1 = std::max(y1, y + r);
    }
    /// Drawing inside a clipped group does not extend the picture.
    void begin_clip(const std::string& id) {
        body += "<g clip-path=\"url(#" + id + ")\">\n";
        quiet_ = true;
    }
    void end_clip() {
        body += "</g>\n";
        quiet_ = false;
    }
    std::string clip_rect(double x, double y, double w, double h) {
        const std::string id = "c" + std::to_string(next_id++);
        defs += f("<clipPath id=\"{}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath>\n", id, num(x), num(y), num(w), num(h));
        return id;
    }

    static std::string dash(const std::string& ls, double lw) {
        const double w = std::max(lw, 0.8);
        if (ls == "--" || ls == "dashed") return " stroke-dasharray=\"" + num(3.7 * w) + " " + num(1.6 * w) + "\"";
        if (ls == ":" || ls == "dotted") return " stroke-dasharray=\"" + num(1.0 * w) + " " + num(1.65 * w) + "\"";
        if (ls == "-." || ls == "dashdot") return " stroke-dasharray=\"" + num(6.4 * w) + " " + num(1.6 * w) + " " + num(w) + " " + num(1.6 * w) + "\"";
        return "";
    }
    static std::string opacity(double a, const char* what = "opacity") { return a >= 0.999 ? "" : std::string(" ") + what + "=\"" + num(a) + "\""; }

    void polyline(const std::vector<Point>& p, const std::string& color, double lw, const std::string& ls = "-", double a = 1, bool closed = false,
                  const std::string& fill = "none", double fill_alpha = 1) {
        if (p.empty()) return;
        std::string d;
        bool pen = false;
        char last = 0;
        for (const auto& [x, y] : p) {
            if (!std::isfinite(x) || !std::isfinite(y)) {
                pen = false;
                continue;
            }
            const char cmd = pen ? 'L' : 'M';
            if (cmd != last || cmd == 'M') d += cmd;
            else d += ' ';
            last = cmd;
            d += num(x) + " " + num(y);
            pen = true;
            see(x, y, lw / 2);
        }
        if (d.empty()) return;
        if (closed) d += "Z";
        body += "<path d=\"" + d + "\" fill=\"" + fill + "\"" + (fill != "none" ? opacity(fill_alpha, "fill-opacity") : "");
        if (color != "none" && lw > 0)
            body += " stroke=\"" + color + "\" stroke-width=\"" + num(lw) + "\" stroke-linejoin=\"round\"" + dash(ls, lw) + opacity(a, "stroke-opacity");
        body += "/>\n";
    }
    /// A filled rectangle given by its two corners. Neighbours that share an edge write the same number for it,
    /// so no renderer can leave a white line between them (a rounded width could).
    void block(double x0, double y0, double x1, double y1, const std::string& fill, double a = 1) {
        see(x0, y0), see(x1, y1);
        body += f("<path d=\"M{} {}H{}V{}H{}Z\" fill=\"{}\"{}/>\n", num(x0), num(y0), num(x1), num(y1), num(x0), fill, opacity(a));
    }
    void rect(double x, double y, double w, double h, const std::string& fill, const std::string& stroke = "none", double lw = 0, double a = 1,
              double rx = 0, double ry = 0, const std::string& ls = "-") {
        if (w < 0) x += w, w = -w;
        if (h < 0) y += h, h = -h;
        see(x, y, lw / 2), see(x + w, y + h, lw / 2);
        body += f("<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\"", num(x), num(y), num(w), num(h), fill);
        if (rx > 0) body += " rx=\"" + num(rx) + "\" ry=\"" + num(ry) + "\"";
        if (stroke != "none" && lw > 0) body += " stroke=\"" + stroke + "\" stroke-width=\"" + num(lw) + "\"" + dash(ls, lw);
        body += opacity(a) + "/>\n";
    }
    void ellipse(double cx, double cy, double rx, double ry, const std::string& fill, const std::string& stroke, double lw, double a, const std::string& ls = "-") {
        see(cx - rx, cy - ry, lw / 2), see(cx + rx, cy + ry, lw / 2);
        if (rx == ry) body += f("<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{}\"", num(cx), num(cy), num(rx), fill);
        else body += f("<ellipse cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\" fill=\"{}\"", num(cx), num(cy), num(rx), num(ry), fill);
        if (stroke != "none" && lw > 0) body += " stroke=\"" + stroke + "\" stroke-width=\"" + num(lw) + "\"" + dash(ls, lw);
        body += opacity(a) + "/>\n";
    }

    /// A hatch pattern as a fill.
    std::string hatch(const std::string& kind, const std::string& color) {
        const std::string id = "h" + std::to_string(next_id++);
        const double step = kind.size() >= 3 ? 5 : 7;
        std::string p;
        const auto line = [&](double a, double b, double c, double d) {
            p += f("<path d=\"M{} {}L{} {}\" stroke=\"{}\" stroke-width=\"0.8\"/>", num(a), num(b), num(c), num(d), color);
        };
        if (kind.find('/') != std::string::npos || kind.find('x') != std::string::npos) line(0, step, step, 0);
        if (kind.find('\\') != std::string::npos || kind.find('x') != std::string::npos) line(0, 0, step, step);
        if (kind.find('-') != std::string::npos || kind.find('+') != std::string::npos) line(0, step / 2, step, step / 2);
        if (kind.find('|') != std::string::npos || kind.find('+') != std::string::npos) line(step / 2, 0, step / 2, step);
        if (kind.find('.') != std::string::npos) p += f("<circle cx=\"{}\" cy=\"{}\" r=\"0.9\" fill=\"{}\"/>", num(step / 2), num(step / 2), color);
        defs += f("<pattern id=\"{}\" width=\"{}\" height=\"{}\" patternUnits=\"userSpaceOnUse\">{}</pattern>\n", id, num(step), num(step), p);
        return "url(#" + id + ")";
    }

    /// Size of a (possibly multi-line) text before rotation.
    static Point text_size(const std::string& s, const TextLook& t) {
        double w = 0;
        const auto lines = split(s, "\n");
        for (const std::string& l : lines) w = std::max(w, line_width(runs_of(l), t.size, t.bold, t.mono));
        return {w, t.size * (kAscent + kDescent + t.spacing * static_cast<double>(lines.size() - 1))};
    }
    /// Size of its bounding box after rotation.
    static Point rotated_size(const std::string& s, const TextLook& t) {
        const auto [w, h] = text_size(s, t);
        const double r = t.rotation * std::numbers::pi / 180, c = std::fabs(std::cos(r)), n = std::fabs(std::sin(r));
        return {w * c + h * n, w * n + h * c};
    }

    /// Draw text so that its rotated bounding box is aligned at (x, y); returns that box.
    Extent text(double x, double y, const std::string& s, const TextLook& t, const Style* boxed = nullptr) {
        const auto lines = split(s, "\n");
        const auto [w, h] = text_size(s, t);
        const double r = t.rotation * std::numbers::pi / 180, co = std::cos(r), si = std::sin(r);
        // Corners relative to the centre of the block, rotated (screen y points down).
        const double bw = std::fabs(w * co) + std::fabs(h * si), bh = std::fabs(w * si) + std::fabs(h * co);
        double cx = x, cy = y;  // centre of the block
        if (t.ha == "left") cx += bw / 2;
        else if (t.ha == "right") cx -= bw / 2;
        if (t.va == "top") cy += bh / 2;
        else if (t.va == "bottom") cy -= bh / 2;
        else if (t.va == "baseline") {
            if (t.rotation == 0) cy += h / 2 - t.size * (kAscent + t.spacing * static_cast<double>(lines.size() - 1));
            else cy -= bh / 2;
        }
        const Extent e{cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2};
        if (boxed && boxed->boxed) {
            const double p = boxed->box_pad * t.size, lw = boxed->lw.value_or(0.8);
            std::string turn;
            if (t.rotation != 0) turn = f("<g transform=\"rotate({} {} {})\">", num(-t.rotation), num(cx), num(cy)), body += turn;
            rect(cx - w / 2 - p, cy - h / 2 - p, w + 2 * p, h + 2 * p, css(boxed->box_fc.value_or("white")), css(boxed->box_ec.value_or("none")), lw,
                 boxed->box_alpha, p, p);
            if (!turn.empty()) body += "</g>\n";
        }
        see(e.x0, e.y0), see(e.x1, e.y1);
        const char* anchor = t.ha == "left" ? "start" : t.ha == "right" ? "end" : "middle";
        const double ax = t.ha == "left" ? cx - w / 2 : t.ha == "right" ? cx + w / 2 : cx;
        for (std::size_t k = 0; k < lines.size(); ++k) {
            if (lines[k].empty()) continue;
            const double by = cy - h / 2 + t.size * (kAscent + t.spacing * static_cast<double>(k));
            body += f("<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"{}\"", num(ax), num(by), num(t.size), t.color);
            if (t.ha != "left") body += std::string(" text-anchor=\"") + anchor + "\"";
            if (t.bold) body += " font-weight=\"bold\"";
            if (t.italic) body += " font-style=\"italic\"";
            if (t.mono) body += " class=\"m\"";
            if (t.rotation != 0) body += f(" transform=\"rotate({} {} {})\"", num(-t.rotation), num(cx), num(cy));
            body += opacity(t.alpha);
            if (lines[k].find("  ") != std::string::npos || lines[k][0] == ' ') body += " xml:space=\"preserve\"";
            body += ">";
            const auto runs = runs_of(lines[k]);
            double dy = 0;
            for (const Run& u : runs) {
                if (u.scale == 1 && u.dy == 0 && dy == 0 && !u.italic) {
                    body += escape(u.text);
                    continue;
                }
                body += "<tspan";
                if (u.dy != dy) body += " dy=\"" + num((dy - u.dy) * t.size) + "\"";
                if (u.scale != 1) body += " font-size=\"" + num(u.scale * t.size) + "\"";
                if (u.italic) body += " font-style=\"italic\"";
                body += ">" + escape(u.text) + "</tspan>";
                dy = u.dy;
            }
            body += "</text>\n";
        }
        return e;
    }

    /// Marker of the given size (diameter in points) at (x, y).
    void mark(const std::string& m, double x, double y, double size, const std::string& face, const std::string& edge, double lw, double a) {
        const double r = size / 2;
        const auto poly = [&](std::vector<Point> p) {
            for (auto& [px, py] : p) px = x + px * r, py = y + py * r;
            polyline(p, edge, lw, "-", a, true, face, a);
        };
        const auto cross = [&](double k, bool diagonal) {
            const double w = std::max(lw, 1.0) * k;
            if (diagonal) polyline({{x - r, y - r}, {x + r, y + r}}, edge == "none" ? face : edge, w, "-", a), polyline({{x - r, y + r}, {x + r, y - r}}, edge == "none" ? face : edge, w, "-", a);
            else polyline({{x - r, y}, {x + r, y}}, edge == "none" ? face : edge, w, "-", a), polyline({{x, y - r}, {x, y + r}}, edge == "none" ? face : edge, w, "-", a);
        };
        if (m == "o") ellipse(x, y, r, r, face, edge, lw, a);
        else if (m == ".") ellipse(x, y, r / 2, r / 2, face, "none", 0, a);
        else if (m == ",") ellipse(x, y, 0.4, 0.4, face, "none", 0, a);
        else if (m == "s") rect(x - r, y - r, size, size, face, edge, lw, a);
        else if (m == "^") poly({{0, -1}, {1, 1}, {-1, 1}});
        else if (m == "v") poly({{0, 1}, {1, -1}, {-1, -1}});
        else if (m == "<") poly({{-1, 0}, {1, -1}, {1, 1}});
        else if (m == ">") poly({{1, 0}, {-1, -1}, {-1, 1}});
        else if (m == "D") poly({{0, -1.2}, {1.2, 0}, {0, 1.2}, {-1.2, 0}});
        else if (m == "d") poly({{0, -1.3}, {0.8, 0}, {0, 1.3}, {-0.8, 0}});
        else if (m == "*") {
            std::vector<Point> p;
            for (int k = 0; k < 10; ++k) {
                const double t = -std::numbers::pi / 2 + k * std::numbers::pi / 5, q = k % 2 ? 0.45 : 1.15;
                p.push_back({q * std::cos(t), q * std::sin(t)});
            }
            poly(p);
        } else if (m == "x") cross(1.3, true);
        else if (m == "X") cross(2.6, true);
        else if (m == "+") cross(1.3, false);
        else if (m == "P") cross(2.6, false);
        else if (m == "|") polyline({{x, y - r}, {x, y + r}}, edge == "none" ? face : edge, std::max(1.0, lw), "-", a);
        else if (m == "_") polyline({{x - r, y}, {x + r, y}}, edge == "none" ? face : edge, std::max(1.0, lw), "-", a);
    }

    /// An arrow from a to b in screen coordinates, with a straight or bent shaft.
    void arrow(Point a, Point b, const std::string& kind, const std::string& color, double lw, double head, double rad, double gap, const std::string& ls, double al) {
        const double dx = b.first - a.first, dy = b.second - a.second, len = std::hypot(dx, dy);
        if (len < 1e-9) return;
        const Point mid{(a.first + b.first) / 2 - rad * dy, (a.second + b.second) / 2 + rad * dx};  // control point of the bend
        const auto toward = [](Point p, Point q, double d) {
            const double l = std::hypot(q.first - p.first, q.second - p.second);
            return l < 1e-9 ? p : Point{p.first + (q.first - p.first) * d / l, p.second + (q.second - p.second) * d / l};
        };
        const double g = std::min(gap, len * 0.3);
        a = toward(a, rad == 0 ? b : mid, g), b = toward(b, rad == 0 ? a : mid, g);
        if (kind == "simple" || kind == "fancy") {  // one thick polygon
            const double hw = head * 0.8, w = head * 0.35, hl = std::min(head, std::hypot(b.first - a.first, b.second - a.second) * 0.6);
            const Point n = toward({0, 0}, {-dy, dx}, 1), s = toward(b, a, hl);
            const auto at = [&](Point p, double k) { return Point{p.first + n.first * k, p.second + n.second * k}; };
            polyline({at(a, w / 2), at(s, w / 2), at(s, hw / 2), b, at(s, -hw / 2), at(s, -w / 2), at(a, -w / 2)}, color, 0.5, "-", al, true, color, al);
            return;
        }
        const double hl = head * 0.4, hw = head * 0.2;
        const auto tip = [&](Point p, Point from, bool filled) {
            const Point u = toward({0, 0}, {p.first - from.first, p.second - from.second}, 1);
            const Point s{p.first - u.first * hl, p.second - u.second * hl};
            const Point l{s.first - u.second * hw, s.second + u.first * hw}, r{s.first + u.second * hw, s.second - u.first * hw};
            if (filled) polyline({p, l, r}, color, 0.6, "-", al, true, color, al);
            else polyline({l, p, r}, color, lw, "-", al);
        };
        const bool filled = kind.find("|>") != std::string::npos || kind.find("<|") != std::string::npos;
        const Point from = rad == 0 ? a : mid, back = rad == 0 ? b : mid;
        const bool end = kind.find('>') != std::string::npos, start = kind.find('<') != std::string::npos;
        Point e = b, s = a;
        if (filled && end) e = toward(b, from, hl * 0.8);
        if (filled && start) s = toward(a, back, hl * 0.8);
        std::string d = "M" + num(s.first) + " " + num(s.second);
        if (rad == 0) d += "L" + num(e.first) + " " + num(e.second);
        else d += "Q" + num(mid.first) + " " + num(mid.second) + " " + num(e.first) + " " + num(e.second);
        see(s.first, s.second, lw), see(e.first, e.second, lw), see((mid.first + (s.first + e.first) / 2) / 2, (mid.second + (s.second + e.second) / 2) / 2, lw);
        body += "<path d=\"" + d + "\" fill=\"none\" stroke=\"" + color + "\" stroke-width=\"" + num(lw) + "\"" + dash(ls, lw) + opacity(al) + "/>\n";
        if (end) tip(b, from, filled);
        if (start) tip(a, back, filled);
        if (kind == "|-|") {
            const Point n = toward({0, 0}, {-dy, dx}, hw * 1.5);
            for (const Point& p : {a, b}) polyline({{p.first - n.first, p.second - n.second}, {p.first + n.first, p.second + n.second}}, color, lw, "-", al);
        }
    }

  private:
    bool quiet_ = false;
};

// ---------------------------------------------------------------- options

void detail::parse_fmt(Style& s, const std::string& fmt) {
    std::size_t i = 0;
    std::string ls;
    while (i < fmt.size()) {
        const char c = fmt[i];
        if (fmt.compare(i, 2, "--") == 0) ls = "--", i += 2;
        else if (fmt.compare(i, 2, "-.") == 0) ls = "-.", i += 2;
        else if (c == '-') ls = "-", ++i;
        else if (c == ':') ls = ":", ++i;
        else if (c == 'C' && i + 1 < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[i + 1]))) s.color = fmt.substr(i, 2), i += 2;
        else if (std::string("rgbcmykw").find(c) != std::string::npos) s.color = std::string(1, c), ++i;
        else if (std::string("os^v<>D*xX+P.,|_d").find(c) != std::string::npos) s.marker = std::string(1, c), ++i;
        else throw std::invalid_argument("bad line format '" + fmt + "'");
    }
    if (!ls.empty()) s.ls = ls;
    else if (s.marker) s.ls = "none";
}

// ---------------------------------------------------------------- scales and ticks

double Scale::forward(double v) const {
    switch (kind) {
        case Log: return v > 0 ? std::log(v) / std::log(base) : -400;
        case Symlog: {
            const double adj = 1 / (1 - 1 / base), a = std::fabs(v);
            if (a <= linthresh) return v / linthresh * adj;
            return (v < 0 ? -1 : 1) * (adj + std::log(a / linthresh) / std::log(base));
        }
        default: return v;
    }
}
double Scale::inverse(double u) const {
    switch (kind) {
        case Log: return std::pow(base, u);
        case Symlog: {
            const double adj = 1 / (1 - 1 / base), a = std::fabs(u);
            if (a <= adj) return u / adj * linthresh;
            return (u < 0 ? -1 : 1) * linthresh * std::pow(base, a - adj);
        }
        default: return u;
    }
}

void Axes::Axis::see(double v) {
    if (!std::isfinite(v)) return;
    dlo = std::min(dlo, v), dhi = std::max(dhi, v);
    if (v > 0) plo = std::min(plo, v);
}

Point Axes::Axis::limits() const {
    double a = dlo, b = dhi;
    if (a > b) a = 0, b = 1;
    if (scale.kind == Scale::Log) {
        if (plo > 1e299) a = 0.1, b = 1;
        else a = std::max(a, plo), b = std::max(b, a);
    }
    double u = scale.forward(a), v = scale.forward(b);
    if (u == v) {
        const double d = scale.kind == Scale::Linear ? (u == 0 ? 0.05 : std::fabs(u) * 0.05) : 0.5;
        u -= d, v += d;
    } else {
        const double m = 0.05 * (v - u);
        if (!sticky_lo) u -= m;
        if (!sticky_hi) v += m;
    }
    return {lo.value_or(scale.inverse(u)), hi.value_or(scale.inverse(v))};
}

Point Axes::xlim() const { return (twin_of_ ? twin_of_->x_ : x_).limits(); }
Point Axes::ylim() const { return y_.limits(); }

namespace {
std::string plain_number(double v, int decimals, bool commas) {
    if (std::fabs(v) < 1e-12) return "0";
    return replace_all(commas ? f("{:,.{}f}", v, decimals) : f("{:.{}f}", v, decimals), "-", "−");
}
/// Fixed decimals with a real minus sign, and never "−0.0".
std::string cell_number(double v, int decimals) {
    const std::string s = f("{:.{}f}", v, decimals);
    return s.find_first_not_of("-0.") == std::string::npos ? lstrip(s, "-") : replace_all(s, "-", "−");
}
}  // namespace

std::vector<Axes::Tick> Axes::ticks(const Axis& a, double length, bool horizontal) const {
    std::vector<Tick> out;
    auto [lo, hi] = a.limits();
    if (lo > hi) std::swap(lo, hi);
    const double eps = 1e-9 * std::max(std::fabs(a.scale.forward(hi) - a.scale.forward(lo)), 1e-300);
    const auto inside = [&](double v) {
        const double u = a.scale.forward(v);
        return u >= a.scale.forward(lo) - eps && u <= a.scale.forward(hi) + eps;
    };
    if (a.ticks) {
        for (std::size_t i = 0; i < a.ticks->size(); ++i) {
            const double v = (*a.ticks)[i];
            if (!inside(v)) continue;
            std::string t;
            if (a.names) t = i < a.names->size() ? (*a.names)[i] : "";
            else if (a.format) t = a.format(v + 0.0);  // + 0.0 turns -0 into 0
            else t = replace_all(std::fabs(v) >= 10000 && v == std::floor(v) ? f("{:,.0f}", v) : f("{:g}", v), "-", "−");
            out.push_back({v, t});
        }
        return out;
    }
    const double size = a.size.value_or(theme().tick);
    if (a.scale.kind == Scale::Linear) {
        double step = 1;
        for (int n = std::clamp(static_cast<int>(length / (horizontal ? size * 4.6 : size * 2.4)), 2, 9);; ++n) {
            const double raw = (hi - lo) / n, mag = std::pow(10, std::floor(std::log10(raw)));
            step = 10 * mag;
            for (const double k : {1.0, 2.0, 2.5, 5.0})
                if (k * mag >= raw * (1 - 1e-9)) {
                    step = k * mag;
                    break;
                }
            // A short axis still needs three numbers to be readable.
            if (n >= 9 || std::floor(hi / step + 1e-9) - std::ceil(lo / step - 1e-9) >= 2) break;
        }
        int dec = std::max(0, static_cast<int>(-std::floor(std::log10(step) + 1e-9)));
        if (std::fabs(step / std::pow(10, -dec) - std::round(step / std::pow(10, -dec))) > 1e-6) ++dec;
        const double big = std::max(std::fabs(lo), std::fabs(hi));
        for (double k = std::ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; ++k) {
            const double v = k * step;
            std::string t;
            if (a.format) t = a.format(v + 0.0);
            else if (big >= 1e6) {
                const double unit = big >= 1e9 ? 1e9 : 1e6;
                t = std::fabs(v) < step / 2 ? "0" : replace_all(f("{:g}", round_to(v / unit, 6)), "-", "−") + (unit == 1e9 ? "B" : "M");
            } else if (dec > 4) {
                const int e = static_cast<int>(std::floor(std::log10(big)));
                t = std::fabs(v) < step / 2 ? "0" : replace_all(f("{:g}", round_to(v / std::pow(10, e), 4)), "-", "−") + f("$×10^{{{}}}$", e);
            } else {
                t = plain_number(v, dec, big >= 10000);
            }
            out.push_back({v, t});
        }
        return out;
    }
    const double base = a.scale.base;
    if (a.scale.kind == Scale::Symlog) {
        std::vector<double> at;
        for (int k = 40; k >= 0; --k) at.push_back(-a.scale.linthresh * std::pow(base, k));
        at.push_back(0);
        for (int k = 0; k <= 40; ++k) at.push_back(a.scale.linthresh * std::pow(base, k));
        for (const double v : at)
            if (inside(v)) out.push_back({v, a.format ? a.format(v + 0.0) : v == 0 ? "0" : plain_number(v, std::fabs(v) < 1 ? 2 : 0, true)});
        return out;
    }
    const int e0 = static_cast<int>(std::ceil(a.scale.forward(lo) - 1e-9)), e1 = static_cast<int>(std::floor(a.scale.forward(hi) + 1e-9));
    const int max_n = std::max(2, static_cast<int>(length / (horizontal ? size * 3.6 : size * 2.0)));
    const int stride = std::max(1, (e1 - e0) / max_n + ((e1 - e0) % max_n ? 1 : 0));
    const bool plain = base == 10 ? e0 >= -3 && e1 <= 5 : e0 >= -4 && e1 <= 13;
    const auto name = [&](double v, int e) {
        if (a.format) return a.format(v + 0.0);
        if (plain) return v >= 1 ? f("{:,.0f}", v) : f("{:g}", v);
        return f("${:g}^{{{}}}$", base, e);
    };
    for (int e = e0; e <= e1; ++e) {
        const double v = std::pow(base, e);
        out.push_back({v, (e - e0) % stride == 0 ? name(v, e) : "", true});
    }
    if (base == 10 && e1 - e0 <= 7) {
        const bool few = e1 - e0 < 1;  // less than two decades on the axis: also name 2 and 5
        for (int e = e0 - 1; e <= e1; ++e)
            for (int k = 2; k <= 9; ++k) {
                const double v = k * std::pow(10, e);
                if (!inside(v)) continue;
                std::string t;
                if (few && (k == 2 || k == 5 || (e1 < e0 && k % 2 == 0))) t = a.format ? a.format(v + 0.0) : v >= 1 ? f("{:,.0f}", v) : f("{:g}", v);
                out.push_back({v, t, !t.empty()});
            }
    }
    return out;
}

// ---------------------------------------------------------------- axes: recording what to draw

Axes& Axes::add(double z, bool clip, std::function<void(Canvas&)> draw) {
    artists_.push_back({z, clip, std::move(draw)});
    return *this;
}
std::string Axes::next_color() {
    Axes* a = twin_of_ ? twin_of_ : this;
    return kCycle[static_cast<std::size_t>(a->color_index_++) % kCycle.size()];
}

double Axes::X(double v) const {
    const Axis& a = twin_of_ ? twin_of_->x_ : x_;
    const auto [lo, hi] = a.limits();
    double t = (a.scale.forward(v) - a.scale.forward(lo)) / (a.scale.forward(hi) - a.scale.forward(lo));
    if (a.invert) t = 1 - t;
    return box_.x + std::clamp(t, -50.0, 50.0) * box_.w;
}
double Axes::Y(double v) const {
    const auto [lo, hi] = y_.limits();
    double t = (y_.scale.forward(v) - y_.scale.forward(lo)) / (y_.scale.forward(hi) - y_.scale.forward(lo));
    if (y_.invert) t = 1 - t;
    return box_.y + box_.h - std::clamp(t, -50.0, 50.0) * box_.h;
}
Point Axes::place(double x, double y, int coords) const {
    const double fx = box_.x + x * box_.w, fy = box_.y + box_.h - y * box_.h;
    return {coords == 1 || coords == 3 ? fx : X(x), coords == 1 || coords == 2 ? fy : Y(y)};
}

namespace {

/// Drop points that do not change a drawn curve by more than 0.12 points (Douglas-Peucker).
std::vector<Point> simplify(const std::vector<Point>& p) {
    if (p.size() < 200) return p;
    std::vector<char> keep(p.size(), 0);
    std::vector<std::pair<std::size_t, std::size_t>> todo;
    std::size_t b = 0;
    for (std::size_t i = 0; i <= p.size(); ++i)
        if (i == p.size() || !std::isfinite(p[i].first) || !std::isfinite(p[i].second)) {
            if (i > b) keep[b] = keep[i - 1] = 1, todo.push_back({b, i - 1});
            if (i < p.size()) keep[i] = 1;
            b = i + 1;
        }
    while (!todo.empty()) {
        const auto [s, e] = todo.back();
        todo.pop_back();
        if (e <= s + 1) continue;
        const double dx = p[e].first - p[s].first, dy = p[e].second - p[s].second, len = std::hypot(dx, dy);
        double worst = 0.12;
        std::size_t at = 0;
        for (std::size_t i = s + 1; i < e; ++i) {
            const double d = len < 1e-12 ? std::hypot(p[i].first - p[s].first, p[i].second - p[s].second)
                                         : std::fabs(dy * (p[i].first - p[s].first) - dx * (p[i].second - p[s].second)) / len;
            if (d > worst) worst = d, at = i;
        }
        if (at) keep[at] = 1, todo.push_back({s, at}), todo.push_back({at, e});
    }
    std::vector<Point> out;
    for (std::size_t i = 0; i < p.size(); ++i)
        if (keep[i]) out.push_back(p[i]);
    return out;
}

TextLook look(const Style& s, double size, const std::string& ha, const std::string& va) {
    TextLook t;
    t.size = s.fontsize.value_or(size);
    t.color = css(s.color.value_or(theme().text));
    t.ha = s.ha.value_or(ha), t.va = s.va.value_or(va);
    t.rotation = s.rotation.value_or(0), t.alpha = s.alpha.value_or(1), t.spacing = s.linespacing.value_or(1.2);
    t.bold = s.bold, t.italic = s.italic, t.mono = s.mono;
    return t;
}

void draw_markers(Canvas& c, const std::vector<Point>& p, const Style& s, const std::string& color, double alpha) {
    if (!s.marker || *s.marker == "none" || s.marker->empty()) return;
    const std::string face = css(s.mfc.value_or(color)), edge = css(s.mec.value_or(color));
    for (const auto& [x, y] : p)
        if (std::isfinite(x) && std::isfinite(y)) c.mark(*s.marker, x, y, s.ms.value_or(6), face == "white" || face == "#ffffff" ? "#ffffff" : face, edge, s.mew.value_or(1), alpha);
}

}  // namespace

Axes& Axes::add_line(Vec x, Vec y, Style s) {
    if (x.size() != y.size()) throw std::invalid_argument(f("plot: {} x values but {} y values", x.size(), y.size()));
    const std::string color = css(s.color ? *s.color : next_color());
    s.color = color;
    if (s.where) {
        Vec a, b;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (i > 0) {
                if (*s.where == "post") a.push_back(x[i]), b.push_back(y[i - 1]);
                else if (*s.where == "pre") a.push_back(x[i - 1]), b.push_back(y[i]);
                else {
                    const double m = (x[i - 1] + x[i]) / 2;
                    a.push_back(m), b.push_back(y[i - 1]), a.push_back(m), b.push_back(y[i]);
                }
            }
            a.push_back(x[i]), b.push_back(y[i]);
        }
        x = a, y = b;
    }
    Axis& ax = twin_of_ ? twin_of_->x_ : x_;
    if (s.coords == 0 || s.coords == 2) for (const double v : x) ax.see(v);
    if (s.coords == 0 || s.coords == 3) for (const double v : y) y_.see(v);
    if (s.coords == 0) for (std::size_t i = 0; i < x.size(); ++i) points_.push_back({x[i], y[i]});
    if (s.label && !s.label->empty() && (*s.label)[0] != '_') handles_.push_back({Handle::Line, s, *s.label});
    return add(s.zorder.value_or(2), s.clip, [this, x, y, s, color](Canvas& c) {
        std::vector<Point> p(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) p[i] = std::isfinite(x[i]) && std::isfinite(y[i]) ? place(x[i], y[i], s.coords) : Point{NAN, NAN};
        const std::string style = s.ls.value_or("-");
        if (style != "none" && !style.empty()) c.polyline(simplify(p), color, s.lw.value_or(1.6), style, s.alpha.value_or(1));
        draw_markers(c, p, s, color, s.alpha.value_or(1));
        if (s.yerr || s.xerr) {
            const double cap = s.capsize.value_or(3), w = s.mew.value_or(1.2);
            for (std::size_t i = 0; i < x.size(); ++i) {
                if (s.yerr) {
                    const double e = (*s.yerr)[std::min(i, s.yerr->size() - 1)];
                    const Point a = place(x[i], y[i] - e, s.coords), b = place(x[i], y[i] + e, s.coords);
                    c.polyline({a, b}, color, w);
                    for (const Point& q : {a, b}) c.polyline({{q.first - cap, q.second}, {q.first + cap, q.second}}, color, w);
                }
                if (s.xerr) {
                    const double e = (*s.xerr)[std::min(i, s.xerr->size() - 1)];
                    const Point a = place(x[i] - e, y[i], s.coords), b = place(x[i] + e, y[i], s.coords);
                    c.polyline({a, b}, color, w);
                    for (const Point& q : {a, b}) c.polyline({{q.first, q.second - cap}, {q.first, q.second + cap}}, color, w);
                }
            }
        }
    });
}

Axes& Axes::add_scatter(Vec x, Vec y, Style s) {
    if (x.size() != y.size()) throw std::invalid_argument("scatter: x and y have different lengths");
    if (!s.marker) s.marker = "o";
    const std::string color = css(s.color ? *s.color : s.colors || s.values ? "#1f77b4" : next_color());
    s.color = color;
    Axis& ax = twin_of_ ? twin_of_->x_ : x_;
    for (std::size_t i = 0; i < x.size(); ++i) ax.see(x[i]), y_.see(y[i]), points_.push_back({x[i], y[i]});
    double lo = s.vmin.value_or(0), hi = s.vmax.value_or(1);
    if (s.values) {
        const auto [a, b] = std::minmax_element(s.values->begin(), s.values->end());
        lo = s.vmin.value_or(*a), hi = s.vmax.value_or(*b);
        image_cmap_ = s.cmap.value_or("viridis"), image_lo_ = lo, image_hi_ = hi;
    }
    if (s.label && !s.label->empty() && (*s.label)[0] != '_') handles_.push_back({Handle::Marker, s, *s.label});
    return add(s.zorder.value_or(2), s.clip, [this, x, y, s, color, lo, hi](Canvas& c) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::string col = color;
            if (s.colors) col = css((*s.colors)[i % s.colors->size()]);
            else if (s.values) col = cmap_color(s.cmap.value_or("viridis"), hi > lo ? ((*s.values)[i] - lo) / (hi - lo) : 0.5);
            const Point p = place(x[i], y[i], s.coords);
            const bool stroke = *s.marker == "x" || *s.marker == "+" || *s.marker == "|" || *s.marker == "X";
            c.mark(*s.marker, p.first, p.second, s.ms.value_or(6), s.mfc ? css(*s.mfc) : col, s.mec ? css(*s.mec) : s.ec ? css(*s.ec) : stroke ? col : "none", s.mew.value_or(s.lw.value_or(0.8)), s.alpha.value_or(1));
        }
    });
}

Axes& Axes::named_bars(const std::vector<std::string>& names, Vec len, double width, bool horizontal, Style s) {
    Vec at(names.size());
    std::iota(at.begin(), at.end(), 0.0);
    Axis& a = horizontal ? y_ : x_;
    a.ticks = at, a.names = names;
    return add_bars(at, std::move(len), width, horizontal, s);
}

Axes& Axes::add_bars(Vec at, Vec len, double width, bool horizontal, Style s) {
    if (len.size() == 1 && at.size() > 1) len.resize(at.size(), len[0]);
    if (at.size() != len.size()) throw std::invalid_argument("bar: positions and lengths differ in number");
    const std::string color = css(s.color ? *s.color : s.fc ? *s.fc : s.colors ? "#1f77b4" : next_color());
    s.color = color;
    Vec start(at.size(), 0.0);
    if (s.base) for (std::size_t i = 0; i < at.size(); ++i) start[i] = (*s.base)[std::min(i, s.base->size() - 1)];
    Axis &along = horizontal ? y_ : (twin_of_ ? twin_of_->x_ : x_), &value = horizontal ? (twin_of_ ? twin_of_->x_ : x_) : y_;
    bool nonneg = true, nonpos = true;
    for (std::size_t i = 0; i < at.size(); ++i) {
        along.see(at[i] - width / 2), along.see(at[i] + width / 2);
        const double end = start[i] + len[i], err = s.yerr ? (*s.yerr)[std::min(i, s.yerr->size() - 1)] : s.xerr ? (*s.xerr)[std::min(i, s.xerr->size() - 1)] : 0;
        value.see(end + err), value.see(end - err);
        if (value.scale.kind != Scale::Log || start[i] > 0) value.see(start[i]);
        nonneg &= std::min(start[i], end) >= 0, nonpos &= std::max(start[i], end) <= 0;
        points_.push_back(horizontal ? Point{end, at[i]} : Point{at[i], end});
        points_.push_back(horizontal ? Point{(start[i] + end) / 2, at[i]} : Point{at[i], (start[i] + end) / 2});
    }
    if (nonneg && value.dlo == 0) value.sticky_lo = true;
    if (nonpos && value.dhi == 0) value.sticky_hi = true;
    if (s.label && !s.label->empty() && (*s.label)[0] != '_') handles_.push_back({Handle::Patch, s, *s.label});
    return add(s.zorder.value_or(1), s.clip, [this, at, len, start, width, horizontal, s, color](Canvas& c) {
        for (std::size_t i = 0; i < at.size(); ++i) {
            if (!std::isfinite(len[i])) continue;
            const std::string col = s.colors ? css((*s.colors)[i % s.colors->size()]) : color;
            const std::string edge = s.ec ? css(*s.ec) : s.hatch ? "#444444" : "none";
            const double a0 = at[i] - width / 2, a1 = at[i] + width / 2, v0 = start[i], v1 = start[i] + len[i];
            const double px = horizontal ? X(v0) : X(a0), py = horizontal ? Y(a1) : Y(v1);
            const double pw = horizontal ? X(v1) - X(v0) : X(a1) - X(a0), ph = horizontal ? Y(a0) - Y(a1) : Y(v0) - Y(v1);
            const double lw = s.lw.value_or(edge == "none" ? 0 : 0.8);
            c.rect(px, py, pw, ph, col, edge, lw, s.alpha.value_or(1), 0, 0, s.ls.value_or("-"));
            if (s.hatch) c.rect(px, py, pw, ph, c.hatch(*s.hatch, edge), "none", 0, 1);
            const auto& err = horizontal ? s.xerr : s.yerr;
            if (err) {
                const double e = (*err)[std::min(i, err->size() - 1)], cap = s.capsize.value_or(3);
                const Point p = horizontal ? Point{X(v1 - e), Y(at[i])} : Point{X(at[i]), Y(v1 - e)};
                const Point q = horizontal ? Point{X(v1 + e), Y(at[i])} : Point{X(at[i]), Y(v1 + e)};
                c.polyline({p, q}, "#222222", 1.2);
                for (const Point& t : {p, q})
                    c.polyline(horizontal ? std::vector<Point>{{t.first, t.second - cap}, {t.first, t.second + cap}} : std::vector<Point>{{t.first - cap, t.second}, {t.first + cap, t.second}}, "#222222", 1.2);
            }
        }
    });
}

Axes& Axes::add_band(Vec x, Vec lo, Vec hi, Style s) {
    const std::string color = css(s.color ? *s.color : s.fc ? *s.fc : next_color());
    s.color = color;
    Axis& ax = twin_of_ ? twin_of_->x_ : x_;
    for (std::size_t i = 0; i < x.size(); ++i) ax.see(x[i]), y_.see(lo[i]), y_.see(hi[i]);
    if (s.label && !s.label->empty()) handles_.push_back({Handle::Patch, s, *s.label});
    return add(s.zorder.value_or(1), s.clip, [this, x, lo, hi, s, color](Canvas& c) {
        std::vector<Point> p;
        for (std::size_t i = 0; i < x.size(); ++i) p.push_back({X(x[i]), Y(hi[i])});
        for (std::size_t i = x.size(); i-- > 0;) p.push_back({X(x[i]), Y(lo[i])});
        const std::string edge = s.ec ? css(*s.ec) : "none";
        c.polyline(simplify(p), edge, s.lw.value_or(0.8), "-", 1, true, color, s.alpha.value_or(1));
        if (s.hatch) c.polyline(p, "none", 0, "-", 1, true, c.hatch(*s.hatch, edge == "none" ? "#444444" : edge));
    });
}

Axes& Axes::add_hist(const Vec& data, const Vec& edges, Style s) {
    Vec h(edges.size() - 1, 0.0);
    for (const double v : data) {
        if (!(v >= edges.front() && v <= edges.back())) continue;
        const auto it = std::upper_bound(edges.begin(), edges.end(), v);
        h[std::min<std::size_t>(h.size() - 1, static_cast<std::size_t>(it - edges.begin()) - 1)] += 1;
    }
    if (s.density) for (std::size_t i = 0; i < h.size(); ++i) h[i] /= static_cast<double>(data.size()) * (edges[i + 1] - edges[i]);
    if (s.cumulative) std::partial_sum(h.begin(), h.end(), h.begin());
    if (s.step_hist) {
        Vec x, y;
        for (std::size_t i = 0; i < h.size(); ++i) x.push_back(edges[i]), y.push_back(h[i]), x.push_back(edges[i + 1]), y.push_back(h[i]);
        x.insert(x.begin(), edges.front()), y.insert(y.begin(), 0), x.push_back(edges.back()), y.push_back(0);
        y_.sticky_lo = true;
        return add_line(x, y, s);
    }
    const std::string color = css(s.color ? *s.color : s.fc ? *s.fc : next_color());
    s.color = color;
    Axis& ax = twin_of_ ? twin_of_->x_ : x_;
    for (const double e : edges) ax.see(e);
    y_.see(0);
    for (std::size_t i = 0; i < h.size(); ++i) y_.see(h[i]), points_.push_back({(edges[i] + edges[i + 1]) / 2, h[i]});
    if (y_.dlo == 0) y_.sticky_lo = true;
    if (s.label) handles_.push_back({Handle::Patch, s, *s.label});
    return add(s.zorder.value_or(1), s.clip, [this, h, edges, s, color](Canvas& c) {
        const std::string edge = s.ec ? css(*s.ec) : "none";
        for (std::size_t i = 0; i < h.size(); ++i)
            if (h[i] > 0) c.rect(X(edges[i]), Y(h[i]), X(edges[i + 1]) - X(edges[i]), Y(0) - Y(h[i]), color, edge, s.lw.value_or(0.6), s.alpha.value_or(1));
    });
}

Axes& Axes::add_boxes(const std::vector<Vec>& groups, Style s) {
    for (std::size_t g = 0; g < groups.size(); ++g) {
        x_.see(static_cast<double>(g) + 0.5), x_.see(static_cast<double>(g) + 1.5);
        for (const double v : groups[g]) y_.see(v);
    }
    x_.sticky_lo = x_.sticky_hi = true;
    return add(s.zorder.value_or(2), s.clip, [this, groups, s](Canvas& c) {
        for (std::size_t g = 0; g < groups.size(); ++g) {
            Vec v = groups[g];
            std::sort(v.begin(), v.end());
            const double q1 = percentile_sorted(v, 25), q2 = percentile_sorted(v, 50), q3 = percentile_sorted(v, 75), r = 1.5 * (q3 - q1);
            double lo = q1, hi = q3;
            for (const double x : v) if (x >= q1 - r) { lo = x; break; }
            for (auto it = v.rbegin(); it != v.rend(); ++it) if (*it <= q3 + r) { hi = *it; break; }
            const double m = static_cast<double>(g) + 1, w = 0.25;
            const std::string face = s.colors ? css((*s.colors)[g % s.colors->size()]) : css(s.color.value_or("#dbe9f6"));
            c.polyline({{X(m), Y(lo)}, {X(m), Y(q1)}}, "#444444", 1), c.polyline({{X(m), Y(q3)}, {X(m), Y(hi)}}, "#444444", 1);
            for (const double e : {lo, hi}) c.polyline({{X(m - w / 2), Y(e)}, {X(m + w / 2), Y(e)}}, "#444444", 1);
            c.rect(X(m - w), Y(q3), X(m + w) - X(m - w), Y(q1) - Y(q3), face, "#444444", 1, s.alpha.value_or(1));
            c.polyline({{X(m - w), Y(q2)}, {X(m + w), Y(q2)}}, "#d62728", 1.8);
            for (const double x : v) if (x < lo || x > hi) c.ellipse(X(m), Y(x), 1.8, 1.8, "none", "#777777", 0.7, 1);
        }
    });
}

Axes& Axes::add_image(ArrD m, Style s) {
    if (m.ndim() != 2) throw std::invalid_argument("imshow needs a 2-D array");
    const i64 rows = m.dim(0), cols = m.dim(1);
    double lo = 1e300, hi = -1e300;
    for (const double v : m) if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    if (lo > hi) lo = 0, hi = 1;
    lo = s.vmin.value_or(lo), hi = s.vmax.value_or(hi);
    image_cmap_ = s.cmap.value_or("viridis"), image_lo_ = lo, image_hi_ = hi;
    const auto e = s.extent.value_or(std::array<double, 4>{-0.5, static_cast<double>(cols) - 0.5, -0.5, static_cast<double>(rows) - 0.5});
    x_.see(e[0]), x_.see(e[1]), y_.see(e[2]), y_.see(e[3]);
    x_.sticky_lo = x_.sticky_hi = y_.sticky_lo = y_.sticky_hi = true;
    if (!s.lower_origin && !s.extent) y_.invert = true;
    if (s.equal_aspect) equal_ = true;
    const std::string map = image_cmap_;
    return add(s.zorder.value_or(0), true, [this, m, s, rows, cols, lo, hi, e, map](Canvas& c) {
        const double x0 = X(e[0]), x1 = X(e[1]);
        double ya = Y(e[2]), yb = Y(e[3]);  // screen y of the first and past-the-last row
        if (s.extent && !s.lower_origin) std::swap(ya, yb);
        c.body += "<g shape-rendering=\"crispEdges\">\n";
        for (i64 r = 0; r < rows; ++r) {
            const double t0 = ya + (yb - ya) * static_cast<double>(r) / static_cast<double>(rows), t1 = ya + (yb - ya) * static_cast<double>(r + 1) / static_cast<double>(rows);
            for (i64 k = 0; k < cols;) {
                const auto shade = [&](i64 j) { return cmap_color(map, std::isfinite(m(r, j)) ? std::round((hi > lo ? (m(r, j) - lo) / (hi - lo) : 0.5) * 255) / 255 : NAN); };
                const std::string col = shade(k);
                i64 j = k + 1;
                while (j < cols && shade(j) == col) ++j;  // one rectangle per run of equal colour
                const double l = x0 + (x1 - x0) * static_cast<double>(k) / static_cast<double>(cols), q = x0 + (x1 - x0) * static_cast<double>(j) / static_cast<double>(cols);
                c.block(l, t0, q, t1, col, s.alpha.value_or(1));
                k = j;
            }
        }
        c.body += "</g>\n";
        if (!s.write_cells) return;
        const double cw = std::fabs(x1 - x0) / static_cast<double>(cols), ch = std::fabs(yb - ya) / static_cast<double>(rows);
        const double size = s.fontsize.value_or(std::min({11.0, ch * 0.55, cw * 0.36}));
        for (i64 r = 0; r < rows; ++r)
            for (i64 k = 0; k < cols; ++k) {
                if (!std::isfinite(m(r, k))) continue;
                const auto [cr, cg, cb] = rgb(cmap_color(map, hi > lo ? (m(r, k) - lo) / (hi - lo) : 0.5));
                TextLook t;
                t.size = size, t.ha = "center", t.va = "center";
                t.color = 0.299 * cr + 0.587 * cg + 0.114 * cb > 140 ? "#111111" : "#ffffff";
                c.text(x0 + (x1 - x0) * (static_cast<double>(k) + 0.5) / static_cast<double>(cols), ya + (yb - ya) * (static_cast<double>(r) + 0.5) / static_cast<double>(rows),
                       cell_number(m(r, k), s.cells), t);
            }
    });
}

Axes& Axes::add_contour(Vec xs, Vec ys, ArrD z, bool filled, Style s) {
    x_.see(xs.front()), x_.see(xs.back()), y_.see(ys.front()), y_.see(ys.back());
    x_.sticky_lo = x_.sticky_hi = y_.sticky_lo = y_.sticky_hi = true;
    Vec lv;
    if (s.levels) lv = *s.levels;
    else {
        const double lo = min(z), hi = max(z);
        for (int i = 0; i <= 10; ++i) lv.push_back(lo + (hi - lo) * i / 10);
    }
    image_cmap_ = s.cmap.value_or("viridis"), image_lo_ = s.vmin.value_or(lv.front()), image_hi_ = s.vmax.value_or(lv.back());
    const std::string map = image_cmap_;
    const double lo = image_lo_, hi = image_hi_;
    return add(s.zorder.value_or(filled ? 0 : 1.5), true, [this, xs, ys, z, filled, s, lv, map, lo, hi](Canvas& c) {
        const i64 rows = static_cast<i64>(ys.size()), cols = static_cast<i64>(xs.size());
        if (filled) {
            // For every band, keep the part of each cell whose (linearly interpolated) value is in it.
            for (std::size_t b = 0; b + 1 < lv.size(); ++b) {
                const double a = b == 0 ? -1e300 : lv[b], d = b + 2 == lv.size() ? 1e300 : lv[b + 1], mid = (lv[b] + lv[b + 1]) / 2;
                const std::string col = s.colors ? css((*s.colors)[b % s.colors->size()]) : cmap_color(map, hi > lo ? (mid - lo) / (hi - lo) : 0.5);
                std::string path;
                struct P { double x, y, v; };
                const auto clip = [](const std::vector<P>& in, double lim, bool above) {
                    std::vector<P> out;
                    for (std::size_t i = 0; i < in.size(); ++i) {
                        const P &p = in[i], &q = in[(i + 1) % in.size()];
                        const bool pi = above ? p.v >= lim : p.v <= lim, qi = above ? q.v >= lim : q.v <= lim;
                        if (pi) out.push_back(p);
                        if (pi != qi) {
                            const double t = (lim - p.v) / (q.v - p.v);
                            out.push_back({p.x + t * (q.x - p.x), p.y + t * (q.y - p.y), lim});
                        }
                    }
                    return out;
                };
                for (i64 r = 0; r + 1 < rows; ++r) {
                    const double y0 = Y(ys[r]), y1 = Y(ys[r + 1]);
                    for (i64 k = 0; k + 1 < cols; ++k) {
                        const auto whole = [&](i64 j) {
                            const double u0 = z(r, j), u1 = z(r, j + 1), u2 = z(r + 1, j), u3 = z(r + 1, j + 1);
                            return std::min({u0, u1, u2, u3}) >= a && std::max({u0, u1, u2, u3}) <= d;
                        };
                        if (whole(k)) {
                            i64 j = k + 1;
                            while (j + 1 < cols && whole(j)) ++j;
                            path += "M" + num(X(xs[k])) + " " + num(y0) + "H" + num(X(xs[j])) + "V" + num(y1) + "H" + num(X(xs[k])) + "Z";
                            k = j - 1;
                            continue;
                        }
                        const double xa = X(xs[k]), xb = X(xs[k + 1]);
                        const auto poly = clip(clip({{xa, y0, z(r, k)}, {xb, y0, z(r, k + 1)}, {xb, y1, z(r + 1, k + 1)}, {xa, y1, z(r + 1, k)}}, a, true), d, false);
                        if (poly.size() < 3) continue;
                        for (std::size_t i = 0; i < poly.size(); ++i) path += (i ? "L" : "M") + num(poly[i].x) + " " + num(poly[i].y);
                        path += "Z";
                    }
                }
                if (!path.empty()) c.body += "<path d=\"" + path + "\" fill=\"" + col + "\" stroke=\"" + col + "\" stroke-width=\"0.3\"" + Canvas::opacity(s.alpha.value_or(1)) + "/>\n";
            }
            return;
        }
        for (std::size_t b = 0; b < lv.size(); ++b) {  // marching squares
            const double level = lv[b];
            const std::string col = s.color ? css(*s.color) : s.colors ? css((*s.colors)[b % s.colors->size()]) : cmap_color(map, hi > lo ? (level - lo) / (hi - lo) : 0.5);
            std::string path;
            for (i64 r = 0; r + 1 < rows; ++r)
                for (i64 k = 0; k + 1 < cols; ++k) {
                    const double v[4] = {z(r, k), z(r, k + 1), z(r + 1, k + 1), z(r + 1, k)};
                    const Point p[4] = {{X(xs[k]), Y(ys[r])}, {X(xs[k + 1]), Y(ys[r])}, {X(xs[k + 1]), Y(ys[r + 1])}, {X(xs[k]), Y(ys[r + 1])}};
                    std::vector<Point> cut;
                    for (int i = 0; i < 4; ++i) {
                        const int j = (i + 1) % 4;
                        if ((v[i] < level) == (v[j] < level)) continue;
                        const double t = (level - v[i]) / (v[j] - v[i]);
                        cut.push_back({p[i].first + t * (p[j].first - p[i].first), p[i].second + t * (p[j].second - p[i].second)});
                    }
                    for (std::size_t i = 0; i + 1 < cut.size(); i += 2)
                        path += "M" + num(cut[i].first) + " " + num(cut[i].second) + "L" + num(cut[i + 1].first) + " " + num(cut[i + 1].second);
                }
            if (!path.empty())
                c.body += "<path d=\"" + path + "\" fill=\"none\" stroke=\"" + col + "\" stroke-width=\"" + num(s.lw.value_or(1)) + "\" stroke-linecap=\"round\"" + Canvas::dash(s.ls.value_or("-"), s.lw.value_or(1)) +
                          Canvas::opacity(s.alpha.value_or(1)) + "/>\n";
        }
    });
}

Axes& Axes::add_ref(double lo, double hi, bool horizontal, Style s) {
    const bool line = lo == hi;
    const std::string color = css(s.color ? *s.color : s.fc ? *s.fc : line ? "#444444" : "#dddddd");
    s.color = color;
    Axis& a = horizontal ? y_ : (twin_of_ ? twin_of_->x_ : x_);
    a.see(lo), a.see(hi);
    if (s.label && !s.label->empty()) handles_.push_back({line ? Handle::Line : Handle::Patch, s, *s.label});
    return add(s.zorder.value_or(line ? 2 : 0.4), true, [this, lo, hi, horizontal, line, s, color](Canvas& c) {
        if (line) {
            const std::vector<Point> p = horizontal ? std::vector<Point>{{box_.x, Y(lo)}, {box_.x + box_.w, Y(lo)}} : std::vector<Point>{{X(lo), box_.y}, {X(lo), box_.y + box_.h}};
            c.polyline(p, color, s.lw.value_or(1.4), s.ls.value_or("-"), s.alpha.value_or(1));
        } else {
            const double a0 = horizontal ? Y(hi) : X(lo), a1 = horizontal ? Y(lo) : X(hi);
            if (horizontal) c.rect(box_.x, a0, box_.w, a1 - a0, color, "none", 0, s.alpha.value_or(1));
            else c.rect(a0, box_.y, a1 - a0, box_.h, color, "none", 0, s.alpha.value_or(1));
        }
    });
}

Axes& Axes::add_poly(std::vector<Point> p, bool is_rect, Style s) {
    if (s.coords == 0) for (const auto& [x, y] : p) x_.see(x), y_.see(y);
    if (s.label && !s.label->empty()) handles_.push_back({Handle::Patch, s, *s.label});
    const std::string face = css(s.fc ? *s.fc : s.color ? *s.color : "none"), edge = css(s.ec ? *s.ec : s.fc || s.color ? "none" : "#222222");
    return add(s.zorder.value_or(1), s.clip, [this, p, is_rect, s, face, edge](Canvas& c) {
        std::vector<Point> q;
        for (const auto& [x, y] : p) q.push_back(place(x, y, s.coords));
        const double lw = s.lw.value_or(1), a = s.alpha.value_or(1);
        if (is_rect) {
            const double x = std::min(q[0].first, q[2].first), y = std::min(q[0].second, q[2].second), w = std::fabs(q[2].first - q[0].first), h = std::fabs(q[2].second - q[0].second);
            double r = 0;
            if (s.rounding) r = std::min({std::fabs(X(*s.rounding) - X(0)), w / 2, h / 2});
            c.rect(x, y, w, h, face, edge, lw, a, r, r, s.ls.value_or("-"));
            if (s.hatch) c.rect(x, y, w, h, c.hatch(*s.hatch, edge == "none" ? "#444444" : edge), "none", 0, 1, r, r);
        } else {
            c.polyline(q, edge, lw, s.ls.value_or("-"), a, true, face, a);
            if (s.hatch) c.polyline(q, "none", 0, "-", 1, true, c.hatch(*s.hatch, edge == "none" ? "#444444" : edge));
        }
    });
}

Axes& Axes::add_circle(double x, double y, double rx, double ry, Style s) {
    const bool round = ry > 0;
    if (s.coords == 0) x_.see(x - rx), x_.see(x + rx), y_.see(y - std::fabs(ry)), y_.see(y + std::fabs(ry));
    const std::string face = css(s.fc ? *s.fc : s.color ? *s.color : "none"), edge = css(s.ec ? *s.ec : s.fc || s.color ? "none" : "#222222");
    return add(s.zorder.value_or(1), s.clip, [=, this](Canvas& c) {
        const Point p = place(x, y, s.coords);
        const double w = s.coords == 1 ? rx * box_.w : std::fabs(X(x + rx) - X(x)), h = s.coords == 1 ? std::fabs(ry) * box_.h : std::fabs(Y(y + std::fabs(ry)) - Y(y));
        c.ellipse(p.first, p.second, w, round ? w : h, face, edge, s.lw.value_or(1), s.alpha.value_or(1), s.ls.value_or("-"));
    });
}

Axes& Axes::add_text(double x, double y, const std::string& t, Style s) {
    return add(s.zorder.value_or(3), false, [this, x, y, t, s](Canvas& c) {
        Point p = place(x, y, s.coords);
        if (s.offset) p.first += s.offset->first, p.second -= s.offset->second;
        c.text(p.first, p.second, t, look(s, theme().font, "left", "baseline"), &s);
    });
}

Axes& Axes::add_arrow(Point a, Point b, Style s) {
    return add(s.zorder.value_or(2), false, [this, a, b, s](Canvas& c) {
        const std::string color = css(s.color ? *s.color : s.fc ? *s.fc : "#222222");
        c.arrow(place(a.first, a.second, s.coords), place(b.first, b.second, s.coords), s.arrow.value_or("-|>"), color, s.lw.value_or(1.6), s.ms.value_or(16), s.rad.value_or(0), s.shrink.value_or(2), s.ls.value_or("-"),
                s.alpha.value_or(1));
    });
}

Axes& Axes::add_note(const std::string& t, Point xy, Point at, Style s) {
    return add(s.zorder.value_or(3), false, [this, t, xy, at, s](Canvas& c) {
        const Point tip = place(xy.first, xy.second, s.coords == 1 ? 1 : 0);
        Point p = s.offset ? Point{tip.first + s.offset->first, tip.second - s.offset->second} : place(at.first, at.second, s.coords);
        const TextLook l = look(s, theme().font, "center", "center");
        const auto [w, h] = Canvas::rotated_size(t, l);
        // The arrow leaves from the side of the text that faces the point.
        const double cx = p.first + (l.ha == "left" ? w / 2 : l.ha == "right" ? -w / 2 : 0), cy = p.second + (l.va == "top" ? h / 2 : l.va == "bottom" || l.va == "baseline" ? -h / 2 : 0);
        const double dx = tip.first - cx, dy = tip.second - cy, grow = 0.25 * l.size;
        const double k = std::min({1.0, dx != 0 ? (w / 2 + grow) / std::fabs(dx) : 1e9, dy != 0 ? (h / 2 + grow) / std::fabs(dy) : 1e9});
        const std::string color = css(s.ec ? *s.ec : s.color ? *s.color : "#444444");
        if (s.arrow.value_or("->") != "none" && k < 1)
            c.arrow({cx + dx * k, cy + dy * k}, tip, s.arrow.value_or("->"), color, s.lw.value_or(1.1), s.ms.value_or(14), s.rad.value_or(0), s.shrink.value_or(1.5), s.ls.value_or("-"), s.alpha.value_or(1));
        c.text(p.first, p.second, t, l, &s);
    });
}

Axes& Axes::add_box(double x, double y, double w, double h, const std::string& t, Style s) {
    Style b = s;
    b.fc = s.fc.value_or("#ffffff"), b.ec = s.ec.value_or("#222222"), b.color.reset(), b.label.reset(), b.alpha.reset();
    b.lw = s.lw.value_or(1.4), b.zorder = s.zorder.value_or(2);
    if (!b.rounding) b.rounding = 0.15 * std::min(std::fabs(w), std::fabs(h));
    b.clip = false;
    add_poly({{x - w / 2, y - h / 2}, {x + w / 2, y - h / 2}, {x + w / 2, y + h / 2}, {x - w / 2, y + h / 2}}, true, b);
    if (t.empty()) return *this;
    Style l = s;
    l.ha = s.ha.value_or("center"), l.va = s.va.value_or("center"), l.zorder = b.zorder.value_or(2) + 0.5, l.boxed = false;
    const double tx = *l.ha == "left" ? x - w / 2 + s.pad.value_or(0.12 * std::fabs(h)) : *l.ha == "right" ? x + w / 2 - s.pad.value_or(0.12 * std::fabs(h)) : x;
    return add_text(tx, y, t, l);
}

// ---------------------------------------------------------------- axes: settings

Axes& Axes::set_xlim(std::optional<double> lo, std::optional<double> hi) {
    if (lo && hi && *lo > *hi) std::swap(lo, hi), x_.invert = true;
    if (lo) x_.lo = lo;
    if (hi) x_.hi = hi;
    return *this;
}
Axes& Axes::set_ylim(std::optional<double> lo, std::optional<double> hi) {
    if (lo && hi && *lo > *hi) std::swap(lo, hi), y_.invert = true;
    if (lo) y_.lo = lo;
    if (hi) y_.hi = hi;
    return *this;
}
namespace {
Scale scale_of(const std::string& kind, double param) {
    if (kind == "log") return {Scale::Log, param > 0 ? param : 10, 1};
    if (kind == "symlog") return {Scale::Symlog, 10, param > 0 ? param : 1};
    if (kind == "linear") return {};
    throw std::invalid_argument("unknown scale " + kind);
}
}  // namespace
Axes& Axes::set_xscale(const std::string& kind, double param) { return x_.scale = scale_of(kind, param), x_.sticky_lo = false, *this; }
Axes& Axes::set_yscale(const std::string& kind, double param) { return y_.scale = scale_of(kind, param), y_.sticky_lo = false, *this; }
Axes& Axes::grid(bool on, const std::string& axis, bool minor) {
    if (axis != "y") grid_x_ = on;
    if (axis != "x") grid_y_ = on;
    grid_minor_ = minor;
    return *this;
}
Axes& Axes::spines(const std::string& which, bool visible) {
    for (const std::string& w : split(which)) spine_[w] = visible;
    return *this;
}
Axes& Axes::twinx() {
    Axes& t = fig_->make();
    t.twin_of_ = this;
    children_.push_back(&t);
    return t;
}
Axes& Axes::inset(double left, double bottom, double width, double height) {
    Axes& t = fig_->make();
    t.inset_of_ = this;
    t.fixed_ = {left, bottom, width, height};
    children_.push_back(&t);
    return t;
}

// ---------------------------------------------------------------- axes: layout and rendering

void Axes::measure(double& left, double& right, double& top, double& bottom) {
    const double tick = 3.5, gap = 3;
    left = right = top = bottom = 0;
    const Theme& th = theme();
    if (!title_.text.empty()) top = Canvas::text_size(title_.text, look(title_.style, th.title, "center", "bottom")).second + title_.style.pad.value_or(6);
    if (off_) return;
    const auto widest = [&](const Axis& a, double len, bool horizontal, double def_rot) {
        Point w{0, 0};
        for (const Tick& t : ticks(a, len, horizontal)) {
            if (t.text.empty()) continue;
            TextLook l = look(a.style, a.size.value_or(th.tick), "center", "center");
            if (!a.style.rotation) l.rotation = def_rot;
            const auto [x, y] = Canvas::rotated_size(t.text, l);
            w.first = std::max(w.first, x), w.second = std::max(w.second, y);
        }
        return w;
    };
    const double yw = widest(y_, box_.h, false, 0).first;
    left = (yw > 0 ? yw + tick + gap : 2);
    if (!ylabel_.text.empty()) left += Canvas::text_size(ylabel_.text, look(ylabel_.style, th.label, "center", "center")).second + 5;
    const double xh = widest(x_, box_.w, true, 0).second;
    double& xside = x_top_ ? top : bottom;
    xside += xh > 0 ? xh + tick + gap : 2;
    if (!xlabel_.text.empty()) xside += Canvas::text_size(xlabel_.text, look(xlabel_.style, th.label, "center", "center")).second + 4;
    for (const Axes* k : children_)
        if (k->twin_of_ == this && !k->off_) {
            double w = 0;
            for (const Tick& t : ticks(k->y_, box_.h, false)) w = std::max(w, Canvas::text_size(t.text, look(k->y_.style, k->y_.size.value_or(th.tick), "left", "center")).first);
            right = std::max(right, w + tick + gap);
            if (!k->ylabel_.text.empty()) right += Canvas::text_size(k->ylabel_.text, look(k->ylabel_.style, th.label, "center", "center")).second + 5;
        }
    if (cbar_) {
        Axis a;
        a.lo = image_lo_, a.hi = image_hi_;
        double w = 0;
        for (const Tick& t : ticks(a, box_.h, false)) w = std::max(w, Canvas::text_size(t.text, look({}, th.tick, "left", "center")).first);
        right += 8 + 9 + tick + gap + w;
        if (!cbar_label_.text.empty()) right += Canvas::text_size(cbar_label_.text, look(cbar_label_.style, th.label, "center", "center")).second + 5;
    }
}

void Axes::render(Canvas& c) {
    const Theme& th = theme();
    const double tick = 3.5, gap = 3;
    const std::string line = spine_color_.empty() ? th.axis : css(spine_color_);
    const auto xt = ticks(twin_of_ ? twin_of_->x_ : x_, box_.w, true), yt = ticks(y_, box_.h, false);

    if (!off_ && !twin_of_ && (grid_x_ || grid_y_)) {
        if (grid_x_) for (const Tick& t : xt) if (t.major || grid_minor_) c.polyline({{X(t.at), box_.y}, {X(t.at), box_.y + box_.h}}, th.grid, 0.8);
        if (grid_y_) for (const Tick& t : yt) if (t.major || grid_minor_) c.polyline({{box_.x, Y(t.at)}, {box_.x + box_.w, Y(t.at)}}, th.grid, 0.8);
    }
    std::vector<const Artist*> order;
    for (const Artist& a : artists_) order.push_back(&a);
    std::stable_sort(order.begin(), order.end(), [](const Artist* a, const Artist* b) { return a->z < b->z; });
    c.see(box_.x, box_.y), c.see(box_.x + box_.w, box_.y + box_.h);
    const std::string clip = c.clip_rect(box_.x - 1, box_.y - 1, box_.w + 2, box_.h + 2);
    const auto draw = [&](double from, double to) {
        bool open = false;
        for (const Artist* a : order) {
            if (a->z < from || a->z >= to) continue;
            const bool want = a->clip && !off_;
            if (want != open) want ? c.begin_clip(clip) : c.end_clip(), open = want;
            a->draw(c);
        }
        if (open) c.end_clip();
    };
    draw(-1e300, 2.5);  // spines are drawn over the data but under the text

    if (!off_) {
        const auto side = [&](const std::string& s, bool def) { const auto it = spine_.find(s); return it == spine_.end() ? def : it->second; };
        const double x0 = box_.x, y0 = box_.y, x1 = box_.x + box_.w, y1 = box_.y + box_.h;
        const bool image = !image_cmap_.empty() && x_.sticky_lo && x_.sticky_hi;
        if (!twin_of_) {
            if (side("left", true)) c.polyline({{x0, y0}, {x0, y1}}, line, 0.9);
            if (side("bottom", true)) c.polyline({{x0, y1}, {x1, y1}}, line, 0.9);
            if (side("top", th.spine_top || image || x_top_)) c.polyline({{x0, y0}, {x1, y0}}, line, 0.9);
        }
        if (side("right", th.spine_right || image || twin_of_)) c.polyline({{x1, y0}, {x1, y1}}, line, 0.9);

        double deepest = 0;
        if (!twin_of_) {
            const double edge = x_top_ ? y0 : y1, dir = x_top_ ? -1 : 1;
            for (const Tick& t : xt) {
                const double px = X(t.at);
                c.polyline({{px, edge}, {px, edge + dir * (t.major ? tick : tick * 0.6)}}, line, t.major ? 0.9 : 0.6);
                if (t.text.empty()) continue;
                TextLook l = look(x_.style, x_.size.value_or(th.tick), "center", x_top_ ? "bottom" : "top");
                c.text(px, edge + dir * (tick + gap), t.text, l);
                deepest = std::max(deepest, Canvas::rotated_size(t.text, l).second);
            }
            if (!xlabel_.text.empty())
                c.text(x0 + box_.w / 2, edge + dir * ((deepest > 0 ? deepest + tick + gap : 2) + 4), xlabel_.text, look(xlabel_.style, th.label, "center", x_top_ ? "bottom" : "top"));
        }
        double widest = 0;
        const double edge = twin_of_ ? x1 : x0, dir = twin_of_ ? 1 : -1;
        for (const Tick& t : yt) {
            const double py = Y(t.at);
            c.polyline({{edge, py}, {edge + dir * (t.major ? tick : tick * 0.6), py}}, line, t.major ? 0.9 : 0.6);
            if (t.text.empty()) continue;
            TextLook l = look(y_.style, y_.size.value_or(th.tick), twin_of_ ? "left" : "right", "center");
            c.text(edge + dir * (tick + gap), py, t.text, l);
            widest = std::max(widest, Canvas::rotated_size(t.text, l).first);
        }
        if (!ylabel_.text.empty()) {
            TextLook l = look(ylabel_.style, th.label, "center", "center");
            if (!ylabel_.style.rotation) l.rotation = 90;
            const double thick = Canvas::text_size(ylabel_.text, l).second;
            c.text(edge + dir * ((widest > 0 ? widest + tick + gap : 2) + 5 + thick / 2), y0 + box_.h / 2, ylabel_.text, l);
        }
        if (cbar_) {
            const double bx = x1 + 8, bw = 9;
            c.body += "<g shape-rendering=\"crispEdges\">\n";
            for (int i = 0; i < 64; ++i) c.rect(bx, y1 - box_.h * (i + 1) / 64, bw, box_.h / 64 + 0.3, cmap_color(image_cmap_, (i + 0.5) / 64));
            c.body += "</g>\n";
            c.rect(bx, y0, bw, box_.h, "none", line, 0.8);
            Axis a;
            a.lo = image_lo_, a.hi = image_hi_;
            double w = 0;
            for (const Tick& t : ticks(a, box_.h, false)) {
                const double py = y1 - (t.at - image_lo_) / (image_hi_ - image_lo_) * box_.h;
                c.polyline({{bx + bw, py}, {bx + bw + tick, py}}, line, 0.8);
                const TextLook l = look({}, th.tick, "left", "center");
                c.text(bx + bw + tick + gap, py, t.text, l);
                w = std::max(w, Canvas::text_size(t.text, l).first);
            }
            if (!cbar_label_.text.empty()) {
                TextLook l = look(cbar_label_.style, th.label, "center", "center");
                l.rotation = 90;
                c.text(bx + bw + tick + gap + w + 5 + Canvas::text_size(cbar_label_.text, l).second / 2, y0 + box_.h / 2, cbar_label_.text, l);
            }
        }
    }
    draw(2.5, 1e300);
    if (!title_.text.empty()) {
        const std::string at = title_.style.loc.value_or("center");
        double extra = 0;
        if (x_top_) {
            double l, r, t, b;
            measure(l, r, t, b);
            extra = t - Canvas::text_size(title_.text, look(title_.style, th.title, "center", "bottom")).second - title_.style.pad.value_or(6);
        }
        const double x = at == "left" ? box_.x : at == "right" ? box_.x + box_.w : box_.x + box_.w / 2;
        c.text(x, box_.y - title_.style.pad.value_or(6) - extra, title_.text, look(title_.style, th.title, at == "left" || at == "right" ? at : "center", "bottom"));
    }
    if (legend_) render_legend(c);
}

void Axes::render_legend(Canvas& c) {
    std::vector<Handle> h = manual_;
    if (h.empty()) {
        h = handles_;
        for (const Axes* k : children_)
            if (k->twin_of_ == this && !k->legend_) h.insert(h.end(), k->handles_.begin(), k->handles_.end());
    }
    if (h.empty()) return;
    const Style& s = *legend_;
    TextLook t;
    t.size = s.fontsize.value_or(theme().legend), t.va = "center", t.color = theme().text, t.mono = s.mono;
    const int cols = std::max(1, s.ncol.value_or(1)), rows = (static_cast<int>(h.size()) + cols - 1) / cols;
    const double key = t.size * 2.1, sep = t.size * 0.6, inner = t.size * 0.55, colgap = t.size * 1.5;
    std::vector<double> width(static_cast<std::size_t>(cols), 0), height(static_cast<std::size_t>(rows), 0);
    for (std::size_t i = 0; i < h.size(); ++i) {
        const auto [w, tall] = Canvas::text_size(h[i].label, t);
        width[i / rows] = std::max(width[i / rows], w), height[i % rows] = std::max(height[i % rows], tall + t.size * 0.42);
    }
    double w = 2 * inner + (cols - 1) * colgap, tall = 2 * inner - t.size * 0.42;
    for (const double x : width) w += x > 0 ? key + sep + x : 0;
    for (const double x : height) tall += x;
    TextLook head = t;
    head.bold = true;
    const Point hs = s.title ? Canvas::text_size(*s.title, head) : Point{0, 0};
    if (s.title) w = std::max(w, hs.first + 2 * inner), tall += hs.second + t.size * 0.5;

    const double m = 6;
    const auto corner = [&](const std::string& where) {
        double x = box_.x + (box_.w - w) / 2, y = box_.y + (box_.h - tall) / 2;
        if (s.anchor) x = box_.x + s.anchor->first * box_.w - w / 2, y = box_.y + (1 - s.anchor->second) * box_.h - tall / 2;
        if (contains(where, "left")) x = s.anchor ? x + w / 2 : box_.x + m;
        if (contains(where, "right")) x = s.anchor ? x - w / 2 : box_.x + box_.w - w - m;
        if (contains(where, "upper")) y = s.anchor ? y + tall / 2 : box_.y + m;
        if (contains(where, "lower")) y = s.anchor ? y - tall / 2 : box_.y + box_.h - tall - m;
        return Point{x, y};
    };
    std::string where = s.loc.value_or("best");
    if (where == "best") {
        std::vector<Point> pts;
        std::vector<const Axes*> all = {this};
        for (const Axes* k : children_) if (k->twin_of_ == this) all.push_back(k);
        for (const Axes* a : all)
            for (std::size_t i = 0; i < a->points_.size(); ++i) {
                const Point p{a->X(a->points_[i].first), a->Y(a->points_[i].second)};
                pts.push_back(p);
                if (i > 0) {  // also points along the segment, so that long lines are avoided
                    const Point q{a->X(a->points_[i - 1].first), a->Y(a->points_[i - 1].second)};
                    const int n = std::min(24, static_cast<int>(std::hypot(p.first - q.first, p.second - q.second) / 12));
                    for (int k = 1; k < n; ++k) pts.push_back({q.first + (p.first - q.first) * k / n, q.second + (p.second - q.second) * k / n});
                }
            }
        long best = -1;
        for (const char* k : {"upper right", "upper left", "lower left", "lower right", "center right", "center left", "lower center", "upper center"}) {
            const auto [x, y] = corner(k);
            long hits = 0;
            for (const auto& [px, py] : pts) hits += px > x - 3 && px < x + w + 3 && py > y - 3 && py < y + tall + 3;
            if (best < 0 || hits < best) best = hits, where = k;
        }
    }
    auto [x, y] = corner(where);
    if (s.frame) c.rect(x, y, w, tall, "#ffffff", "#cccccc", 0.8, 0.88, 3, 3);
    double top = y + inner;
    if (s.title) {
        head.ha = "left", head.va = "top";
        c.text(x + inner, top, *s.title, head);
        top += hs.second + t.size * 0.5;
    }
    std::size_t i = 0;
    double cx = x + inner;
    for (int k = 0; k < cols && i < h.size(); ++k) {
        double cy = top;
        for (int r = 0; r < rows && i < h.size(); ++r, ++i) {
            const double mid = cy + (height[r] - t.size * 0.42) / 2;
            const Style& e = h[i].style;
            const std::string color = css(e.color.value_or(e.fc.value_or("#1f77b4")));
            if (h[i].kind == Handle::Patch) {
                const std::string face = css(e.fc ? *e.fc : color), edge = e.ec ? css(*e.ec) : "none";
                c.rect(cx, mid - t.size * 0.36, key, t.size * 0.72, face, edge, e.lw.value_or(0.8), e.alpha.value_or(1));
                if (e.hatch) c.rect(cx, mid - t.size * 0.36, key, t.size * 0.72, c.hatch(*e.hatch, edge == "none" ? "#444444" : edge));
            } else {
                const std::string ls = h[i].kind == Handle::Marker ? "none" : e.ls.value_or("-");
                if (ls != "none" && !ls.empty()) c.polyline({{cx, mid}, {cx + key, mid}}, color, e.lw.value_or(1.6), ls, e.alpha.value_or(1));
                Style one = e;
                one.ms = std::min(e.ms.value_or(6), 8.0);
                draw_markers(c, {{cx + key / 2, mid}}, one, e.colors ? css((*e.colors)[0]) : color, std::max(0.6, e.alpha.value_or(1)));
            }
            c.text(cx + key + sep, mid, h[i].label, t);
            cy += height[r];
        }
        cx += key + sep + width[k] + colgap;
    }
}

// ---------------------------------------------------------------- figure

Figure::Figure(double width, double height) : w_(width * 72), h_(height * 72) {}
Figure::~Figure() = default;

Axes& Figure::make() {
    axes_.push_back(std::make_unique<Axes>(this, static_cast<int>(axes_.size())));
    return *axes_.back();
}
void Figure::grid(int rows, int cols, const Grid& g) { rows_ = rows, cols_ = cols, grid_ = g; }
Axes& Figure::cell(int row, int col, int row_span, int col_span) {
    Axes& a = make();
    a.cell_ = {row, col, row_span, col_span};
    return a;
}
std::vector<Axes*> Figure::subplots(int rows, int cols, const Grid& g) {
    grid(rows, cols, g);
    std::vector<Axes*> out;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) out.push_back(&cell(r, c));
    return out;
}
Axes& Figure::add_axes(double left, double bottom, double width, double height) {
    Axes& a = make();
    a.fixed_ = {left, bottom, width, height};
    return a;
}

void Figure::layout() {
    const double edge = 6;
    double head = 0;
    if (!suptitle_.empty()) head = Canvas::text_size(suptitle_, look(suptitle_style_, theme().suptitle, "center", "top")).second + 10;
    Vec wr = grid_.width_ratios, hr = grid_.height_ratios;
    wr.resize(static_cast<std::size_t>(cols_), 1), hr.resize(static_cast<std::size_t>(rows_), 1);
    const double ws = total(wr), hs = total(hr);
    for (auto& a : axes_)
        if (a->cell_[0] >= 0) a->box_ = {0, 0, w_ / std::max(1, cols_) * 0.8, h_ / std::max(1, rows_) * 0.75};  // a first guess, so that ticks can be counted
    std::vector<double> cx(static_cast<std::size_t>(cols_)), cw(cx.size()), ry(static_cast<std::size_t>(rows_)), rh(ry.size());
    for (int pass = 0; pass < 4 && rows_ > 0; ++pass) {
        std::vector<double> l(static_cast<std::size_t>(cols_), 0), r(l), t(static_cast<std::size_t>(rows_), 0), b(t);
        for (auto& a : axes_) {
            if (a->cell_[0] < 0) continue;
            double dl, dr, dt, db;
            a->measure(dl, dr, dt, db);
            const auto [row, col, rs, cs] = a->cell_;
            l[col] = std::max(l[col], dl), r[col + cs - 1] = std::max(r[col + cs - 1], dr);
            t[row] = std::max(t[row], dt), b[row + rs - 1] = std::max(b[row + rs - 1], db);
        }
        // Panels share what is left after margins and gaps, in proportion to their ratios.
        const auto share = [&](double full, const Vec& before, const Vec& after, const Vec& ratio, double sum, double space, double start, std::vector<double>& pos, std::vector<double>& len) {
            const std::size_t n = ratio.size();
            double used = 2 * edge;
            for (std::size_t i = 0; i < n; ++i) used += before[i] + after[i];
            const double gap = 14;
            double unit = std::max(10.0, (full - used - gap * static_cast<double>(n - 1)) / sum);
            if (space >= 0 && n > 1) {  // a requested gap larger than what the labels need
                double extra = 0;
                for (std::size_t i = 0; i + 1 < n; ++i) extra += std::max(0.0, space * unit * sum / static_cast<double>(n) - (after[i] + before[i + 1] + gap));
                unit = std::max(10.0, unit - extra / sum);
            }
            double at = start + edge;
            for (std::size_t i = 0; i < n; ++i) {
                at += before[i];
                pos[i] = at, len[i] = unit * ratio[i];
                at += len[i] + after[i] + gap;
                if (space >= 0 && i + 1 < n) at += std::max(0.0, space * unit * sum / static_cast<double>(n) - (after[i] + before[i + 1] + gap));
            }
        };
        share(w_, l, r, wr, ws, grid_.wspace, 0, cx, cw);
        share(h_ - head, t, b, hr, hs, grid_.hspace, head, ry, rh);
        for (auto& a : axes_) {
            if (a->cell_[0] < 0) continue;
            const auto [row, col, rs, cs] = a->cell_;
            a->box_ = {cx[col], ry[row], cx[col + cs - 1] + cw[col + cs - 1] - cx[col], ry[row + rs - 1] + rh[row + rs - 1] - ry[row]};
        }
    }
    const auto keep_aspect = [](Axes& a) {
        if (!a.equal_) return;
        const auto [x0, x1] = a.xlim();
        const auto [y0, y1] = a.ylim();
        const double want = std::fabs((y1 - y0) / (x1 - x0)), have = a.box_.h / a.box_.w;
        if (have > want) a.box_.y += (a.box_.h - a.box_.w * want) / 2, a.box_.h = a.box_.w * want;
        else a.box_.x += (a.box_.w - a.box_.h / want) / 2, a.box_.w = a.box_.h / want;
    };
    for (auto& a : axes_)
        if (a->fixed_ && !a->inset_of_) {
            const auto [l, b, w, h] = *a->fixed_;
            a->box_ = {l * w_, (1 - b - h) * h_, w * w_, h * h_};
        }
    for (auto& a : axes_) if (!a->twin_of_ && !a->inset_of_) keep_aspect(*a);
    for (auto& a : axes_) {
        if (a->twin_of_) a->box_ = a->twin_of_->box_;
        if (a->inset_of_) {
            const auto& p = a->inset_of_->box_;
            const auto [l, b, w, h] = *a->fixed_;
            a->box_ = {p.x + l * p.w, p.y + (1 - b - h) * p.h, w * p.w, h * p.h};
            keep_aspect(*a);
        }
    }
}

std::string Figure::svg() {
    layout();
    Canvas c;
    for (auto& a : axes_) a->render(c);
    if (!suptitle_.empty()) {
        double l = 1e300, r = -1e300, top = 1e300;
        for (auto& a : axes_) l = std::min(l, a->box_.x), r = std::max(r, a->box_.x + a->box_.w);
        top = 6;
        c.text(l > r ? w_ / 2 : (l + r) / 2, top, suptitle_, look(suptitle_style_, theme().suptitle, "center", "top"));
    }
    for (const Note& n : texts_) c.text(n.x * w_, (1 - n.y) * h_, n.text, look(n.style, theme().font, "left", "baseline"), &n.style);
    const double pad = 7, x0 = c.x0 - pad, y0 = c.y0 - pad, w = c.x1 - c.x0 + 2 * pad, h = c.y1 - c.y0 + 2 * pad;
    std::string s = f("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{} {} {} {}\" width=\"{}\" height=\"{}\" "
                      "font-family=\"Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif\">\n",
                      num(x0), num(y0), num(w), num(h), num(w * 4 / 3), num(h * 4 / 3));
    if (contains(c.body, "class=\"m\"")) s += "<style>.m{font-family:Menlo,Consolas,'DejaVu Sans Mono','Liberation Mono',monospace}</style>\n";
    if (!c.defs.empty()) s += "<defs>\n" + c.defs + "</defs>\n";
    s += f("<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#ffffff\"/>\n", num(x0), num(y0), num(w), num(h));
    return s + c.body + "</svg>\n";
}

void Figure::save(const std::string& path) {
    const std::string s = svg();
    write_file(path.starts_with("/") || (path.size() > 1 && path[1] == ':') ? path : repo_path(path), s);
    print("  wrote {} ({} KB)", path, (s.size() + 1023) / 1024);
}

}  // namespace lab::plot
