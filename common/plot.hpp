#pragma once
/// @file
/// Figures as SVG, drawn from scratch. Every picture in this repo is made with this file.
///
///     Figure fig(10, 4);                                   // inches
///     auto ax = fig.subplots(1, 2);
///     ax[0]->plot(x, y, "o-", color("C0"), lw(2), label("simulated"));
///     ax[0]->set_title("Latency"); ax[0]->set_xlabel("utilization"); ax[0]->legend();
///     fig.save("queueing/images/hockey_stick.svg");
///
/// Options are small named values in any order: color, lw, ls, marker, label, alpha, fontsize...
/// Units: line widths, font sizes and marker sizes are points (1/72 inch); positions are data
/// coordinates unless axes_coords() is given. Layout is automatic: room is made for tick labels,
/// titles and legends, and the final picture is cropped to what was drawn.
///
/// Text may contain simple maths between dollar signs: "$x_1^2$", "$\\lambda / \\mu$".

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/fmt.hpp"
#include "common/nd.hpp"
#include "common/stats.hpp"

namespace lab::plot {

using Vec = std::vector<double>;
using Point = std::pair<double, double>;

/// Defaults for every figure; change them at the start of a program.
struct Theme {
    double font = 11, title = 13, label = 11, tick = 10, legend = 9.5, suptitle = 15;
    bool spine_top = false, spine_right = false;
    std::string axis = "#444444", grid = "#e5e5e5", text = "#1a1a1a";
};
Theme& theme();

/// All options of all drawing functions; each function reads the ones it needs.
struct Style {
    std::optional<std::string> color, fc, ec, ls, marker, mfc, mec, label, hatch, cmap, loc, where, ha, va, arrow, title;
    std::optional<double> lw, ms, mew, alpha, zorder, fontsize, rotation, vmin, vmax, capsize, linespacing, rad, shrink, rounding, pad;
    std::optional<Vec> yerr, xerr, base, values, levels;
    std::optional<std::vector<std::string>> colors;
    std::optional<std::array<double, 4>> extent;
    std::optional<Point> anchor, offset;
    std::optional<int> ncol;
    std::optional<std::string> box_fc, box_ec;
    double box_pad = 0.3, box_alpha = 1;
    bool bold = false, italic = false, mono = false, boxed = false, frame = true, clip = true, lower_origin = false,
         equal_aspect = true, density = false, step_hist = false, cumulative = false;
    int coords = 0;  // 0 data, 1 axes fraction, 2 x data + y axes, 3 x axes + y data
    int cells = 0;   // decimals of the numbers written into heatmap cells, -1 = none
    bool write_cells = false;
};

using Opt = std::function<void(Style&)>;

// clang-format off
inline Opt color(std::string v)  { return [=](Style& s) { s.color = v; }; }
inline Opt fc(std::string v)     { return [=](Style& s) { s.fc = v; }; }        ///< fill colour
inline Opt ec(std::string v)     { return [=](Style& s) { s.ec = v; }; }        ///< outline colour
inline Opt lw(double v)          { return [=](Style& s) { s.lw = v; }; }        ///< line width
inline Opt ls(std::string v)     { return [=](Style& s) { s.ls = v; }; }        ///< "-", "--", ":", "-."
inline Opt marker(std::string v) { return [=](Style& s) { s.marker = v; }; }    ///< o s ^ v D * x + . |
inline Opt ms(double v)          { return [=](Style& s) { s.ms = v; }; }        ///< marker size
inline Opt mfc(std::string v)    { return [=](Style& s) { s.mfc = v; }; }
inline Opt mec(std::string v)    { return [=](Style& s) { s.mec = v; }; }
inline Opt mew(double v)         { return [=](Style& s) { s.mew = v; }; }
inline Opt alpha(double v)       { return [=](Style& s) { s.alpha = v; }; }
inline Opt label(std::string v)  { return [=](Style& s) { s.label = v; }; }     ///< legend entry
inline Opt zorder(double v)      { return [=](Style& s) { s.zorder = v; }; }    ///< higher is drawn later
inline Opt hatch(std::string v)  { return [=](Style& s) { s.hatch = v; }; }     ///< "///", "xx", ".."
inline Opt where(std::string v)  { return [=](Style& s) { s.where = v; }; }     ///< steps: "post", "pre", "mid"
inline Opt fontsize(double v)    { return [=](Style& s) { s.fontsize = v; }; }
inline Opt bold()                { return [](Style& s) { s.bold = true; }; }
inline Opt italic()              { return [](Style& s) { s.italic = true; }; }
inline Opt mono()                { return [](Style& s) { s.mono = true; }; }
inline Opt ha(std::string v)     { return [=](Style& s) { s.ha = v; }; }        ///< left, center, right
inline Opt va(std::string v)     { return [=](Style& s) { s.va = v; }; }        ///< top, center, bottom, baseline
inline Opt rotation(double v)    { return [=](Style& s) { s.rotation = v; }; }  ///< degrees, counter-clockwise
inline Opt linespacing(double v) { return [=](Style& s) { s.linespacing = v; }; }
inline Opt axes_coords()         { return [](Style& s) { s.coords = 1; }; }     ///< (0,0) bottom left, (1,1) top right
inline Opt xdata_yaxes()         { return [](Style& s) { s.coords = 2; }; }
inline Opt xaxes_ydata()         { return [](Style& s) { s.coords = 3; }; }
inline Opt offset(double dx, double dy) { return [=](Style& s) { s.offset = Point{dx, dy}; }; }  ///< in points
/// A box behind the text.
inline Opt bbox(std::string face = "white", std::string edge = "none", double pad = 0.3, double opacity = 1) {
    return [=](Style& s) { s.boxed = true, s.box_fc = face, s.box_ec = edge, s.box_pad = pad, s.box_alpha = opacity; };
}
inline Opt no_clip()             { return [](Style& s) { s.clip = false; }; }
inline Opt yerr(Vec v)           { return [=](Style& s) { s.yerr = v; }; }
inline Opt xerr(Vec v)           { return [=](Style& s) { s.xerr = v; }; }
inline Opt capsize(double v)     { return [=](Style& s) { s.capsize = v; }; }
/// Where bars start: the running total in a stacked bar chart.
inline Opt base(Vec v)           { return [=](Style& s) { s.base = v; }; }
inline Opt base(double v)        { return [=](Style& s) { s.base = Vec{v}; }; }
inline Opt colors(std::vector<std::string> v) { return [=](Style& s) { s.colors = v; }; }  ///< one per bar or point
inline Opt values(Vec v)         { return [=](Style& s) { s.values = v; }; }    ///< numbers mapped to colours
inline Opt cmap(std::string v)   { return [=](Style& s) { s.cmap = v; }; }
inline Opt vmin(double v)        { return [=](Style& s) { s.vmin = v; }; }
inline Opt vmax(double v)        { return [=](Style& s) { s.vmax = v; }; }
inline Opt extent(double l, double r, double b, double t) { return [=](Style& s) { s.extent = {l, r, b, t}; }; }
inline Opt lower_origin()        { return [](Style& s) { s.lower_origin = true; }; }
inline Opt auto_aspect()         { return [](Style& s) { s.equal_aspect = false; }; }
/// Write each cell's number into a heatmap.
inline Opt cell_text(int decimals = 2) { return [=](Style& s) { s.write_cells = true, s.cells = decimals; }; }
inline Opt levels(Vec v)         { return [=](Style& s) { s.levels = v; }; }
inline Opt density()             { return [](Style& s) { s.density = true; }; }
inline Opt outline_only()        { return [](Style& s) { s.step_hist = true; }; }
inline Opt cumulative()          { return [](Style& s) { s.cumulative = true; }; }
inline Opt loc(std::string v)    { return [=](Style& s) { s.loc = v; }; }       ///< "upper left", "best", ...
inline Opt ncol(int v)           { return [=](Style& s) { s.ncol = v; }; }
inline Opt title(std::string v)  { return [=](Style& s) { s.title = v; }; }
inline Opt no_frame()            { return [](Style& s) { s.frame = false; }; }
inline Opt anchor(double x, double y) { return [=](Style& s) { s.anchor = Point{x, y}; }; }
inline Opt arrowstyle(std::string v) { return [=](Style& s) { s.arrow = v; }; } ///< "->", "-|>", "<->", "-", "simple"
inline Opt curve(double v)       { return [=](Style& s) { s.rad = v; }; }       ///< bend an arrow
inline Opt shrink(double v)      { return [=](Style& s) { s.shrink = v; }; }    ///< gap at both ends of an arrow
inline Opt rounding(double v)    { return [=](Style& s) { s.rounding = v; }; }  ///< corner radius, data units
inline Opt pad(double v)         { return [=](Style& s) { s.pad = v; }; }
// clang-format on

namespace detail {
void parse_fmt(Style& s, const std::string& fmt);
inline void apply(Style& s, const Opt& o) { o(s); }
inline void apply(Style& s, const std::string& fmt) { parse_fmt(s, fmt); }  ///< "o-", "k--", "s:"
inline void apply(Style& s, const char* fmt) { parse_fmt(s, fmt); }
template <class... O> Style make(const O&... o) {
    Style s;
    (apply(s, o), ...);
    return s;
}
template <class T> concept Numbers = requires(const T& t) {
    std::begin(t);
    std::end(t);
    static_cast<double>(*std::begin(t));
} && !std::is_convertible_v<T, std::string>;
template <class T> Vec vec(const T& t) {
    if constexpr (std::is_arithmetic_v<T>) return {static_cast<double>(t)};
    else return to_vec(t);
}
}  // namespace detail

/// Colour maps: viridis, magma, plasma, Blues, Greens, Oranges, Reds, Greys, Purples, gray, RdBu_r,
/// coolwarm, tab10. t is in [0, 1]; the result is "#rrggbb".
std::string cmap_color(const std::string& name, double t);
/// Define a map of your own from evenly spaced colours; stepped = no blending between them.
void add_cmap(const std::string& name, const std::vector<std::string>& colors, bool stepped = false);

class Figure;
class Canvas;

/// A legend entry made by hand, or collected from drawn data.
struct Handle {
    enum Kind { Line, Patch, Marker } kind = Line;
    Style style;
    std::string label;
};
template <class... O> Handle line_handle(const std::string& text, const O&... o) { return {Handle::Line, detail::make(o...), text}; }
template <class... O> Handle patch_handle(const std::string& text, const O&... o) { return {Handle::Patch, detail::make(o...), text}; }

/// How an axis maps numbers to positions.
struct Scale {
    enum Kind { Linear, Log, Symlog } kind = Linear;
    double base = 10, linthresh = 1;
    double forward(double v) const;
    double inverse(double u) const;
};

class Axes {
  public:
    // ---- data -------------------------------------------------------------------------------
    template <detail::Numbers X, detail::Numbers Y, class... O> Axes& plot(const X& x, const Y& y, const O&... o) {
        return add_line(detail::vec(x), detail::vec(y), detail::make(o...));
    }
    template <class... O> Axes& plot(std::initializer_list<double> x, std::initializer_list<double> y, const O&... o) {
        return add_line(x, y, detail::make(o...));
    }
    /// A step curve; where("post") keeps each value until the next x.
    template <detail::Numbers X, detail::Numbers Y, class... O> Axes& step(const X& x, const Y& y, const O&... o) {
        Style s = detail::make(o...);
        if (!s.where) s.where = "pre";
        return add_line(detail::vec(x), detail::vec(y), s);
    }
    template <detail::Numbers X, detail::Numbers Y, class... O> Axes& scatter(const X& x, const Y& y, const O&... o) {
        return add_scatter(detail::vec(x), detail::vec(y), detail::make(o...));
    }
    template <class... O> Axes& scatter(std::initializer_list<double> x, std::initializer_list<double> y, const O&... o) {
        return add_scatter(x, y, detail::make(o...));
    }
    template <detail::Numbers X, detail::Numbers H, class... O> Axes& bar(const X& x, const H& h, double width, const O&... o) {
        return add_bars(detail::vec(x), detail::vec(h), width, false, detail::make(o...));
    }
    /// Bars named on the axis: bar(names, heights, 0.8, ...).
    template <detail::Numbers H, class... O>
    Axes& bar(const std::vector<std::string>& names, const H& h, double width, const O&... o) {
        return named_bars(names, detail::vec(h), width, false, detail::make(o...));
    }
    template <detail::Numbers Y, detail::Numbers W, class... O> Axes& barh(const Y& y, const W& w, double height, const O&... o) {
        return add_bars(detail::vec(y), detail::vec(w), height, true, detail::make(o...));
    }
    template <detail::Numbers W, class... O>
    Axes& barh(const std::vector<std::string>& names, const W& w, double height, const O&... o) {
        return named_bars(names, detail::vec(w), height, true, detail::make(o...));
    }
    template <detail::Numbers X, detail::Numbers A, detail::Numbers B, class... O>
    Axes& fill_between(const X& x, const A& lo, const B& hi, const O&... o) {
        return add_band(detail::vec(x), detail::vec(lo), detail::vec(hi), detail::make(o...));
    }
    /// Between a curve and a constant level.
    template <detail::Numbers X, detail::Numbers A, class... O>
    Axes& fill_between(const X& x, const A& y, double level, const O&... o) {
        const Vec v = detail::vec(y);
        return add_band(detail::vec(x), v, Vec(v.size(), level), detail::make(o...));
    }
    template <detail::Numbers X, class... O> Axes& hist(const X& data, int bins, const O&... o) {
        const Vec v = detail::vec(data);
        const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        return add_hist(v, histogram(v, bins, *lo, *hi).edges, detail::make(o...));
    }
    template <detail::Numbers X, class... O> Axes& hist(const X& data, const Vec& edges, const O&... o) {
        return add_hist(detail::vec(data), edges, detail::make(o...));
    }
    template <class... O> Axes& boxplot(const std::vector<Vec>& groups, const O&... o) { return add_boxes(groups, detail::make(o...)); }
    /// A matrix as coloured cells; NaN cells are light grey.
    template <class T, class... O> Axes& imshow(const Array<T>& m, const O&... o) {
        return add_image(m.template as<double>(), detail::make(o...));
    }
    /// Level curves / filled bands of z over the grid xs x ys, with z(row = y, column = x).
    template <class... O> Axes& contour(const Vec& xs, const Vec& ys, const ArrD& z, const O&... o) {
        return add_contour(xs, ys, z, false, detail::make(o...));
    }
    template <class... O> Axes& contourf(const Vec& xs, const Vec& ys, const ArrD& z, const O&... o) {
        return add_contour(xs, ys, z, true, detail::make(o...));
    }

    // ---- reference lines, shapes, text ----------------------------------------------------------
    template <class... O> Axes& axhline(double y, const O&... o) { return add_ref(y, y, true, detail::make(o...)); }
    template <class... O> Axes& axvline(double x, const O&... o) { return add_ref(x, x, false, detail::make(o...)); }
    template <class... O> Axes& axhspan(double lo, double hi, const O&... o) { return add_ref(lo, hi, true, detail::make(o...)); }
    template <class... O> Axes& axvspan(double lo, double hi, const O&... o) { return add_ref(lo, hi, false, detail::make(o...)); }
    template <class... O> Axes& hline(double y, double x0, double x1, const O&... o) { return add_line({x0, x1}, {y, y}, detail::make(o...)); }
    template <class... O> Axes& vline(double x, double y0, double y1, const O&... o) { return add_line({x, x}, {y0, y1}, detail::make(o...)); }
    /// A rectangle by its bottom-left corner; rounding(r) rounds it.
    template <class... O> Axes& rect(double x, double y, double w, double h, const O&... o) {
        return add_poly({{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}}, true, detail::make(o...));
    }
    template <class... O> Axes& polygon(const std::vector<Point>& p, const O&... o) { return add_poly(p, false, detail::make(o...)); }
    /// Radius in x data units; the circle is round on screen.
    template <class... O> Axes& circle(double x, double y, double r, const O&... o) { return add_circle(x, y, r, r, detail::make(o...)); }
    template <class... O> Axes& ellipse(double x, double y, double rx, double ry, const O&... o) {
        Style s = detail::make(o...);
        return add_circle(x, y, rx, -ry, s);
    }
    template <class... O> Axes& text(double x, double y, const std::string& s, const O&... o) { return add_text(x, y, s, detail::make(o...)); }
    template <class... O> Axes& arrow(Point from, Point to, const O&... o) { return add_arrow(from, to, detail::make(o...)); }
    /// Text at `at` with an arrow to the point `xy`.
    template <class... O> Axes& annotate(const std::string& s, Point xy, Point at, const O&... o) {
        return add_note(s, xy, at, detail::make(o...));
    }
    /// A labelled rounded box centred on (x, y): the building block of the diagrams.
    template <class... O> Axes& box(double x, double y, double w, double h, const std::string& s, const O&... o) {
        return add_box(x, y, w, h, s, detail::make(o...));
    }

    // ---- axis ------------------------------------------------------------------------------------
    template <class... O> Axes& set_title(const std::string& s, const O&... o) { return title_ = {s, detail::make(o...)}, *this; }
    template <class... O> Axes& set_xlabel(const std::string& s, const O&... o) { return xlabel_ = {s, detail::make(o...)}, *this; }
    template <class... O> Axes& set_ylabel(const std::string& s, const O&... o) { return ylabel_ = {s, detail::make(o...)}, *this; }
    Axes& set_xlim(std::optional<double> lo, std::optional<double> hi);
    Axes& set_ylim(std::optional<double> lo, std::optional<double> hi);
    Axes& set_xscale(const std::string& kind, double param = 0);  ///< "log" (param = base), "symlog" (param = linear zone)
    Axes& set_yscale(const std::string& kind, double param = 0);
    template <class... O> Axes& set_xticks(const Vec& at, const std::vector<std::string>& names, const O&... o) {
        return x_.ticks = at, x_.names = names, x_.style = detail::make(o...), *this;
    }
    template <class... O> Axes& set_yticks(const Vec& at, const std::vector<std::string>& names, const O&... o) {
        return y_.ticks = at, y_.names = names, y_.style = detail::make(o...), *this;
    }
    Axes& set_xticks(const Vec& at) { return x_.ticks = at, x_.names.reset(), *this; }
    Axes& set_yticks(const Vec& at) { return y_.ticks = at, y_.names.reset(), *this; }
    /// How to write tick numbers: [](double v) { return f("{:.0f} ms", v); }
    Axes& xformat(std::function<std::string(double)> fn) { return x_.format = std::move(fn), *this; }
    Axes& yformat(std::function<std::string(double)> fn) { return y_.format = std::move(fn), *this; }
    Axes& tick_size(double pt) { return x_.size = y_.size = pt, *this; }
    Axes& xticks_on_top(bool on = true) { return x_top_ = on, *this; }
    /// Light grid lines; axis is "both", "x" or "y".
    Axes& grid(bool on = true, const std::string& axis = "both", bool minor = false);
    template <class... O> Axes& legend(const O&... o) { return legend_ = detail::make(o...), *this; }
    template <class... O> Axes& legend(const std::vector<Handle>& h, const O&... o) {
        return legend_ = detail::make(o...), manual_ = h, *this;
    }
    const std::vector<Handle>& handles() const { return handles_; }
    /// A second y axis on the right that shares this x axis.
    Axes& twinx();
    Axes& axis_off() { return off_ = true, *this; }
    Axes& invert_x() { return x_.invert = true, *this; }
    Axes& invert_y() { return y_.invert = true, *this; }
    /// One data unit is equally long on both axes.
    Axes& set_aspect_equal() { return equal_ = true, *this; }
    Axes& spines(const std::string& which, bool visible);  ///< which: any of "top right bottom left"
    Axes& spine_color(const std::string& c) { return spine_color_ = c, *this; }
    /// A small plot inside this one; position in axes fractions.
    Axes& inset(double left, double bottom, double width, double height);
    template <class... O> Axes& colorbar(const std::string& text = "", const O&... o) {
        return cbar_ = true, cbar_label_ = {text, detail::make(o...)}, *this;
    }
    Point xlim() const;
    Point ylim() const;

    Axes(Figure* fig, int id) : fig_(fig), id_(id) {}
    Axes(const Axes&) = delete;
    Axes& operator=(const Axes&) = delete;

  private:
    friend class Figure;
    struct Label {
        std::string text;
        Style style;
    };
    struct Axis {
        Scale scale;
        std::optional<double> lo, hi;            // limits set by hand
        double dlo = 1e300, dhi = -1e300;        // limits of the data
        double plo = 1e300;                      // smallest positive value, for log scales
        bool sticky_lo = false, sticky_hi = false;
        bool invert = false;
        std::optional<Vec> ticks;
        std::optional<std::vector<std::string>> names;
        Style style;
        std::function<std::string(double)> format;
        std::optional<double> size;
        void see(double v);
        Point limits() const;
    };
    struct Artist {
        double z;
        bool clip;
        std::function<void(Canvas&)> draw;
    };
    struct Tick {
        double at;
        std::string text;
        bool major = true;
    };
    struct Rect {
        double x = 0, y = 0, w = 0, h = 0;
    };

    Axes& add(double z, bool clip, std::function<void(Canvas&)> draw);
    Axes& add_line(Vec x, Vec y, Style s);
    Axes& add_scatter(Vec x, Vec y, Style s);
    Axes& add_bars(Vec at, Vec len, double width, bool horizontal, Style s);
    Axes& named_bars(const std::vector<std::string>& names, Vec len, double width, bool horizontal, Style s);
    Axes& add_band(Vec x, Vec lo, Vec hi, Style s);
    Axes& add_hist(const Vec& data, const Vec& edges, Style s);
    Axes& add_boxes(const std::vector<Vec>& groups, Style s);
    Axes& add_image(ArrD m, Style s);
    Axes& add_contour(Vec xs, Vec ys, ArrD z, bool filled, Style s);
    Axes& add_ref(double lo, double hi, bool horizontal, Style s);
    Axes& add_poly(std::vector<Point> p, bool is_rect, Style s);
    Axes& add_circle(double x, double y, double rx, double ry, Style s);
    Axes& add_text(double x, double y, const std::string& t, Style s);
    Axes& add_arrow(Point a, Point b, Style s);
    Axes& add_note(const std::string& t, Point xy, Point at, Style s);
    Axes& add_box(double x, double y, double w, double h, const std::string& t, Style s);

    double X(double v) const;
    double Y(double v) const;
    Point place(double x, double y, int coords) const;
    std::vector<Tick> ticks(const Axis& a, double length, bool horizontal) const;
    std::string next_color();
    void share_x();
    void measure(double& left, double& right, double& top, double& bottom);
    void render(Canvas& c);
    void render_legend(Canvas& c);

    Figure* fig_;
    int id_;
    std::array<int, 4> cell_{-1, -1, -1, -1};  // row, column, row span, column span
    std::optional<std::array<double, 4>> fixed_;
    Axes* inset_of_ = nullptr;
    Axes* twin_of_ = nullptr;
    std::vector<Axes*> children_;
    Rect box_;
    Axis x_, y_;
    std::vector<Artist> artists_;
    std::vector<Point> points_;  // where the data is, to find a free corner for the legend
    std::vector<Handle> handles_, manual_;
    std::optional<Style> legend_;
    Label title_, xlabel_, ylabel_, cbar_label_;
    bool off_ = false, equal_ = false, x_top_ = false, cbar_ = false;
    bool grid_x_ = false, grid_y_ = false, grid_minor_ = false;
    std::map<std::string, bool> spine_;
    std::string spine_color_;
    std::string image_cmap_;
    double image_lo_ = 0, image_hi_ = 1;
    int color_index_ = 0;
};

struct Grid {
    std::vector<double> width_ratios = {}, height_ratios = {};
    double wspace = -1, hspace = -1;  ///< minimum gap between panels, as a fraction of a panel
};

class Figure {
  public:
    /// Width and height in inches.
    Figure(double width, double height);
    ~Figure();
    Figure(const Figure&) = delete;
    Figure& operator=(const Figure&) = delete;

    /// rows x cols panels, returned row by row.
    std::vector<Axes*> subplots(int rows, int cols, const Grid& g = {});
    Axes& axes() { return *subplots(1, 1)[0]; }
    /// For panels that span cells: call grid() once, then cell(row, col, row span, column span).
    void grid(int rows, int cols, const Grid& g = {});
    Axes& cell(int row, int col, int row_span = 1, int col_span = 1);
    /// A panel at a fixed position, as fractions of the figure.
    Axes& add_axes(double left, double bottom, double width, double height);

    template <class... O> void suptitle(const std::string& s, const O&... o) { suptitle_ = s, suptitle_style_ = detail::make(o...); }
    /// Text at a position given as fractions of the figure.
    template <class... O> void text(double x, double y, const std::string& s, const O&... o) {
        texts_.push_back({x, y, s, detail::make(o...)});
    }
    std::string svg();
    /// Write the file (relative paths start at the repository root) and print its name and size.
    void save(const std::string& path);

  private:
    friend class Axes;
    struct Note {
        double x, y;
        std::string text;
        Style style;
    };
    Axes& make();
    void layout();
    double w_, h_;
    int rows_ = 0, cols_ = 0;
    Grid grid_;
    std::vector<std::unique_ptr<Axes>> axes_;
    std::string suptitle_;
    Style suptitle_style_;
    std::vector<Note> texts_;
};

}  // namespace lab::plot
