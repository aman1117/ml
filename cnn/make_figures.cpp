/// Draw the pictures used in cnn/README.md (saved to cnn/images/).
///
/// Every number shown in a figure is computed here: the program trains the same CNN as cnn.cpp (same
/// data, settings and seed, so the weights are identical), runs the experiments of cnn_vs_mlp.hpp, and
/// then looks inside the models.
///
///     ./run cnn/make_figures        (~6 s)
#include <array>

#include "cnn/cnn_vs_mlp.hpp"
#include "cnn/conv_visual.hpp"
#include "common/plot.hpp"

using namespace cnn;
using namespace lab::plot;

namespace {

// Colours used in every figure.
const std::string C_IMAGE = "#1f77b4", C_KERNEL = "#ff7f0e", C_OUT = "#2ca02c", RED = "#d62728", GREY = "#555555";
const std::string WINDOW = "#cfe3f7", KERNEL = "#ffe6c7", OUTPUT = "#e3f4e1", PADDING = "#e6e6e6", NOTE = "#fffbe6", NOTE_EDGE = "#d4b106";
const std::string C_MLP = "#7f7f7f", C_FLAT = "#1f77b4", C_GAP = "#2ca02c";
const std::vector<std::string> BLOCK = {"#fdd0a2", "#c6dbef", "#c7e9c0", "#dadaeb"};       // four windows or pooling blocks
const std::vector<std::string> BLOCK_EDGE = {"#e6550d", "#3182bd", "#31a354", "#756bb1"};

void save(Figure& fig, const std::string& name) { fig.save("cnn/images/" + name + ".svg"); }
void blank(Axes& ax, Point x, Point y) { ax.set_xlim(x.first, x.second).set_ylim(y.first, y.second).set_aspect_equal().axis_off(); }
std::string minus(const std::string& s) { return replace_all(s, "-", "−"); }
std::string number(double v) { return minus(std::fabs(v - round_to(v, 2)) < 1e-9 ? f("{:g}", v + 0.0) : f("{:.2f}", v)); }

struct Cells {
    double size = 1;                                      ///< side of a cell in data units
    std::string fill = "white";
    std::map<std::pair<i64, i64>, std::string> own = {};  ///< colours of single cells
    double font = 12;
    std::string (*text)(double) = number;
    bool grey = false;                                    ///< grey level = the value: 0 = black, 1 = white
};
/// A matrix with its top-left corner at (x0, y0); the rows go down.
void draw_grid(Axes& ax, const ArrD& M, double x0, double y0, const Cells& o = {}) {
    for (i64 i = 0; i < M.dim(0); ++i)
        for (i64 j = 0; j < M.dim(1); ++j) {
            const double v = M(i, j), x = x0 + static_cast<double>(j) * o.size, y = y0 - static_cast<double>(i) * o.size;
            const auto own = o.own.find({i, j});
            const bool shaded = o.grey && own == o.own.end();
            const std::string face = shaded ? cmap_color("gray", 0.15 + 0.85 * std::clamp(v, 0.0, 1.0)) : own == o.own.end() ? o.fill : own->second;
            ax.rect(x, y - o.size, o.size, o.size, fc(face), ec("#555555"), lw(1), zorder(1), no_clip());
            ax.text(x + o.size / 2, y - o.size / 2, o.text(v), ha("center"), va("center"), fontsize(o.font), color(shaded && v < 0.45 ? "#ffffff" : "#111111"));
        }
}
/// A frame around rows x cols cells.
void outline(Axes& ax, double x0, double y0, double rows, double cols, const std::string& c, double size = 1, double width = 3, const std::string& style = "-") {
    ax.rect(x0, y0 - rows * size, cols * size, rows * size, fc("none"), ec(c), lw(width), ls(style), zorder(2.4), no_clip());
}
void heading(Axes& ax, double x, double y, const std::string& s) { ax.text(x, y, s, ha("center"), va("bottom"), fontsize(13), bold()); }
void sign(Axes& ax, double x, double y, const std::string& s) { ax.text(x, y, s, ha("center"), va("center"), fontsize(26)); }
void note(Axes& ax, double x, double y, const std::string& s) { ax.text(x, y, s, ha("center"), va("center"), fontsize(12.5), linespacing(1.35), bbox(NOTE, NOTE_EDGE, 0.6)); }
void flow(Axes& ax, Point from, Point to) { ax.arrow(from, to, color("black"), lw(2.5), ms(20), shrink(0)); }
/// Lines of explanation under a figure.
void caption(Figure& fig, double y, const std::string& s) { fig.text(0.5, y, s, ha("center"), va("top"), fontsize(12), linespacing(1.35)); }

/// A picture without axes. The lowest value gets the first colour of the map, the highest the last one.
template <class... O> void picture(Axes& ax, const ArrD& image, const std::string& name, const std::string& map, double lowest, double highest, const O&... o) {
    const double h = static_cast<double>(image.dim(0)), w = static_cast<double>(image.dim(1));
    ax.rect(-0.5, -0.5, w, h, fc(cmap_color(map, -lowest / (highest - lowest))), zorder(-1));  // the colour of 0, in case a browser leaves hairlines between the cells
    ax.imshow(image, cmap(map), vmin(lowest), vmax(highest), o...).set_xticks({}).set_yticks({}).set_title(name, fontsize(11.5));
}
/// Red = positive, blue = negative, with the numbers written into the cells.
void kernel_picture(Axes& ax, const ArrD& K, double limit, const std::string& name, int decimals) { picture(ax, K, name, "RdBu_r", -limit, limit, cell_text(decimals)); }

ArrD image_of(const Images& d, i64 i) { return d.X.row(i).row(0); }
Images one(const Images& d, i64 i) { return {d.X.slice(i, i + 1), d.y.slice(i, i + 1)}; }

/// Send a gradient back through the network and keep what ARRIVES at the output of every layer.
Dict<std::string, ArrD> backward_trace(CNN& model, const ArrD& dlogits) {
    Dict<std::string, ArrD> arriving;
    ArrD d = dlogits;
    for (auto it = model.layers.rbegin(); it != model.layers.rend(); ++it) {
        arriving[it->name] = d;
        d = it->layer->backward(d);
    }
    return arriving;
}

// ---------------------------------------------------------------- 1. one convolution, with numbers

void fig_conv_operation() {
    const ArrD &X = EXAMPLE_IMAGE, &K = EXAMPLE_KERNEL;
    const double b = EXAMPLE_BIAS;
    const i64 i = 1, j = 1;  // the output cell we explain
    const ArrD out = conv2d_naive(X.reshape({1, 1, 6, 6}), K.reshape({1, 1, 3, 3}), ArrD::of({b})).row(0).row(0);
    const ArrD products = X.slice(i, i + 3, 0).slice(j, j + 3, 1) * K;

    Figure fig(12, 6);
    Axes& ax = fig.axes();
    blank(ax, {-0.3, 22.7}, {-9.4, 1.6});
    Cells image{.grey = true};
    for (i64 u = 0; u < 3; ++u)
        for (i64 v = 0; v < 3; ++v) image.own[{i + u, j + v}] = WINDOW;
    draw_grid(ax, X, 0, 0, image);
    outline(ax, j, -i, 3, 3, C_IMAGE);
    heading(ax, 3, 0.75, "input image X  (6x6)");
    ax.text(3, 0.2, "0 = black, 1 = white", ha("center"), fontsize(11), color(GREY));
    ax.text(3, -6.25, "blue window = the patch for output[1,1]\n(it slides right, then down)", ha("center"), va("top"), fontsize(11), color(C_IMAGE));
    sign(ax, 7.4, -3, "⊙");
    draw_grid(ax, K, 8.7, -1.5, {.fill = KERNEL});
    outline(ax, 8.7, -1.5, 3, 3, C_KERNEL);
    heading(ax, 10.2, -1.2, "kernel K (3x3)");
    ax.text(10.2, -4.7, minus(f("bias b = {:g}", b)), ha("center"), va("top"), fontsize(12.5));
    sign(ax, 12.7, -3, "=");
    draw_grid(ax, products, 13.7, -1.5, {.fill = "#f4f4f4"});
    heading(ax, 15.2, -1.2, "patch ⊙ K");
    ax.text(15.2, -4.7, f("sum = {:g}", sum(products)), ha("center"), va("top"), fontsize(12.5));
    sign(ax, 17.6, -3, "→");
    draw_grid(ax, out, 18.6, -1, {.fill = OUTPUT, .own = {{{i, j}, "#9be29b"}}});
    outline(ax, 18.6 + j, -1 - i, 1, 1, C_OUT);
    heading(ax, 20.6, -0.7, "output (4x4)");

    std::vector<std::string> terms;
    for (const double v : products) terms.push_back(v < 0 ? "(" + number(v) + ")" : number(v));
    note(ax, 11.2, -8.6, f("output[{},{}] = Σ (patch ⊙ K) + b = {} + ({}) = {}\n", i, j, join(terms, " + "), number(b), number(out(i, j))) +
                             "The same 9 weights are used at every one of the 16 positions (weight sharing). Output size = (6 − 3)/1 + 1 = " + std::to_string(out.dim(0)) + ".");
    ax.set_title("A convolution: slide the kernel over the image; each output = dot product of a patch with the kernel, plus the bias", fontsize(13.5), bold());
    save(fig, "conv_operation");
    print("  conv_operation: output map {}", out);
}

// ---------------------------------------------------------------- 2. kernels are pattern detectors

void fig_filters() {
    ArrD scene({30, 30});  // several shapes in one picture
    draw_shape(scene, SQUARE, 2, 2, 11, 2);
    draw_shape(scene, DIAG_UP, 2, 17, 11, 2);
    draw_shape(scene, PLUS, 16, 2, 11);
    draw_shape(scene, HORIZONTAL, 16, 14, 9, 2);
    draw_shape(scene, VERTICAL, 17, 21, 11, 1, 0.6);  // a dim one

    struct Filter {
        std::string name;
        ArrD K;
        bool grey;  // show the output as a grey image, not as evidence for and against
    };
    const std::vector<Filter> filters = {{"vertical edge\n(Sobel x)", ArrD::of({{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}}), false},
                                         {"horizontal edge\n(Sobel y)", ArrD::of({{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}}), false},
                                         {"diagonal \"/\"", ArrD::of({{-1, -1, 2}, {-1, 2, -1}, {2, -1, -1}}), false},
                                         {"blur\n(box average)", ArrD({3, 3}, 1.0 / 9), true},
                                         {"sharpen", ArrD::of({{0, -1, 0}, {-1, 5, -1}, {0, -1, 0}}), true}};
    Figure fig(12.5, 5.2);
    fig.grid(2, 6, {.height_ratios = {1, 1.35}});
    Axes& legend = fig.cell(0, 0);
    legend.set_xlim(0, 1).set_ylim(0, 1).axis_off();
    legend.text(0.5, 0.5, "hand-made\n3x3 kernels:\nred = positive,\nblue = negative", ha("center"), va("center"), fontsize(12), linespacing(1.35));
    picture(fig.cell(1, 0), scene, "input image (30x30)", "gray", 0, 1);
    std::vector<std::string> ranges;
    for (std::size_t k = 0; k < filters.size(); ++k) {
        const auto& [name, K, grey] = filters[k];
        kernel_picture(fig.cell(0, static_cast<int>(k) + 1), K, 2.5, name, k == 3 ? 2 : 0);
        const ArrD out = conv2d_naive(scene.reshape({1, 1, 30, 30}), K.reshape({1, 1, 3, 3}), ArrD({1}), 1, 1).row(0).row(0);
        const double limit = max(abs(out));
        const std::string range = minus(f("output: {:.1f} to {:.1f}", min(out), max(out)));
        if (grey) picture(fig.cell(1, static_cast<int>(k) + 1), out, range, "gray", 0, 1);
        else picture(fig.cell(1, static_cast<int>(k) + 1), out, range, "RdBu_r", -limit, limit);
        ranges.push_back(f("{} [{:.1f}, {:.1f}]", split(name, "\n")[0], min(out), max(out)));
    }
    caption(fig, 0.0, "Bottom: the image convolved with each kernel (padding 1). Edge kernels give red (+) on one side of a line, blue (−) on the other\n"
                      "side, and 0 on flat areas. The diagonal kernel responds strongly only to the \"/\" line.");
    fig.suptitle("Kernels are pattern detectors: the output is large where the image locally looks like the kernel", bold(), fontsize(14));
    save(fig, "filters");
    print("  filters: {}", join(ranges, ", "));
}

// ---------------------------------------------------------------- 3. padding and stride

void fig_padding_stride() {
    const i64 n = 5, k = 3, widest = n + 2;
    const std::vector<std::pair<i64, i64>> cases = {{0, 1}, {1, 1}, {1, 2}};
    Figure fig(12, 7.6);
    const auto axes = fig.subplots(1, 3);
    for (std::size_t c = 0; c < cases.size(); ++c) {
        Axes& ax = *axes[c];
        const auto [p, s] = cases[c];
        const i64 o = out_size(n, k, s, p), N = n + 2 * p;
        if (conv2d_naive(ArrD({1, 1, n, n}), ArrD({1, 1, k, k}), ArrD({1}), s, p).dim(3) != o) throw std::logic_error("the output-size formula is wrong");
        blank(ax, {-0.4, static_cast<double>(widest) + 0.4}, {-14.6, 1.9});
        const double x0 = static_cast<double>(widest - N) / 2, y0 = -x0;  // centre the smaller grid
        for (i64 r = 0; r < N; ++r)
            for (i64 q = 0; q < N; ++q) {
                const bool zero = r < p || q < p || r >= N - p || q >= N - p;
                const double x = x0 + static_cast<double>(q), y = y0 - static_cast<double>(r) - 1;
                ax.rect(x, y, 1, 1, fc(zero ? PADDING : "white"), ec(zero ? "#aaaaaa" : "#333333"), lw(1), zorder(zero ? 1 : 1.2));
                if (zero) ax.text(x + 0.5, y + 0.5, "0", ha("center"), va("center"), fontsize(11), color("#888888"));
            }
        outline(ax, x0, y0, k, k, C_KERNEL, 1, 3.5);
        outline(ax, x0 + static_cast<double>(s), y0, k, k, C_OUT, 1, 2.8, "--");
        ax.text(widest / 2.0, 1.0, f("p = {}, s = {}", p, s), ha("center"), fontsize(15), bold());
        ax.text(widest / 2.0, 0.35, "orange: 1st window, green: 2nd", ha("center"), fontsize(11), color(GREY));

        const double left = static_cast<double>(widest - o) / 2, top = -static_cast<double>(widest) - 2.1;
        for (i64 r = 0; r < o; ++r)
            for (i64 q = 0; q < o; ++q)
                ax.rect(left + static_cast<double>(q), top - static_cast<double>(r) - 1, 1, 1, fc(r == 0 && q == 0 ? "#f7bd85" : r == 0 && q == 1 ? "#8fce8f" : OUTPUT), ec(C_OUT), lw(1.5));
        ax.text(widest / 2.0, top + 0.95, f("({} + 2·{} − {}) / {} + 1 = {}   →   {}x{}", n, p, k, s, o, o, o), ha("center"), va("center"), fontsize(12.5), bbox(NOTE, NOTE_EDGE, 0.45));
    }
    fig.suptitle("Padding and stride: a 5x5 input (white) and a 3x3 kernel. Grey cells are zero padding.", bold(), fontsize(14.5));
    caption(fig, -0.01, "p = 0 shrinks the map by k − 1.   p = 1 with a 3x3 kernel keeps the size (\"same\" padding).\ns = 2 jumps two cells per step and roughly halves the size.");
    save(fig, "padding_stride");
}

// ---------------------------------------------------------------- 4. max pooling, forward and backward

/// A real 4x4 block of a real ReLU feature map, and the real gradient routing.
void fig_maxpool(CNN& model, const Images& val) {
    const Images d = one(val, 0);
    CNN::Activations acts;
    ArrD start(model.forward(d.X, &acts).shape());
    start(0, d.y[0]) = 1.0;  // the gradient of the true class's score
    const Dict<std::string, ArrD> arriving = backward_trace(model, start);
    const ArrD maps = acts["relu1"].row(0);

    // The winner of block (a, b) of a 4x4 square: its position, and whether it is the only one.
    const auto winner = [](const ArrD& square, i64 a, i64 b) {
        const ArrD w = square.slice(2 * a, 2 * a + 2, 0).slice(2 * b, 2 * b + 2, 1);
        const i64 at = argmax(w);
        return std::pair(std::pair(2 * a + at / 2, 2 * b + at % 2), w[at] > 0 && count_true(equal(w, w[at])) == 1);
    };
    // Look for the square with the most non-zero values, preferably with one clear winner per block.
    const auto square = [](const ArrD& map, i64 r, i64 c) { return map.slice(r, r + 4, 0).slice(c, c + 4, 1); };
    std::array<i64, 3> where{};
    i64 best = -1;
    for (i64 ch = 0; ch < maps.dim(0); ++ch)
        for (i64 r = 0; r < SIZE; r += 4)
            for (i64 c = 0; c < SIZE; c += 4) {
                const ArrD s = square(maps.row(ch), r, c);
                const bool clear = winner(s, 0, 0).second && winner(s, 0, 1).second && winner(s, 1, 0).second && winner(s, 1, 1).second;
                const i64 score = count_true(s > 0.0) + (clear ? 10 : 0);
                if (score > best) best = score, where = {ch, r, c};
            }
    const auto [ch, r, c] = where;
    const ArrD A = square(maps.row(ch), r, c), dA = square(arriving.at("relu1").row(0).row(ch), r, c);
    const ArrD P = acts["pool1"].row(0).row(ch).slice(r / 2, r / 2 + 2, 0).slice(c / 2, c / 2 + 2, 1);
    const ArrD dP = arriving.at("pool1").row(0).row(ch).slice(r / 2, r / 2 + 2, 0).slice(c / 2, c / 2 + 2, 1);

    const double cell = 1.45;
    const auto two = [](double v) { return f("{:.2f}", v); };
    const auto gradient = [](double v) { return v == 0 ? std::string("0") : minus(f("{:+.3f}", v)); };
    Cells before{.size = cell, .font = 13, .text = two}, small{.size = cell, .font = 13, .text = two}, after{.size = cell, .font = 12, .text = gradient};
    for (i64 i = 0; i < 4; ++i)
        for (i64 j = 0; j < 4; ++j) before.own[{i, j}] = BLOCK[static_cast<std::size_t>(i / 2 * 2 + j / 2)];
    for (i64 a = 0; a < 2; ++a)
        for (i64 b = 0; b < 2; ++b) small.own[{a, b}] = after.own[winner(A, a, b).first] = BLOCK[static_cast<std::size_t>(2 * a + b)];

    Figure fig(12, 6);
    Axes& ax = fig.axes();
    blank(ax, {-0.2, 24}, {-10.4, 1.9});
    const double mid = -2 * cell;
    draw_grid(ax, A, 0, 0, before);
    for (i64 a = 0; a < 2; ++a)
        for (i64 b = 0; b < 2; ++b) {
            const auto [i, j] = winner(A, a, b).first;
            outline(ax, static_cast<double>(j) * cell, -static_cast<double>(i) * cell, 1, 1, RED, cell);
        }
    heading(ax, 2 * cell, 0.35, f("FORWARD: a real 4x4 block of\na feature map (conv1, channel {})", ch));
    flow(ax, {6.2, mid}, {8.7, mid});
    ax.text(7.4, mid + 0.35, "max of each\n2x2 block", ha("center"), va("bottom"), fontsize(12));
    draw_grid(ax, P, 9, mid + cell, small);
    heading(ax, 9 + cell, mid + cell + 0.3, "pooled (2x2)");
    small.text = gradient, small.font = 12;
    draw_grid(ax, dP, 13.4, mid + cell, small);
    heading(ax, 13.4 + cell, mid + cell + 0.3, "dout (2x2)");
    flow(ax, {16.6, mid}, {17.8, mid});
    draw_grid(ax, dA, 18.1, 0, after);
    heading(ax, 18.1 + 2 * cell, 0.35, "BACKWARD: the gradient goes\nONLY to the winner");
    ax.text(18.1 + 2 * cell, -4 * cell - 0.25, "dX (4x4)", ha("center"), va("top"), fontsize(13), bold());
    note(ax, 11.9, -8.9, "Red boxes = the max of each block. Forward keeps only those 4 numbers. Backward sends each block's gradient to the cell\n"
                         "that won, and 0 to the other three (the losers did not affect the output). The numbers: a real validation image (" + CLASSES[d.y[0]] + ")\n"
                         "through the trained CNN; dout = ∂(score of the true class) / ∂(output of pool1).");
    ax.set_title("Max pooling: keep the strongest response in each 2x2 block; route the gradient back to the winner", bold(), fontsize(14), pad(10));
    save(fig, "maxpool");
    print("  maxpool: block max {}, dout {}", P.flatten().map([](double v) { return round_to(v, 2); }), dP.flatten().map([](double v) { return round_to(v, 3); }));
}

// ---------------------------------------------------------------- 5. receptive field

/// Which input pixels can affect ONE unit at each layer? Computed by sending a one-hot gradient back
/// through 3x3 convolutions with all weights 1 and through 2x2 pooling.
void fig_receptive_field() {
    Generator rng(0);
    Conv2D conv(1, 1, {.k = 3, .pad = 1}, rng);
    conv.W.fill(1.0);
    const auto back_conv = [&](const ArrD& m) {  // the 3x3 window around an active output becomes active
        conv.forward(ArrD({1, 1, m.dim(0), m.dim(1)}));
        return conv.backward(m.reshape({1, 1, m.dim(0), m.dim(1)})).row(0).row(0).map([](double v) { return v > 0 ? 1.0 : 0.0; });
    };
    const auto back_pool = [](const ArrD& m) {  // a pooled cell depends on all 4 cells of its block
        ArrD out({2 * m.dim(0), 2 * m.dim(1)});
        for (i64 i = 0; i < out.dim(0); ++i)
            for (i64 j = 0; j < out.dim(1); ++j) out(i, j) = m(i / 2, j / 2);
        return out;
    };
    struct Stage {
        std::string name;
        i64 side, window, stride;
    };
    const std::vector<Stage> stages = {{"conv1", 16, 3, 1}, {"pool1", 8, 2, 2}, {"conv2", 8, 3, 1}, {"pool2", 4, 2, 2}};
    const auto lines = [](Axes& ax, double cells) {  // the borders of the cells
        for (double v = 0.5; v < cells - 1; ++v) ax.axhline(v, color("#bbbbbb"), lw(0.5)).axvline(v, color("#bbbbbb"), lw(0.5));
    };

    Figure fig(12, 7);
    const auto axes = fig.subplots(2, 4, {.height_ratios = {1, 1.35}});
    i64 seen = 1, jump = 1;  // the rule: a window of size k adds (k - 1)·jump, then a stride multiplies the jump
    std::vector<std::string> sizes;
    for (std::size_t s = 0; s < stages.size(); ++s) {
        const auto& [name, side, window, stride] = stages[s];
        ArrD unit({side, side});
        unit(side / 2 - 1, side / 2 - 1) = 1;  // near the centre
        ArrD field = unit;
        for (std::size_t k = s + 1; k-- > 0;) field = stages[k].window == 3 ? back_conv(field) : back_pool(field);
        i64 top = SIZE, left = SIZE, bottom = -1, right = -1;
        for (i64 i = 0; i < SIZE; ++i)
            for (i64 j = 0; j < SIZE; ++j)
                if (field(i, j) > 0) top = std::min(top, i), left = std::min(left, j), bottom = std::max(bottom, i), right = std::max(right, j);
        const i64 h = bottom - top + 1, w = right - left + 1;
        const std::string sum = f("{} + {}·{} = {}", seen, window - 1, jump, seen + (window - 1) * jump);
        seen += (window - 1) * jump, jump *= stride;
        if (h != seen || w != seen) throw std::logic_error("the receptive-field rule is wrong");
        sizes.push_back(f("'{}': ({}, {})", name, h, w));

        Axes &map = *axes[s], &input = *axes[s + 4];
        picture(map, unit, f("after {}: {}x{} map\none unit (green)", name, side, side), "Greens", 0, 1.3);
        lines(map, static_cast<double>(side));
        picture(input, field, "", "Blues", 0, 1.4);
        lines(input, SIZE);
        input.rect(static_cast<double>(left) - 0.5, static_cast<double>(top) - 0.5, static_cast<double>(w), static_cast<double>(h), fc("none"), ec(RED), lw(2.5), zorder(2.4));
        input.set_title(f("sees {}x{} input pixels", h, w), fontsize(13), bold(), color(RED));
        input.set_xlabel(sum, fontsize(13));
    }
    axes[4]->set_ylabel("the 16x16 input image", fontsize(12));
    fig.suptitle("Receptive field: the deeper a unit sits, the more of the input image it can see", bold(), fontsize(14.5));
    caption(fig, 0.0, "The sums: a window of size k adds k − 1 steps to the view. A step is 1 pixel at first; every 2x2 pool doubles it.\n"
                      "A pool2 unit sees 10 of the 16 rows and columns, enough to hold a whole 5-7 px shape.\n"
                      "Stacking small kernels grows the view cheaply: two 3x3 convs see 5x5 with 18 weights instead of 25 (the VGG idea).");
    save(fig, "receptive_field");
    print("  receptive fields: {{{}}}", join(sizes, ", "));
}

// ---------------------------------------------------------------- 6. im2col

void fig_im2col() {
    const ArrD X = EXAMPLE_IMAGE.slice(1, 5, 0).slice(0, 4, 1);  // a 4x4 crop of the worked example
    const ArrD filters = concat<double>({EXAMPLE_KERNEL.reshape({1, 1, 3, 3}), EXAMPLE_KERNEL.t().reshape({1, 1, 3, 3})});  // vertical and horizontal Sobel
    const ArrD cols = im2col(X.reshape({1, 1, 4, 4}), 3), W = filters.reshape({2, 9}).t(), out = matmul(cols, W);  // (4, 9), (9, 2), (4, 2)
    if (!allclose(out.t().reshape({1, 2, 2, 2}), conv2d_naive(X.reshape({1, 1, 4, 4}), filters, ArrD({2})))) throw std::logic_error("im2col is wrong");

    Figure fig(12.5, 6.6);
    Axes& ax = fig.axes();
    blank(ax, {-0.2, 28.6}, {-11.4, 2.5});
    const double cell = 0.66;
    for (i64 p = 0; p < 4; ++p) {  // the input four times, once per window
        const i64 r = p / 2, c = p % 2;
        const double x = static_cast<double>(c) * 3, y = 0.9 - static_cast<double>(r) * 3.7;
        Cells o{.size = cell, .font = 9.5};
        for (i64 u = 0; u < 3; ++u)
            for (i64 v = 0; v < 3; ++v) o.own[{r + u, c + v}] = BLOCK[static_cast<std::size_t>(p)];
        draw_grid(ax, X, x, y, o);
        outline(ax, x + static_cast<double>(c) * cell, y - static_cast<double>(r) * cell, 3, 3, BLOCK_EDGE[static_cast<std::size_t>(p)], cell, 2.4);
        ax.text(x + 2 * cell, y - 4 * cell - 0.12, f("patch {}", p), ha("center"), va("top"), fontsize(11), color(BLOCK_EDGE[static_cast<std::size_t>(p)]));
    }
    heading(ax, 2.8, 1.2, "input 4x4: 4 windows");
    flow(ax, {5.9, -2.6}, {7.3, -2.6});
    ax.text(6.55, -2.3, "im2col", ha("center"), va("bottom"), fontsize(12), bold());

    Cells rows{.font = 12}, results{.font = 12};
    for (i64 p = 0; p < 4; ++p) {
        for (i64 q = 0; q < 9; ++q) rows.own[{p, q}] = BLOCK[static_cast<std::size_t>(p)];
        for (i64 q = 0; q < 2; ++q) results.own[{p, q}] = BLOCK[static_cast<std::size_t>(p)];
    }
    draw_grid(ax, cols, 7.6, -0.6, rows);
    heading(ax, 12.1, 0.15, "cols (4, 9): one ROW per patch");
    for (i64 q = 0; q < 9; ++q) ax.text(8.1 + static_cast<double>(q), -0.45, f("x{}{}", q / 3, q % 3), ha("center"), fontsize(10), color("#666666"));
    sign(ax, 17.3, -2.6, "@");
    draw_grid(ax, W, 18.1, 1.4, {.fill = KERNEL, .font = 12});
    heading(ax, 19.1, 1.65, "W (9, 2)");
    ax.text(19.1, -7.8, "column 0: vertical-edge kernel,\ncolumn 1: horizontal-edge kernel", ha("center"), va("top"), fontsize(11), color(GREY));
    sign(ax, 20.8, -2.6, "=");
    draw_grid(ax, out, 21.5, -0.6, results);
    heading(ax, 22.5, -0.35, "(4, 2)");
    flow(ax, {23.7, -2.6}, {25.0, -2.6});
    ax.text(24.35, -2.3, "reshape", ha("center"), va("bottom"), fontsize(12));
    const std::vector<std::string> names = {"vertical\nedges", "horizontal\nedges"};
    for (i64 k = 0; k < 2; ++k) {
        const double y = k == 0 ? 0.6 : -3.6;
        Cells o{.font = 12};
        for (i64 p = 0; p < 4; ++p) o.own[{p / 2, p % 2}] = BLOCK[static_cast<std::size_t>(p)];
        ax.text(26.4, y + 0.15, names[static_cast<std::size_t>(k)], ha("center"), va("bottom"), fontsize(11.5));
        draw_grid(ax, out.col(k).reshape({2, 2}), 25.4, y, o);
    }
    note(ax, 14.0, -10.4, "Convolution = (all patches as rows) @ (all filters as columns). In a real layer: (N·H_out·W_out, C_in·k·k) @ (C_in·k·k, C_out).\n"
                          "One big matrix multiply is what GPUs and CPUs do best. The price: every pixel is copied up to k·k = 9 times.");
    ax.set_title("im2col: turn convolution into ONE matrix multiplication (@)", bold(), fontsize(14.5));
    save(fig, "im2col");
}

// ---------------------------------------------------------------- 7. inside the trained network

void fig_learned(CNN& model, const Images& val) {
    const ArrD kernels = *model.params()[0].value;  // conv1.W: (8, 1, 3, 3)
    const i64 index = argmax(equal(val.y, PLUS));   // the first plus in the validation set
    CNN::Activations acts;
    const ArrD p = softmax(model.forward(one(val, index).X, &acts)).row(0);
    const ArrD m1 = acts["relu1"].row(0), m2 = acts["relu2"].row(0);  // (8, 16, 16) and (16, 8, 8)

    Figure fig(12.5, 7.6);
    fig.grid(4, 9, {.width_ratios = {1.15, 1, 1, 1, 1, 1, 1, 1, 1}});
    const auto words = [&](int row, int rows, const std::string& s) {
        Axes& ax = fig.cell(row, 0, rows, 1);
        ax.set_xlim(0, 1).set_ylim(0, 1).axis_off();
        ax.text(0.5, 0.5, s, ha("center"), va("center"), fontsize(12), linespacing(1.3));
    };
    words(0, 1, "conv1 kernels\n(learned 3x3,\nred +, blue −)");
    picture(fig.cell(1, 0), image_of(val, index), "input (" + CLASSES[val.y[index]] + ")", "gray", 0, 1);
    words(2, 2, f("conv2 feature\nmaps (8x8)\nafter ReLU\n\nthe model says:\n{} {:.1%}", CLASSES[argmax(p)], max(p)));
    for (int k = 0; k < 8; ++k) {
        kernel_picture(fig.cell(0, k + 1), kernels.row(k).row(0), max(abs(kernels)), f("filter {}", k), 1);
        picture(fig.cell(1, k + 1), m1.row(k), f("conv1 map {}", k), "magma", 0, max(m1));
    }
    for (int k = 0; k < 16; ++k) picture(fig.cell(2 + k / 8, k % 8 + 1), m2.row(k), f("conv2 map {}", k), "magma", 0, max(m2));
    fig.suptitle("Inside the trained CNN: the 8 learned first-layer kernels, and what every channel sees in one real image", bold(), fontsize(14));
    caption(fig, 0.0, "Row 2: conv1 maps are full-size (16x16) and simple: each lights up where its kernel's small pattern (a bar piece, an edge) appears.\n"
                      "Rows 3-4: conv2 maps are coarser (8x8) and combine conv1 channels, so they respond to bigger parts. Black = 0 after ReLU.");
    save(fig, "learned_filters");
    print("  learned_filters: val image {} -> {} {:.1%}", index, CLASSES[argmax(p)], max(p));
}

// ---------------------------------------------------------------- 8. training curves

void fig_training(const std::vector<Epoch>& history) {
    Vec epoch, train_loss, val_loss, train_acc, val_acc;
    for (const Epoch& h : history) {
        epoch.push_back(h.epoch);
        train_loss.push_back(h.train_loss), val_loss.push_back(h.val_loss);
        train_acc.push_back(100 * h.train_acc), val_acc.push_back(100 * h.val_acc);
    }
    const double C = static_cast<double>(CLASSES.size()), last = epoch.back();
    Figure fig(12, 4.9);
    const auto axes = fig.subplots(1, 2);
    Axes &loss = *axes[0], &acc = *axes[1];
    loss.set_yscale("log").set_ylim(3e-4, 4);
    loss.plot(epoch, train_loss, "o-", color(C_IMAGE), lw(2), label("train")).plot(epoch, val_loss, "s-", color(C_KERNEL), lw(2), label("validation"));
    loss.axhline(std::log(C), color(RED), ls("--"), lw(1.5)).text(last, std::log(C) * 1.18, f("random guessing: ln 6 = {:.2f}", std::log(C)), color(RED), ha("right"), va("bottom"), fontsize(11));
    loss.set_ylabel("cross-entropy loss (log scale)").set_title("loss").legend(loc("lower left"), fontsize(11));
    acc.plot(epoch, train_acc, "o-", color(C_IMAGE), lw(2), label("train")).plot(epoch, val_acc, "s-", color(C_KERNEL), lw(2), label("validation"));
    acc.axhline(100 / C, color(RED), ls("--"), lw(1.5)).text(last, 100 / C + 2, f("chance = {:.1f}%", 100 / C), color(RED), ha("right"), va("bottom"), fontsize(11));
    acc.set_ylim(0, 105).set_ylabel("accuracy (%)").set_title("accuracy").legend(loc("center right"), fontsize(11));
    acc.text(last, 68, f("at the end: train {:.1f}%, validation {:.1f}%", train_acc.back(), val_acc.back()), ha("right"), fontsize(11));
    for (Axes* ax : axes) ax->set_xticks(epoch).set_xlabel("epoch").grid(true, "y");
    fig.suptitle("Training the from-scratch CNN (2,790 parameters, SGD + momentum, 3000 images, batch 32)", bold(), fontsize(14));
    caption(fig, 0.0, "Train numbers are averaged over each epoch while the weights move; validation is measured at the end of the epoch,\nso validation can beat train early on.");
    save(fig, "training_curves");
}

// ---------------------------------------------------------------- 9. CNN vs MLP

void fig_cnn_vs_mlp(const Part1& r1, const Part2& r2) {
    const std::vector<std::string> colours = {C_MLP, C_FLAT, C_GAP};
    Figure fig(12.5, 5.2);
    fig.grid(1, 3, {.width_ratios = {1, 0.72, 1.6}});
    const auto label_bars = [](Axes& ax, const Vec& x, const Vec& height, const char* format) {
        for (std::size_t i = 0; i < x.size(); ++i) ax.text(x[i], height[i], f(format, height[i]), ha("center"), va("bottom"), fontsize(11.5), offset(0, 3));
    };
    Axes& size = fig.cell(0, 0);
    Vec params, left, right;
    for (const Part2::Row& m : r2.rows) params.push_back(static_cast<double>(m.params)), left.push_back(100 * m.left), right.push_back(100 * m.right);
    size.bar({"MLP", "CNN\n(flatten)", "CNN\n(gap)"}, params, 0.8, colors(colours));
    label_bars(size, {0, 1, 2}, params, "{:,.0f}");
    size.set_ylabel("number of parameters").set_title("model size").set_ylim(0, 38000);

    Axes& anywhere = fig.cell(0, 1);
    const Vec accuracy = {100 * r1.mlp.val, 100 * r1.cnn.val};
    anywhere.bar({"MLP", "CNN\n(flatten)"}, accuracy, 0.8, colors({C_MLP, C_FLAT}));
    label_bars(anywhere, {0, 1}, accuracy, "{:.1f}%");
    anywhere.set_ylim(0, 112).set_ylabel("validation accuracy (%)").set_title("shapes anywhere");

    Axes& halves = fig.cell(0, 2);
    const Vec at = {0, 1, 2}, x_left = {-0.2, 0.8, 1.8}, x_right = {0.2, 1.2, 2.2};
    halves.bar(x_left, left, 0.38, color("#c6dbef"), ec("#3182bd"));
    halves.bar(x_right, right, 0.38, colors(colours), ec("black"));
    label_bars(halves, x_left, left, "{:.1f}%");
    label_bars(halves, x_right, right, "{:.1f}%");
    halves.axhline(100.0 / 6, color(RED), ls("--"), lw(1.5), zorder(2.4)).text(2.62, 100.0 / 6 + 1.5, "chance", color(RED), ha("center"), va("bottom"), fontsize(11));
    halves.set_xlim(-0.5, 2.85).set_xticks(at, {"MLP", "CNN (flatten)", "CNN (gap)"}).set_ylim(0, 128).set_ylabel("accuracy (%)").set_yticks({0, 20, 40, 60, 80, 100});
    halves.set_title("train on LEFT-half shapes, test on both halves");
    halves.legend({patch_handle("left half (seen in training)", fc("#c6dbef"), ec("#3182bd")), patch_handle("right half (never seen)", fc("#888888"), ec("black"))}, loc("upper center"), fontsize(11), ncol(2));
    fig.suptitle("Weight sharing: fewer parameters, better accuracy, and (with global pooling) it works at new positions", bold(), fontsize(14));
    caption(fig, -0.015, f("MLP: right-half pixels never carried a shape in training; their first-layer weights moved {:.2f} on average, those of left-half pixels {:.2f}.\n", r2.moved_right, r2.moved_left) +
                          "CNN (flatten): the convs still detect the shape on the right, but the dense layer has a separate weight per position.\n"
                          "CNN (gap): global average pooling forgets WHERE and keeps WHAT.");
    save(fig, "cnn_vs_mlp");
}

// ---------------------------------------------------------------- 10. equivariance and invariance

/// The same shape, moved 8 pixels to the right. Both models were trained on LEFT-half shapes only.
void fig_equivariance(CNN& flat, CNN& gap) {
    const i64 row = 4, s = 6;  // a vertical bar without noise, so that the shift is exact
    ArrD A({SIZE, SIZE}), moved({SIZE, SIZE});
    draw_shape(A, VERTICAL, row, 1, s);
    draw_shape(moved, VERTICAL, row, 9, s);
    const ArrD x = concat<double>({A.reshape({1, 1, SIZE, SIZE}), moved.reshape({1, 1, SIZE, SIZE})});
    CNN::Activations acts;
    const std::array<ArrD, 2> p = {softmax(flat.forward(x)), softmax(gap.forward(x, &acts))};
    const ArrD &f1 = acts["relu1"], &f2 = acts["relu2"], &g = acts["gap"];
    const auto strongest = [](const ArrD& maps) { return argmax(max(maps.row(0).reshape({maps.dim(1), -1}), 1)); };  // channel, for image A
    const i64 ch1 = strongest(f1), ch2 = strongest(f2);
    // Equivariance: B's map == A's map shifted right, by 8 pixels after conv1 and by 4 cells after conv2.
    const auto columns = [](const ArrD& maps, i64 image, i64 from, i64 to) { return maps.row(image).slice(from, to, 2); };
    const double err1 = max_abs_diff(columns(f1, 1, 8, 16), columns(f1, 0, 0, 8));
    // conv2 sees zeros beyond the border but relu(bias) in empty places, so compare the columns whose 3x3
    // window does not touch the border.
    const double err2 = max_abs_diff(columns(f2, 1, 5, 7), columns(f2, 0, 1, 3)), err2_all = max_abs_diff(columns(f2, 1, 4, 8), columns(f2, 0, 0, 4));
    const double gap_diff = max_abs_diff(g.row(0), g.row(1)) / max(abs(g.row(0)));

    Figure fig(12.5, 6);
    const auto axes = fig.subplots(2, 5, {.width_ratios = {1, 1, 1, 1.15, 1.15}});
    std::vector<std::string> says;
    for (int r = 0; r < 2; ++r) {
        const auto ax = [&](int c) -> Axes& { return *axes[static_cast<std::size_t>(5 * r + c)]; };
        const bool top = r == 0;
        picture(ax(0), x.row(r).row(0), top ? "input (true: vertical)" : "", "gray", 0, 1);
        ax(0).set_ylabel(top ? "A: on the left\n(as in training)" : "B: moved 8 px right\n(never seen)", fontsize(12));
        picture(ax(1), f1.row(r).row(ch1), top ? f("conv1 map, channel {}\n(16x16)", ch1) : "", "magma", 0, max(f1.permute({1, 0, 2, 3}).row(ch1)));
        picture(ax(2), f2.row(r).row(ch2), top ? f("conv2 map, channel {}\n(8x8)", ch2) : "", "magma", 0, max(f2.permute({1, 0, 2, 3}).row(ch2)));
        for (int m = 0; m < 2; ++m) {
            const ArrD q = p[static_cast<std::size_t>(m)].row(r);
            const i64 guess = argmax(q);
            std::vector<std::string> colour(CLASSES.size(), "#bbbbbb");
            colour[static_cast<std::size_t>(guess)] = guess == VERTICAL ? C_OUT : RED;
            ax(3 + m).barh(CLASSES, q, 0.8, colors(colour)).invert_y().set_xlim(0, 1.35).set_xticks({0, 0.5, 1});
            ax(3 + m).text(q[guess] + 0.04, static_cast<double>(guess), f("{:.0%}", q[guess]), va("center"), fontsize(11.5));
            if (top) ax(3 + m).set_title(m == 0 ? "CNN (flatten)\nprediction" : "CNN (gap)\nprediction", fontsize(11.5));
            else ax(3 + m).set_xlabel("probability");
            says.push_back(f("{} {:.0%}", CLASSES[guess], q[guess]));
        }
    }
    fig.suptitle("Equivariance vs invariance: move the input, and the feature maps move with it", bold(), fontsize(14.5));
    caption(fig, -0.01, f("Feature maps of B = feature maps of A shifted right: max difference {:.0f} at conv1, and {:.0f} at conv2 away from the border. Convolution is\n"
                        "translation-EQUIVARIANT. Flatten + dense reads each position with its own weights, so the moved bar looks like something else (red = wrong).\n"
                        "Global average pooling gives almost the same vector for A and B (they differ by {:.0%}, only because of the zero padding at the border),\n"
                        "so the gap model is translation-INVARIANT. Both models were trained on left-half shapes only (cnn_vs_mlp.cpp, part 2).", err1, err2, gap_diff));
    save(fig, "equivariance");
    print("  equivariance: conv1 err {:.1e}, conv2 err {:.1e} (incl. border {:.2f}), gap rel diff {:.1%}; flatten says {} / {}, gap says {} / {}", err1, err2, err2_all, gap_diff,
          says[0], says[2], says[1], says[3]);
}

// ---------------------------------------------------------------- 11. mistakes

void fig_confusion(CNN& model, const Images& val) {
    const ArrD p = model.predict_proba(val.X);
    const ArrI guess = argmax(p, 1);
    const i64 C = static_cast<i64>(CLASSES.size());
    ArrD table({C, C});
    std::vector<i64> wrong;
    for (i64 i = 0; i < val.size(); ++i) {
        table(val.y[i], guess[i]) += 1;
        if (guess[i] != val.y[i]) wrong.push_back(i);
    }
    const std::size_t shown = std::min<std::size_t>(wrong.size(), 10);
    const int across = std::max(2, static_cast<int>(shown + 1) / 2);
    Figure fig(6.4 + 2.7 * across, 5.8);
    Grid grid{.width_ratios = {2.9}};
    grid.width_ratios.resize(static_cast<std::size_t>(across) + 1, 1.0);
    fig.grid(2, across + 1, grid);
    Axes& ax = fig.cell(0, 0, 2, 1);
    ax.imshow(table, cmap("Blues"));
    for (i64 t = 0; t < C; ++t)
        for (i64 q = 0; q < C; ++q) {
            const double v = table(t, q);
            ax.text(static_cast<double>(q), static_cast<double>(t), f("{:.0f}", v), ha("center"), va("center"), fontsize(12.5), color(v > max(table) / 2 ? "white" : v > 0 && t != q ? RED : "#111111"));
        }
    const Vec ticks = arange(C).as<double>().vec();
    ax.set_xticks(ticks, CLASSES, rotation(30)).set_yticks(ticks, CLASSES).tick_size(11).set_xlabel("predicted", fontsize(12)).set_ylabel("true", fontsize(12));
    ax.set_title(f("confusion matrix: {} validation images,\n{:.1%} correct", val.size(), 1 - static_cast<double>(wrong.size()) / static_cast<double>(val.size())), fontsize(13));
    std::vector<std::string> names;
    for (std::size_t k = 0; k < wrong.size(); ++k) {
        const i64 i = wrong[k];
        names.push_back(CLASSES[val.y[i]] + " → " + CLASSES[guess[i]]);
        if (k >= shown) continue;
        Axes& cell = fig.cell(static_cast<int>(k) % 2, 1 + static_cast<int>(k) / 2);
        picture(cell, image_of(val, i), "", "gray", 0, 1);
        cell.set_title(f("true: {}\npredicted: {} {:.0%}", CLASSES[val.y[i]], CLASSES[guess[i]], p(i, guess[i])), fontsize(11.5), color(RED));
    }
    fig.suptitle("Where the trained CNN goes wrong (right: all of its validation mistakes)", bold(), fontsize(14.5));
    save(fig, "confusion");
    print("  confusion: {} mistakes: {}", wrong.size(), join(names, ", "));
}

}  // namespace

int main() {
    set_num_threads(3);  // part 2 trains three models at the same time
    const double t0 = now();
    print("training the CNN (same settings as cnn.cpp)...");
    const Split data = default_data();
    CNN model;
    const std::vector<Epoch> history = train(model, data.train, data.val, {.verbose = false});
    print("  final: train acc {:.1%}, val loss {:.3f}, val acc {:.1%}", history.back().train_acc, history.back().val_loss, history.back().val_acc);
    print("running the experiments of cnn_vs_mlp.cpp...");
    const Part1 r1 = run_part1(data, 15, 128);
    Part2 r2 = run_part2(half_data(), 15, 128);
    print("  part 1 val acc: MLP {:.1%}, CNN {:.1%}", r1.mlp.val, r1.cnn.val);
    std::vector<std::string> rows;
    for (const Part2::Row& m : r2.rows) rows.push_back(f("{} {:.1%}/{:.1%}", m.model, m.left, m.right));
    print("  part 2 left/right: {}", join(rows, ", "));

    fig_conv_operation();
    fig_filters();
    fig_padding_stride();
    fig_maxpool(model, data.val);
    fig_receptive_field();
    fig_im2col();
    fig_learned(model, data.val);
    fig_training(history);
    fig_cnn_vs_mlp(r1, r2);
    fig_equivariance(r2.flat, r2.gap);
    fig_confusion(model, data.val);
    print("total time {:.1f} s", now() - t0);
}
