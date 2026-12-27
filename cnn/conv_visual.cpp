/// See a convolution computed step by step, as pictures in your terminal.
///
/// A 6x6 image and one 3x3 kernel (a vertical-edge detector). The kernel slides over the image; at every
/// position:
///     output cell = Σ (3x3 patch ⊙ kernel) + bias          (⊙ = multiply cell by cell)
/// Then ReLU, then 2x2 max pooling, then what padding and stride do to the output size:
///     out = (n + 2p - k) / s + 1
/// At the end: the 8 filters a REAL trained CNN learned (cnn.cpp) and what they see in a real image.
///
///     ./run cnn/conv_visual        (press Enter to go to the next step)
#include "cnn/conv_visual.hpp"

#include <set>

#include "cnn/cnn.hpp"
#include "common/parallel.hpp"
#include "common/term.hpp"

using namespace cnn;

namespace {

const ArrD &X = EXAMPLE_IMAGE, &K = EXAMPLE_KERNEL;
const double B = EXAMPLE_BIAS;
const i64 k = K.dim(0), Hn = X.dim(0), Ho = out_size(Hn, k);

// The same three as a batch of one image and a layer of one filter.
const ArrD X4 = X.reshape({1, 1, Hn, Hn}), K4 = K.reshape({1, 1, k, k}), B1 = ArrD::of({B});

// ---------------------------------------------------------------- printing

using Lines = std::vector<std::string>;
using Cells = std::set<std::pair<i64, i64>>;
using Paint = std::string (*)(std::string_view);  // cyan: the image; yellow: the kernel; green: results

std::string n(double v) { return f("{:g}", v + 0.0); }  // + 0.0 turns -0 into 0

/// A matrix as text. Cells in `marked` are [bracketed] and coloured; NaN means "not computed yet".
Lines grid(const ArrD& M, const Cells& marked = {}, Paint paint = cyan) {
    Lines lines;
    for (i64 i = 0; i < M.dim(0); ++i) {
        std::string line;
        for (i64 j = 0; j < M.dim(1); ++j) {
            const std::string s = std::isnan(M(i, j)) ? "·" : n(M(i, j));
            line += marked.count({i, j}) ? paint(f("[{:>4}]", s)) : f(" {:>4} ", s);
        }
        lines.push_back(line);
    }
    return lines;
}

/// How wide a text is on the screen: colour codes like "\033[96m" take no space.
std::size_t width(const std::string& s) {
    std::size_t w = utf8_len(s);
    for (std::size_t i = s.find('\033'); i != std::string::npos; i = s.find('\033', i + 1)) w -= s.find('m', i) + 1 - i;
    return w;
}

/// Print blocks of text next to each other.
void beside(const std::vector<Lines>& blocks, const Lines& titles = {}, int gap = 6) {
    std::vector<std::size_t> widths;
    std::size_t height = 0;
    for (const Lines& b : blocks) {
        widths.push_back(0);
        for (const std::string& line : b) widths.back() = std::max(widths.back(), width(line));
        height = std::max(height, b.size());
    }
    const std::string space = repeat(" ", gap);
    if (!titles.empty()) {
        Lines names;
        for (std::size_t c = 0; c < titles.size(); ++c) names.push_back(ljust(titles[c], widths[c]));
        print("{}", rstrip(join(names, space)));
    }
    for (std::size_t i = 0; i < height; ++i) {
        Lines parts;
        for (std::size_t c = 0; c < blocks.size(); ++c) {
            const std::string s = i < blocks[c].size() ? blocks[c][i] : "";
            parts.push_back(s + std::string(widths[c] - width(s), ' '));
        }
        print("{}", rstrip("   " + join(parts, space)));
    }
}

int step = 0;
void title(const std::string& s) { print("STEP {}: {}\n", step++, s); }
void next_step() {
    pause("\n  [Enter] next step ");
    print("\n{}\n", repeat("=", 72));
}

// ---------------------------------------------------------------- the steps

void setup() {
    title("the setup. A 6x6 grayscale image (0 = black, 1 = white) and ONE 3x3 kernel.");
    Lines picture;
    for (const std::string& line : ascii_image(X)) picture.push_back(" " + line);
    beside({grid(X), picture, grid(K)}, {"   image X (numbers)", "  as a picture", "kernel K (weights)"});
    print("\n  The kernel's left column is negative and its right column positive: it asks");
    print("  'is it brighter on my RIGHT than on my LEFT?'  That's a vertical-edge detector");
    print("  (the classic Sobel filter). The middle row counts double. Bias b = {}.", n(B));
    print("\n  Output size: (n + 2p - k) / s + 1 = ({} + 0 - {}) / 1 + 1 = {}  →  a {}x{} feature map.", Hn, k, Ho, Ho, Ho);
    print("  Each output cell = Σ(3x3 patch ⊙ kernel) + bias. Same 9 weights at EVERY position.");
    next_step();
}

ArrD patch_at(i64 i, i64 j) { return X.slice(i, i + k, 0).slice(j, j + k, 1); }

/// One output cell in full detail.
void show_cell(ArrD& out, i64 i, i64 j) {
    title(f("output cell ({}, {})", i, j));
    const ArrD patch = patch_at(i, j), products = patch * K;
    out(i, j) = sum(products) + B;
    Cells window;
    for (i64 u = 0; u < k; ++u)
        for (i64 v = 0; v < k; ++v) window.insert({i + u, j + v});
    print("  The 3x3 window sits on rows {}-{}, columns {}-{} of the image:\n", i, i + 2, j, j + 2);
    beside({grid(X, window), grid(patch), grid(K), grid(products)}, {"   image (window in [ ])", "patch", "kernel", "patch ⊙ kernel"}, 4);
    Lines terms;
    for (const double v : products) terms.push_back(v < 0 ? "(" + n(v) + ")" : n(v));
    print("\n  sum of the 9 products = {}", join(terms, " + "));
    print("                        = {}", n(sum(products)));
    print("  + bias ({})           = {}   → output cell ({}, {})\n", n(B), green(n(out(i, j))), i, j);
    print("  feature map so far:");
    beside({grid(out, {{i, j}}, green)});
}

/// The first row cell by cell, the other rows as a list. Returns the full feature map.
ArrD slide() {
    ArrD out({Ho, Ho}, NAN);
    for (i64 j = 0; j < Ho; ++j) {
        show_cell(out, 0, j);
        if (j == 0) print("{}", dim("\n  The block's left edge is inside the window (dark left, bright right): a big\n"
                                    "  positive number. The kernel 'found' what it looks for."));
        if (j == 2) print("{}", dim("\n  Now bright is on the LEFT and dark on the RIGHT: strongly negative. This kernel\n"
                                    "  fires on dark→bright edges only; it is a pattern detector, not a general 'edge' detector."));
        next_step();
    }
    title("the remaining rows, same recipe (slide right, then move down one row):");
    for (i64 i = 1; i < Ho; ++i)
        for (i64 j = 0; j < Ho; ++j) {
            const double evidence = sum(patch_at(i, j) * K);
            out(i, j) = evidence + B;
            print("  cell ({}, {}): Σ(patch ⊙ K) = {:>4}, + bias → {}", i, j, n(evidence), green(n(out(i, j))));
        }
    print("\n  the full feature map:");
    beside({grid(out)});
    next_step();
    return out;
}

void show_im2col(const ArrD& out) {
    title(f("the same thing, fast. All {} windows at once as ONE matrix multiply (im2col):", Ho * Ho));
    const ArrD cols = im2col(X4, k);
    const auto numbers = [](const ArrD& row, const char* format) {
        Lines s;
        for (const double v : row) s.push_back(f(format, n(v)));
        return join(s, " ");
    };
    print("  im2col cuts every 3x3 patch into a ROW of 9 numbers → a {} matrix. The first 3 rows:", shape_str(cols.shape()));
    for (i64 r = 0; r < 3; ++r) print("     {}   ← patch at (0, {})", cyan("[" + numbers(cols.row(r), "{:>3}") + " ]"), r);
    print("     ...");
    print("  kernel flattened to a column of 9: {}", yellow("[" + numbers(K.flatten(), "{}") + "]"));
    print("\n  ({}, 9) @ (9, 1) + b = ({}, 1) → reshape to {}x{}.", cols.dim(0), cols.dim(0), Ho, Ho);
    Generator rng(0);
    Conv2D conv(1, 1, {.k = k}, rng);
    conv.W = K4, conv.b = B1;
    const ArrD fast = conv.forward(X4).reshape({Ho, Ho}), slow = conv2d_naive(X4, K4, B1).reshape({Ho, Ho});
    if (!allclose(fast, out) || !allclose(slow, out)) throw std::logic_error("the fast and the slow convolution differ");
    print("{}  (Conv2D and conv2d_naive in cnn.hpp agree)", green("  Same numbers as the cell-by-cell loop ✔"));
    print("  GPUs love this: a huge matrix multiply is exactly what they are built for.");
    next_step();
}

ArrD show_relu(const ArrD& out) {
    title("ReLU = max(0, z) on every cell. Negative evidence becomes 0.");
    const ArrD relu = maximum(out, 0.0);
    Cells alive;
    for (i64 i = 0; i < Ho; ++i)
        for (i64 j = 0; j < Ho; ++j)
            if (relu(i, j) > 0) alive.insert({i, j});
    beside({grid(out), grid(relu, alive, green)}, {"   feature map", "after ReLU"}, 8);
    print("\n  Only the block's LEFT edge survives. A second kernel (this one flipped left↔right)\n"
          "  would light up on the right edge: that is why real layers have MANY kernels (channels).");
    next_step();
    return relu;
}

void show_pooling(const ArrD& relu) {
    title("2x2 max pooling (stride 2). Keep only the biggest number of each 2x2 block.");
    ArrD pooled({Ho / 2, Ho / 2});
    for (i64 a = 0; a < Ho / 2; ++a)
        for (i64 b = 0; b < Ho / 2; ++b) {
            const ArrD block = relu.slice(2 * a, 2 * a + 2, 0).slice(2 * b, 2 * b + 2, 1);
            const i64 best = argmax(block);  // the first one on ties
            pooled(a, b) = block[best];
            Lines values;
            for (const double v : block) values.push_back(n(v));
            print("  block ({}, {}): values [{}] → max {}{}", a, b, join(values, ", "), green(n(pooled(a, b))),
                  pooled(a, b) == 0 ? "  (all zero: nothing detected here)" : "");
            beside({grid(relu, {{2 * a + best / 2, 2 * b + best % 2}}, green)});
            print();
        }
    print("  pooled map (4x4 → 2x2):");
    beside({grid(pooled)});
    print("\n  What pooling buys: 4x fewer numbers for the next layer, and a small shift of the");
    print("  edge inside a block gives the same answer (a bit of translation invariance).");
    print("  Backward: the gradient of each pooled cell goes ONLY to the winning [cell].");
    next_step();
}

void show_padding_and_stride() {
    title("padding p and stride s change the output size:  out = (n + 2p - k) / s + 1");
    const std::vector<std::pair<i64, i64>> cases = {{0, 1}, {1, 1}, {0, 2}, {1, 2}};
    for (const auto& [p, s] : cases) {
        const ArrD out = conv2d_naive(X4, K4, B1, s, p).row(0).row(0);
        const double exact = static_cast<double>(Hn + 2 * p - k) / static_cast<double>(s) + 1;
        const std::string rounding = exact == std::floor(exact) ? "" : f(" → floor → {}", static_cast<i64>(exact));
        print("  p={}, s={}:  ({} + {} - {}) / {} + 1 = {}{}   →  {}x{}", p, s, Hn, 2 * p, k, s, n(exact), rounding, out.dim(0), out.dim(1));
        beside({grid(out)});
        print();
    }
    print("  p=1 with a 3x3 kernel keeps the size ('same' padding): a ring of zeros around the");
    print("  image lets the window be centred on border pixels. s=2 jumps 2 pixels at a time,");
    print("  which halves the size (like pooling, but learned).");
    next_step();
}

void show_trained_network() {
    title("a REAL trained CNN. Nobody designed its first-layer kernels; they were learned.");
    CNN model = get_model(stdout_is_terminal());
    const std::vector<Param> params = model.params();
    const ArrD &W = *params[0].value, &b = *params[1].value;  // conv1.W and conv1.b
    print("  conv1 has {} kernels, W shape (C_out, C_in, kH, kW) = {}:\n", W.dim(0), shape_str(W.shape()));
    for (const i64 from : {0, 4}) {
        std::vector<Lines> kernels;
        Lines titles;
        for (i64 q = from; q < from + 4; ++q) {
            kernels.push_back(grid(W.row(q).row(0).map([](double v) { return round_to(v, 1); })));
            titles.push_back(f("   filter {} (b={:+.2f})", q, b[q]));
        }
        beside(kernels, titles, 3);
        if (from == 0) print();
    }

    const Images val = default_data().val;
    CNN::Activations acts;
    model.forward(val.X.slice(2, 3), &acts);
    const ArrD maps = acts["relu1"].row(0);  // (8, 16, 16)
    const ArrD strongest = max(maps.reshape({maps.dim(0), -1}), 1);
    const std::vector<i64> order = argsort(strongest);  // the two filters that respond most are at the end
    const i64 first = order[order.size() - 1], second = order[order.size() - 2];
    print("\n  A validation image ({}) and the two feature maps (after ReLU) that respond most:\n", CLASSES[val.y[2]]);
    side_by_side({ascii_image(val.X.row(2).row(0)), ascii_image(maps.row(first), 0, strongest[first]), ascii_image(maps.row(second), 0, strongest[first])},
                 {"input image", f("filter {} feature map", first), f("filter {} feature map", second)});
    print("\n  Each feature map is the SAME picture-sized grid, lit up wherever its kernel's");
    print("  pattern appears. Move the shape, and the bright spots move with it (equivariance).");
    next_step();
}

void recap() {
    print("RECAP\n");
    print("  * A conv layer slides a small kernel over the image. Each output cell is a dot");
    print("    product of a patch with the kernel, plus a bias: an MLP neuron that only looks");
    print("    at a 3x3 patch and is REUSED at every position (weight sharing).");
    print("  * Kernel = pattern detector: big positive output where the patch looks like it.");
    print("  * ReLU keeps the positive evidence; max pooling keeps the strongest per block.");
    print("  * Output size = (n + 2p - k) / s + 1. Padding keeps size, stride shrinks it.");
    print("  * In practice all windows are done at once: im2col + one matrix multiply.");
    print("  * A trained CNN learns its own kernels (edges and bars first, shapes later).");
    print("\nNext: README sections 2-6 (./run cnn/make_figures redraws the pictures).");
}

}  // namespace

int main() {
    set_num_threads(1);  // if get_model() has to train: small matrices are fastest on one thread
    setup();
    const ArrD out = slide();
    show_im2col(out);
    const ArrD relu = show_relu(out);
    show_pooling(relu);
    show_padding_and_stride();
    show_trained_network();
    recap();
}
